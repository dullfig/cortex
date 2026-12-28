//! Wire types — OpenAI-compatible + cache/tokenize request/response (split from main.rs, Phase N).
#![allow(unused_imports)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::info;
use cortex::layers::gpu_engine::{GpuEngine, HiddenCaptures};
use cortex::wgpu;
use cortex::layers::gpu_kv_cache::GpuKvCache;
use cortex::layers::sampler::{Sampler, SamplerConfig};
use cortex::{ForwardTrace, ModelConfig, Tokenizer};

use crate::metrics;
use crate::state::*;
use crate::shims::*;
use crate::chat::*;
use crate::cache::*;

/// Stop sequences for `POST /v1/chat/completions`: one string or up to 16.
///
/// # Arguments
/// In JSON (untagged): either a single non-empty stop string (`"stop": "\n"`)
/// or an array of 1 to 16 non-empty strings (`"stop": ["\nUser:", "<END>"]`),
/// each at most 256 bytes.
///
/// # Returns
/// Not applicable (request field).
///
/// # Errors
/// `400 invalid_stop` when a stop string is empty, longer than 256 bytes, or
/// more than 16 strings are supplied.
#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
pub enum StopParam {
    /// A single stop sequence (`"stop": "\n"`).
    ///
    /// # Arguments
    /// One non-empty UTF-8 stop string of at most 256 bytes.
    ///
    /// # Returns
    /// A [`StopParam`] matching that single stop sequence.
    ///
    /// # Errors
    /// Rejected by request validation with `400 invalid_stop` when empty or
    /// longer than 256 bytes.
    Single(String),
    /// Up to 16 stop sequences (`"stop": ["\nUser:", "<END>"]`).
    ///
    /// # Arguments
    /// A list of 1 to 16 non-empty UTF-8 stop strings, each at most 256 bytes.
    ///
    /// # Returns
    /// A [`StopParam`] matching the earliest occurring sequence in the list.
    ///
    /// # Errors
    /// Rejected by request validation with `400 invalid_stop` when more than
    /// 16 strings are given, or when any string is empty or longer than 256
    /// bytes.
    Multiple(Vec<String>),
}

impl StopParam {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

/// Body of `POST /v1/chat/completions`.
///
/// # Arguments
/// Contract JSON fields: `messages` (non-empty list of [`ChatMessage`]s),
/// `max_tokens` (`>= 1`, default `2048`), `temperature` (`0.0..=2.0`, default
/// `0.7`; `0` = greedy), `top_p` (`(0.0, 1.0]`, optional; default `0.95` when
/// sampling), `top_k` (`>= 1`, optional; default `40` when sampling),
/// `repetition_penalty` (`>= 1.0`, optional; default `1.0` = disabled, applied
/// over a 64-token window), `stop` (optional [`StopParam`]), `seed` (optional
/// `u64`; same weights, prompt, settings and seed give the same reply),
/// `timeout_ms` (`1..=86400000`, optional; deadline for the whole request, GPU
/// queueing included), `stream` (`bool`, default `false`; SSE
/// `chat.completion.chunk` stream ending in `data: [DONE]`), `tools` (optional
/// list of [`Tool`] definitions; mutually exclusive with `response_format`),
/// `response_format` (`{"type": "json_schema", ...}` or
/// `{"type": "json_object"}`; mutually exclusive with `tools`),
/// `continue_final_message` (`bool`, default `false`; requires final message
/// `role: "assistant"` and leaves that turn open without an end-of-turn token
/// so a preempted slice resumes bit-for-bit from its warm KV prefix), and
/// `critical_section_tokens` (`0..=2048`, optional, default `0`; grace tokens
/// allowed past `max_tokens` only when a slice expires inside an active
/// tool-call JSON block, `response_format` schema, or split multi-byte UTF-8
/// sequence). Other fields exist for internal clients and are not part of the
/// contract.
///
/// # Returns
/// Not applicable (request body).
///
/// # Errors
/// Malformed JSON is a `400`, a field of the wrong type a `422`, and
/// out-of-range or incompatible contract fields return `400`, all before any
/// generation. Unknown fields are ignored.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[allow(dead_code)]
    pub(crate) model: Option<String>,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub(crate) max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub(crate) temperature: f32,
    /// Nucleus sampling threshold in `(0.0, 1.0]`. Defaults to `0.95` when
    /// sampling (`temperature > 0`).
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    /// Repetition penalty (`>= 1.0`, default `1.0` = disabled).
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    /// Up to 16 sequences where generation stops and output is truncated.
    #[serde(default)]
    pub(crate) stop: Option<StopParam>,
    /// Sampling seed. With the same model, prompt, settings and seed, a
    /// reply is reproducible. Absent: a fresh seed is drawn; either way
    /// the seed used is echoed in `cortex.settings`. Irrelevant at
    /// temperature 0 (greedy).
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    /// Caller's deadline for the whole request, in milliseconds (queueing
    /// for the GPU included). When it passes, the request is dropped: the
    /// generation stops at its next decode step, the GPU is released, and
    /// the caller gets 504 `request_timeout`. Absent: no deadline. Applies
    /// to stateless requests; a cached (`cache_shards`) generation cannot
    /// be interrupted and runs to its end (review #32). On a stream it
    /// covers the time to the first byte.
    #[serde(default)]
    pub(crate) timeout_ms: Option<u64>,
    #[serde(default)]
    pub(crate) tools: Option<Vec<Tool>>,
    /// Optional OpenAI `tool_choice` (`"auto"`, `"none"`, `"required"`, or
    /// `{"type": "function", "function": {"name": "..."}}`).
    #[serde(default)]
    pub(crate) tool_choice: Option<serde_json::Value>,
    /// Ordered list of cache shard names to compose for this request.
    /// Cortex looks up each shard in the pool, composes them in the given
    /// order (with correct RoPE positions via sequential token replay),
    /// and runs inference over the composed context.
    ///
    /// If any shard is not in the pool, cortex returns 404. Use
    /// POST /v1/cache/load to create shards before referencing them.
    /// If absent (or empty), the request runs stateless with a fresh
    /// temporary cache.
    #[serde(default)]
    pub(crate) cache_shards: Option<Vec<String>>,

    /// Backward-compatible single cache ID. If present and cache_shards
    /// is absent, treated as a one-element shard list. Deprecated in
    /// favor of cache_shards.
    #[serde(default)]
    pub(crate) cache_id: Option<String>,

    /// Inference mode. "generate" (default) produces tokens. "retrieve"
    /// computes attention from query positions over the cached corpus
    /// and returns top-K positions with scores instead of generating.
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) mode: Option<String>,

    /// For `mode: "retrieve"`, number of top-scoring positions to return
    /// (default `10`). For generation (`temperature > 0`), top-k sampling
    /// cutoff (default `40`).
    #[serde(default)]
    pub(crate) top_k: Option<usize>,

    /// OpenAI-compatible streaming flag. When true, the response is an
    /// SSE stream of `chat.completion.chunk` events terminated by a
    /// `data: [DONE]` event. First wire supports stateless mode only
    /// (no cache_shards, mode=generate); cached + streaming is a
    /// follow-up because it requires holding the cache pool lock across
    /// the entire generation, which serializes all other requests.
    #[serde(default)]
    pub(crate) stream: bool,

    /// Gate shims to evaluate on the prefilled prompt's final hidden
    /// state. Each shim must be registered and its phase must be
    /// "gate" (otherwise the request is rejected before generation).
    /// Decisions are evaluated against `shim_rules`; if a rule routes
    /// to silent, generation is skipped and a `done{silent:true}`
    /// response is emitted. Per `project_cortex_v1_shim_api.md`, the
    /// gate fires once after prefill — the single prefill is what made
    /// the decision possible. Empty / absent = no gate dispatch.
    #[serde(default)]
    pub(crate) gate_shims: Vec<String>,

    /// Steer shims to apply during decode (per-token hidden
    /// modification). v1 records the active set in response metadata
    /// but does not yet apply it — the steer-phase forward path is
    /// scheduled for #6b. Listed here so callers (AgentOS) can pin
    /// the wire shape now and v1 servers accept the field without
    /// erroring.
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) steer_shims: Vec<String>,

    /// Injection shims attached to layer entrances (residual add to
    /// hidden state during forward). v1 records the requested set in
    /// response metadata but does not yet apply it — the injection
    /// hook lands in #6c. Field present for forward-compat.
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) inject_shims: Vec<String>,

    /// Declarative dispatch rules evaluated against gate decisions.
    /// First matching rule wins; an `else` arm (rule with no `if`)
    /// is the conventional fallthrough. See `ShimRule` for the wire
    /// shape. Empty / absent = run all gates for observability but
    /// take no action (generation proceeds normally).
    #[serde(default)]
    pub(crate) shim_rules: Vec<ShimRule>,

    /// OpenAI-compatible structured output: `{"type": "json_object"}` or
    /// `{"type": "json_schema", "json_schema": {"schema": {...}}}`.
    /// Generation is constrained so the reply is always valid JSON (matching
    /// the schema). Kept raw so an unsupported shape is a 400 naming it.
    #[serde(default)]
    pub(crate) response_format: Option<serde_json::Value>,

    /// OpenAI / vLLM / llama.cpp extension for preemptive time-slicing: when
    /// `true`, the final message must have `role: "assistant"` and is left open
    /// (no `<|im_end|>` / `<|eot_id|>` / EOS appended) so generation continues
    /// seamlessly from the resident KV prefix (`c-054`).
    #[serde(default)]
    pub(crate) continue_final_message: bool,

    /// Optional grace budget (`0..=2048` tokens, default `0`) granted past
    /// `max_tokens` ONLY when a time-slice quantum expires inside a critical
    /// section (an active tool-call JSON block, `response_format` JSON schema,
    /// or a split multi-byte UTF-8 character) so preemptive schedulers never
    /// context-switch mid-JSON (`c-054`).
    #[serde(default)]
    pub(crate) critical_section_tokens: Option<u32>,
}

pub(crate) fn default_top_k() -> usize { 10 }

pub(crate) fn default_max_tokens() -> u32 { 2048 }

pub(crate) fn default_temperature() -> f32 { 0.7 }

pub(crate) fn default_tool_parameters() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

/// One turn of the conversation, in requests and in the reply.
///
/// # Arguments
/// JSON fields: `role` (`"system"`, `"user"`, `"assistant"`, or `"tool"`),
/// `content` (text; optional on `"assistant"` turns carrying `tool_calls`;
/// always encoded literally so client text cannot forge the model's control
/// tokens), `tool_calls` (optional list of [`ToolCall`]s on `"assistant"`
/// turns), and `tool_call_id` (optional call identifier matching an earlier
/// [`ToolCall`] on `"tool"` result turns).
///
/// # Returns
/// In a reply: `role: "assistant"` with generated `content`, `tool_calls`, or
/// both (leading prose plus `tool_calls`).
///
/// # Errors
/// None of its own (`messages` as a whole must be non-empty, or
/// `400 invalid_request`).
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
}

/// One callable tool offered to the model on `POST /v1/chat/completions`.
///
/// # Arguments
/// JSON fields: `type` (must be `"function"`) and `function` (a
/// [`ToolFunction`] describing the tool's name, optional description, and JSON
/// Schema parameters).
///
/// # Returns
/// Not applicable (request field).
///
/// # Errors
/// `400 invalid_tools` when `type` is not `"function"`.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Tool {
    #[serde(rename = "type")]
    pub(crate) tool_type: String,
    pub(crate) function: ToolFunction,
}

/// Function signature inside a [`Tool`] definition.
///
/// # Arguments
/// JSON fields: `name` (non-empty tool name), `description` (optional
/// plain-text description, defaulting to `""`), and `parameters` (optional
/// JSON Schema object describing the function's arguments, defaulting to
/// `{"type": "object", "properties": {}}`).
///
/// # Returns
/// Not applicable (request field).
///
/// # Errors
/// `400 invalid_tools` when `name` is empty or blank, or when `parameters` is
/// neither a JSON object nor `null`.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolFunction {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: String,
    #[serde(default = "default_tool_parameters")]
    pub(crate) parameters: serde_json::Value,
}

/// A tool invocation emitted by the assistant (or replayed in `messages`).
///
/// # Arguments
/// When replaying an assistant tool-call turn in `messages`: `id`, `type`
/// (`"function"`), and `function` ([`ToolCallFunction`]).
///
/// # Returns
/// In a reply (`message.tool_calls` or SSE `choices[0].delta.tool_calls`, where
/// each element also carries `index`):
/// - `id`: call identifier (e.g. `"call_0"`) to echo in `tool_call_id`
/// - `type`: `"function"`
/// - `function`: [`ToolCallFunction`] with the called `name` and normalized
///   JSON-object `arguments` string
///
/// # Errors
/// None of its own.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) call_type: String,
    pub(crate) function: ToolCallFunction,
}

/// Function name and JSON arguments inside a [`ToolCall`].
///
/// # Arguments
/// When replaying history in `messages`: `name` and `arguments` (a JSON-encoded
/// object string).
///
/// # Returns
/// `name` and `arguments`. `arguments` is always normalized to a valid JSON
/// object string (`"{}"` when the call took no arguments, never `""` or
/// double-stringified).
///
/// # Errors
/// None of its own.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolCallFunction {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

/// Reply of `POST /v1/chat/completions`.
///
/// # Arguments
/// Not applicable (response body).
///
/// # Returns
/// `id`, `model`, `choices` (one [`Choice`]), `usage` ([`Usage`]) and the
/// `cortex` extension object:
/// - `cortex.settings`, always: `model`, `weights_sha256`, `seed`,
///   `sampling` (`"greedy"` or `"sample"`), `temperature`, `top_k`,
///   `top_p`, `max_tokens`, so the reply can be re-run and its record
///   says exactly what produced it;
/// - `cortex.structured`, under `response_format`: `confidence` (every leaf
///   value, keyed by JSON Pointer, 0 to 1), `confidence_method`
///   (`"min_token_prob"`), `overall_confidence`, `low_confidence` (values
///   the schema forced) and `forced_tokens`. Scores do not catch a model
///   that is confidently wrong; give every field a way out in the schema.
///
/// # Errors
/// See [`CHAT_COMPLETIONS`].
#[derive(Serialize)]
pub struct ChatResponse {
    pub(crate) id: String,
    pub(crate) object: &'static str,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) choices: Vec<Choice>,
    pub(crate) usage: Usage,
    /// Shim phase-dispatch metadata. Present only when gate_shims fired
    /// for this request: includes per-shim decisions, active steers, and
    /// any signals emitted by matched rules. Omitted (not `null`) when
    /// no shim work happened for this completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) metadata: Option<serde_json::Value>,
    /// cortex extensions. `structured`: under `response_format`, the
    /// values the schema forced (`low_confidence`: path + share of the
    /// model's probability that was allowed; review these) and the tokens
    /// the budget-aware close forced. Omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cortex: Option<serde_json::Value>,
}

/// The one generated reply inside a [`ChatResponse`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `index` (`0`), `message` (a [`ChatMessage`]) and `finish_reason`:
/// - `"stop"`: the model finished or matched a `stop` sequence
/// - `"length"`: `max_tokens` (or the context window) was reached; under
///   `response_format` the JSON is still complete
/// - `"tool_calls"`: the model emitted one or more [`ToolCall`]s in
///   `message.tool_calls`
///
/// # Errors
/// None of its own.
#[derive(Serialize)]
pub struct Choice {
    pub(crate) index: u32,
    pub(crate) message: ChatMessage,
    pub(crate) finish_reason: String,
}

/// Token counts of one chat completion (non-streaming body and final SSE chunk).
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `prompt_tokens`, `completion_tokens`, `total_tokens`, and
/// `prompt_tokens_details` ([`PromptTokensDetails`]).
///
/// # Errors
/// None of its own.
#[derive(Serialize)]
pub struct Usage {
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) total_tokens: u32,
    pub(crate) prompt_tokens_details: PromptTokensDetails,
}

/// Prompt-token reuse breakdown inside [`Usage`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `cached_tokens`: how many `prompt_tokens` were served directly from a warm
/// KV prefix-cache slot without re-prefilling (`0` on a cold slot or when the
/// server runs without `--prefix-cache`).
///
/// # Errors
/// None of its own.
#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTokensDetails {
    pub(crate) cached_tokens: u32,
}

/// Reply of `GET /v1/models`.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `data`: a list with one [`ModelEntry`], the loaded model.
///
/// # Errors
/// See [`MODELS`].
#[derive(Serialize)]
pub struct ModelsResponse {
    pub(crate) data: Vec<ModelEntry>,
}

/// The loaded model and its weights.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `id`; `context_length` (tokens per request, prompt plus reply: budget
/// documents against this); `trained_context_length`; `weights_file`; and
/// `weights_sha256` (lowercase hex SHA-256 of the GGUF file, computed at
/// startup). `object`, `created` and `owned_by` are fixed OpenAI fields.
///
/// # Errors
/// None of its own.
#[derive(Serialize)]
pub struct ModelEntry {
    pub(crate) id: String,
    pub(crate) object: String,
    pub(crate) created: u64,
    pub(crate) owned_by: String,
    /// Tokens of context this server accepts per request (prompt plus
    /// reply): the served window, `--max-seq-len`.
    pub(crate) context_length: usize,
    /// The context length the model was trained for (GGUF metadata).
    pub(crate) trained_context_length: u32,
    /// File name of the loaded GGUF.
    pub(crate) weights_file: String,
    /// SHA-256 (lowercase hex) of the loaded GGUF file.
    pub(crate) weights_sha256: String,
}

/// SHA-256 of a file, lowercase hex, read in 8 MB chunks.
pub(crate) fn file_sha256(path: &std::path::Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Reply of `GET /health`.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `status` (`"ready"`, or `"device_lost"` with `error` naming the driver
/// reason), `model`, `uptime_secs`, and `memory` (cache-pool counts and
/// `max_seq_len`).
///
/// # Errors
/// See [`HEALTH`].
#[derive(Serialize)]
pub struct HealthResponse {
    /// "ready", or "device_lost" (HTTP 503) after the GPU was reset.
    pub(crate) status: String,
    /// Why the GPU device was lost (driver reason), when it was.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    pub(crate) model: String,
    pub(crate) uptime_secs: u64,
    pub(crate) memory: HealthMemory,
}

/// Cache-pool and context-window summary inside a [`HealthResponse`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `cache_pool_size`, `cache_pool_total_tokens`, and `max_seq_len` (the served
/// context window in tokens).
///
/// # Errors
/// None of its own.
#[derive(Serialize)]
pub struct HealthMemory {
    pub(crate) cache_pool_size: usize,
    pub(crate) cache_pool_total_tokens: usize,
    pub(crate) max_seq_len: usize,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CacheLoadRequest {
    pub(crate) cache_id: String,
    /// Token IDs to replay through the model to build the KV cache.
    /// For a brand-new user this is empty []. For a returning user after
    /// eviction, this is the full conversation history from sled.
    #[serde(default)]
    pub(crate) tokens: Vec<u32>,
    /// When true, build the polar-compressed cache and drop the f32 KV
    /// copy. The resulting shard is read-only: only `/v1/retrieve`
    /// works against it; chat (`cache_shards`) and `cache_append`
    /// reject it with 409 Conflict. Requires the server to be started
    /// with `--enable-polar-cache`; otherwise the request is rejected
    /// with 400. ~7x VRAM reduction per shard for retrieval-only use
    /// cases (RAG corpora, knowledge bases).
    #[serde(default)]
    pub(crate) polar_only: bool,
    /// When true, mark the shard as chattable via the polar path:
    /// greedy chat against this shard routes through the polar
    /// orchestrator (compresses new K/V into the polar cache as it
    /// generates). Requires `--enable-polar-cache`. Append remains
    /// 409 — Phase 4b will add a polar-aware append helper. Can be
    /// combined with `polar_only` to drop the f32 cache entirely
    /// (chat goes via polar, retrieve goes via polar — minimum VRAM).
    #[serde(default)]
    pub(crate) polar_chat: bool,
    /// When true, the polar cache is built with K-residual QJL
    /// correction enabled (`--qjl-projections` projections per layer,
    /// seeded from `--qjl-seed`). Brings polar attention output
    /// cosine from ~0.84 to ~0.95 vs f32 at small storage cost (~1.1
    /// MB extra for Qwen 3B). Requires `--enable-polar-cache`. Has
    /// no effect when neither `polar_only` nor `polar_chat` is set.
    #[serde(default)]
    pub(crate) qjl: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CacheAppendRequest {
    pub(crate) cache_id: String,
    pub(crate) tokens: Vec<u32>,
}

#[derive(Serialize)]
pub(crate) struct CacheInfoResponse {
    pub(crate) cache_id: String,
    pub(crate) seq_len: usize,
    pub(crate) max_seq_len: usize,
}

#[derive(Serialize)]
pub(crate) struct CacheLoadResponse {
    pub(crate) cache_id: String,
    pub(crate) seq_len: usize,
    pub(crate) status: String,
}

#[derive(Serialize)]
pub(crate) struct RetrievalResponse {
    pub(crate) hits: Vec<RetrievalHit>,
    pub(crate) metadata: RetrievalMetadata,
}

#[derive(Serialize)]
pub(crate) struct RetrievalHit {
    pub(crate) shard_id: String,
    pub(crate) offset: usize,
    pub(crate) length: u32,
    pub(crate) score: f32,
}

#[derive(Serialize)]
pub(crate) struct RetrievalMetadata {
    pub(crate) retrieval_ms: u64,
    pub(crate) query_tokens: u32,
    pub(crate) corpus_tokens: u32,
    pub(crate) layers_used: Vec<usize>,
}

/// Maps a position in a composed token sequence back to its shard + offset.
pub(crate) struct ShardMap {
    /// Sorted by start position: (shard_name, start, end)
    pub(crate) entries: Vec<(String, usize, usize)>,
}

impl ShardMap {
    pub(crate) fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub(crate) fn add(&mut self, shard_name: String, start: usize, end: usize) {
        self.entries.push((shard_name, start, end));
    }

    /// Resolve an absolute position in the composed sequence to (shard_name, offset_within_shard).
    pub(crate) fn resolve(&self, pos: usize) -> Option<(&str, usize)> {
        for (name, start, end) in &self.entries {
            if pos >= *start && pos < *end {
                return Some((name, pos - start));
            }
        }
        None
    }

    /// Total corpus positions (sum of all shard lengths).
    pub(crate) fn corpus_len(&self) -> usize {
        self.entries.last().map(|(_, _, end)| *end).unwrap_or(0)
    }
}

/// Body of `POST /v1/tokenize`.
///
/// # Arguments
/// `text`; `add_bos` (optional, default: the model's own setting).
///
/// # Returns
/// Not applicable (request body).
///
/// # Errors
/// See [`TOKENIZE`].
#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    pub(crate) text: String,
    #[serde(default)]
    pub(crate) add_bos: Option<bool>,
}

/// Reply of `POST /v1/tokenize`.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `tokens` (the ids) and `count`.
///
/// # Errors
/// None of its own.
#[derive(Serialize)]
pub struct TokenizeResponse {
    pub(crate) tokens: Vec<u32>,
    pub(crate) count: usize,
}

#[derive(Deserialize)]
pub(crate) struct DetokenizeRequest {
    pub(crate) tokens: Vec<u32>,
}

#[derive(Serialize)]
pub(crate) struct DetokenizeResponse {
    pub(crate) text: String,
}

/// Contract version announced by `GET /v1/capabilities` and `--probe-json`.
pub(crate) const CORTEX_API_VERSION: &str = "1.2.0";

/// Dense SiLU/SwiGLU GGUF architectures supported by Cortex's `GpuEngine`.
/// Shared between `GET /v1/capabilities` and `cortex-server --probe-json` so
/// multi-engine routers (`MultiSlice`, `uni-graph`) see one authoritative list.
pub(crate) const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "mistral3",
    "devstral",
    "qwen",
    "qwen2",
    "qwen3",
    "phi3",
    "internlm2",
    "starcoder2",
    "olmo",
    "olmo2",
    "exaone",
    "nemotron",
    "granite",
    "minicpm",
    "minicpm3",
    "deci",
    "baichuan",
    "orion",
    "openelm",
    "arctic",
    "xverse",
    "stablelm",
    "codeshell",
    "plamo",
];

/// GGUF tensor quantization formats loaded by Cortex (`Q4_K`, `Q6_K`, `Q8_0`,
/// and `F16` stay packed on GPU; remaining float/K-quant formats expand to
/// `F16` on GPU at load time). 1.58-bit ternary types (`TQ1_0`, `TQ2_0`, `I2_S`)
/// are intentionally absent and served by `ternary-rs`.
pub(crate) const SUPPORTED_QUANTIZATIONS: &[&str] = &[
    "F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K",
    "Q5_K", "Q6_K",
];

/// Reply of `GET /v1/capabilities`.
///
/// # Arguments
/// Not applicable (response body).
///
/// # Returns
/// `engine` (`"cortex"`), `version` (`"1.2.0"`), `formats` (`["gguf"]`),
/// `architectures` (dense GGUF architectures this engine serves),
/// `quantizations` (GGUF tensor quantization formats this engine loads), and
/// `features` ([`EngineFeatures`]).
///
/// # Errors
/// See [`CAPABILITIES`].
#[derive(Debug, Clone, Serialize)]
pub struct CapabilitiesResponse {
    pub(crate) engine: &'static str,
    pub(crate) version: &'static str,
    pub(crate) formats: Vec<&'static str>,
    pub(crate) architectures: Vec<&'static str>,
    pub(crate) quantizations: Vec<&'static str>,
    pub(crate) features: EngineFeatures,
}

/// Protocol and memory-tier feature flags inside [`CapabilitiesResponse`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// Boolean capability flags: `streaming` (SSE `stream: true`), `tools`
/// (OpenAI function `tools` / `tool_calls`), `response_format` (schema-guided
/// JSON output), `tokenize` (`POST /v1/tokenize`), `prefix_cache` (whether warm
/// `x-graph-session-id` KV prefix caching is active on this server),
/// `ram_parking` (whether evicted `x-graph-session-id` KV caches spill to
/// System RAM on this server), and `time_slice` (`continue_final_message` and
/// `critical_section_tokens` preemptive scheduling hooks).
///
/// # Errors
/// None of its own.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct EngineFeatures {
    pub(crate) streaming: bool,
    pub(crate) tools: bool,
    pub(crate) response_format: bool,
    pub(crate) tokenize: bool,
    pub(crate) prefix_cache: bool,
    pub(crate) ram_parking: bool,
    pub(crate) time_slice: bool,
}

