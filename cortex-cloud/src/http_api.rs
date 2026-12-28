//! The cortex API: the HTTP contract other projects call, kept stable.
//!
//! cortex is used over HTTP (OpenAI wire format), never in-process by other
//! projects: a crash or out-of-memory in the model runtime must not take
//! the caller down, and the model may run on another machine. This file is
//! the whole contract: five endpoints, one optional session-affinity header,
//! and the JSON / SSE shapes they exchange. Everything else the server mounts
//! (detokenize, cache, retrieve and shim endpoints, `/metrics`, `/chat`) is
//! internal and may change without notice.
//!
//! Defined with MyERP (capsule c-020) and extended for local multi-agent
//! loops and preemptive time-slicing with uni-graph and MultiSlice (Stage 1,
//! capsules c-049, c-053, c-054); see `api-spec.md` for the full text.
//!
//! **Transport and auth.** The server binds `127.0.0.1` by default. With
//! `--api-key-file`, every request needs `Authorization: Bearer <key>`
//! (`401 unauthorized` otherwise). With `--tls-cert`/`--tls-key` it speaks
//! HTTPS only. A non-loopback bind without both refuses to start.
//!
//! **Session KV affinity (opt-in on the server).** By default every prompt's
//! KV state is wiped when the request finishes. When the server is started
//! with `--prefix-cache` (or `--prefix-cache-slots <N>`, default 4 warm VRAM
//! slots), callers may send [`SESSION_ID_HEADER`] (`x-graph-session-id`) on
//! `POST /v1/chat/completions` so each agent session keeps its own warm KV
//! prefix slot across turns and preempted quanta without being evicted by
//! anonymous utility calls.
//!
//! **Errors.** Every failure before streaming starts is a non-2xx status with
//! a JSON body `{"error": {"type": "<kind>", "message": "<text>", ...}}`. On
//! an active SSE stream (`stream: true`), a mid-stream timeout or failure emits
//! a final `data: {"error": {"type": "<kind>", "message": "..."}}\n\n` chunk
//! with no `data: [DONE]` terminator. The error kinds a contract caller can
//! meet: `unauthorized` (401), `invalid_request`, `invalid_tools`,
//! `invalid_session_id`, `invalid_response_format`, `invalid_temperature`,
//! `invalid_sampling_param`, `invalid_stop`, `invalid_timeout`,
//! `context_length_exceeded`, `input_too_long` (400), `request_timeout` (504,
//! or mid-stream SSE error chunk), `vram_exhausted` (503),
//! `internal_generation_error` (500, or mid-stream SSE error chunk), and a 503
//! from `/health` when the GPU device was lost.
//!
//! **Content.** cortex never writes request or reply content to disk, logs
//! or metric labels (checked by `pinky/e2e/e2e_no_content_kept.py`).

#![allow(unused_imports)]

/// Chat completion: the model reads `messages` and writes one reply (JSON or
/// SSE `chat.completion.chunk` stream), including tool calls and preemptive
/// time-slice continuation.
///
/// # Arguments
/// The body is a [`ChatRequest`]. Optional request header:
/// [`SESSION_ID_HEADER`] (`x-graph-session-id`) to bind the request to a warm
/// KV prefix slot when `--prefix-cache` is enabled on the server.
///
/// Contract fields on [`ChatRequest`]: `messages`, `max_tokens` (default 2048),
/// `temperature` (default 0.7; 0 = greedy), `top_p`, `top_k`,
/// `repetition_penalty`, `stop`, `seed`, `timeout_ms`, `stream` (default
/// `false`), `tools`, `response_format` (`{"type": "json_schema",
/// "json_schema": {"name": ..., "strict": true, "schema": {...}}}`, or
/// `{"type": "json_object"}`), `continue_final_message`, and
/// `critical_section_tokens`.
///
/// # Returns
/// - When `stream` is `false` (or omitted): `200 application/json` with a
///   [`ChatResponse`]. Under `response_format` the reply text always parses as
///   JSON matching the schema; when the model invokes tools, `finish_reason`
///   is `"tool_calls"` and `choices[0].message.tool_calls` holds the parsed
///   [`ToolCall`]s with normalized JSON-object `arguments`.
/// - When `stream` is `true`: `200 text/event-stream` emitting OpenAI
///   `chat.completion.chunk` `data: <json>\n\n` events followed by
///   `data: [DONE]\n\n`:
///   - opening role chunk: `choices[0].delta: {"role": "assistant", "content": ""}`;
///   - text deltas: `choices[0].delta: {"content": "<piece>"}`;
///   - keepalive chunks while buffering a candidate tool-call JSON block on a
///     long generation: `choices: []` (resets client `data:` idle timers);
///   - tool-call chunk (when `tools` was supplied and the model called one or
///     more tools): `choices[0].delta: {"tool_calls": [{"index": 0, "id": "call_0",
///     "type": "function", "function": {"name": "...", "arguments": "{...}"}}]}`;
///   - final chunk before `[DONE]`: `choices[0].delta: {}`,
///     `choices[0].finish_reason` (`"stop"`, `"length"`, or `"tool_calls"`),
///     `usage` ([`Usage`], including `prompt_tokens_details.cached_tokens`),
///     and `cortex` (`settings`, plus `structured` under `response_format`).
///
/// # Errors
/// `400 invalid_request` (empty `messages`, 0-token prompt, `max_tokens: 0`,
/// `continue_final_message: true` when the final message is not `"assistant"`,
/// `critical_section_tokens > 2048`, or `tools` combined with
/// `response_format`), `400 invalid_tools`, `400 invalid_session_id`,
/// `400 invalid_response_format` (an unsupported schema keyword is named,
/// never silently loosened), `400 invalid_temperature`,
/// `400 invalid_sampling_param`, `400 invalid_stop`, `400 invalid_timeout`,
/// `400 context_length_exceeded`, `400 input_too_long`, `401 unauthorized`,
/// `503 vram_exhausted`, `504 request_timeout` (or a mid-stream
/// `data: {"error": {"type": "request_timeout", ...}}` event without `[DONE]`),
/// `500 internal_generation_error` (or a mid-stream `error` event without
/// `[DONE]`).
pub const CHAT_COMPLETIONS: &str = "/v1/chat/completions";

/// Optional HTTP header on [`CHAT_COMPLETIONS`] binding a conversation to a
/// warm KV prefix-cache slot (`x-graph-session-id`).
///
/// # Arguments
/// Header value matching `^[A-Za-z0-9._-]{1,128}$` (for example
/// `ug-<uuidv4>`). Omit on single-shot utility calls so they share and recycle
/// anonymous slots without evicting named agent sessions.
///
/// # Returns
/// Not applicable (request header). When the server runs with `--prefix-cache`
/// (or `--prefix-cache-slots <N>`), matching prefix tokens reused from the
/// session's slot are reported in `usage.prompt_tokens_details.cached_tokens`.
/// When `--prefix-cache` is off (the default), the header is still validated
/// and accepted, and `cached_tokens` is `0`.
///
/// # Errors
/// `400 invalid_session_id` when the header is empty, longer than 128 bytes,
/// non-ASCII, or contains characters outside `[A-Za-z0-9._-]`.
pub const SESSION_ID_HEADER: &str = "x-graph-session-id";

/// The loaded model, and exactly which weights.
///
/// # Arguments
/// None (`GET`).
///
/// # Returns
/// `200` with a [`ModelsResponse`]: one [`ModelEntry`] carrying the
/// served context length and the SHA-256 of the weights file, to check
/// against the publisher's.
///
/// # Errors
/// `401 unauthorized` only.
pub const MODELS: &str = "/v1/models";

/// Whether the server can take requests.
///
/// # Arguments
/// None (`GET`).
///
/// # Returns
/// `200` with a [`HealthResponse`] whose `status` is `"ready"`.
///
/// # Errors
/// `503` with `status: "device_lost"` and the driver's reason after the
/// GPU was reset (restart the server); `401 unauthorized`.
pub const HEALTH: &str = "/health";

/// Counts the tokens a text takes, to budget long documents before
/// sending them.
///
/// # Arguments
/// The body is a [`TokenizeRequest`]: `text`, and optionally `add_bos`.
///
/// # Returns
/// `200` with a [`TokenizeResponse`]: the token ids and their `count`.
///
/// # Errors
/// `400 input_too_long` when the text is larger than the context could
/// ever hold; `401 unauthorized`.
pub const TOKENIZE: &str = "/v1/tokenize";

/// Engine identity, supported GGUF architectures and quantizations, and
/// active protocol/cache capabilities (shared across local engines such as
/// `cortex` and `ternary-rs` so multi-engine routers can route models and
/// features uniformly).
///
/// # Arguments
/// None (`GET`).
///
/// # Returns
/// `200` with a [`CapabilitiesResponse`] announcing `engine` (`"cortex"`),
/// `version`, `formats` (`["gguf"]`), `architectures`, `quantizations`, and
/// `features` ([`EngineFeatures`]).
///
/// # Errors
/// `401 unauthorized` only.
pub const CAPABILITIES: &str = "/v1/capabilities";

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
/// `chat.completion.chunk` stream terminated by `data: [DONE]`), `tools`
/// (optional list of [`Tool`] definitions; mutually exclusive with
/// `response_format`), `response_format` (`{"type": "json_schema", ...}` or
/// `{"type": "json_object"}`; mutually exclusive with `tools`),
/// `continue_final_message` (`bool`, default `false`; requires the last
/// message to have `role: "assistant"` and leaves that turn open without an
/// end-of-turn token so a preempted time-slice resumes bit-for-bit from its
/// warm KV prefix), and `critical_section_tokens` (`0..=2048`, optional,
/// default `0`; extra non-preemptible tokens allowed past `max_tokens` only
/// when a slice expires inside an active tool-call JSON block,
/// `response_format` schema, or split multi-byte UTF-8 sequence). Other fields
/// exist for internal clients and are not part of the contract.
///
/// # Returns
/// Not applicable (request body).
///
/// # Errors
/// Malformed JSON is a `400`, a field of the wrong type a `422`, and invalid
/// or incompatible contract values return `400` (see [`CHAT_COMPLETIONS`]),
/// all before any generation. Unknown fields are ignored.
pub use crate::api::ChatRequest;

/// Stop sequences on a [`ChatRequest`]: one string or an array of up to 16.
///
/// # Arguments
/// Untagged JSON: either a single non-empty string (`"stop": "\n"`) or an
/// array of 1 to 16 non-empty strings (`"stop": ["\nUser:", "<END>"]`), each
/// at most 256 bytes.
///
/// # Returns
/// Not applicable (request field). When matched, generation stops and the
/// matched stop sequence is excluded from the returned text (`finish_reason: "stop"`).
///
/// # Errors
/// `400 invalid_stop` when empty, longer than 256 bytes, or more than 16 items.
pub use crate::api::StopParam;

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
pub use crate::api::ChatMessage;

/// One callable tool offered to the model in `ChatRequest.tools`.
///
/// # Arguments
/// JSON fields: `type` (must be `"function"`) and `function` (a
/// [`ToolFunction`] describing the callable function).
///
/// # Returns
/// Not applicable (request field).
///
/// # Errors
/// `400 invalid_tools` when `type` is not `"function"`.
pub use crate::api::Tool;

/// Function signature declared inside a [`Tool`].
///
/// # Arguments
/// JSON fields: `name` (non-empty function name), `description` (optional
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
pub use crate::api::ToolFunction;

/// A tool invocation emitted by the assistant (or replayed in `messages`).
///
/// # Arguments
/// When replaying an assistant tool-call turn in `messages`: `id`, `type`
/// (`"function"`), and `function` ([`ToolCallFunction`]).
///
/// # Returns
/// In a non-streaming reply (`choices[0].message.tool_calls`) or SSE chunk
/// (`choices[0].delta.tool_calls`, where each element also carries `index`):
/// - `id`: call identifier (e.g. `"call_0"`) to pass back as `tool_call_id`
/// - `type`: `"function"`
/// - `function`: [`ToolCallFunction`]
///
/// # Errors
/// None of its own.
pub use crate::api::ToolCall;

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
pub use crate::api::ToolCallFunction;

/// Non-streaming reply of `POST /v1/chat/completions`.
///
/// # Arguments
/// Not applicable (response body).
///
/// # Returns
/// `id`, `object` (`"chat.completion"`), `created`, `model`, `choices` (one
/// [`Choice`]), `usage` ([`Usage`]) and the `cortex` extension object:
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
pub use crate::api::ChatResponse;

/// The one generated reply inside a [`ChatResponse`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `index` (`0`), `message` (a [`ChatMessage`]) and `finish_reason`:
/// - `"stop"`: the model finished naturally or matched a `stop` sequence
/// - `"length"`: `max_tokens` (or the context window) was reached; under
///   `response_format` the JSON is still complete
/// - `"tool_calls"`: the model invoked one or more tools in
///   `message.tool_calls`
///
/// # Errors
/// None of its own.
pub use crate::api::Choice;

/// Token counts of one chat completion (in [`ChatResponse`] and the final SSE
/// `chat.completion.chunk` before `data: [DONE]`).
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
pub use crate::api::Usage;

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
pub use crate::api::PromptTokensDetails;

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
pub use crate::api::ModelsResponse;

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
pub use crate::api::ModelEntry;

/// Reply of `GET /health`.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `status` (`"ready"`, or `"device_lost"` with `error` naming the driver
/// reason), `model`, `uptime_secs`, and `memory` ([`HealthMemory`]).
///
/// # Errors
/// See [`HEALTH`].
pub use crate::api::HealthResponse;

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
pub use crate::api::HealthMemory;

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
pub use crate::api::TokenizeRequest;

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
pub use crate::api::TokenizeResponse;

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
pub use crate::api::CapabilitiesResponse;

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
pub use crate::api::EngineFeatures;
