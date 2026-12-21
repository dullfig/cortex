//! The cortex API: the HTTP contract other projects call, kept stable.
//!
//! cortex is used over HTTP (OpenAI wire format), never in-process by other
//! projects: a crash or out-of-memory in the model runtime must not take
//! the caller down, and the model may run on another machine. This file is
//! the whole contract: four endpoints and the JSON shapes they exchange.
//! Everything else the server mounts (streaming, tools, detokenize, cache,
//! retrieve and shim endpoints, `/metrics`, `/chat`) is internal and may
//! change without notice.
//!
//! Defined with MyERP (capsule c-020); see `api-spec.md` for the full text.
//!
//! **Transport and auth.** The server binds `127.0.0.1` by default. With
//! `--api-key-file`, every request needs `Authorization: Bearer <key>`
//! (`401 unauthorized` otherwise). With `--tls-cert`/`--tls-key` it speaks
//! HTTPS only. A non-loopback bind without both refuses to start.
//!
//! **Errors.** Every failure is a non-2xx status with a JSON body
//! `{"error": {"type": "<kind>", "message": "<text>", ...}}`. The kinds a
//! contract caller can meet: `unauthorized` (401), `invalid_response_format`,
//! `invalid_temperature`, `invalid_timeout`, `context_length_exceeded`,
//! `input_too_long` (400), `request_timeout` (504), `vram_exhausted` (503),
//! `internal_generation_error` (500), and a 503 from `/health` when the
//! GPU device was lost.
//!
//! **Content.** cortex never writes request or reply content to disk, logs
//! or metric labels (checked by `pinky/e2e/e2e_no_content_kept.py`).

#![allow(unused_imports)]

/// Chat completion: the model reads `messages` and writes one reply.
///
/// # Arguments
/// The body is a [`ChatRequest`]. Contract fields: `messages`,
/// `max_tokens` (default 2048), `temperature` (default 0.7; 0 = greedy),
/// `seed`, `timeout_ms`, and `response_format` (`{"type": "json_schema",
/// "json_schema": {"name": ..., "strict": true, "schema": {...}}}`, or
/// `{"type": "json_object"}`). Use it non-streaming (`stream` absent).
///
/// # Returns
/// `200` with a [`ChatResponse`]. Under `response_format` the reply text
/// always parses as JSON matching the schema.
///
/// # Errors
/// `400 invalid_response_format` (a schema keyword cortex does not support
/// is named, never silently loosened), `400 invalid_temperature`,
/// `400 invalid_timeout`, `400 context_length_exceeded`,
/// `504 request_timeout` (the deadline passed; generation was stopped),
/// `503 vram_exhausted`, `500 internal_generation_error`, `401 unauthorized`.
pub(crate) const CHAT_COMPLETIONS: &str = "/v1/chat/completions";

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
pub(crate) const MODELS: &str = "/v1/models";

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
pub(crate) const HEALTH: &str = "/health";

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
pub(crate) const TOKENIZE: &str = "/v1/tokenize";

/// Body of `POST /v1/chat/completions`.
///
/// # Arguments
/// Contract fields: `messages` ([`ChatMessage`]s), `max_tokens`,
/// `temperature`, `seed` (same weights, prompt, settings and seed give the
/// same reply), `timeout_ms` (1 to 86400000: a deadline for the whole
/// request, GPU queueing included), `response_format`. Other fields exist
/// for internal clients and are not part of the contract.
///
/// # Returns
/// Not applicable (request body).
///
/// # Errors
/// Malformed JSON is a `400`, a field of the wrong type a `422`, both
/// before any generation. Unknown fields are ignored.
pub(crate) use crate::api::ChatRequest;

/// One turn of the conversation, in requests and in the reply.
///
/// # Arguments
/// `role` (`"system"`, `"user"` or `"assistant"`) and `content` (text).
/// Client text is always encoded literally: it cannot forge the model's
/// control tokens.
///
/// # Returns
/// In a reply: `role: "assistant"` and the generated `content`.
///
/// # Errors
/// None of its own.
pub(crate) use crate::api::ChatMessage;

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
pub(crate) use crate::api::ChatResponse;

/// The one generated reply inside a [`ChatResponse`].
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `message` (a [`ChatMessage`]) and `finish_reason`: `"stop"` (the model
/// finished) or `"length"` (`max_tokens` was reached; under
/// `response_format` the JSON is still complete).
///
/// # Errors
/// None of its own.
pub(crate) use crate::api::Choice;

/// Token counts of one chat completion.
///
/// # Arguments
/// Not applicable.
///
/// # Returns
/// `prompt_tokens` and `completion_tokens`.
///
/// # Errors
/// None of its own.
pub(crate) use crate::api::Usage;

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
pub(crate) use crate::api::ModelsResponse;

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
pub(crate) use crate::api::ModelEntry;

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
pub(crate) use crate::api::HealthResponse;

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
pub(crate) use crate::api::TokenizeRequest;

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
pub(crate) use crate::api::TokenizeResponse;
