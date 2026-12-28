# Cortex Inference Server — API Specification

**Date:** 2026-04-05
**Consumer:** any OpenAI-compatible client (AgentOS was the first; it is a separate project)

## Overview

Cortex needs an HTTP server that speaks the OpenAI `/v1/chat/completions` wire
format. This is the de facto standard for local inference engines (vLLM, llama.cpp
server, Ollama). AgentOS's `OpenAiClient` is already built and tested against
this format — cortex just needs to serve it.

The server is a thin wrapper around `TransformerModel::generate()`. The persistent
KV memory system is *internal* to cortex — the API is stateless request/response
from the caller's perspective, but cortex remembers across calls.

## Required Endpoints

### `POST /v1/chat/completions`

The only endpoint that matters for AgentOS integration.

**Request:**
```json
{
  "model": "qwen-30b",
  "messages": [
    {"role": "system", "content": "You are the ringhub concierge."},
    {"role": "user", "content": "What events are happening tonight?"}
  ],
  "max_tokens": 4096,
  "temperature": 0.7,
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search_events",
        "description": "Search ringhub events",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
      }
    }
  ]
}
```

**Response (text):**
```json
{
  "id": "cortex-abc123",
  "model": "qwen-30b",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "Let me check what's happening tonight!"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 10,
    "total_tokens": 52,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  }
}
```

**Response (tool call):**
```json
{
  "id": "cortex-def456",
  "model": "qwen-30b",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "id": "call_001",
            "type": "function",
            "function": {
              "name": "search_events",
              "arguments": "{\"query\": \"tonight\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ],
  "usage": {
    "prompt_tokens": 85,
    "completion_tokens": 20,
    "total_tokens": 105,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  }
}
```

**Repeatability — `seed` and `cortex.settings`:**

`seed` (integer, optional) seeds sampling. With the same weights, prompt,
settings and seed, the reply is the same. At `temperature: 0` decoding is
greedy and the seed does not matter. Without a seed, one is drawn (below
2^53, so any JSON reader holds it exactly).

Every chat response (non-streaming body; on a stream, the final chunk)
echoes what produced it in `cortex.settings`:

```json
"cortex": {"settings": {
  "model": "qwen2.5-3b-instruct",
  "weights_sha256": "626b4a66…c62d",
  "seed": 42,
  "sampling": "sample",
  "temperature": 1.0, "top_k": 40, "top_p": 0.95,
  "max_tokens": 24
}}
```

`sampling` is `"greedy"` at temperature 0. To re-run a reply, send the
same messages with these settings. Under `response_format`, the same
`cortex` object also carries `structured` (below).

**Deadline — `timeout_ms`:**

`timeout_ms` (integer, 1 to 86400000, optional) is the caller's deadline
for the whole request, queueing for the GPU included. When it passes,
generation stops at its next decode step, the GPU is released for the next
request, and the reply is:

```json
504 {"error": {"type": "request_timeout",
               "message": "the request's timeout_ms (1500) passed; generation was stopped"}}
```

Out of range is `400 invalid_timeout`. Absent: no deadline. On a cached
(`cache_shards`) request, a timeout stops generation and rolls the shard
back to its pre-request state so resident shards stay consistent. On a
stream, a deadline that passes
before the first byte is the 504 above; one that passes after it stops
generation and ends the stream with the same error as an event (no
`[DONE]` follows):

```
data: {"error": {"type": "request_timeout",
                 "message": "the request's timeout_ms passed; generation was stopped"}}
```

Timeouts are counted in `cortex_request_timeouts_total`.

**Extended field — `cache_id`:**

The chat completions endpoint accepts an optional `cache_id` field that references
a resident per-user KV cache. When present, cortex uses the cached attention state
instead of recomputing from scratch. This is the mechanism that gives the concierge
persistent memory across conversations.

```json
{
  "model": "qwen-30b",
  "cache_id": "user-alice",
  "messages": [...]
}
```

If `cache_id` is provided but not resident, cortex returns 404 with:
```json
{"error": "cache_not_found", "cache_id": "user-alice"}
```
The caller (AgentOS) should then `POST /v1/cache/load` to restore from its sled
backup, then retry the completion.

The response includes new KV entries generated during this turn:
```json
{
  "id": "cortex-abc123",
  "model": "qwen-30b",
  "choices": [...],
  "usage": {...},
  "new_cache_entries": [
    {"layer": 0, "seq_start": 2048, "seq_len": 128, "format": "turboquant", "data": "<base64>"},
    {"layer": 1, "seq_start": 2048, "seq_len": 128, "format": "turboquant", "data": "<base64>"}
  ]
}
```

AgentOS appends these to both cortex (via `/v1/cache/append`) and its local sled
store (for durability). If `new_cache_entries` is absent or empty, no new entries
were generated (e.g., very short response).

**Other field notes:**
- `model` in the request is informational — cortex serves whatever model it loaded at startup
- `temperature`, `max_tokens` map directly to sampler config
- `tools` support is available on both non-streaming and streaming (`stream: true`) stateless requests: on a stream, completed tool calls emit as `choices[0].delta.tool_calls` (`{ index, id, type: "function", function: { name, arguments } }`) followed by a terminal `finish_reason: "tool_calls"` chunk (carrying `usage` with `prompt_tokens_details.cached_tokens`) and `[DONE]`, with periodic `data: {"choices":[]}` keepalive chunks while tool JSON is buffered
- `tool_calls[].function.arguments` is always a valid **JSON object string** (e.g. `"{}"` when a tool takes no arguments), not a raw object or empty string (OpenAI convention)
- `finish_reason`: `"stop"` for normal completion, `"tool_calls"` when the model invokes tools, `"length"` if max_tokens hit
- `continue_final_message` (boolean, default `false`): when `true`, the final message must have `role: "assistant"` and is encoded without a closing end-of-turn token (`<|im_end|>`, `<|eot_id|>`, `</s>`) so a time-sliced generation resumes seamlessly from its resident KV prefix
- `critical_section_tokens` (integer `0..=2048`, optional, default `0`): grace budget granted past `max_tokens` only when a time-slice quantum expires inside an active critical section (an unclosed tool-call JSON block, `response_format` JSON schema, or split multi-byte UTF-8 character) so preemptive schedulers (`MultiSlice`) never context-switch mid-JSON
- `id` can be any unique string, `"cortex-"` + uuid is fine

**Error contract (adversarial-review hardening, 2026-09):** every error is
`{"error": {"type": ..., "message": ...}}`; no request input reaches a
panic. The types a client should handle:
- `400 invalid_request` (`max_tokens` must be ≥ 1; malformed fields),
  `400 context_length_exceeded` (prompt / query / composition does not fit
  the window or the traced-forward bound; carries `prompt_tokens`,
  `max_seq_len`), `400 input_too_long` (request text over
  `max(64 KiB, 16 × max_seq_len)` bytes — checked before tokenization),
  `400 invalid_token_id`, `400 shape_mismatch` (a shim's ONNX graph or
  manifest does not fit the model — refused at `PUT /v1/shims/{id}`),
  `413` (JSON body over 2 MiB).
- `404 cache_not_found`, `409 cache_changed` / `cache_desynced` (the shard
  changed under the request; reload it), `503 vram_exhausted` (free a
  shard), `507 cache_pool_full` (`--max-cache-shards`).
- `500 internal_generation_error`: the generation panicked; the server is
  still up and the GPU is released. On a **stream** the same failure is an
  SSE event whose data is `{"error": {"type": "internal_generation_error",
  ...}}` and it is the LAST event — `data: [DONE]` follows a
  `finish_reason` chunk only, never an error. A client that disconnects
  mid-generation stops a stateless / streaming / shim request at its next
  decode step; a cached (`cache_shards`) request runs to `max_tokens`.

#### Structured output: `response_format`

OpenAI-compatible. Generation is **constrained**: at every step cortex only
allows tokens that keep the reply a valid prefix of JSON matching the
schema, so the reply always parses and matches. The model still chooses
the content.

```json
"response_format": {"type": "text"}                     // default: free text
"response_format": {"type": "json_object"}              // any JSON object
"response_format": {"type": "json_schema",
                    "json_schema": {"name": "traveler", "strict": true,
                                    "schema": { ... }}}
```

**Supported schema subset (v1):**
- `type`: object, array, string, number, integer, boolean, null, or a type
  list like `["integer","null"]`.
- Objects: `properties` + `required`, emitted in **schema order**; optional
  properties may be skipped, extra properties never appear.
  `additionalProperties` (a schema) types a free-form object without
  `properties`.
- Arrays: `items`, `minItems`, `maxItems`.
- Strings: `maxLength` (characters).
- `enum`, `const`, `anyOf`, nested to any depth (32 levels).
- Annotations (`title`, `description`, `default`, `examples`, ...) are
  accepted and ignored.

Anything else (`pattern`, `format`, `$ref`, `minimum`, ...) is a
**`400 invalid_response_format` naming the keyword**: never silently
loosened. Also in v1: `response_format` with `tools`, shims, `cache_shards`
/ `cache_id` or `mode: "retrieve"` is a 400.

**Guarantees:**
- Valid JSON matching the schema.
- Strings are strict UTF-8.
- Integers have at most 18 digits (fit an i64).
- At most one newline per whitespace run, and nothing before the document.
- The reply ends only when the JSON is complete.
- **Within `max_tokens`**: near the budget, cortex steers onto the shortest
  valid completion, so even a tight budget yields complete JSON.
  `max_tokens` below the shortest valid output for the schema is a 400.
- Temperature and sampling apply normally among the allowed tokens.

The schema is also summarized into the system turn so the model knows what
the fields mean: the constraint guarantees syntax, the prompt conveys intent.

**`cortex.structured` report** (response body; on a stream, the final chunk,
the one carrying `finish_reason`, has the same `cortex` field):

```json
"cortex": {"structured": {
  "low_confidence": [{"path": "$.quantity", "allowed_mass": 0.02}],
  "forced_tokens": 0,
  "confidence": {"/po_number": 0.97, "/quantity": 0.41, "/status": 0.93},
  "confidence_method": "min_token_prob",
  "overall_confidence": 0.41
}}
```

- `confidence`: **every leaf value written**, keyed by its RFC 6901 JSON
  Pointer into the reply (`/lines/0/quantity`; `~` and `/` in names are
  `~0` / `~1`), with a score from 0 to 1. Method `min_token_prob`: the
  lowest probability the model itself gave (whole vocabulary, temperature
  1, before the schema mask) to any token written in that value. Tokens
  that only close a value (`,` or `}` after a number) are not counted.
  Unlike `low_confidence`, this also catches a model torn between values
  the schema allows: a quantity of `0` the model was unsure of, or the
  enum value chosen (`"to_follow"` at 0.9 is a confident "can't tell").
  Scores are a raw signal: calibrate thresholds per model and per method
  on your own documents. **They cannot catch a model that is confidently
  wrong.** Measured on Qwen 2.5-3B Q4_K_M: "quantity to be confirmed by the
  buyer" under an integer-only schema gave `"quantity": 0` at 0.97, with no
  `low_confidence` flag either; the same text under a schema with a way out
  (`["integer","null"]` plus a status enum) gave `null` and `"to_follow"`,
  both above 0.99. The schema's way out does more than any score. Values inside free-form objects (no
  `properties`) use `*` for the key. Values cut short by the budget are
  scored on the tokens written.
- `confidence_method`: names the method, so thresholds can be calibrated
  per method.
- `overall_confidence`: the lowest per-value score, a convenience only
  (`null` when no value was written). Never use it instead of the
  per-value scores.

- `low_confidence`: values where the schema overrode the model, i.e. less
  than half of the model's own probability was on allowed tokens while
  writing that value. Example: a PO with no quantity, under a schema
  requiring an integer. The model would have written "unknown", was
  forced to a number, and `$.quantity` is reported with `allowed_mass:
  0.02`. **Treat these values as unverified: route the document to
  review.** Only values are scored, never structure (keys, brackets).
- `forced_tokens`: tokens the budget-aware close had to force (non-zero =
  the reply was cut to its shortest valid ending to fit `max_tokens`).

Schema design tip: give the model an honest way out. Make fields that may
be missing nullable (`["integer","null"]`), and add a `"problems"` list of
strings, so it does not have to invent a value.

`cortex-local` accepts the same `response_format` on `ChatRequest` and
returns the same report in `ChatResponse.cortex`. Unsupported formats are
`LocalError::InvalidRequest` naming the problem.

### `GET /v1/models`

What is loaded, and exactly which weights.

```json
{
  "data": [
    {
      "id": "qwen2.5-3b-instruct",
      "object": "model",
      "created": 0,
      "owned_by": "cortex",
      "context_length": 4096,
      "trained_context_length": 32768,
      "weights_file": "qwen2.5-3b-instruct-q4_k_m.gguf",
      "weights_sha256": "626b4a66…c62d"
    }
  ]
}
```

- `context_length`: tokens this server accepts per request, prompt plus
  reply (`--max-seq-len`). Budget documents against this.
- `trained_context_length`: what the model was trained for (GGUF metadata).
- `weights_sha256`: SHA-256 (lowercase hex) of the GGUF file, computed at
  startup. Compare it with the publisher's published hash to check the
  weights are unmodified.

### `POST /v1/cache/load`

Full cache restore — called on cold start when a user's cache is not resident.
AgentOS sends the compressed KV entries from its sled store; cortex loads them
into GPU memory so subsequent requests can use `cache_id`.

**Request:**
```json
{
  "cache_id": "user-alice",
  "entries": [
    {"layer": 0, "seq_start": 0, "seq_len": 128, "format": "turboquant", "data": "<base64>"},
    {"layer": 0, "seq_start": 128, "seq_len": 128, "format": "turboquant", "data": "<base64>"},
    {"layer": 1, "seq_start": 0, "seq_len": 128, "format": "turboquant", "data": "<base64>"}
  ]
}
```

**Response:**
```json
{
  "cache_id": "user-alice",
  "status": "loaded",
  "entries_loaded": 3,
  "layers": 2,
  "seq_range": [0, 256],
  "memory_mb": 42.5
}
```

**Notes:**
- This is the only request that sends bulk KV data. It happens once per session
  (when a user first talks after being idle) — not on every message.
- Transfer size: ~42MB for a 2000-token history with TurboQuant at 12x compression.
- Cortex should decompress and inject entries into the model's KV cache layers.
- If `cache_id` already exists, the old cache is replaced (not merged).

### `POST /v1/cache/append`

Incremental update — adds new KV entries to an existing resident cache.
Called after each inference turn to keep the cache current.

**Request:**
```json
{
  "cache_id": "user-alice",
  "entries": [
    {"layer": 0, "seq_start": 2048, "seq_len": 128, "format": "turboquant", "data": "<base64>"},
    {"layer": 1, "seq_start": 2048, "seq_len": 128, "format": "turboquant", "data": "<base64>"}
  ]
}
```

**Response:**
```json
{
  "cache_id": "user-alice",
  "status": "appended",
  "entries_added": 2,
  "total_entries": 50,
  "memory_mb": 43.2
}
```

**Notes:**
- Tiny payload — only the new entries from the latest turn (~0.5-2MB).
- Returns 404 if `cache_id` not resident (caller needs to do a full load first).
- AgentOS also writes these same entries to its local sled store for durability.

### `GET /v1/cache/{cache_id}`

Check if a user's cache is resident and get stats. Used by AgentOS to decide
whether to do a full load or go straight to inference.

**Response (resident):**
```json
{
  "cache_id": "user-alice",
  "status": "resident",
  "entries": 48,
  "layers": 32,
  "seq_range": [0, 2048],
  "memory_mb": 42.5,
  "last_accessed_secs_ago": 30
}
```

**Response (not resident):**
```json
HTTP 404
{"error": "cache_not_found", "cache_id": "user-alice"}
```

### `DELETE /v1/cache/{cache_id}`

Evict a user's cache from GPU memory. Called when a user goes idle or when
cortex needs to free memory for other users.

**Response:**
```json
{
  "cache_id": "user-alice",
  "status": "evicted",
  "memory_freed_mb": 42.5
}
```

**Notes:**
- AgentOS should call this proactively when a user goes idle (e.g., 5 min timeout).
- Cortex may also auto-evict LRU caches when GPU memory pressure is high.
  In that case, subsequent requests with that `cache_id` get 404 and AgentOS
  does a full load — graceful degradation.

### No content kept

cortex never writes request or reply content (messages, schemas, tokenize
text, generated text) to disk, to its logs, or to metric labels. Logs and
`/metrics` carry counts, sizes, timings, ids and error types only. Content
exists in memory for the life of the request and goes back to the caller.

Checked by `pinky/e2e/e2e_no_content_kept.py`: it runs the server with
cortex logging at `trace` in an empty working directory, sends a unique
marker through chat, structured output, tokenize, a rejected request and a
timed-out one (and gets it echoed in a reply), then finds the marker in no
log line, no metric and no file.

Outside this guarantee, all off by default and outside the stable API:
- `--prefix-cache` / `--prefix-cache-slots <N>` /
  `--prefix-cache-ram-slots <M>` / `--prefix-cache-ram-mb <MB>` (Docker:
  `CORTEX_PREFIX_CACHE=1`, `CORTEX_PREFIX_CACHE_SLOTS=<N>` default 4,
  `CORTEX_PREFIX_CACHE_RAM_SLOTS=<M>` default 16,
  `CORTEX_PREFIX_CACHE_RAM_MB=<MB>` default 4096) keeps up to `N` stateless
  conversations' prompt/reply K/V and token ids warm in GPU memory across
  turns (keyed by optional `x-graph-session-id` header with longest-prefix
  LRU fallback, recycling anonymous single-shot slots before evicting named
  sessions) and parks up to `M` evicted named `x-graph-session-id` sessions
  (up to `MB` MiB) in System RAM using incremental dirty-delta PCIe
  readbacks, so 8–16 GB GPUs can run 1–2 large-context VRAM slots while
  keeping an entire multi-agent team warm in RAM. Nothing is written to disk
  or logs, but prompts outlive their requests in GPU/process memory, and
  response timing can hint whether another client recently sent the same
  prefix. Meant for single-tenant servers;
- `CORTEX_RETRIEVE_HEAD_DUMP=<dir>` (retrieve mode, for research) writes
  attention scores and shard names to files;
- the cache endpoints log the client-chosen `cache_id`;
- trace logging of third-party crates (`hyper`, `h2`, `axum`) is not
  covered: leave `RUST_LOG` at its default (`info`) or limit `trace` to
  `cortex` and `cortex_server`.

### Auth and TLS

Flags on `cortex-server`:

| Flag | Effect |
|---|---|
| `--bind` | Default `127.0.0.1` (this machine only). |
| `--api-key-file <path>` | Every endpoint requires `Authorization: Bearer <key>`; otherwise `401 unauthorized`. The key is the file's content, trimmed; at least 16 characters, no spaces. Compared in constant time. |
| `--tls-cert <pem>` + `--tls-key <pem>` | The server speaks HTTPS only (TLS 1.2/1.3, rustls). Any PEM certificate works, e.g. one from the domain CA. |
| `--behind-proxy` | A proxy in front terminates TLS (the Docker deploy's Caddy). Waives the TLS requirement only: the key is still required and checked by cortex-server. |

**Startup rule:** a bind that is not loopback must have a key, and TLS
unless `--behind-proxy` is given; otherwise the server refuses to start
and names what is missing. Content never crosses the network
unprotected by accident, and a port published by mistake is never
unauthenticated.

With a key set, the built-in `/chat` page cannot authenticate (it sends no
token); use it on a loopback server without a key.

### `GET /v1/capabilities`

Announces the engine identity, supported GGUF architectures and quantizations,
and active protocol/memory-tier feature flags (shared across local engines such
as `cortex` and `ternary-rs` so multi-engine routers like `MultiSlice` and
`uni-graph` can route GGUFs and features uniformly):

```json
{
  "engine": "cortex",
  "version": "1.2.0",
  "formats": ["gguf"],
  "architectures": ["llama", "mistral", "mistral3", "devstral", "qwen", "qwen2", "qwen3", "phi3", "..."],
  "quantizations": ["F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"],
  "features": {
    "streaming": true,
    "tools": true,
    "response_format": true,
    "tokenize": true,
    "prefix_cache": true,
    "ram_parking": true,
    "time_slice": true
  }
}
```

`features.prefix_cache` and `features.ram_parking` reflect whether warm KV
prefix caching and System-RAM parking are active on this running server
instance (`--prefix-cache` / `--prefix-cache-slots`).

### `GET /health`

For cloud-expert to poll during provisioning.

```json
{
  "status": "ready",
  "model": "qwen-30b",
  "uptime_secs": 3600,
  "cache_pool": {
    "resident_users": 347,
    "total_entries": 16384,
    "total_memory_mb": 14700.0,
    "gpu_memory_used_mb": 58000.0,
    "gpu_memory_total_mb": 81920.0
  }
}
```

`status` values: `"loading"` (model still loading), `"ready"` (accepting requests), `"error"`.

## Implementation Notes

### Server framework

Suggest `axum` — already tokio-native, minimal, plays well with Rust async.
Add to Cargo.toml behind a feature flag:

```toml
[features]
server = ["axum", "tokio"]

[dependencies]
axum = { version = "0.8", optional = true }
tokio = { version = "1", features = ["full"], optional = true }
```

### Binary

`src/bin/cortex-server.rs` — loads model, starts axum, serves the API:

```rust
// Pseudocode
let model = cortex::load_model(&args.model_path)?;
let cache_pool = Arc::new(CachePool::new(gpu_memory_budget));
let app = Router::new()
    .route("/v1/chat/completions", post(chat_completions))
    .route("/v1/cache/load", post(cache_load))
    .route("/v1/cache/append", post(cache_append))
    .route("/v1/cache/{cache_id}", get(cache_status))
    .route("/v1/cache/{cache_id}", delete(cache_evict))
    .route("/v1/models", get(list_models))
    .route("/health", get(health))
    .with_state((model, cache_pool));
axum::serve(listener, app).await?;
```

### Chat template

The server needs to convert `messages[]` → token sequence using the model's
chat template (ChatML for Qwen, Llama-style for others). The tokenizer already
knows the template from GGUF metadata — just apply it.

### Tool calling

For a 30B model to reliably produce tool calls, cortex should:
1. Inject tool definitions into the system prompt (as structured text)
2. Use grammar-constrained decoding to force valid JSON in tool call output
3. Parse the output to detect tool call patterns and structure the response

This is where cortex's grammar constraints + the Code-Savant approach pay off.
The model doesn't need to "know" the tool call format — the grammar forces it.

### Memory integration — incremental cache protocol

Cortex manages a **cache pool** — a collection of per-user KV caches resident
in GPU memory. The protocol is designed so the A100 is semi-stateful (caches
live on GPU for performance) but the source of truth is AgentOS's sled store.

**Request flow (warm user — cache resident):**
```
AgentOS: GET  /v1/cache/alice            → 200, resident
AgentOS: POST /v1/chat/completions       → {cache_id: "alice", messages: [...]}
Cortex: runs inference with resident cache, returns response + new_cache_entries
AgentOS: POST /v1/cache/append           → appends new entries to cortex
AgentOS: kv_store.append("alice", ...)   → appends to local sled (durability)
```

**Request flow (cold user — cache not resident):**
```
AgentOS: GET  /v1/cache/alice            → 404
AgentOS: loads entries from sled
AgentOS: POST /v1/cache/load             → full restore (~42MB one-time)
AgentOS: POST /v1/chat/completions       → {cache_id: "alice", messages: [...]}
... (same as warm from here)
```

**Idle eviction:**
```
AgentOS: user idle 5 min
AgentOS: DELETE /v1/cache/alice           → frees GPU memory
(sled still has everything — next message triggers cold load)
```

**Pod death recovery:**
```
Pod dies → all resident caches lost
New pod starts → all users are cold
First message from each user → full load from sled → back to warm
```

Key points:
- Bulk transfer (full load) happens once per session, not per message
- Per-turn transfer (append) is tiny: ~0.5-2MB of new entries
- Cortex may auto-evict LRU caches under memory pressure — AgentOS handles 404 gracefully
- AgentOS's sled store is the source of truth, cortex's GPU memory is a hot cache
- The `/health` endpoint reports cache pool stats for monitoring

### Docker image

```dockerfile
FROM rust:1.82-slim AS builder
WORKDIR /app
COPY . .
RUN cargo build --release --features server,gpu

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
COPY --from=builder /app/target/release/cortex-server /usr/local/bin/
EXPOSE 8080
ENTRYPOINT ["cortex-server", "--port", "8080", "--model", "/models/model.gguf"]
```

Model weights mount as a volume at `/models/` — RunPod network volumes
persist across pod restarts, so you download once.

### Startup sequence (on RunPod)

1. Pod starts with `dullfig/cortex:latest`
2. cortex-server loads model from `/models/` volume
3. Hits `/health` → returns `"loading"` while model loads
4. Model ready → `/health` returns `"ready"`
5. cloud-expert sees `"ready"` → calls `register_cloud_endpoint()`
6. LlmPool picks up the new provider → pipeline routes inference to cortex

## What AgentOS Already Has

These are built and tested — cortex just needs to serve the format:

- `OpenAiClient` (`crates/llm/src/openai.rs`) — translates AgentOS messages ↔ OpenAI format
- `LlmPool` auto-detects OpenAI protocol for provider names containing "cortex"
- `register_cloud_endpoint()` — writes the provider entry into ModelsConfig
- `cloud-expert` organism — provisions RunPod, polls health, registers endpoint
- `runpod.rhai` — RunPod GraphQL adapter for provisioning

## Testing the Integration

Before deploying to RunPod, test locally:

```bash
# Terminal 1: start cortex with a small model
cortex-server --port 8080 --model path/to/qwen-0.5b.gguf

# Terminal 2: test with curl
curl http://localhost:8080/health
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"test","messages":[{"role":"user","content":"Hello"}],"max_tokens":100}'

# Terminal 3: test through AgentOS
# Add to ~/.agentos/models.yaml:
#   cortex-local:
#     base_url: http://localhost:8080/v1
#     models:
#       local: qwen-0.5b
# Then: /model local
```
