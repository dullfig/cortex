# Cortex API (v1.2.0)

## Overview
cortex is the HTTP contract other projects use to call the model server. Other projects never use it in-process, so a crash or out-of-memory in the model runtime cannot take the caller down, and the model can run on another machine. The API is five endpoints, one optional session-affinity header, and the JSON and SSE shapes they exchange, in the OpenAI wire format. It was defined with MyERP (capsule c-020) and extended for local multi-agent loops and preemptive time-slicing with uni-graph and MultiSlice (Stage 1, capsules c-049, c-053, c-054). See `api-spec.md` for the full text.

## Getting started
cortex has no import line. Callers send HTTP requests to the server.

- **Transport and auth:** The server binds `127.0.0.1` by default. With `--api-key-file`, every request needs `Authorization: Bearer <key>`, and otherwise gets `401 unauthorized`. With `--tls-cert` and `--tls-key`, the server speaks HTTPS only. A non-loopback bind without both refuses to start.
- **Session affinity (opt-in on the server):** By default, every prompt's KV state is wiped when the request finishes. When the server runs with `--prefix-cache` (or `--prefix-cache-slots <N>`, default 4 warm VRAM slots), callers may send the `x-graph-session-id` header on chat completions to keep a warm KV prefix slot per session.
- **Errors:** Every failure before streaming starts is a non-2xx status with a JSON body of the form `{"error": {"type": "<kind>", "message": "<text>", ...}}`. On an active SSE stream (`stream: true`), a mid-stream failure ends with a final `data: {"error": {...}}` chunk and no `data: [DONE]`. The kinds a caller can meet are `unauthorized` (401); `invalid_request`, `invalid_tools`, `invalid_session_id`, `invalid_response_format`, `invalid_temperature`, `invalid_sampling_param`, `invalid_stop`, `invalid_timeout`, `context_length_exceeded` and `input_too_long` (400); `request_timeout` (504, or a mid-stream error chunk); `vram_exhausted` (503); `internal_generation_error` (500, or a mid-stream error chunk); and a 503 from `/health` when the GPU device was lost.

The smallest working call is a chat completion:

```bash
curl -X POST http://127.0.0.1:<port>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

Add `-H "Authorization: Bearer <key>"` when the server runs with `--api-key-file`, and use `https` when it runs with TLS.

## Reference

### `CHAT_COMPLETIONS`
**Signature:** `pub const CHAT_COMPLETIONS: &str = "/v1/chat/completions";`

**Purpose:** Chat completion: the model reads `messages` and writes one reply (JSON, or an SSE `chat.completion.chunk` stream), including tool calls and preemptive time-slice continuation.

**Parameters:** The body is a `ChatRequest`. Optional request header: `SESSION_ID_HEADER` (`x-graph-session-id`), to bind the request to a warm KV prefix slot when `--prefix-cache` is enabled on the server. Contract fields on `ChatRequest`:
- `messages`
- `max_tokens` (default 2048)
- `temperature` (default 0.7; 0 = greedy)
- `top_p`
- `top_k`
- `repetition_penalty`
- `stop`
- `seed`
- `timeout_ms`
- `stream` (default `false`)
- `tools`
- `response_format`: `{"type": "json_schema", "json_schema": {"name": ..., "strict": true, "schema": {...}}}`, or `{"type": "json_object"}`
- `continue_final_message`
- `critical_section_tokens`

**Returns:**
- When `stream` is `false` or omitted: `200 application/json` with a `ChatResponse`. Under `response_format`, the reply text always parses as JSON matching the schema. When the model invokes tools, `finish_reason` is `"tool_calls"` and `choices[0].message.tool_calls` holds the parsed `ToolCall`s, with normalized JSON-object `arguments`.
- When `stream` is `true`: `200 text/event-stream` with `data: <json>` events, ending in `data: [DONE]`. Events are an opening role chunk, text deltas, keepalive chunks with `choices: []` while a candidate tool-call block is buffered, an optional tool-call chunk, and a final chunk with `finish_reason` and `usage`.

**Errors:**
- `400 invalid_request`: empty `messages`, a 0-token prompt, `max_tokens: 0`, `continue_final_message: true` when the final message is not `"assistant"`, `critical_section_tokens` above 2048, or `tools` combined with `response_format`.
- `400 invalid_tools`
- `400 invalid_session_id`
- `400 invalid_response_format`: an unsupported schema keyword is named, never silently loosened.
- `400 invalid_temperature`
- `400 invalid_sampling_param`
- `400 invalid_stop`
- `400 invalid_timeout`
- `400 context_length_exceeded`
- `400 input_too_long`
- `401 unauthorized`
- `503 vram_exhausted`
- `504 request_timeout`: the deadline passed and generation was stopped. On a stream, this is a `request_timeout` error event without `[DONE]`.
- `500 internal_generation_error`: on a stream, an `error` event without `[DONE]`.

**Example:**
```bash
curl -X POST http://127.0.0.1:<port>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-graph-session-id: ug-3f2c9a1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f" \
  -d '{"messages":[{"role":"user","content":"Name a colour."}],"temperature":0}'
```

### `SESSION_ID_HEADER`
**Signature:** `pub const SESSION_ID_HEADER: &str = "x-graph-session-id";`

**Purpose:** Optional HTTP header on `CHAT_COMPLETIONS` that binds a conversation to a warm KV prefix-cache slot.

**Parameters:** Header value matching `^[A-Za-z0-9._-]{1,128}$` (for example `ug-<uuidv4>`). Omit it on single-shot utility calls, so they share and recycle anonymous slots without evicting named agent sessions.

**Returns:** Nothing. It is a request header. When the server runs with `--prefix-cache` (or `--prefix-cache-slots <N>`), prefix tokens reused from the session's slot are reported in `usage.prompt_tokens_details.cached_tokens`. When `--prefix-cache` is off (the default), the header is still validated and accepted, and `cached_tokens` is `0`.

**Errors:** `400 invalid_session_id` when the header is empty, longer than 128 bytes, non-ASCII, or contains characters outside `[A-Za-z0-9._-]`.

**Example:**
```bash
curl -X POST http://127.0.0.1:<port>/v1/chat/completions \
  -H "x-graph-session-id: ug-3f2c9a1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

### `MODELS`
**Signature:** `pub const MODELS: &str = "/v1/models";`

**Purpose:** The loaded model, and exactly which weights.

**Parameters:** none (`GET`).

**Returns:** `200` with a `ModelsResponse`: one `ModelEntry` carrying the served context length and the SHA-256 of the weights file, to check against the publisher's.

**Errors:** `401 unauthorized` only.

**Example:**
```bash
curl http://127.0.0.1:<port>/v1/models
```

### `HEALTH`
**Signature:** `pub const HEALTH: &str = "/health";`

**Purpose:** Whether the server can take requests.

**Parameters:** none (`GET`).

**Returns:** `200` with a `HealthResponse` whose `status` is `"ready"`.

**Errors:**
- `503` with `status: "device_lost"` and the driver's reason after the GPU was reset. Restart the server.
- `401 unauthorized`

**Example:**
```bash
curl http://127.0.0.1:<port>/health
```

### `TOKENIZE`
**Signature:** `pub const TOKENIZE: &str = "/v1/tokenize";`

**Purpose:** Counts the tokens a text takes, to budget long documents before sending them.

**Parameters:** The body is a `TokenizeRequest`: `text`, and optionally `add_bos`.

**Returns:** `200` with a `TokenizeResponse`: the token ids and their `count`.

**Errors:**
- `400 input_too_long`: the text is larger than the context could ever hold.
- `401 unauthorized`

**Example:**
```bash
curl -X POST http://127.0.0.1:<port>/v1/tokenize \
  -H "Content-Type: application/json" \
  -d '{"text":"Summarise the attached report."}'
```

### `CAPABILITIES`
**Signature:** `pub const CAPABILITIES: &str = "/v1/capabilities";`

**Purpose:** Engine identity, supported GGUF architectures and quantizations, and active protocol/cache capabilities. It is shared across local engines such as `cortex` and `ternary-rs`, so multi-engine routers can route models and features uniformly.

**Parameters:** none (`GET`).

**Returns:** `200` with a `CapabilitiesResponse` announcing `engine` (`"cortex"`), `version`, `formats` (`["gguf"]`), `architectures`, `quantizations`, and `features` (an `EngineFeatures`).

**Errors:** `401 unauthorized` only.

**Example:**
```bash
curl http://127.0.0.1:<port>/v1/capabilities
```

### `ChatRequest`
**Signature:** `pub struct ChatRequest`

**Purpose:** Body of `POST /v1/chat/completions`.

**Parameters:**
- `messages`: a non-empty list of `ChatMessage`s
- `max_tokens`: `>= 1`, default `2048`
- `temperature`: `0.0` to `2.0`, default `0.7`; `0` = greedy
- `top_p`: `(0.0, 1.0]`, optional; default `0.95` when sampling
- `top_k`: `>= 1`, optional; default `40` when sampling
- `repetition_penalty`: `>= 1.0`, optional; default `1.0` (disabled), applied over a 64-token window
- `stop`: optional `StopParam`
- `seed`: optional `u64`. The same weights, prompt, settings and seed give the same reply.
- `timeout_ms`: `1` to `86400000`, optional. A deadline for the whole request, GPU queueing included.
- `stream`: `bool`, default `false`. When `true`, the reply is an SSE `chat.completion.chunk` stream ending in `data: [DONE]`.
- `tools`: optional list of `Tool` definitions. Mutually exclusive with `response_format`.
- `response_format`: `{"type": "json_schema", ...}` or `{"type": "json_object"}`. Mutually exclusive with `tools`.
- `continue_final_message`: `bool`, default `false`. Requires the final message to have `role: "assistant"`, and leaves that turn open without an end-of-turn token, so a preempted slice resumes bit-for-bit from its warm KV prefix.
- `critical_section_tokens`: `0` to `2048`, optional, default `0`. Grace tokens allowed past `max_tokens` only when a slice expires inside an active tool-call JSON block, a `response_format` schema, or a split multi-byte UTF-8 sequence.

Other fields exist for internal clients and are not part of the contract.

**Returns:** Nothing. It is a request body.

**Errors:** Malformed JSON is a `400`, and a field of the wrong type is a `422`. Out-of-range or incompatible contract fields return `400`. All of these happen before any generation. Unknown fields are ignored.

**Example:**
```json
{
  "messages": [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "Name a colour."}
  ],
  "max_tokens": 64,
  "temperature": 0,
  "seed": 42,
  "timeout_ms": 5000
}
```

### `StopParam`
**Signature:** `pub enum StopParam`

**Purpose:** Stop sequences for `POST /v1/chat/completions`: one string or up to 16.

**Parameters:** In JSON (untagged), either a single non-empty stop string (`"stop": "\n"`), or an array of 1 to 16 non-empty strings (`"stop": ["\nUser:", "<END>"]`), each at most 256 bytes.

**Returns:** Nothing. It is a request field.

**Errors:** `400 invalid_stop` when a stop string is empty, longer than 256 bytes, or when more than 16 strings are supplied.

**Example:**
```json
{"stop": ["\nUser:", "<END>"]}
```

### `StopParam.Single`
**Signature:** `Single(String)`

**Purpose:** A single stop sequence (`"stop": "\n"`).

**Parameters:** One non-empty UTF-8 stop string of at most 256 bytes.

**Returns:** A `StopParam` matching that single stop sequence.

**Errors:** Rejected by request validation with `400 invalid_stop` when empty or longer than 256 bytes.

**Example:**
```json
{"stop": "\n"}
```

### `StopParam.Multiple`
**Signature:** `Multiple(Vec<String>)`

**Purpose:** Up to 16 stop sequences (`"stop": ["\nUser:", "<END>"]`).

**Parameters:** A list of 1 to 16 non-empty UTF-8 stop strings, each at most 256 bytes.

**Returns:** A `StopParam` matching the earliest occurring sequence in the list.

**Errors:** Rejected by request validation with `400 invalid_stop` when more than 16 strings are given, or when any string is empty or longer than 256 bytes.

**Example:**
```json
{"stop": ["\nUser:", "<END>"]}
```

### `ChatMessage`
**Signature:** `pub struct ChatMessage`

**Purpose:** One turn of the conversation, in requests and in the reply.

**Parameters:**
- `role`: `"system"`, `"user"`, `"assistant"`, or `"tool"`
- `content`: the text. Optional on `"assistant"` turns that carry `tool_calls`. Always encoded literally, so client text cannot forge the model's control tokens.
- `tool_calls`: optional list of `ToolCall`s, on `"assistant"` turns
- `tool_call_id`: optional call identifier matching an earlier `ToolCall`, on `"tool"` result turns

**Returns:** In a reply, `role: "assistant"` with generated `content`, `tool_calls`, or both (leading prose plus `tool_calls`).

**Errors:** none of its own. `messages` as a whole must be non-empty, or the request fails with `400 invalid_request`.

**Example:**
```json
{"role": "user", "content": "Hello"}
```

### `Tool`
**Signature:** `pub struct Tool`

**Purpose:** One callable tool offered to the model on `POST /v1/chat/completions`.

**Parameters:**
- `type`: must be `"function"`
- `function`: a `ToolFunction` describing the tool's name, optional description, and JSON Schema parameters

**Returns:** Nothing. It is a request field.

**Errors:** `400 invalid_tools` when `type` is not `"function"`.

**Example:**
```json
{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
```

### `ToolFunction`
**Signature:** `pub struct ToolFunction`

**Purpose:** Function signature inside a `Tool` definition.

**Parameters:**
- `name`: non-empty tool name
- `description`: optional plain-text description, defaulting to `""`
- `parameters`: optional JSON Schema object describing the function's arguments, defaulting to `{"type": "object", "properties": {}}`

**Returns:** Nothing. It is a request field.

**Errors:** `400 invalid_tools` when `name` is empty or blank, or when `parameters` is neither a JSON object nor `null`.

**Example:**
```json
{"name": "get_weather", "description": "Current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
```

### `ToolCall`
**Signature:** `pub struct ToolCall`

**Purpose:** A tool invocation emitted by the assistant, or replayed in `messages`.

**Parameters:** When replaying an assistant tool-call turn in `messages`: `id`, `type` (`"function"`), and `function` (a `ToolCallFunction`).

**Returns:** In a reply (`message.tool_calls`, or SSE `choices[0].delta.tool_calls`, where each element also carries `index`):
- `id`: the call identifier (e.g. `"call_0"`), to echo in `tool_call_id`
- `type`: `"function"`
- `function`: a `ToolCallFunction` with the called `name` and a normalized JSON-object `arguments` string

**Errors:** none of its own.

**Example:**
```json
{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}
```

### `ToolCallFunction`
**Signature:** `pub struct ToolCallFunction`

**Purpose:** Function name and JSON arguments inside a `ToolCall`.

**Parameters:** When replaying history in `messages`: `name`, and `arguments` (a JSON-encoded object string).

**Returns:** `name` and `arguments`. `arguments` is always normalized to a valid JSON object string: `"{}"` when the call took no arguments, never `""` or double-stringified.

**Errors:** none of its own.

**Example:**
```json
{"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}
```

### `ChatResponse`
**Signature:** `pub struct ChatResponse`

**Purpose:** Reply of `POST /v1/chat/completions`.

**Parameters:** none (response body).

**Returns:** `id`, `model`, `choices` (one `Choice`), `usage` (a `Usage`), and the `cortex` extension object:
- `cortex.settings`, always present: `model`, `weights_sha256`, `seed`, `sampling` (`"greedy"` or `"sample"`), `temperature`, `top_k`, `top_p` and `max_tokens`. These let the reply be re-run, and its record says exactly what produced it.
- `cortex.structured`, under `response_format`: `confidence` (every leaf value, keyed by JSON Pointer, 0 to 1), `confidence_method` (`"min_token_prob"`), `overall_confidence`, `low_confidence` (values the schema forced) and `forced_tokens`. Scores do not catch a model that is confidently wrong, so give every field a way out in the schema.

**Errors:** See `CHAT_COMPLETIONS`.

**Example:** Abridged reply:
```json
{
  "id": "...",
  "model": "...",
  "choices": [{"message": {"role": "assistant", "content": "Blue"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 12, "completion_tokens": 1},
  "cortex": {"settings": {"sampling": "greedy", "temperature": 0, "seed": 42}}
}
```

### `Choice`
**Signature:** `pub struct Choice`

**Purpose:** The one generated reply inside a `ChatResponse`.

**Parameters:** none.

**Returns:**
- `index`: `0`
- `message`: a `ChatMessage`
- `finish_reason`:
  - `"stop"`: the model finished, or matched a `stop` sequence
  - `"length"`: `max_tokens` (or the context window) was reached. Under `response_format`, the JSON is still complete.
  - `"tool_calls"`: the model emitted one or more `ToolCall`s in `message.tool_calls`

**Errors:** none of its own.

**Example:**
```json
{"message": {"role": "assistant", "content": "Blue"}, "finish_reason": "stop"}
```

### `Usage`
**Signature:** `pub struct Usage`

**Purpose:** Token counts of one chat completion, in the non-streaming body and in the final SSE chunk.

**Parameters:** none.

**Returns:** `prompt_tokens`, `completion_tokens`, `total_tokens`, and `prompt_tokens_details` (a `PromptTokensDetails`).

**Errors:** none of its own.

**Example:**
```json
{"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 0}}
```

### `PromptTokensDetails`
**Signature:** `pub struct PromptTokensDetails`

**Purpose:** Prompt-token reuse breakdown inside `Usage`.

**Parameters:** none.

**Returns:** `cached_tokens`: how many `prompt_tokens` were served directly from a warm KV prefix-cache slot without re-prefilling. It is `0` on a cold slot, or when the server runs without `--prefix-cache`.

**Errors:** none of its own.

**Example:**
```json
{"cached_tokens": 0}
```

### `ModelsResponse`
**Signature:** `pub struct ModelsResponse`

**Purpose:** Reply of `GET /v1/models`.

**Parameters:** none.

**Returns:** `data`: a list with one `ModelEntry`, the loaded model.

**Errors:** See `MODELS`.

**Example:**
```json
{"data": [{"id": "...", "context_length": 4096, "weights_sha256": "..."}]}
```

### `ModelEntry`
**Signature:** `pub struct ModelEntry`

**Purpose:** The loaded model and its weights.

**Parameters:** none.

**Returns:**
- `id`
- `context_length`: tokens per request, prompt plus reply. Budget documents against this.
- `trained_context_length`
- `weights_file`
- `weights_sha256`: lowercase hex SHA-256 of the GGUF file, computed at startup.

`object`, `created` and `owned_by` are fixed OpenAI fields.

**Errors:** none.

**Example:** Abridged:
```json
{"id": "...", "context_length": 4096, "trained_context_length": 8192, "weights_file": "...", "weights_sha256": "..."}
```

### `HealthResponse`
**Signature:** `pub struct HealthResponse`

**Purpose:** Reply of `GET /health`.

**Parameters:** none.

**Returns:** `status` (`"ready"`, or `"device_lost"` with `error` naming the driver reason), `model`, `uptime_secs`, and `memory` (a `HealthMemory`).

**Errors:** See `HEALTH`.

**Example:** Abridged:
```json
{"status": "ready", "model": "...", "uptime_secs": 120, "memory": {"max_seq_len": 4096}}
```

### `HealthMemory`
**Signature:** `pub struct HealthMemory`

**Purpose:** Cache-pool and context-window summary inside a `HealthResponse`.

**Parameters:** none.

**Returns:** `cache_pool_size`, `cache_pool_total_tokens`, and `max_seq_len` (the served context window, in tokens).

**Errors:** none of its own.

**Example:**
```json
{"cache_pool_size": 4, "cache_pool_total_tokens": 16384, "max_seq_len": 4096}
```

### `TokenizeRequest`
**Signature:** `pub struct TokenizeRequest`

**Purpose:** Body of `POST /v1/tokenize`.

**Parameters:**
- `text`
- `add_bos`: optional. The default is the model's own setting.

**Returns:** nothing (request body).

**Errors:** See `TOKENIZE`.

**Example:**
```json
{"text": "Summarise the attached report.", "add_bos": false}
```

### `TokenizeResponse`
**Signature:** `pub struct TokenizeResponse`

**Purpose:** Reply of `POST /v1/tokenize`.

**Parameters:** none.

**Returns:** `tokens` (the ids) and `count`.

**Errors:** none.

**Example:**
```json
{"tokens": [1, 9259, 3], "count": 3}
```

### `CapabilitiesResponse`
**Signature:** `pub struct CapabilitiesResponse`

**Purpose:** Reply of `GET /v1/capabilities`.

**Parameters:** none (response body).

**Returns:** `engine` (`"cortex"`), `version` (`"1.2.0"`), `formats` (`["gguf"]`), `architectures` (the dense GGUF architectures this engine serves), `quantizations` (the GGUF tensor quantization formats this engine loads), and `features` (an `EngineFeatures`).

**Errors:** See `CAPABILITIES`.

**Example:** Abridged:
```json
{"engine": "cortex", "version": "1.2.0", "formats": ["gguf"], "architectures": ["..."], "quantizations": ["..."], "features": {"streaming": true}}
```

### `EngineFeatures`
**Signature:** `pub struct EngineFeatures`

**Purpose:** Protocol and memory-tier feature flags inside `CapabilitiesResponse`.

**Parameters:** none.

**Returns:** Boolean capability flags:
- `streaming`: SSE `stream: true`
- `tools`: OpenAI function `tools` and `tool_calls`
- `response_format`: schema-guided JSON output
- `tokenize`: `POST /v1/tokenize`
- `prefix_cache`: whether warm `x-graph-session-id` KV prefix caching is active on this server
- `ram_parking`: whether evicted `x-graph-session-id` KV caches spill to System RAM on this server
- `time_slice`: the `continue_final_message` and `critical_section_tokens` preemptive scheduling hooks

**Errors:** none of its own.

**Example:** Illustrative values:
```json
{"streaming": true, "tools": true, "response_format": true, "tokenize": true, "prefix_cache": false, "ram_parking": false, "time_slice": false}
```

## Changes since the last version
v1.2.0 (adds): existing callers keep working. No signature changed and no item was removed.

- **Added:**
  - the capabilities endpoint `CAPABILITIES` (`GET /v1/capabilities`)
  - the reply type `CapabilitiesResponse`
  - the feature-flag type `EngineFeatures`
- **Changed:** none.
- **Removed:** none.

## Not part of the API
Everything the server mounts outside this contract is internal and may change without notice. This includes the detokenize, cache, retrieve and shim endpoints, `/metrics`, and `/chat`. cortex never writes request or reply content to disk, logs or metric labels (checked by `pinky/e2e/e2e_no_content_kept.py`).
