# Cortex API (v1.0.0)

## Overview
cortex is the HTTP contract other projects use to call the model server. Other projects never use it in-process, so a crash or out-of-memory in the model runtime cannot take the caller down, and the model can run on another machine. The API is the four endpoints and the JSON shapes they exchange, in the OpenAI wire format.

## Getting started
cortex has no import line. Callers send HTTP requests to the server.

- **Transport and auth:** The server binds `127.0.0.1` by default. With `--api-key-file`, every request needs `Authorization: Bearer <key>`. With `--tls-cert` and `--tls-key`, the server speaks HTTPS only. A non-loopback bind without both refuses to start.
- **Errors:** Every failure is a non-2xx status with a JSON body of the form `{"error": {"type": "<kind>", "message": "<text>", ...}}`. The kinds a caller can meet are `unauthorized` (401), `invalid_response_format`, `invalid_temperature`, `invalid_timeout`, `context_length_exceeded`, `input_too_long` (400), `request_timeout` (504), `vram_exhausted` (503), `internal_generation_error` (500), and a 503 from `/health` when the GPU device was lost.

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

**Purpose:** Chat completion: the model reads `messages` and writes one reply.

**Parameters:** The body is a `ChatRequest`. Contract fields:
- `messages`
- `max_tokens` (default 2048)
- `temperature` (default 0.7; 0 = greedy)
- `seed`
- `timeout_ms`
- `response_format`: `{"type": "json_schema", "json_schema": {"name": ..., "strict": true, "schema": {...}}}`, or `{"type": "json_object"}`

Use it non-streaming (`stream` absent).

**Returns:** `200` with a `ChatResponse`. Under `response_format`, the reply text always parses as JSON matching the schema.

**Errors:**
- `400 invalid_response_format`: a schema keyword cortex does not support is named, never silently loosened.
- `400 invalid_temperature`
- `400 invalid_timeout`
- `400 context_length_exceeded`
- `504 request_timeout`: the deadline passed and generation was stopped.
- `503 vram_exhausted`
- `500 internal_generation_error`
- `401 unauthorized`

**Example:**
```bash
curl -X POST http://127.0.0.1:<port>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Name a colour."}],"temperature":0}'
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

### `ChatRequest`
**Signature:** `pub struct ChatRequest`

**Purpose:** Body of `POST /v1/chat/completions`.

**Parameters:**
- `messages`: a list of `ChatMessage`s
- `max_tokens`
- `temperature`
- `seed`: the same weights, prompt, settings and seed give the same reply
- `timeout_ms`: 1 to 86400000. A deadline for the whole request, GPU queueing included.
- `response_format`

Other fields exist for internal clients and are not part of the contract.

**Returns:** nothing (request body).

**Errors:** Malformed JSON is a `400`, and a field of the wrong type is a `422`. Both happen before any generation. Unknown fields are ignored.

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

### `ChatMessage`
**Signature:** `pub struct ChatMessage`

**Purpose:** One turn of the conversation, in requests and in the reply.

**Parameters:**
- `role`: `"system"`, `"user"` or `"assistant"`
- `content`: the text. Client text is always encoded literally, so it cannot forge the model's control tokens.

**Returns:** In a reply, `role: "assistant"` and the generated `content`.

**Errors:** none.

**Example:**
```json
{"role": "user", "content": "Hello"}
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

**Returns:** `message` (a `ChatMessage`) and `finish_reason`: `"stop"` (the model finished) or `"length"` (`max_tokens` was reached; under `response_format`, the JSON is still complete).

**Errors:** none.

**Example:**
```json
{"message": {"role": "assistant", "content": "Blue"}, "finish_reason": "stop"}
```

### `Usage`
**Signature:** `pub struct Usage`

**Purpose:** Token counts of one chat completion.

**Parameters:** none.

**Returns:** `prompt_tokens` and `completion_tokens`.

**Errors:** none.

**Example:**
```json
{"prompt_tokens": 12, "completion_tokens": 1}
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

**Returns:** `status` (`"ready"`, or `"device_lost"` with `error` naming the driver reason), `model`, `uptime_secs`, and `memory` (cache-pool counts and `max_seq_len`).

**Errors:** See `HEALTH`.

**Example:** Abridged:
```json
{"status": "ready", "model": "...", "uptime_secs": 120, "memory": {"max_seq_len": 4096}}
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

## Changes since the last version
v1.0.0 (first version)

- Added: the four endpoints, `CHAT_COMPLETIONS`, `MODELS`, `HEALTH` and `TOKENIZE`, and the JSON types they exchange: `ChatRequest`, `ChatMessage`, `ChatResponse`, `Choice`, `Usage`, `ModelsResponse`, `ModelEntry`, `HealthResponse`, `TokenizeRequest` and `TokenizeResponse`.
- Changed: none.
- Removed: none.

## Not part of the API
Everything the server mounts outside this contract is internal and may change without notice. This includes streaming, tools, detokenize, cache, retrieve and shim endpoints, `/metrics`, and `/chat`. cortex never writes request or reply content to disk, logs or metric labels.
