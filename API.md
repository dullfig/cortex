# Cortex API (v1.0.0)

## Overview
cortex is the HTTP contract other projects use to call the model server, and it is never used in-process. This keeps a crash or out-of-memory in the model runtime from taking the caller down, and lets the model run on another machine. The API is the four endpoints and the JSON shapes they exchange, using the OpenAI wire format.

## Getting started
cortex has no import line. Callers send HTTP requests to the server.

- **Transport and auth:** The server binds `127.0.0.1` by default. With `--api-key-file`, every request needs `Authorization: Bearer <key>`. With `--tls-cert` and `--tls-key`, the server speaks HTTPS only. A non-loopback bind without both refuses to start.
- **Errors:** Every failure is a non-2xx status with a JSON body of the form `{"error": {"type": "<kind>", "message": "<text>", ...}}`. The kinds a caller can meet are `unauthorized` (401), `invalid_response_format`, `invalid_temperature`, `invalid_timeout`, `context_length_exceeded`, `input_too_long` (400), `request_timeout` (504), `vram_exhausted` (503), `internal_generation_error` (500), and a 503 from `/health` when the GPU device was lost.

No example is given yet, because the public endpoints have not been listed with signatures and doc comments.

## Reference
The four public endpoints are not yet listed. Each needs its kind, name, signature and doc comment from the author before its entry can be written.

## Changes since the last version
v1.0.0 (first version)

- Added: the four endpoints and their JSON shapes, as described in the Overview. The item list is still to be supplied.
- Changed: none.
- Removed: none.

## Not part of the API
Everything the server mounts outside this contract is internal and may change without notice. This includes streaming, tools, detokenize, cache, retrieve and shim endpoints, `/metrics`, and `/chat`. cortex never writes request or reply content to disk, logs or metric labels.
