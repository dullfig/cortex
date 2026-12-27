#!/usr/bin/env bash
# cortex-server container entrypoint (Phase Q).
#
# Resolves the model (volume-mounted, or fetched from CORTEX_MODEL_URL),
# then exec's cortex-server with flags from environment variables. Keeps
# the image model-agnostic and config-via-env so one image serves any
# model on any box.
#
# Env:
#   CORTEX_MODEL          path to GGUF inside the container
#                         (default /models/model.gguf)
#   CORTEX_MODEL_URL      if set and the model file is absent, fetch it here
#                         (https only)
#   CORTEX_MODEL_SHA256   optional lowercase hex SHA-256; when set, the model
#                         is verified at every start, downloaded or mounted
#   CORTEX_API_KEY        bearer key cortex-server checks itself (the same
#                         one Caddy checks); written to a private file
#   CORTEX_API_KEY_FILE   or: path to a bearer-key file (--api-key-file)
#                         One of the two is required: the proxy waives TLS
#                         only, so a published port is never unauthenticated.
#   CORTEX_PORT           listen port (default 8100; compose proxies to it)
#   CORTEX_BIND           bind addr (default 0.0.0.0 — REQUIRED for the
#                         Caddy sidecar to reach it over the compose net;
#                         isolation comes from NOT publishing this port to
#                         the host, never from a 127.0.0.1 bind)
#   CORTEX_MAX_SEQ        --max-seq-len (default 4096)
#   CORTEX_ENABLE_CACHE / CORTEX_ENABLE_RETRIEVE /
#   CORTEX_ENABLE_POLAR_CACHE / CORTEX_ENABLE_SHIMS / CORTEX_PREFIX_CACHE
#                         set to "1"/"true" to add the corresponding flag
#   CORTEX_PREFIX_CACHE_SLOTS  --prefix-cache-slots (1..=64; default 4 when
#                         CORTEX_PREFIX_CACHE is enabled)
#   CORTEX_PREFIX_CACHE_RAM_SLOTS  --prefix-cache-ram-slots (0..=256; default 16
#                         when CORTEX_PREFIX_CACHE is enabled)
#   CORTEX_PREFIX_CACHE_RAM_MB     --prefix-cache-ram-mb (0..=262144; default
#                         4096 MiB when CORTEX_PREFIX_CACHE is enabled)
#   CORTEX_QJL_PROJECTIONS / CORTEX_QJL_SEED   passthrough if set
#   CORTEX_EXTRA_ARGS     extra args, split on whitespace (no globbing, no
#                         quoting: one arg per word)
set -euo pipefail

MODEL="${CORTEX_MODEL:-/models/model.gguf}"

if [[ ! -f "$MODEL" ]]; then
    if [[ -n "${CORTEX_MODEL_URL:-}" ]]; then
        echo "entrypoint: fetching model from \$CORTEX_MODEL_URL -> $MODEL"
        mkdir -p "$(dirname "$MODEL")"
        # -f fail on HTTP error, -L follow redirects, -S show errors;
        # https only, redirects included, so the weights can't be swapped
        # in transit.
        curl -fSL --proto '=https' --proto-redir '=https' --tlsv1.2 --retry 3 \
            -o "$MODEL.partial" "$CORTEX_MODEL_URL"
        mv "$MODEL.partial" "$MODEL"
    else
        echo "entrypoint: ERROR no model at $MODEL and CORTEX_MODEL_URL unset." >&2
        echo "  Mount a GGUF at /models or set CORTEX_MODEL_URL." >&2
        exit 1
    fi
fi
# Verify every start, not just after a download: a mounted or cached file
# is checked too.
if [[ -n "${CORTEX_MODEL_SHA256:-}" ]]; then
    echo "entrypoint: verifying model SHA-256"
    echo "${CORTEX_MODEL_SHA256}  ${MODEL}" | sha256sum -c -
fi

# The bearer key cortex-server checks itself. From an env var it goes to a
# private file, so it never shows in the process list.
KEY_FILE="${CORTEX_API_KEY_FILE:-}"
if [[ -z "$KEY_FILE" && -n "${CORTEX_API_KEY:-}" ]]; then
    KEY_FILE="$(mktemp)"
    chmod 600 "$KEY_FILE"
    printf '%s' "$CORTEX_API_KEY" > "$KEY_FILE"
fi
if [[ -z "$KEY_FILE" ]]; then
    echo "entrypoint: ERROR set CORTEX_API_KEY (or CORTEX_API_KEY_FILE)." >&2
    echo "  cortex-server checks the key itself, even behind the proxy." >&2
    exit 1
fi

args=(--model "$MODEL"
      --port "${CORTEX_PORT:-8100}"
      --bind "${CORTEX_BIND:-0.0.0.0}"
      # Caddy in front terminates TLS; cortex-server still checks the key.
      --behind-proxy
      --api-key-file "$KEY_FILE"
      --max-seq-len "${CORTEX_MAX_SEQ:-4096}")

is_on() { case "${1:-}" in 1|true|TRUE|yes|on) return 0;; *) return 1;; esac; }
is_on "${CORTEX_ENABLE_CACHE:-}"        && args+=(--enable-cache)
is_on "${CORTEX_ENABLE_RETRIEVE:-}"     && args+=(--enable-retrieve)
is_on "${CORTEX_ENABLE_POLAR_CACHE:-}"  && args+=(--enable-polar-cache)
is_on "${CORTEX_ENABLE_SHIMS:-}"        && args+=(--enable-shims)
is_on "${CORTEX_PREFIX_CACHE:-}"        && args+=(--prefix-cache)
[[ -n "${CORTEX_PREFIX_CACHE_SLOTS:-}" ]] && args+=(--prefix-cache-slots "$CORTEX_PREFIX_CACHE_SLOTS")
[[ -n "${CORTEX_PREFIX_CACHE_RAM_SLOTS:-}" ]] && args+=(--prefix-cache-ram-slots "$CORTEX_PREFIX_CACHE_RAM_SLOTS")
[[ -n "${CORTEX_PREFIX_CACHE_RAM_MB:-}" ]] && args+=(--prefix-cache-ram-mb "$CORTEX_PREFIX_CACHE_RAM_MB")
[[ -n "${CORTEX_QJL_PROJECTIONS:-}" ]]  && args+=(--qjl-projections "$CORTEX_QJL_PROJECTIONS")
[[ -n "${CORTEX_QJL_SEED:-}" ]]         && args+=(--qjl-seed "$CORTEX_QJL_SEED")
if [[ -n "${CORTEX_EXTRA_ARGS:-}" ]]; then
    read -r -a extra <<< "$CORTEX_EXTRA_ARGS"   # word split, no glob
    args+=("${extra[@]}")
fi

echo "entrypoint: exec cortex-server ${args[*]}"
exec cortex-server "${args[@]}"
