//! Shared server state (split from main.rs, Phase N).
#![allow(unused_imports)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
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
use crate::api::*;
use crate::shims::*;
use crate::chat::*;
use crate::cache::*;

/// Number of dummy "sink" tokens prepended to every shard at load time.
/// These absorb the position-0 attention sink artifact (see POSITION-
/// addendum.md section 15 on the structural cause) so real content tokens
/// aren't contaminated. Retrieval scoring skips the first SINK_TOKENS
/// positions per shard.
pub(crate) const SINK_TOKENS: usize = 4;

/// Per-cache metadata stored alongside the KV cache in the pool.
pub(crate) struct CacheEntry {
    /// f32 KV cache. `None` for polar-only shards (loaded with
    /// `polar_only=true` so the f32 copy is dropped after the polar
    /// cache is materialized — ~7x VRAM win per shard). Polar-only
    /// shards reject chat and append operations with 409 since both
    /// require the f32 cache today; only `/v1/retrieve` is supported.
    pub(crate) cache: Option<GpuKvCache>,
    /// Optional PolarQuant-compressed K/V. Populated once at cache_load
    /// time (via `populate_from_f32_cache_gpu`) when `--enable-polar-cache`
    /// is set. Single-shard `/v1/retrieve` queries route through this
    /// when present; multi-shard composition replays from `tokens`
    /// regardless. When `cache` is `None`, this is the only KV storage.
    pub(crate) polar: Option<cortex::layers::gpu_polar_kv_cache::GpuPolarKvCache>,
    /// When true (set via `polar_chat=true` at cache_load), greedy
    /// chat against this shard routes through the polar orchestrator
    /// (compresses new K/V into the polar cache as it generates).
    /// Non-greedy / steered chat falls through to the f32 path during
    /// Phase 2. Append still 409s.
    pub(crate) polar_chat: bool,
    /// Token history that built this cache. Stored so shards can be composed
    /// by replaying tokens in sequence (which gives correct RoPE positions).
    pub(crate) tokens: Vec<u32>,
    /// Changes any time the shard's K/V content changes (load replaces, append
    /// extends, chat writes back). Drawn from `ServerState::next_cache_version`
    /// so it is unique across the whole process lifetime — a DELETE followed
    /// by a same-id load can never reproduce an earlier value. Used as the
    /// staleness witness for the multi-shard `composition` cache and, via
    /// `EntryWitness`, for every lock re-acquisition (review #9).
    pub(crate) version: u64,
    #[allow(dead_code)]
    pub(crate) created_at: Instant,
    pub(crate) last_used: Instant,
}

/// What a handler remembers about an entry across a gap in holding the
/// pool lock. Review #9: after the lock is dropped and re-taken, the entry
/// may be gone (`DELETE`), replaced (same-id `cache/load`) or mutated
/// (`cache/append`, chat write-back); the witness lets `relookup` tell the
/// difference instead of `unwrap()`ing a stale assumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EntryWitness {
    pub(crate) version: u64,
    pub(crate) tokens_len: usize,
}

impl CacheEntry {
    pub(crate) fn witness(&self) -> EntryWitness {
        EntryWitness { version: self.version, tokens_len: self.tokens.len() }
    }

    /// Review #8 — THE invariant of a resident shard: `tokens` describes
    /// exactly what every resident cache holds, i.e.
    /// `tokens.len() == cache.seq_len() == polar.seq_len()` for whichever
    /// caches are present (sink tokens are counted on both sides — they are
    /// prepended into `tokens` at load and prefilled). Retrieve derives its
    /// score-row width from the cache and its corpus width from `tokens`;
    /// any drift is either silent mis-scoring or an out-of-bounds index.
    /// Every mutation path must leave this true; `check_lockstep` is the
    /// runtime backstop that turns a wedged entry into a 409 instead.
    pub(crate) fn check_lockstep(&self) -> Result<(), LockstepError> {
        let tokens_len = self.tokens.len();
        let f32_len = self.cache.as_ref().map(|c| c.seq_len());
        let polar_len = self.polar.as_ref().map(|p| p.seq_len());
        let ok = f32_len.map_or(true, |l| l == tokens_len)
            && polar_len.map_or(true, |l| l == tokens_len);
        if ok {
            Ok(())
        } else {
            Err(LockstepError { tokens_len, f32_len, polar_len })
        }
    }

    /// Rewind every resident KV cache back to `self.tokens.len()`, restoring
    /// lockstep when a cancelled or timed-out generation advanced a GPU cursor
    /// without committing the turn to `self.tokens` (audit 2026-12-25).
    pub(crate) fn rollback_to_tokens(&mut self) {
        let target = self.tokens.len();
        if let Some(c) = self.cache.as_mut() {
            c.truncate(target);
        }
        if let Some(p) = self.polar.as_mut() {
            p.truncate(target);
        }
    }
}

/// What `CacheEntry::check_lockstep` found when the invariant is broken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LockstepError {
    pub(crate) tokens_len: usize,
    pub(crate) f32_len: Option<usize>,
    pub(crate) polar_len: Option<usize>,
}

pub(crate) type CachePool = HashMap<String, CacheEntry>;

/// Review #7 — admission control for the GPU. The engine shares three
/// transient lanes, the params ring and its timers between all callers and
/// was written for one forward at a time; nothing in the server enforced
/// that (9 of 20 GPU regions ran with no lock at all, the rest happened to
/// hold the pool mutex). `admit()` hands out the single permit in FIFO
/// order; a handler holds it across its whole `block_in_place` /
/// `spawn_blocking` region — cache allocation, prefill, polar populate,
/// `poll_wait` included. Lock order, enforced by placement: **gpu_gate →
/// cache_pool → composition** (never wait for the gate while holding a
/// pool lock). `waiting` is the queue depth, exported as
/// `cortex_gpu_gate_waiting` — the Stage-2 (batching) trigger signal.
pub(crate) struct GpuGate {
    sem: Arc<tokio::sync::Semaphore>,
    waiting: AtomicU64,
}

struct WaitingGuard<'a>(&'a AtomicU64);

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl GpuGate {
    pub(crate) fn new() -> Self {
        Self { sem: Arc::new(tokio::sync::Semaphore::new(1)), waiting: AtomicU64::new(0) }
    }

    /// Wait for the GPU. The returned permit is owned so it can be moved
    /// into a `spawn_blocking` closure; it is released on drop.
    /// Cancel-safe: if this future is dropped while queued (client disconnect
    /// or `timeout_ms`), `WaitingGuard` still decrements `waiting`.
    pub(crate) async fn admit(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let _guard = WaitingGuard(&self.waiting);
        self.sem
            .clone()
            .acquire_owned()
            .await
            .expect("gpu_gate semaphore is never closed")
    }

    pub(crate) fn waiting(&self) -> u64 {
        self.waiting.load(Ordering::Relaxed)
    }
}

/// Re-find `id` after a lock gap and check it is still the entry the caller
/// snapshotted. 404 `cache_not_found` if it is gone, 409 `cache_changed` if
/// it was replaced or mutated in the meantime.
pub(crate) fn relookup<'a>(
    pool: &'a CachePool,
    id: &str,
    expected: EntryWitness,
) -> Result<&'a CacheEntry, (StatusCode, Json<serde_json::Value>)> {
    match pool.get(id) {
        None => Err(cache_not_found_err(id)),
        Some(e) if e.witness() != expected => Err(cache_changed_err(id, expected, e.witness())),
        Some(e) => Ok(e),
    }
}

/// Mutable twin of [`relookup`].
pub(crate) fn relookup_mut<'a>(
    pool: &'a mut CachePool,
    id: &str,
    expected: EntryWitness,
) -> Result<&'a mut CacheEntry, (StatusCode, Json<serde_json::Value>)> {
    match pool.get_mut(id) {
        None => Err(cache_not_found_err(id)),
        Some(e) if e.witness() != expected => Err(cache_changed_err(id, expected, e.witness())),
        Some(e) => Ok(e),
    }
}

/// One composed-cache slot, reused across multi-shard retrieve requests so
/// each query doesn't re-allocate and re-prefill ~85 MiB of K/V buffers.
/// Populated lazily on first multi-shard retrieve and reused while the
/// cached `(shard_name, version)` key keeps matching incoming requests.
pub(crate) struct ComposedEntry {
    /// Ordered list of `(shard_name, version_at_compose_time)`. Matches
    /// the request key exactly: same shards, same order, same versions.
    /// Order matters because RoPE positions depend on token order.
    pub(crate) key: Vec<(String, u64)>,
    /// The composed cache itself.
    pub(crate) cache: GpuKvCache,
}

pub(crate) struct ServerState {
    /// GPU-resident inference engine. Owns the underlying TransformerModel
    /// and the GPU device. CPU-side calls go through `engine.cpu()`; the
    /// GPU-native retrieve path goes through `engine.forward_full_gpu_with_cache_traced()`
    /// (f32 shards) / `forward_full_gpu_polar_traced()` (polar shards).
    pub(crate) engine: cortex::layers::gpu_engine::GpuEngine,
    pub(crate) tokenizer: Tokenizer,
    /// Structured output's per-model token index, built on first use
    /// (`Err` = this vocabulary cannot be guided safely).
    pub(crate) token_index: std::sync::OnceLock<Result<Arc<cortex::structured::TokenIndex>, String>>,
    #[allow(dead_code)]
    pub(crate) config: ModelConfig,
    /// Pool of named KV caches. Only used when cache_enabled is true
    /// (librarian deployment). When false (32B Bob deployment), the pool
    /// is empty and cache_shards on requests are ignored.
    pub(crate) cache_pool: Mutex<HashMap<String, CacheEntry>>,
    /// Source of `CacheEntry::version` values: a process-wide monotonic
    /// counter, so no two entries (or two states of one entry) ever share a
    /// version. See `EntryWitness`.
    pub(crate) next_cache_version: AtomicU64,
    /// Review #7: one GPU region at a time. See `GpuGate`.
    pub(crate) gpu_gate: GpuGate,
    /// Single-slot composition cache for multi-shard retrieve. Holds at most
    /// one composed `GpuKvCache`; reused when the next request's
    /// `(shard, version)` key matches; rebuilt in place (clear + re-prefill,
    /// no buffer alloc) when it differs. Critical for stability: rapid
    /// per-request alloc-and-drop of ~85 MiB buffer arrays hangs the wgpu
    /// driver after ~3 requests.
    pub(crate) composition: Mutex<Option<ComposedEntry>>,
    /// Multi-slot persistent KV cache pool reused across stateless
    /// `/v1/chat/completions` requests (serialized under `gpu_gate`). Eliminates
    /// per-request 272–544 MB Vulkan heap alloc/free churn, keeps `DecodeCache`'s
    /// KV bind groups warm, and — when `prefix_cache` is enabled — holds up to
    /// `prefix_cache_slots` warm session/prefix slots keyed by
    /// `x-graph-session-id` with longest-prefix LRU fallback.
    pub(crate) stateless_kv: std::sync::Mutex<StatelessKvPool>,
    /// `--prefix-cache`: keep prompts' K/V between stateless requests so
    /// multi-turn agent loops skip re-reading unchanged prefixes.
    /// Off by default: checked-out slots are wiped when every request ends,
    /// so the api-spec "No content kept" guarantee holds (decided 2026-12-25).
    pub(crate) prefix_cache: bool,
    /// Maximum warm slots in `stateless_kv` when `prefix_cache` is enabled
    /// (`--prefix-cache-slots`, default 4; 1 when `prefix_cache` is off).
    pub(crate) prefix_cache_slots: usize,
    /// Maximum idle named (`x-graph-session-id`) sessions parked in System RAM
    /// when evicted from VRAM (`--prefix-cache-ram-slots`, default 16 when
    /// `prefix_cache` is on; 0 when `prefix_cache` is off).
    pub(crate) prefix_cache_ram_slots: usize,
    /// Maximum System RAM bytes used by parked KV sessions
    /// (`--prefix-cache-ram-mb`, default 4096 MiB when `prefix_cache` is on;
    /// 0 when `prefix_cache` is off).
    pub(crate) prefix_cache_ram_bytes: usize,
    pub(crate) model_name: String,
    /// SHA-256 (lowercase hex) of the loaded GGUF file, computed at startup,
    /// so a client can check the weights are the publisher's unmodified
    /// file and record which exact weights produced each reply.
    pub(crate) weights_sha256: String,
    /// File name of the loaded GGUF (no directory).
    pub(crate) weights_file: String,
    pub(crate) start_time: Instant,
    pub(crate) max_seq_len: usize,
    /// Review #6: cap on resident cache shards (see --max-cache-shards).
    pub(crate) max_cache_shards: usize,
    /// Whether cache endpoints and cache_shards are enabled.
    pub(crate) cache_enabled: bool,
    /// Whether retrieval mode is enabled.
    pub(crate) retrieve_enabled: bool,
    /// Whether to build a parallel polar-compressed cache on cache_load
    /// (and use it for single-shard retrieve when present).
    pub(crate) polar_cache_enabled: bool,
    /// Per-layer rotation seed base for any polar caches built by this
    /// server. Stored on ServerState so all polar caches share the same
    /// seeding scheme — required for cross-cache compatibility (e.g.
    /// multi-shard polar composition, future).
    pub(crate) polar_rotation_seed: u64,
    /// Number of QJL projections per K residual when a polar cache is
    /// loaded with `qjl: true`. Comes from `--qjl-projections` (default
    /// 32). 0 disables QJL even if the request asks for it (not
    /// currently used — CLI default is 32).
    pub(crate) qjl_projections: usize,
    /// Seed base for per-layer QJL projection matrices. From `--qjl-seed`.
    /// Independent of `polar_rotation_seed` — see CLI docs.
    pub(crate) qjl_seed: u64,
    /// Shim registry: hot-resident ONNX shims keyed by id. Empty unless
    /// `shims_enabled` is true. `Arc` so handlers can clone-into-handler
    /// without holding the registry lock through inference.
    pub(crate) shims: Mutex<HashMap<String, Arc<RegisteredShim>>>,
    /// Whether shim endpoints are enabled.
    pub(crate) shims_enabled: bool,
    /// Prometheus telemetry. Recorded by chat_completions / cache_load /
    /// cache_append handlers; rendered via `GET /metrics`.
    pub(crate) metrics: Arc<crate::metrics::Metrics>,
}

/// Default number of warm stateless KV slots when `--prefix-cache` is enabled.
pub(crate) const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;
/// Upper bound on `--prefix-cache-slots`.
pub(crate) const MAX_PREFIX_CACHE_SLOTS: usize = 64;
/// Default number of idle named sessions parked in System RAM when `--prefix-cache` is enabled.
pub(crate) const DEFAULT_PREFIX_CACHE_RAM_SLOTS: usize = 16;
/// Upper bound on `--prefix-cache-ram-slots`.
pub(crate) const MAX_PREFIX_CACHE_RAM_SLOTS: usize = 256;
/// Default System RAM cap (MiB) for parked KV sessions when `--prefix-cache` is enabled.
pub(crate) const DEFAULT_PREFIX_CACHE_RAM_MB: usize = 4096;
/// Upper bound on `--prefix-cache-ram-mb` (256 GiB).
pub(crate) const MAX_PREFIX_CACHE_RAM_MB: usize = 262_144;
pub(crate) use crate::http_api::SESSION_ID_HEADER;

/// Resolved VRAM + System-RAM prefix-cache settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefixCacheSettings {
    pub(crate) enabled: bool,
    pub(crate) vram_slots: usize,
    pub(crate) ram_slots: usize,
    pub(crate) ram_bytes: usize,
}

/// Resolve `--prefix-cache`, `--prefix-cache-slots`, `--prefix-cache-ram-slots`,
/// and `--prefix-cache-ram-mb` CLI flags.
///
/// Passing `--prefix-cache-slots N`, `--prefix-cache-ram-slots M` (`M > 0`), or
/// `--prefix-cache-ram-mb MB` (`MB > 0`) implies `--prefix-cache`. Passing `0`
/// for either RAM flag disables the System-RAM tier while keeping VRAM slots.
pub(crate) fn resolve_prefix_cache_settings(
    prefix_cache_flag: bool,
    slots_arg: Option<usize>,
    ram_slots_arg: Option<usize>,
    ram_mb_arg: Option<usize>,
) -> Result<PrefixCacheSettings, String> {
    if let Some(n) = slots_arg {
        if !(1..=MAX_PREFIX_CACHE_SLOTS).contains(&n) {
            return Err(format!(
                "--prefix-cache-slots must be between 1 and {MAX_PREFIX_CACHE_SLOTS} (got {n})"
            ));
        }
    }
    if let Some(m) = ram_slots_arg {
        if m > MAX_PREFIX_CACHE_RAM_SLOTS {
            return Err(format!(
                "--prefix-cache-ram-slots must be between 0 and {MAX_PREFIX_CACHE_RAM_SLOTS} (got {m})"
            ));
        }
    }
    if let Some(mb) = ram_mb_arg {
        if mb > MAX_PREFIX_CACHE_RAM_MB {
            return Err(format!(
                "--prefix-cache-ram-mb must be between 0 and {MAX_PREFIX_CACHE_RAM_MB} (got {mb})"
            ));
        }
    }

    let enabled = prefix_cache_flag
        || slots_arg.is_some()
        || ram_slots_arg.is_some_and(|m| m > 0)
        || ram_mb_arg.is_some_and(|mb| mb > 0);

    if !enabled {
        return Ok(PrefixCacheSettings {
            enabled: false,
            vram_slots: 1,
            ram_slots: 0,
            ram_bytes: 0,
        });
    }

    let vram_slots = slots_arg.unwrap_or(DEFAULT_PREFIX_CACHE_SLOTS);
    let raw_ram_slots = ram_slots_arg.unwrap_or(DEFAULT_PREFIX_CACHE_RAM_SLOTS);
    let raw_ram_mb = ram_mb_arg.unwrap_or(DEFAULT_PREFIX_CACHE_RAM_MB);
    let (ram_slots, ram_bytes) = if raw_ram_slots == 0 || raw_ram_mb == 0 {
        (0, 0)
    } else {
        (raw_ram_slots, raw_ram_mb.saturating_mul(1024 * 1024))
    };

    Ok(PrefixCacheSettings {
        enabled: true,
        vram_slots,
        ram_slots,
        ram_bytes,
    })
}

/// Resolve `--prefix-cache` and `--prefix-cache-slots` CLI flags into
/// `(enabled, slot_count)`. Passing `--prefix-cache-slots N` implies
/// `--prefix-cache`.
#[allow(dead_code)]
pub(crate) fn resolve_prefix_cache_config(
    prefix_cache_flag: bool,
    slots_arg: Option<usize>,
) -> Result<(bool, usize), String> {
    let s = resolve_prefix_cache_settings(prefix_cache_flag, slots_arg, None, None)?;
    Ok((s.enabled, s.vram_slots))
}

/// Extract and validate the optional `x-graph-session-id` header
/// (`^[A-Za-z0-9._-]{1,128}$`).
pub(crate) fn parse_session_id(
    headers: &axum::http::HeaderMap,
) -> Result<Option<String>, (StatusCode, Json<serde_json::Value>)> {
    let Some(raw) = headers.get(SESSION_ID_HEADER) else {
        return Ok(None);
    };
    let bad = || {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "type": "invalid_session_id",
                    "message": "x-graph-session-id must be 1..=128 ASCII characters in [A-Za-z0-9._-]",
                }
            })),
        )
    };
    let s = raw.to_str().map_err(|_| bad())?.trim();
    if s.is_empty()
        || s.len() > 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(bad());
    }
    Ok(Some(s.to_string()))
}

/// GPU-independent metadata of one resident stateless KV cache slot.
#[derive(Clone, Debug)]
pub(crate) struct PrefixSlotMeta {
    /// Bound session identifier (`x-graph-session-id`), or `None` for anonymous
    /// / single-shot requests.
    pub(crate) session_id: Option<String>,
    /// Exact token sequence currently resident in positions `[0..cache.seq_len())`.
    pub(crate) tokens: Vec<u32>,
    /// Monotonic recency stamp from [`StatelessKvPool::clock`].
    pub(crate) last_used_seq: u64,
}

/// Decision returned by [`choose_prefix_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotChoice {
    /// Reuse resident slot `index` with its cached prefix intact.
    Reuse(usize),
    /// Lazily allocate a new slot (current resident count < `max_slots`).
    AllocateNew,
    /// Evict resident slot `index` in place (clear KV/tokens and rebind).
    Evict(usize),
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Pick which resident slot to evict when the pool is full (or VRAM cannot fit
/// another slot): prefers the least-recently-used *anonymous* slot first so
/// bursts of single-shot utility calls (which omit `x-graph-session-id`) do not
/// flush active named agent sessions; falls back to global LRU across named
/// slots when all slots are named.
pub(crate) fn eviction_victim(metas: &[PrefixSlotMeta]) -> usize {
    debug_assert!(!metas.is_empty());
    metas
        .iter()
        .enumerate()
        .filter(|(_, m)| m.session_id.is_none())
        .min_by_key(|(_, m)| m.last_used_seq)
        .or_else(|| {
            metas
                .iter()
                .enumerate()
                .min_by_key(|(_, m)| m.last_used_seq)
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Pure slot-selection policy over resident slot metadata.
pub(crate) fn choose_prefix_slot(
    metas: &[PrefixSlotMeta],
    max_slots: usize,
    prefix_cache_enabled: bool,
    session_id: Option<&str>,
    prompt_tokens: &[u32],
    allow_prefix: bool,
) -> SlotChoice {
    if !prefix_cache_enabled {
        return if metas.is_empty() {
            SlotChoice::AllocateNew
        } else {
            SlotChoice::Evict(0)
        };
    }

    let max_slots = max_slots.max(1);
    if let Some(sid) = session_id {
        // 1. Exact session affinity match.
        if let Some(idx) = metas.iter().position(|m| m.session_id.as_deref() == Some(sid)) {
            return SlotChoice::Reuse(idx);
        }
        // 2. Reclaim an already-allocated empty anonymous buffer before
        // allocating another multi-hundred-MB KV heap.
        if let Some(idx) = metas
            .iter()
            .position(|m| m.session_id.is_none() && m.tokens.is_empty())
        {
            return SlotChoice::Evict(idx);
        }
        // 3. Grow lazily up to `max_slots`, else evict (anonymous victim first).
        if metas.len() < max_slots {
            SlotChoice::AllocateNew
        } else {
            SlotChoice::Evict(eviction_victim(metas))
        }
    } else {
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        // 1. Longest token-prefix match among ANONYMOUS slots (never hijack and
        // truncate a named session's 16K KV cache just because a single-shot
        // utility call shares a 4-token `<|im_start|>system` header).
        if allow_prefix && max_reuse > 0 {
            let prefix_slice = &prompt_tokens[..max_reuse];
            let best = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| m.session_id.is_none())
                .map(|(i, m)| (i, common_prefix_len(&m.tokens, prefix_slice), m.last_used_seq))
                .filter(|&(_, pfx, _)| pfx > 0)
                .max_by_key(|&(_, pfx, seq)| (pfx, seq));
            if let Some((idx, _, _)) = best {
                return SlotChoice::Reuse(idx);
            }
        }
        // 2. Reuse any empty anonymous slot in place.
        if let Some(idx) = metas
            .iter()
            .position(|m| m.session_id.is_none() && m.tokens.is_empty())
        {
            return SlotChoice::Evict(idx);
        }
        // 3. Grow lazily up to `max_slots` (so headerless OpenAI clients also
        // enjoy N-way longest-prefix LRU), else evict (anonymous victim first).
        if metas.len() < max_slots {
            SlotChoice::AllocateNew
        } else {
            SlotChoice::Evict(eviction_victim(metas))
        }
    }
}

/// Persistent stateless KV cache together with its session affinity, token log,
/// and LRU timestamp.
pub(crate) struct StatelessKvSlot {
    pub(crate) cache: GpuKvCache,
    pub(crate) meta: PrefixSlotMeta,
}

/// System-RAM snapshot of an evicted named (`x-graph-session-id`) session's KV
/// cache (`q-5` / `c-073`).
#[derive(Clone, Debug)]
pub(crate) struct ParkedKvSession {
    pub(crate) tokens: Vec<u32>,
    pub(crate) data: cortex::layers::gpu_kv_cache::ParkedKvData,
    pub(crate) last_used_seq: u64,
}

impl ParkedKvSession {
    pub(crate) fn new_for(cache: &GpuKvCache) -> Self {
        Self {
            tokens: Vec::new(),
            data: cortex::layers::gpu_kv_cache::ParkedKvData::new_for(cache),
            last_used_seq: 0,
        }
    }

    /// Total System-RAM footprint (K/V payload bytes + token ID vector).
    pub(crate) fn ram_bytes(&self) -> usize {
        self.data
            .kv_bytes()
            .saturating_add(self.tokens.len().saturating_mul(std::mem::size_of::<u32>()))
    }
}

/// Two-tier pool of persistent stateless KV caches:
/// - Tier 1 (VRAM): up to `prefix_cache_slots` resident `GpuKvCache` instances;
/// - Tier 2 (System RAM): up to `prefix_cache_ram_slots` /
///   `prefix_cache_ram_bytes` parked named `x-graph-session-id` snapshots,
///   updated via incremental dirty-delta `[common_prefix..seq_len)` readbacks
///   on VRAM eviction and restored via `[0..restore_len)` PCIe DMA on swap-in.
#[derive(Default)]
pub(crate) struct StatelessKvPool {
    pub(crate) slots: Vec<StatelessKvSlot>,
    pub(crate) parked: HashMap<String, ParkedKvSession>,
    pub(crate) clock: u64,
    pub(crate) budget_capped_logged: bool,
    /// Discovered VRAM slot ceiling once `try_create_gpu_kv_cache` hits
    /// `BudgetExceeded`, avoiding repeated failed allocation attempts on every
    /// subsequent quantum switch.
    pub(crate) effective_max_slots: Option<usize>,
}

impl StatelessKvPool {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Total System-RAM bytes currently held across all parked sessions.
    pub(crate) fn total_parked_bytes(&self) -> usize {
        self.parked.values().map(ParkedKvSession::ram_bytes).sum()
    }

    /// Insert or update a parked named session in System RAM, evicting the
    /// least-recently-used parked session(s) until both `max_ram_slots` and
    /// `max_ram_bytes` are satisfied. Returns `false` (without evicting peers)
    /// if the tier is disabled or `session` alone exceeds `max_ram_bytes`.
    pub(crate) fn upsert_parked_session(
        &mut self,
        session_id: String,
        session: ParkedKvSession,
        max_ram_slots: usize,
        max_ram_bytes: usize,
    ) -> bool {
        if max_ram_slots == 0
            || max_ram_bytes == 0
            || session.tokens.is_empty()
            || session.data.is_empty()
            || session.tokens.len() != session.data.len()
        {
            self.parked.remove(&session_id);
            return false;
        }
        let needed = session.ram_bytes();
        if needed > max_ram_bytes {
            return false;
        }
        // Remove any prior version of this session first so its old bytes are
        // not double-counted against `max_ram_bytes`.
        self.parked.remove(&session_id);

        while !self.parked.is_empty()
            && (self.parked.len() >= max_ram_slots
                || self.total_parked_bytes().saturating_add(needed) > max_ram_bytes)
        {
            let Some(victim_key) = self
                .parked
                .iter()
                .min_by_key(|(_, p)| p.last_used_seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.parked.remove(&victim_key);
        }

        if self.parked.len() >= max_ram_slots
            || self.total_parked_bytes().saturating_add(needed) > max_ram_bytes
        {
            return false;
        }
        self.parked.insert(session_id, session);
        true
    }

    /// Return a checked-out VRAM slot back to the pool, clearing torn or
    /// un-opted-in state.
    pub(crate) fn return_slot(&mut self, mut slot: StatelessKvSlot, prefix_cache_enabled: bool) {
        if !prefix_cache_enabled
            || std::thread::panicking()
            || slot.cache.seq_len() != slot.meta.tokens.len()
        {
            slot.cache.clear();
            slot.meta.tokens.clear();
            slot.meta.session_id = None;
            slot.meta.last_used_seq = 0;
            if !prefix_cache_enabled {
                self.parked.clear();
            }
        } else {
            self.clock += 1;
            slot.meta.last_used_seq = self.clock;
            if let Some(ref sid) = slot.meta.session_id {
                if let Some(p) = self.parked.get_mut(sid) {
                    p.last_used_seq = self.clock;
                }
            }
        }
        self.slots.push(slot);
    }

    /// Two-tier (VRAM + System RAM) slot checkout without holding `pool_mutex`
    /// across GPU PCIe DMA transfers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn checkout_slot_with(
        pool_mutex: &std::sync::Mutex<Self>,
        max_seq_len: usize,
        settings: PrefixCacheSettings,
        session_id: Option<&str>,
        prompt_tokens: &[u32],
        allow_prefix: bool,
        create_cache: impl FnOnce() -> Result<GpuKvCache, cortex::vram_heap::Error>,
    ) -> Result<StatelessKvSlot, cortex::vram_heap::Error> {
        let bound_session = if settings.enabled {
            session_id.map(str::to_owned)
        } else {
            None
        };
        let ram_enabled =
            settings.enabled && settings.ram_slots > 0 && settings.ram_bytes > 0;

        enum Plan {
            ReuseVram(StatelessKvSlot),
            EvictVram(StatelessKvSlot),
            AllocateNew,
        }

        let plan = {
            let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
            let prev_len = pool.slots.len();
            pool.slots.retain(|s| s.cache.max_seq_len() >= max_seq_len);
            if pool.slots.len() < prev_len {
                pool.effective_max_slots = None;
            }
            let max_vram_slots = pool
                .effective_max_slots
                .map_or(settings.vram_slots, |cap| cap.min(settings.vram_slots))
                .max(1);
            let metas: Vec<PrefixSlotMeta> =
                pool.slots.iter().map(|s| s.meta.clone()).collect();
            match choose_prefix_slot(
                &metas,
                max_vram_slots,
                settings.enabled,
                bound_session.as_deref(),
                prompt_tokens,
                allow_prefix,
            ) {
                SlotChoice::Reuse(idx) => {
                    let slot = pool.slots.swap_remove(idx);
                    if ram_enabled {
                        if let Some(ref sid) = slot.meta.session_id {
                            pool.clock += 1;
                            let stamp = pool.clock;
                            if let Some(p) = pool.parked.get_mut(sid) {
                                p.last_used_seq = stamp;
                            }
                        }
                    }
                    Plan::ReuseVram(slot)
                }
                SlotChoice::Evict(idx) => Plan::EvictVram(pool.slots.swap_remove(idx)),
                SlotChoice::AllocateNew => Plan::AllocateNew,
            }
        };

        // Park an evicted named VRAM slot's dirty delta `[common..n_toks)` into
        // System RAM outside `pool_mutex`, then reset the slot for `bound_session`.
        let park_and_reset_victim = |mut victim: StatelessKvSlot| -> StatelessKvSlot {
            if ram_enabled {
                if let Some(victim_sid) = victim.meta.session_id.take() {
                    let n_toks = victim.meta.tokens.len();
                    if n_toks > 0 && victim.cache.seq_len() == n_toks {
                        let est_bytes = 2usize
                            .saturating_mul(victim.cache.n_layers())
                            .saturating_mul(n_toks)
                            .saturating_mul(victim.cache.bytes_per_token())
                            .saturating_add(n_toks.saturating_mul(std::mem::size_of::<u32>()));
                        if est_bytes <= settings.ram_bytes {
                            let mut base = {
                                let mut pool =
                                    pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
                                pool.parked
                                    .remove(&victim_sid)
                                    .unwrap_or_else(|| ParkedKvSession::new_for(&victim.cache))
                            };
                            let common = if base.data.matches_shape(&victim.cache)
                                && base.tokens.len() == base.data.len()
                            {
                                common_prefix_len(&base.tokens, &victim.meta.tokens)
                            } else {
                                base = ParkedKvSession::new_for(&victim.cache);
                                0
                            };
                            let delta = n_toks - common;
                            match victim.cache.try_export_into(&mut base.data, common, n_toks) {
                                Ok(()) => {
                                    base.tokens.truncate(common);
                                    base.tokens.extend_from_slice(&victim.meta.tokens[common..]);
                                    let (stored, total_mb) = {
                                        let mut pool = pool_mutex
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        pool.clock += 1;
                                        base.last_used_seq = pool.clock;
                                        let ok = pool.upsert_parked_session(
                                            victim_sid.clone(),
                                            base,
                                            settings.ram_slots,
                                            settings.ram_bytes,
                                        );
                                        (ok, pool.total_parked_bytes() / (1024 * 1024))
                                    };
                                    if stored {
                                        tracing::info!(
                                            session_id = %victim_sid,
                                            parked_tokens = n_toks,
                                            delta_tokens = delta,
                                            ram_pool_mb = total_mb,
                                            "parked stateless KV session in host RAM"
                                        );
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        session_id = %victim_sid,
                                        error = %err,
                                        "failed to park stateless KV session in host RAM; dropping warm prefix"
                                    );
                                }
                            }
                        }
                    }
                }
            }
            victim.cache.clear();
            victim.meta.tokens.clear();
            victim.meta.session_id = bound_session.clone();
            victim.meta.last_used_seq = 0;
            victim
        };

        let mut slot = match plan {
            Plan::ReuseVram(s) => return Ok(s),
            Plan::EvictVram(victim) => park_and_reset_victim(victim),
            Plan::AllocateNew => match create_cache() {
                Ok(cache) => StatelessKvSlot {
                    cache,
                    meta: PrefixSlotMeta {
                        session_id: bound_session.clone(),
                        tokens: Vec::new(),
                        last_used_seq: 0,
                    },
                },
                Err(e) => {
                    let victim = {
                        let mut pool = pool_mutex.lock().unwrap_or_else(|p| p.into_inner());
                        if pool.slots.is_empty() {
                            return Err(e);
                        }
                        let cap = pool.slots.len();
                        pool.effective_max_slots = Some(cap);
                        if !pool.budget_capped_logged {
                            pool.budget_capped_logged = true;
                            tracing::warn!(
                                resident_slots = cap,
                                requested_slots = settings.vram_slots,
                                ram_slots = settings.ram_slots,
                                error = %e,
                                "VRAM budget filled before reaching --prefix-cache-slots; parking overflow sessions in host RAM",
                            );
                        }
                        let metas: Vec<PrefixSlotMeta> =
                            pool.slots.iter().map(|s| s.meta.clone()).collect();
                        let idx = eviction_victim(&metas);
                        pool.slots.swap_remove(idx)
                    };
                    park_and_reset_victim(victim)
                }
            },
        };

        // If `bound_session` has a warm snapshot parked in System RAM, DMA-upload
        // only the matching prefix `[0..restore_len)` into `slot.cache` and keep
        // the base snapshot in `pool.parked` so the next quantum park-out only
        // reads back the newly appended delta tokens.
        if ram_enabled && allow_prefix {
            if let Some(ref sid) = bound_session {
                let max_reuse = prompt_tokens
                    .len()
                    .saturating_sub(1)
                    .min(slot.cache.max_seq_len());
                if max_reuse > 0 {
                    let maybe_parked = {
                        let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
                        pool.parked.remove(sid)
                    };
                    if let Some(mut parked) = maybe_parked {
                        let valid_shape = parked.data.matches_shape(&slot.cache)
                            && parked.tokens.len() == parked.data.len();
                        let restore_len = if valid_shape {
                            common_prefix_len(&parked.tokens, &prompt_tokens[..max_reuse])
                        } else {
                            0
                        };
                        if restore_len > 0 {
                            match slot.cache.try_import_prefix(&parked.data, restore_len) {
                                Ok(()) => {
                                    slot.meta.tokens.clear();
                                    slot.meta
                                        .tokens
                                        .extend_from_slice(&parked.tokens[..restore_len]);
                                    debug_assert_eq!(
                                        slot.cache.seq_len(),
                                        slot.meta.tokens.len()
                                    );
                                    tracing::info!(
                                        session_id = %sid,
                                        restored_tokens = restore_len,
                                        prompt_len = prompt_tokens.len(),
                                        "restored stateless KV session from host RAM"
                                    );
                                }
                                Err(err) => {
                                    slot.cache.clear();
                                    slot.meta.tokens.clear();
                                    tracing::warn!(
                                        session_id = %sid,
                                        error = %err,
                                        "failed to restore stateless KV session from host RAM; re-prefilling"
                                    );
                                }
                            }
                        }
                        if valid_shape {
                            let mut pool = pool_mutex.lock().unwrap_or_else(|e| e.into_inner());
                            pool.clock += 1;
                            parked.last_used_seq = pool.clock;
                            pool.upsert_parked_session(
                                sid.clone(),
                                parked,
                                settings.ram_slots,
                                settings.ram_bytes,
                            );
                        }
                    }
                }
            }
        }

        Ok(slot)
    }
}

/// RAII guard returning the checked-out stateless `GpuKvCache` slot to
/// `ServerState` on drop. If prefix caching is disabled, the thread is
/// panicking, or the cache/token cursors diverged, the slot is wiped before
/// returning so torn or un-opted-in state is never retained.
pub(crate) struct StatelessKvCheckout {
    state: Arc<ServerState>,
    slot: Option<StatelessKvSlot>,
}

impl StatelessKvCheckout {
    /// Whether this checkout is bound to a named `x-graph-session-id`.
    pub(crate) fn is_session_bound(&self) -> bool {
        self.slot
            .as_ref()
            .is_some_and(|s| s.meta.session_id.is_some())
    }

    /// Reuse the longest matching prefix of `prompt_tokens` already resident in
    /// the cache (at most `prompt_tokens.len() - 1` so the final prompt token
    /// always runs to produce next-token logits), returning the prefix length
    /// skipped. When `allow_prefix` is false (e.g. active inject deltas), resets
    /// to 0.
    pub(crate) fn prepare_prefix(&mut self, prompt_tokens: &[u32], allow_prefix: bool) -> usize {
        let slot = self.slot.as_mut().expect("StatelessKvCheckout slot present");
        debug_assert_eq!(slot.cache.seq_len(), slot.meta.tokens.len());
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        let prefix = if allow_prefix && max_reuse > 0 {
            common_prefix_len(&slot.meta.tokens, &prompt_tokens[..max_reuse])
        } else {
            0
        };
        slot.cache.truncate(prefix);
        slot.meta.tokens.truncate(prefix);
        prefix
    }

    /// Record tokens that were just forwarded into the cache (keeps `tokens`
    /// in lockstep with `cache.seq_len()`).
    pub(crate) fn record_fed(&mut self, tokens: &[u32]) {
        let slot = self.slot.as_mut().expect("StatelessKvCheckout slot present");
        slot.meta.tokens.extend_from_slice(tokens);
        debug_assert_eq!(slot.cache.seq_len(), slot.meta.tokens.len());
    }

    /// Mutable access to the underlying KV cache.
    pub(crate) fn cache_mut(&mut self) -> &mut GpuKvCache {
        &mut self.slot.as_mut().expect("StatelessKvCheckout slot present").cache
    }

    /// Borrow both the underlying KV cache and its prefix token log mutably.
    pub(crate) fn split_mut(&mut self) -> (&mut GpuKvCache, &mut Vec<u32>) {
        let slot = self.slot.as_mut().expect("StatelessKvCheckout slot present");
        (&mut slot.cache, &mut slot.meta.tokens)
    }

    /// Clear cached prefix state (e.g. after a shim-injected request whose K/V
    /// states differ from un-injected tokens).
    pub(crate) fn invalidate_prefix(&mut self) {
        let slot = self.slot.as_mut().expect("StatelessKvCheckout slot present");
        slot.cache.clear();
        slot.meta.tokens.clear();
    }
}

impl std::ops::Deref for StatelessKvCheckout {
    type Target = GpuKvCache;
    fn deref(&self) -> &Self::Target {
        &self.slot.as_ref().expect("StatelessKvCheckout slot present").cache
    }
}

impl std::ops::DerefMut for StatelessKvCheckout {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slot.as_mut().expect("StatelessKvCheckout slot present").cache
    }
}

impl Drop for StatelessKvCheckout {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut pool = self
                .state
                .stateless_kv
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pool.return_slot(slot, self.state.prefix_cache);
        }
    }
}

impl ServerState {
    /// Check out a stateless KV cache slot for `(session_id, prompt_tokens)`
    /// across the two-tier VRAM + System-RAM prefix-cache pool:
    /// - Reuses an active VRAM slot bound to `session_id` (or the anonymous
    ///   slot with the longest matching prefix);
    /// - Restores `[0..restore_len)` from System RAM (`parked`) when an evicted
    ///   named session returns;
    /// - Lazily allocates up to `self.prefix_cache_slots` VRAM slots, parking
    ///   evicted named sessions' dirty delta `[common..seq_len)` into System
    ///   RAM when either `prefix_cache_slots` or the GPU VRAM budget is full.
    pub(crate) fn checkout_stateless_kv_for(
        self: &Arc<Self>,
        session_id: Option<&str>,
        prompt_tokens: &[u32],
        allow_prefix: bool,
    ) -> Result<StatelessKvCheckout, cortex::vram_heap::Error> {
        let settings = PrefixCacheSettings {
            enabled: self.prefix_cache,
            vram_slots: self.prefix_cache_slots,
            ram_slots: self.prefix_cache_ram_slots,
            ram_bytes: self.prefix_cache_ram_bytes,
        };
        let slot = StatelessKvPool::checkout_slot_with(
            &self.stateless_kv,
            self.max_seq_len,
            settings,
            session_id,
            prompt_tokens,
            allow_prefix,
            || self.engine.try_create_gpu_kv_cache(self.max_seq_len),
        )?;

        Ok(StatelessKvCheckout {
            state: Arc::clone(self),
            slot: Some(slot),
        })
    }
    /// Next unique `CacheEntry::version`. Starts at 1 so 0 never appears.
    pub(crate) fn next_cache_version(&self) -> u64 {
        self.next_cache_version.fetch_add(1, Ordering::Relaxed) + 1
    }
}

#[cfg(test)]
mod witness_tests {
    use super::*;

    fn entry(version: u64, n_tokens: usize) -> CacheEntry {
        let now = Instant::now();
        CacheEntry {
            cache: None,
            polar: None,
            polar_chat: false,
            tokens: vec![0; n_tokens],
            version,
            created_at: now,
            last_used: now,
        }
    }

    fn err_type(e: &(StatusCode, Json<serde_json::Value>)) -> (StatusCode, String) {
        (e.0, e.1["error"]["type"].as_str().unwrap_or("").to_string())
    }

    #[test]
    fn relookup_accepts_an_unchanged_entry() {
        let mut pool = CachePool::new();
        pool.insert("a".into(), entry(7, 10));
        let w = pool["a"].witness();
        assert!(relookup(&pool, "a", w).is_ok());
        assert!(relookup_mut(&mut pool, "a", w).is_ok());
    }

    #[test]
    fn relookup_404s_when_the_entry_was_deleted() {
        let mut pool = CachePool::new();
        pool.insert("a".into(), entry(7, 10));
        let w = pool["a"].witness();
        pool.remove("a");
        let e = relookup(&pool, "a", w).err().unwrap();
        assert_eq!(err_type(&e), (StatusCode::NOT_FOUND, "cache_not_found".into()));
        let e = relookup_mut(&mut pool, "a", w).err().unwrap();
        assert_eq!(err_type(&e), (StatusCode::NOT_FOUND, "cache_not_found".into()));
    }

    #[test]
    fn relookup_409s_when_the_entry_was_replaced_or_mutated() {
        let mut pool = CachePool::new();
        pool.insert("a".into(), entry(7, 10));
        let w = pool["a"].witness();
        // Same-id reload: different version, same length.
        pool.insert("a".into(), entry(8, 10));
        let e = relookup(&pool, "a", w).err().unwrap();
        assert_eq!(err_type(&e), (StatusCode::CONFLICT, "cache_changed".into()));
        // Append that forgot to bump the version: same version, longer.
        pool.insert("a".into(), entry(7, 11));
        let e = relookup_mut(&mut pool, "a", w).err().unwrap();
        assert_eq!(err_type(&e), (StatusCode::CONFLICT, "cache_changed".into()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gpu_gate_admits_one_at_a_time_and_counts_waiters() {
        let gate = Arc::new(GpuGate::new());
        let first = gate.admit().await;
        assert_eq!(gate.waiting(), 0);

        let g2 = gate.clone();
        let second = tokio::spawn(async move {
            let _p = g2.admit().await;
            g2.waiting()
        });
        // Give the second task time to park on the semaphore.
        for _ in 0..50 {
            if gate.waiting() == 1 { break; }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(gate.waiting(), 1, "second admit should be queued");
        assert!(!second.is_finished(), "second admit ran while the first permit was held");

        drop(first);
        let waiting_seen_inside = tokio::time::timeout(
            std::time::Duration::from_secs(2), second,
        ).await.expect("second admit never completed").unwrap();
        assert_eq!(waiting_seen_inside, 0);
        assert_eq!(gate.waiting(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gpu_gate_waiting_decrements_when_waiter_is_cancelled() {
        let gate = Arc::new(GpuGate::new());
        let first = gate.admit().await;

        let g2 = gate.clone();
        let res = tokio::time::timeout(
            std::time::Duration::from_millis(30),
            g2.admit(),
        ).await;
        assert!(res.is_err(), "queued admit should time out while permit is held");
        assert_eq!(gate.waiting(), 0, "waiting gauge must not leak on cancel/timeout");
        drop(first);
    }

    #[test]
    fn lockstep_holds_vacuously_without_resident_caches() {
        // cache: None, polar: None is the only shape constructible without a
        // GPU; the invariant is vacuous there. The populated shapes are
        // covered end-to-end (e2e_lockstep.py).
        assert!(entry(1, 10).check_lockstep().is_ok());
    }

    #[test]
    fn a_refreshed_witness_tracks_the_callers_own_mutation() {
        let mut pool = CachePool::new();
        pool.insert("a".into(), entry(1, 10));
        let mut w = pool["a"].witness();
        {
            let e = relookup_mut(&mut pool, "a", w).unwrap();
            e.tokens.push(0);
            e.version = 2;
            w = e.witness();
        }
        assert!(relookup(&pool, "a", w).is_ok());
    }

    #[test]
    fn rollback_to_tokens_restores_lockstep() {
        let Some(gpu) = cortex::compute::wgpu_backend::GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);
        let mut f32_kv = GpuKvCache::new(gpu.clone(), 2, 2, 8, 16);
        let mut polar_kv = cortex::layers::gpu_polar_kv_cache::GpuPolarKvCache::new(gpu, 2, 2, 8, 16, 42);
        f32_kv.advance(10);
        polar_kv.set_len(10);
        let mut e = entry(1, 6);
        e.cache = Some(f32_kv);
        e.polar = Some(polar_kv);
        assert!(e.check_lockstep().is_err(), "advanced caches must fail lockstep before rollback");
        e.rollback_to_tokens();
        assert_eq!(e.check_lockstep(), Ok(()));
    }

    #[test]
    fn prefix_cache_cli_resolution_and_session_header_validation() {
        assert_eq!(resolve_prefix_cache_config(false, None), Ok((false, 1)));
        assert_eq!(
            resolve_prefix_cache_config(true, None),
            Ok((true, DEFAULT_PREFIX_CACHE_SLOTS)),
        );
        assert_eq!(resolve_prefix_cache_config(false, Some(6)), Ok((true, 6)));
        assert_eq!(resolve_prefix_cache_config(true, Some(1)), Ok((true, 1)));
        assert!(resolve_prefix_cache_config(true, Some(0)).is_err());
        assert!(resolve_prefix_cache_config(false, Some(MAX_PREFIX_CACHE_SLOTS + 1)).is_err());

        let mut h = axum::http::HeaderMap::new();
        assert_eq!(parse_session_id(&h).unwrap(), None);

        h.insert(
            SESSION_ID_HEADER,
            axum::http::HeaderValue::from_static("ug-550e8400-e29b-41d4-a716-446655440000"),
        );
        assert_eq!(
            parse_session_id(&h).unwrap().as_deref(),
            Some("ug-550e8400-e29b-41d4-a716-446655440000"),
        );

        for bad in ["", "   ", "has space", "bad/slash", "bad:colon"] {
            h.insert(
                SESSION_ID_HEADER,
                axum::http::HeaderValue::from_str(bad).unwrap(),
            );
            assert_eq!(parse_session_id(&h).unwrap_err().0, StatusCode::BAD_REQUEST, "{bad:?}");
        }
        let too_long = "a".repeat(129);
        h.insert(
            SESSION_ID_HEADER,
            axum::http::HeaderValue::from_str(&too_long).unwrap(),
        );
        assert_eq!(parse_session_id(&h).unwrap_err().0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn multi_session_slot_selection_protects_named_agents_from_utility_bursts() {
        fn meta(sid: Option<&str>, tokens: &[u32], seq: u64) -> PrefixSlotMeta {
            PrefixSlotMeta {
                session_id: sid.map(str::to_owned),
                tokens: tokens.to_vec(),
                last_used_seq: seq,
            }
        }

        // Disabled mode ("No content kept"): never grows past 1 slot and
        // always clears slot 0 in place.
        assert_eq!(
            choose_prefix_slot(&[], 4, false, Some("ug-1"), &[1, 2, 3], true),
            SlotChoice::AllocateNew,
        );
        assert_eq!(
            choose_prefix_slot(&[meta(Some("ug-1"), &[1, 2], 1)], 4, false, Some("ug-1"), &[1, 2, 3], true),
            SlotChoice::Evict(0),
        );

        // 3 active uni-graph agents (ug-1, ug-2, ug-3) + 1 anonymous slot in a
        // 4-slot pool:
        let slots = vec![
            meta(Some("ug-1"), &[10, 11, 100, 101, 102], 1),
            meta(Some("ug-2"), &[10, 11, 200, 201, 202], 2),
            meta(Some("ug-3"), &[10, 11, 300, 301, 302], 3),
            meta(None, &[99, 98, 97], 4),
        ];

        // Each named agent hits its own slot regardless of recency order.
        assert_eq!(
            choose_prefix_slot(&slots, 4, true, Some("ug-1"), &[10, 11, 100, 101, 102, 103], true),
            SlotChoice::Reuse(0),
        );
        assert_eq!(
            choose_prefix_slot(&slots, 4, true, Some("ug-2"), &[10, 11, 200, 201, 202, 203], true),
            SlotChoice::Reuse(1),
        );

        // An anonymous single-shot utility call sharing `[10, 11]` (e.g.
        // `<|im_start|>system`) MUST NOT hijack/truncate `ug-1`..`ug-3`, AND
        // MUST recycle the anonymous slot (index 3) even though `ug-1` has an
        // older timestamp!
        assert_eq!(
            choose_prefix_slot(&slots, 4, true, None, &[10, 11, 999, 888], true),
            SlotChoice::Evict(3),
        );

        // When a 4th named agent `ug-4` arrives, it ALSO evicts the anonymous
        // slot (index 3) before touching `ug-1`..`ug-3`.
        assert_eq!(
            choose_prefix_slot(&slots, 4, true, Some("ug-4"), &[10, 11, 400], true),
            SlotChoice::Evict(3),
        );

        // Once all 4 slots hold named agents, a 5th named agent evicts the
        // least-recently-used named agent (`ug-1` at index 0, seq=1).
        let all_named = vec![
            meta(Some("ug-1"), &[1, 2], 1),
            meta(Some("ug-2"), &[1, 3], 5),
            meta(Some("ug-3"), &[1, 4], 3),
            meta(Some("ug-4"), &[1, 5], 4),
        ];
        assert_eq!(
            choose_prefix_slot(&all_named, 4, true, Some("ug-5"), &[1, 6], true),
            SlotChoice::Evict(0),
        );

        // Headerless OpenAI clients (all slots anonymous) get longest-prefix
        // matching across all N slots, breaking ties by recency.
        let anon_pool = vec![
            meta(None, &[1, 2, 3], 10),
            meta(None, &[1, 2, 3, 4, 5], 2),
            meta(None, &[1, 2, 3, 4, 5], 8),
        ];
        assert_eq!(
            choose_prefix_slot(&anon_pool, 4, true, None, &[1, 2, 3, 4, 5, 6], true),
            SlotChoice::Reuse(2),
        );
    }

    #[test]
    fn ram_tier_cli_settings_and_byte_lru_eviction() {
        // Off by default ("No content kept"): both VRAM reuse and RAM parking off.
        let off = resolve_prefix_cache_settings(false, None, None, None).unwrap();
        assert!(!off.enabled);
        assert_eq!(off.vram_slots, 1);
        assert_eq!(off.ram_slots, 0);
        assert_eq!(off.ram_bytes, 0);

        // `--prefix-cache` enables both tiers with defaults (4 VRAM, 16 RAM, 4096 MiB).
        let on = resolve_prefix_cache_settings(true, None, None, None).unwrap();
        assert!(on.enabled);
        assert_eq!(on.vram_slots, DEFAULT_PREFIX_CACHE_SLOTS);
        assert_eq!(on.ram_slots, DEFAULT_PREFIX_CACHE_RAM_SLOTS);
        assert_eq!(on.ram_bytes, DEFAULT_PREFIX_CACHE_RAM_MB * 1024 * 1024);

        // Passing `--prefix-cache-ram-slots` or `--prefix-cache-ram-mb` > 0 implies `--prefix-cache`.
        let ram_only_flag = resolve_prefix_cache_settings(false, Some(1), Some(12), Some(2048)).unwrap();
        assert!(ram_only_flag.enabled);
        assert_eq!(ram_only_flag.vram_slots, 1);
        assert_eq!(ram_only_flag.ram_slots, 12);
        assert_eq!(ram_only_flag.ram_bytes, 2048 * 1024 * 1024);

        // Passing 0 for either RAM limit disables RAM parking while keeping VRAM slots.
        let vram_only = resolve_prefix_cache_settings(true, Some(2), Some(0), Some(1024)).unwrap();
        assert!(vram_only.enabled);
        assert_eq!(vram_only.vram_slots, 2);
        assert_eq!(vram_only.ram_slots, 0);
        assert_eq!(vram_only.ram_bytes, 0);

        assert!(resolve_prefix_cache_settings(true, None, Some(MAX_PREFIX_CACHE_RAM_SLOTS + 1), None).is_err());
        assert!(resolve_prefix_cache_settings(true, None, None, Some(MAX_PREFIX_CACHE_RAM_MB + 1)).is_err());

        // Pure CPU LRU + byte-cap eviction check on `StatelessKvPool::upsert_parked_session`.
        // Shape: 2 layers, 2 kv_heads, head_dim 8 -> bytes_per_token = 32 -> kv_bytes/tok = 128, + 4 B token id = 132 B/tok.
        let mk_parked = |len: usize, seq: u64| ParkedKvSession {
            tokens: (0..len as u32).collect(),
            data: cortex::layers::gpu_kv_cache::ParkedKvData::synthetic(2, 2, 8, len),
            last_used_seq: seq,
        };

        let mut pool = StatelessKvPool::new();
        let one_size = mk_parked(10, 1).ram_bytes(); // 1,320 bytes
        let cap_bytes = one_size * 2 + 50; // room for at most 2 sessions of 10 tokens

        assert!(pool.upsert_parked_session("ug-1".into(), mk_parked(10, 10), 8, cap_bytes));
        assert!(pool.upsert_parked_session("ug-2".into(), mk_parked(10, 5), 8, cap_bytes));
        assert_eq!(pool.parked.len(), 2);

        // Inserting ug-3 exceeds `cap_bytes` -> evicts least-recently-used `ug-2` (seq=5), keeping `ug-1` (seq=10).
        assert!(pool.upsert_parked_session("ug-3".into(), mk_parked(10, 20), 8, cap_bytes));
        assert_eq!(pool.parked.len(), 2);
        assert!(pool.parked.contains_key("ug-1"));
        assert!(!pool.parked.contains_key("ug-2"));
        assert!(pool.parked.contains_key("ug-3"));

        // An oversized single session (> cap_bytes) is refused WITHOUT evicting existing parked sessions.
        assert!(!pool.upsert_parked_session("ug-huge".into(), mk_parked(100, 99), 8, cap_bytes));
        assert!(pool.parked.contains_key("ug-1"));
        assert!(pool.parked.contains_key("ug-3"));
    }

    #[test]
    fn single_vram_slot_parks_and_restores_interleaved_sessions_bit_exactly() {
        use cortex::layers::attention::MultiHeadAttention;
        use cortex::layers::ffn::FeedForward;
        use cortex::layers::gpu_floatlinear::GpuFloatLinear;
        use cortex::layers::model::{OutputProjection, TransformerModel};
        use cortex::layers::rmsnorm::RmsNorm;
        use cortex::layers::rope::RoPELayout;
        use cortex::layers::swiglu::SwiGLU;
        use cortex::layers::transformer::TransformerBlock;
        use cortex::tensor::FloatTensor;

        let Some(gpu) = cortex::compute::wgpu_backend::GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        // Build a deterministic 2-layer GPU-resident GQA transformer so real
        // K/V projections and attention run across VRAM <-> System RAM swaps.
        let vocab = 32usize;
        let embed = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 4usize;
        let kv_dim = n_kv_heads * head_dim;
        let inter = 32usize;
        let max_seq = 32usize;

        let mk_tensor = |out_d: usize, in_d: usize, salt: usize| -> FloatTensor {
            let mut w = vec![0.0f32; out_d * in_d];
            for r in 0..out_d {
                for c in 0..in_d {
                    let v = (((r * 17 + c * 31 + salt * 13) % 29) as f32 - 14.0) * 0.03;
                    w[r * in_d + c] = v;
                }
            }
            FloatTensor::new(w, vec![out_d, in_d])
        };
        let mk_weights = |out_d: usize, in_d: usize, salt: usize| -> Box<dyn cortex::layers::linear::LinearLayer> {
            Box::new(GpuFloatLinear::try_from_float_tensor(gpu.clone(), mk_tensor(out_d, in_d, salt)).unwrap())
        };
        let mk_block = |layer_idx: usize| -> TransformerBlock {
            let s = layer_idx * 100;
            let attn = MultiHeadAttention::with_rope_layout(
                mk_weights(embed, embed, s + 1),
                mk_weights(kv_dim, embed, s + 2),
                mk_weights(kv_dim, embed, s + 3),
                mk_weights(embed, embed, s + 4),
                n_heads,
                n_kv_heads,
                head_dim,
                10_000.0,
                RoPELayout::Halved,
            );
            let ffn: Box<dyn FeedForward> = Box::new(SwiGLU::new(
                mk_weights(inter, embed, s + 5),
                mk_weights(inter, embed, s + 6),
                mk_weights(embed, inter, s + 7),
            ));
            TransformerBlock::new(
                RmsNorm::new(vec![1.0; embed], 1e-5),
                attn,
                RmsNorm::new(vec![1.0; embed], 1e-5),
                ffn,
            )
        };

        let cpu_model = TransformerModel::new(
            mk_tensor(vocab, embed, 777),
            vec![mk_block(0), mk_block(1)],
            RmsNorm::new(vec![1.0; embed], 1e-5),
            OutputProjection::Float(mk_tensor(vocab, embed, 999)),
        );
        let engine = GpuEngine::try_with_max_seq(cpu_model, gpu, max_seq).unwrap();

        // Reference: run Session A's full 7-token trajectory `[1, 2, 3, 4, 5, 6, 7]`
        // uninterrupted in a dedicated VRAM KV cache.
        let seq_a_q1 = [1u32, 2, 3, 4, 5, 6];
        let seq_a_q2 = [1u32, 2, 3, 4, 5, 6, 7];
        let seq_b_q1 = [1u32, 2, 11, 12, 13];
        let seq_b_q2 = [1u32, 2, 11, 12, 13, 14];

        let ref_logits_a = {
            let mut ref_kv = engine.try_create_gpu_kv_cache(max_seq).unwrap();
            engine.forward_full_gpu_with_cache_inject_advance_only(&seq_a_q2[..6], &mut ref_kv, &[]);
            engine.forward_full_gpu_with_cache(&seq_a_q2[6..], &mut ref_kv)
        };
        let ref_logits_b = {
            let mut ref_kv = engine.try_create_gpu_kv_cache(max_seq).unwrap();
            engine.forward_full_gpu_with_cache_inject_advance_only(&seq_b_q2[..5], &mut ref_kv, &[]);
            engine.forward_full_gpu_with_cache(&seq_b_q2[5..], &mut ref_kv)
        };

        // Two-tier pool with ONLY 1 VRAM SLOT (`vram_slots = 1`) + 4 System-RAM slots!
        let pool = std::sync::Mutex::new(StatelessKvPool::new());
        let settings = PrefixCacheSettings {
            enabled: true,
            vram_slots: 1,
            ram_slots: 4,
            ram_bytes: 16 * 1024 * 1024,
        };

        // 1. Session A Quantum 1 runs in the single VRAM slot (`[1..=6]` cached).
        {
            let mut slot = StatelessKvPool::checkout_slot_with(
                &pool, max_seq, settings, Some("ug-a"), &seq_a_q1, true,
                || engine.try_create_gpu_kv_cache(max_seq),
            ).unwrap();
            assert!(slot.meta.tokens.is_empty());
            engine.forward_full_gpu_with_cache_inject_advance_only(&seq_a_q1, &mut slot.cache, &[]);
            slot.meta.tokens.extend_from_slice(&seq_a_q1);
            pool.lock().unwrap().return_slot(slot, true);
        }

        // 2. Session B Quantum 1 arrives -> evicts Session A from the 1 VRAM slot
        // into System RAM and runs `[1, 2, 11, 12, 13]`.
        {
            let mut slot = StatelessKvPool::checkout_slot_with(
                &pool, max_seq, settings, Some("ug-b"), &seq_b_q1, true,
                || engine.try_create_gpu_kv_cache(max_seq),
            ).unwrap();
            assert_eq!(pool.lock().unwrap().parked.get("ug-a").map(|p| p.tokens.as_slice()), Some(&seq_a_q1[..]));
            assert!(slot.meta.tokens.is_empty());
            engine.forward_full_gpu_with_cache_inject_advance_only(&seq_b_q1, &mut slot.cache, &[]);
            slot.meta.tokens.extend_from_slice(&seq_b_q1);
            pool.lock().unwrap().return_slot(slot, true);
        }

        // 3. Anonymous utility call arrives (`session_id = None`) -> evicts
        // Session B into System RAM, and does NOT pollute System RAM when later evicted.
        {
            let anon_prompt = [20u32, 21, 22];
            let mut slot = StatelessKvPool::checkout_slot_with(
                &pool, max_seq, settings, None, &anon_prompt, true,
                || engine.try_create_gpu_kv_cache(max_seq),
            ).unwrap();
            assert_eq!(pool.lock().unwrap().parked.len(), 2, "both ug-a and ug-b parked in RAM");
            engine.forward_full_gpu_with_cache_inject_advance_only(&anon_prompt, &mut slot.cache, &[]);
            slot.meta.tokens.extend_from_slice(&anon_prompt);
            pool.lock().unwrap().return_slot(slot, true);
        }

        // 4. Session A Quantum 2 (`continue_final_message` shape: `[1..=6, 7]`):
        // restores all 6 cached tokens from System RAM into the single VRAM slot
        // (0 prefill tokens!) and produces bit-identical logits on token 7!
        {
            let mut slot = StatelessKvPool::checkout_slot_with(
                &pool, max_seq, settings, Some("ug-a"), &seq_a_q2, true,
                || engine.try_create_gpu_kv_cache(max_seq),
            ).unwrap();
            assert_eq!(slot.meta.tokens, &seq_a_q1[..], "all 6 prefix tokens restored from host RAM");
            assert_eq!(slot.cache.seq_len(), 6);
            let logits_a = engine.forward_full_gpu_with_cache(&seq_a_q2[6..], &mut slot.cache);
            slot.meta.tokens.push(seq_a_q2[6]);
            assert_eq!(logits_a, ref_logits_a, "VRAM -> RAM -> VRAM logits must be bit-identical");
            pool.lock().unwrap().return_slot(slot, true);
        }

        // 5. Session B Quantum 2 (`[1, 2, 11, 12, 13, 14]`): incrementally
        // delta-parks Session A's 1 new token (`6 -> 7`) onto its RAM base and
        // restores Session B's 5 tokens bit-for-bit!
        {
            let mut slot = StatelessKvPool::checkout_slot_with(
                &pool, max_seq, settings, Some("ug-b"), &seq_b_q2, true,
                || engine.try_create_gpu_kv_cache(max_seq),
            ).unwrap();
            assert_eq!(
                pool.lock().unwrap().parked.get("ug-a").map(|p| p.tokens.as_slice()),
                Some(&seq_a_q2[..]),
                "Session A's 1-token delta must be appended in host RAM",
            );
            assert_eq!(slot.meta.tokens, &seq_b_q1[..]);
            assert_eq!(slot.cache.seq_len(), 5);
            let logits_b = engine.forward_full_gpu_with_cache(&seq_b_q2[5..], &mut slot.cache);
            slot.meta.tokens.push(seq_b_q2[5]);
            assert_eq!(logits_b, ref_logits_b, "Session B restored logits must be bit-identical");
            pool.lock().unwrap().return_slot(slot, true);
        }
        assert_eq!(pool.lock().unwrap().slots.len(), 1, "pool never exceeded 1 VRAM slot");
    }
}

