//! cortex-server — OpenAI-compatible HTTP inference server.
//!
//! Loads a GGUF model and serves the OpenAI `/v1/chat/completions` wire format
//! so that any OpenAI-protocol client (AgentOS, curl, etc.) can use cortex
//! as a drop-in inference backend.
//!
//! ```text
//! POST /v1/chat/completions   — chat completion (text + tool calls)
//! GET  /v1/models             — list loaded model
//! GET  /health                — readiness probe
//! ```
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use clap::Parser;
use tokio::sync::Mutex;
use tracing::info;


mod metrics;
mod api;
mod cache;
mod chat;
mod shims;
mod state;
mod security;
mod probe;
/// The cortex API (the stable HTTP contract): see http_api.rs.
mod http_api;

use self::api::*;
use self::cache::*;
use self::chat::*;
use self::shims::*;
use self::state::*;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "cortex-server", about = "OpenAI-compatible cortex inference server")]
struct Cli {
    /// Path to the GGUF model file (required unless `--probe-json` is used).
    #[arg(long, short, required_unless_present = "probe_json")]
    model: Option<String>,

    /// Probe GPU adapter(s) (and optional `--probe-models-dir` / `--model` GGUF
    /// headers), print a single JSON capability + fit report to stdout, and
    /// exit immediately without starting the HTTP server or loading weights.
    #[arg(long)]
    probe_json: bool,

    /// Optional folder of `.gguf` files to inspect alongside `--probe-json`
    /// (header-only scan in milliseconds; reports `green` / `amber` / `red`
    /// VRAM fit per model).
    #[arg(long)]
    probe_models_dir: Option<String>,

    /// Port to listen on.
    #[arg(long, short, default_value = "8080")]
    port: u16,

    /// Bind address. Default loopback only. Any other address needs TLS
    /// and a bearer key (or --behind-proxy).
    #[arg(long, default_value = "127.0.0.1")]
    bind: String,

    /// File holding the bearer key. When set, every endpoint requires
    /// `Authorization: Bearer <key>` (401 otherwise). At least 16
    /// characters; surrounding whitespace is ignored.
    #[arg(long)]
    api_key_file: Option<String>,

    /// TLS certificate chain (PEM). With --tls-key, the server speaks HTTPS.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<String>,

    /// TLS private key (PEM) for --tls-cert.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<String>,

    /// A proxy in front terminates TLS and checks auth (the Docker deploy's
    /// Caddy), so a non-loopback bind without them is allowed.
    #[arg(long)]
    behind_proxy: bool,

    /// Reuse stateless requests' prompt K/V across turns (faster multi-turn
    /// agent loops). Off by default: with it on, prompts stay in GPU memory
    /// across turns (up to `--prefix-cache-slots`), and response timing can
    /// hint whether another client sent the same prefix. For single-tenant
    /// servers.
    #[arg(long)]
    prefix_cache: bool,

    /// Number of warm stateless KV prefix-cache slots in GPU VRAM (1..=64;
    /// default 4 when `--prefix-cache` is set). Keyed by `x-graph-session-id`
    /// with longest-prefix LRU fallback. Passing this flag implies
    /// `--prefix-cache`.
    #[arg(long)]
    prefix_cache_slots: Option<usize>,

    /// Maximum idle named (`x-graph-session-id`) sessions parked in System RAM
    /// when evicted from VRAM (0..=256; default 16 when `--prefix-cache` is
    /// set; 0 disables System RAM parking). Passing > 0 implies `--prefix-cache`.
    #[arg(long)]
    prefix_cache_ram_slots: Option<usize>,

    /// Maximum System RAM in MiB used to park evicted `x-graph-session-id` KV
    /// caches (0..=262144; default 4096 MiB when `--prefix-cache` is set; 0
    /// disables System RAM parking). Passing > 0 implies `--prefix-cache`.
    #[arg(long)]
    prefix_cache_ram_mb: Option<usize>,

    /// Maximum sequence length for KV cache.
    #[arg(long, default_value = "4096")]
    max_seq_len: usize,

    /// Maximum number of resident cache shards. A cache/load beyond this
    /// returns 507 unless it replaces an existing id. Bounds the VRAM the
    /// cache pool can consume (each shard reserves a full max-seq-len cache).
    #[arg(long, default_value = "32")]
    max_cache_shards: usize,

    /// Enable cache endpoints (/v1/cache/*) and cache_shards support on
    /// /v1/chat/completions. Use this for the librarian deployment.
    /// When disabled (default), the server is a stateless generation
    /// endpoint only — appropriate for the 32B Bob deployment.
    #[arg(long)]
    enable_cache: bool,

    /// Enable retrieval mode (mode: "retrieve" on /v1/chat/completions).
    /// Implies --enable-cache since retrieval operates over cached shards.
    #[arg(long)]
    enable_retrieve: bool,

    /// Enable PolarQuant-compressed KV cache for retrieval. When set,
    /// every shard built via /v1/cache/load is compressed to polar
    /// format on the GPU after the f32 prefill. Single-shard
    /// /v1/retrieve queries then run against the polar cache via
    /// `forward_full_gpu_polar_traced`. Multi-shard composition and
    /// chat-mode generation continue to use the f32 cache for now.
    /// Trades polar quantization noise (per-row cosine ~0.95+ at
    /// realistic head_dim) for ~7x KV VRAM reduction.
    #[arg(long)]
    enable_polar_cache: bool,

    /// Number of QJL (Quantized Johnson-Lindenstrauss) projections for
    /// K-residual correction when a shard is loaded with `qjl: true`.
    /// 32 is the standard tradeoff (matches CPU default); brings polar
    /// attention output cosine from ~0.84 to ~0.95 vs f32 at ~32 KB
    /// extra per layer at Qwen 3B / max_seq=4096. Max 32 in current
    /// shader (single u32 sign word per entry).
    #[arg(long, default_value_t = 32)]
    qjl_projections: usize,

    /// Seed base for per-layer QJL projection matrices. Layer i uses
    /// `qjl_seed + i`. Kept separate from `--polar-rotation-seed`
    /// because rotation matrices are square orthonormal and QJL
    /// projections are rectangular Gaussian-normalized.
    #[arg(long, default_value_t = 0xDEADBEEFCAFEF00Du64)]
    qjl_seed: u64,

    /// Enable shim registry endpoints (PUT/GET/DELETE /v1/shims/{id},
    /// GET /v1/shims/, POST /v1/shims/infer). Shims are small ONNX
    /// modules used as classifiers / gates / steers per the v1 shim API
    /// (project_cortex_v1_shim_api.md). When disabled, the routes are
    /// not mounted (404).
    #[arg(long)]
    enable_shims: bool,

    /// Arm the review #24 e2e hooks: with `CORTEX_TEST_PANIC_AFTER_TOKENS=N`
    /// in the environment every generation panics on purpose once N tokens
    /// exist. Off by default; nothing a client sends can arm it. Never for
    /// a production deployment.
    #[arg(long)]
    enable_test_hooks: bool,
}























// ---------------------------------------------------------------------------
// OpenAI wire types
// ---------------------------------------------------------------------------
















// ---------------------------------------------------------------------------
// Cache endpoint wire types
// ---------------------------------------------------------------------------





// ---------------------------------------------------------------------------
// Chat template — converts messages[] to a token sequence
// ---------------------------------------------------------------------------




// ---------------------------------------------------------------------------
// Retrieval response types
// ---------------------------------------------------------------------------






// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------





// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------







// Suppress unused-import warning for Stream when only used via concrete types.
#[allow(dead_code)]
fn _stream_marker(_: impl Stream) {}




// ---------------------------------------------------------------------------
// Tokenize endpoint
// ---------------------------------------------------------------------------



/// POST /v1/tokenize — convert text to token IDs using the loaded model's tokenizer.
///
/// This ensures memex and cortex use the same tokenizer, so token IDs from
/// memex's ingestion pipeline match what cortex's cache endpoints expect.
async fn tokenize(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, (StatusCode, Json<serde_json::Value>)> {
    // Review #10: cap the text before encoding, and encode off the reactor
    // thread — a large tokenize used to stall every other request.
    crate::chat::check_input_bytes(req.text.len(), state.max_seq_len)?;
    let add_bos = req.add_bos.unwrap_or(state.tokenizer.add_bos_default());
    let tokens = tokio::task::block_in_place(|| state.tokenizer.encode(&req.text, add_bos));
    let count = tokens.len();
    Ok(Json(TokenizeResponse { tokens, count }))
}



/// GET /chat: a small built-in chat page for trying the loaded model in a
/// browser. Same origin as the API (no CORS), uses only the public
/// `/v1/models` and streaming `/v1/chat/completions`, and shows tokens/s
/// and time to first token per reply.
async fn chat_ui() -> axum::response::Html<&'static str> {
    axum::response::Html(include_str!("chat_ui.html"))
}

/// POST /v1/detokenize — convert token IDs back to text.
///
/// Useful for resolving retrieval hits — given a hit at (offset, length),
/// the caller can pull tokens[offset-k .. offset+length+k] from the original
/// shard token list and POST them here to get a human-readable context window.
async fn detokenize(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<DetokenizeResponse>, (axum::http::StatusCode, Json<serde_json::Value>)> {
    // Bound token count before decoding and decode off the Tokio worker thread.
    let max_tokens = state.max_seq_len.saturating_mul(4).max(4096);
    if req.tokens.len() > max_tokens {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "type": "input_too_long",
                    "message": format!("detokenize received {} tokens, exceeding limit {}", req.tokens.len(), max_tokens),
                }
            })),
        ));
    }
    // Review #11: an out-of-range id indexed the tokenizer tables directly.
    crate::chat::check_token_ids(&req.tokens, state.engine.vocab_size())?;
    let text = tokio::task::block_in_place(|| state.tokenizer.decode(&req.tokens));
    Ok(Json(DetokenizeResponse { text }))
}

// ---------------------------------------------------------------------------
// Other handlers
// ---------------------------------------------------------------------------

async fn list_models(
    State(state): State<Arc<ServerState>>,
) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        data: vec![ModelEntry {
            id: state.model_name.clone(),
            object: "model".to_string(),
            created: 0,
            owned_by: "cortex".to_string(),
            context_length: state.max_seq_len,
            trained_context_length: state.config.context_length,
            weights_file: state.weights_file.clone(),
            weights_sha256: state.weights_sha256.clone(),
        }],
    })
}

async fn capabilities(
    State(state): State<Arc<ServerState>>,
) -> Json<CapabilitiesResponse> {
    Json(CapabilitiesResponse {
        engine: "cortex",
        version: CORTEX_API_VERSION,
        formats: vec!["gguf"],
        architectures: SUPPORTED_ARCHITECTURES.to_vec(),
        quantizations: SUPPORTED_QUANTIZATIONS.to_vec(),
        features: EngineFeatures {
            streaming: true,
            tools: true,
            response_format: true,
            tokenize: true,
            prefix_cache: state.prefix_cache,
            ram_parking: state.prefix_cache
                && state.prefix_cache_ram_slots > 0
                && state.prefix_cache_ram_bytes > 0,
            time_slice: true,
        },
    })
}

/// Prometheus text-format metrics. Served at `GET /metrics`.
/// Pulls counters/histograms from `state.metrics`. New metrics belong
/// in `metrics.rs` — see the module doc for the no-phantom rule.
async fn metrics_endpoint(
    State(state): State<Arc<ServerState>>,
) -> axum::response::Response {
    let body = state.metrics.render_prometheus();
    axum::response::Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        .body(body.into())
        .expect("static response builder cannot fail")
}

async fn health(
    State(state): State<Arc<ServerState>>,
) -> (StatusCode, Json<HealthResponse>) {
    // A lost GPU device (e.g. a Windows TDR reset) never recovers: every
    // generation fails until restart. Say so, with HTTP 503, so supervisors
    // and the chat page see it instead of a cheerful "ready".
    let lost = state.engine.gpu().device_lost.lock().ok().and_then(|g| g.clone());
    // Use try_lock so /health stays responsive even when cache_append /
    // cache_load are holding the pool mutex during a long forward pass.
    // Reporting "(busy)" is much better than letting health probes hang
    // — orchestrators (memex, AgentOS) need timely liveness signals.
    let (pool_size, total_tokens) = match state.cache_pool.try_lock() {
        Ok(pool) => (
            pool.len(),
            pool.values().map(|e| {
                // Polar-only shards report seq_len from polar; f32 shards from cache.
                e.cache.as_ref().map(|c| c.seq_len())
                    .or_else(|| e.polar.as_ref().map(|p| p.seq_len()))
                    .unwrap_or(0)
            }).sum(),
        ),
        Err(_) => (0, 0), // pool busy; report zeros rather than hang
    };
    let code = if lost.is_some() { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK };
    (code, Json(HealthResponse {
        status: if lost.is_some() { "device_lost" } else { "ready" }.to_string(),
        error: lost,
        model: state.model_name.clone(),
        uptime_secs: state.start_time.elapsed().as_secs(),
        memory: HealthMemory {
            cache_pool_size: pool_size,
            cache_pool_total_tokens: total_tokens,
            max_seq_len: state.max_seq_len,
        },
    }))
}


// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if cli.probe_json {
        return crate::probe::run_probe_json(
            cli.model.as_deref(),
            cli.probe_models_dir.as_deref(),
        );
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    // Review #24: every panic — worker, blocking or generation thread — is
    // logged through tracing with its location before it unwinds, so a
    // generation that dies is in the server log even when the HTTP layer
    // turns it into a structured error. `RUST_BACKTRACE=1` adds the trace.
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_default();
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".to_string());
        tracing::error!(
            thread = thread.name().unwrap_or("?"),
            location = %location,
            backtrace = %std::backtrace::Backtrace::capture(),
            "panicked: {payload}",
        );
    }));

    // Who may call, and over what (security.rs). Checked before the model
    // loads, so a misconfigured server fails in a second, not a minute.
    let api_key = cli.api_key_file.as_deref().map(crate::security::load_api_key).transpose()?;
    crate::security::check_exposure(&cli.bind, cli.tls_cert.is_some(), api_key.is_some(), cli.behind_proxy)?;
    let prefix_cfg = crate::state::resolve_prefix_cache_settings(
        cli.prefix_cache,
        cli.prefix_cache_slots,
        cli.prefix_cache_ram_slots,
        cli.prefix_cache_ram_mb,
    )?;

    if cli.enable_test_hooks {
        if let Some(n) = std::env::var("CORTEX_TEST_PANIC_AFTER_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            tracing::warn!(
                panic_after_tokens = n,
                "TEST HOOK ARMED: generations panic on purpose (review #24 e2e); never in production",
            );
            crate::chat::install_test_hooks(n);
        }
    }

    let model_path = cli
        .model
        .as_deref()
        .ok_or("--model <PATH> is required when not running --probe-json")?;
    info!(model = %model_path, "loading model");
    let loaded = cortex::load_model(model_path)?;
    let hash_started = Instant::now();
    let weights_sha256 = crate::api::file_sha256(std::path::Path::new(model_path))?;
    let weights_file = std::path::Path::new(model_path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    info!(
        sha256 = %weights_sha256,
        seconds = hash_started.elapsed().as_secs_f32(),
        "weights file hashed",
    );

    let model_name = loaded
        .config
        .model_name
        .clone()
        .unwrap_or_else(|| "cortex-model".to_string());

    // --enable-retrieve implies --enable-cache
    let cache_enabled = cli.enable_cache || cli.enable_retrieve;
    let retrieve_enabled = cli.enable_retrieve;

    // Wrap the loaded model in a GpuEngine. Reuses the GpuDevice the loader
    // built (the layers' resident weights are tied to it — building a second
    // device produces cross-device buffer-binding errors, see #16).
    let gpu = loaded.gpu.clone()
        .ok_or_else(|| std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "cortex-server requires a discrete GPU; none detected",
        ))?;
    let engine = cortex::layers::gpu_engine::GpuEngine::try_with_max_seq(
        loaded.model, gpu, cli.max_seq_len,
    )?;

    // Polar caching only meaningful when retrieval is enabled. Refuse the
    // confusing combination at startup rather than silently ignoring.
    if cli.enable_polar_cache && !retrieve_enabled {
        return Err("--enable-polar-cache requires --enable-retrieve".into());
    }
    let polar_cache_enabled = cli.enable_polar_cache;
    // Fixed deterministic seed base for this server's polar caches. All
    // shards loaded by this process share it (so future multi-shard polar
    // composition can use a single rotation scheme). Different runs are
    // free to pick different seeds; persistence across restarts is not
    // a property anything in cortex-cloud relies on yet.
    let polar_rotation_seed: u64 = 0x9E37_79B9_7F4A_7C15;

    let state = Arc::new(ServerState {
        engine,
        tokenizer: loaded.tokenizer,
        token_index: std::sync::OnceLock::new(),
        config: loaded.config,
        cache_pool: Mutex::new(HashMap::new()),
        next_cache_version: std::sync::atomic::AtomicU64::new(0),
        gpu_gate: GpuGate::new(),
        composition: Mutex::new(None),
        stateless_kv: std::sync::Mutex::new(StatelessKvPool::new()),
        prefix_cache: prefix_cfg.enabled,
        prefix_cache_slots: prefix_cfg.vram_slots,
        prefix_cache_ram_slots: prefix_cfg.ram_slots,
        prefix_cache_ram_bytes: prefix_cfg.ram_bytes,
        model_name: model_name.clone(),
        weights_sha256,
        weights_file,
        start_time: Instant::now(),
        max_seq_len: cli.max_seq_len,
        max_cache_shards: cli.max_cache_shards,
        cache_enabled,
        retrieve_enabled,
        polar_cache_enabled,
        polar_rotation_seed,
        qjl_projections: cli.qjl_projections,
        qjl_seed: cli.qjl_seed,
        shims: Mutex::new(HashMap::new()),
        shims_enabled: cli.enable_shims,
        metrics: Arc::new(metrics::Metrics::new(
            model_name.clone(),
            env!("CARGO_PKG_VERSION").to_string(),
        )),
    });

    // Phase K: periodic metrics sampler. Snapshots the read-only
    // gauges (cache pool depth/tokens, vram-heap usage across all 5
    // heaps, ParamsBufferPool cumulative acquire count) into the
    // Metrics struct so `/metrics` exposes them. Push-style metrics
    // (concurrent_requests, request histograms, token counters) go
    // through RequestTimer / handler code paths and don't need the
    // sampler.
    //
    // Interval tunable via CORTEX_METRICS_SAMPLE_INTERVAL_MS
    // (default 1000 ms). The locked region under cache_pool is
    // tiny: just `len()` and a sum of `tokens.len()` per entry,
    // then release. vram-heap stats() each hold the heap's
    // internal lock for microseconds; safe at 1 Hz.
    let sampler_state = state.clone();
    let sampler_interval_ms: u64 = std::env::var("CORTEX_METRICS_SAMPLE_INTERVAL_MS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(1000);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(
            std::time::Duration::from_millis(sampler_interval_ms),
        );
        // Skip the immediate first tick so we don't read empty
        // state before the engine is warm.
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;

            // Cache pool: lock briefly, copy out size + token-sum,
            // release.
            let (pool_size, pool_tokens) = {
                let pool = sampler_state.cache_pool.lock().await;
                let size = pool.len() as u64;
                let tokens: u64 = pool.values()
                    .map(|e| e.tokens.len() as u64).sum();
                (size, tokens)
            };
            sampler_state.metrics.record_cache_pool(pool_size, pool_tokens);
            sampler_state.metrics.record_gpu_gate_waiting(sampler_state.gpu_gate.waiting());

            // vram-heap usage across all 5 heaps.
            let gpu = sampler_state.engine.gpu();
            for (id, used_bytes) in gpu.vram_heap_usage() {
                let label = match id {
                    cortex::compute::wgpu_backend::VramHeapId::TransientA =>
                        metrics::VramHeapLabel::TransientA,
                    cortex::compute::wgpu_backend::VramHeapId::TransientB =>
                        metrics::VramHeapLabel::TransientB,
                    cortex::compute::wgpu_backend::VramHeapId::TransientC =>
                        metrics::VramHeapLabel::TransientC,
                    cortex::compute::wgpu_backend::VramHeapId::Weights =>
                        metrics::VramHeapLabel::Weights,
                    cortex::compute::wgpu_backend::VramHeapId::HostReadback =>
                        metrics::VramHeapLabel::HostReadback,
                };
                sampler_state.metrics.record_vram_heap(label, used_bytes);
            }

            // ParamsBufferPool cumulative acquire count.
            let p = gpu.params_pool.stats();
            sampler_state.metrics.record_params_pool(p.total_acquired as u64);

            // Device VRAM budget (Phase M): total + committed across all
            // live DeviceLocal heaps (globals + per-cache).
            let (budget_total, budget_committed) = gpu.vram_budget_snapshot();
            sampler_state.metrics.record_vram_budget(budget_total, budget_committed);
        }
    });

    // Build router: always include completions, models, capabilities, health, metrics.
    // Cache and retrieve endpoints are conditional on startup flags.
    let mut app = Router::new()
        .route(crate::http_api::CHAT_COMPLETIONS, post(chat_completions))
        .route(crate::http_api::TOKENIZE, post(tokenize))
        .route("/v1/detokenize", post(detokenize))
        .route(crate::http_api::MODELS, get(list_models))
        .route(crate::http_api::CAPABILITIES, get(capabilities))
        .route(crate::http_api::HEALTH, get(health))
        .route("/chat", get(chat_ui))
        .route("/metrics", get(metrics_endpoint));

    if cache_enabled {
        app = app
            .route("/v1/cache/load", post(cache_load))
            .route("/v1/cache/append", post(cache_append))
            .route("/v1/cache/{id}", get(cache_get).delete(cache_delete));
    }

    if cli.enable_shims {
        app = app
            .route("/v1/shims/", get(shims_list))
            .route("/v1/shims/infer", post(shim_infer))
            .route("/v1/shims/embed", post(shim_embed))
            .route("/v1/shims/{id}", get(shim_get).put(shim_put).delete(shim_delete));
    }

    // Review #10: the body limit was axum's implicit 2 MiB `Json` default;
    // make it explicit (and one place to tune) — every JSON body above it
    // is a 413 before deserialization.
    let app = app
        .layer(axum::extract::DefaultBodyLimit::max(2 * 1024 * 1024))
        .with_state(state);
    let app = crate::security::apply_security_layers(
        app,
        &cli.bind,
        api_key.clone(),
        cli.behind_proxy,
    );

    let addr = if cli.bind.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{}]:{}", cli.bind, cli.port)
    } else {
        format!("{}:{}", cli.bind, cli.port)
    };
    info!(
        addr = %addr,
        model = %model_name,
        cache = cache_enabled,
        retrieve = retrieve_enabled,
        polar = polar_cache_enabled,
        shims = cli.enable_shims,
        tls = cli.tls_cert.is_some(),
        auth = api_key.is_some(),
        behind_proxy = cli.behind_proxy,
        prefix_cache = prefix_cfg.enabled,
        prefix_cache_slots = if prefix_cfg.enabled { prefix_cfg.vram_slots } else { 0 },
        prefix_cache_ram_slots = prefix_cfg.ram_slots,
        prefix_cache_ram_mb = prefix_cfg.ram_bytes / (1024 * 1024),
        "cortex-server ready",
    );

    match (&cli.tls_cert, &cli.tls_key) {
        (Some(cert), Some(key)) => {
            let _ = rustls::crypto::ring::default_provider().install_default();
            let tls = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key)
                .await
                .map_err(|e| format!("TLS certificate/key ({cert}, {key}): {e}"))?;
            let sock: std::net::SocketAddr = tokio::net::lookup_host(&addr)
                .await?
                .next()
                .ok_or_else(|| format!("cannot resolve {addr}"))?;
            let handle = axum_server::Handle::new();
            let shutdown_handle = handle.clone();
            tokio::spawn(async move {
                shutdown_signal().await;
                info!("shutdown signal received; draining in-flight requests");
                shutdown_handle.graceful_shutdown(Some(std::time::Duration::from_secs(30)));
            });
            axum_server::bind_rustls(sock, tls)
                .handle(handle)
                .serve(app.into_make_service())
                .await?;
        }
        _ => {
            if api_key.is_none() {
                info!("chat in a browser: http://localhost:{}/chat", cli.port);
            }
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    shutdown_signal().await;
                    info!("shutdown signal received; draining in-flight requests");
                })
                .await?;
        }
    }

    Ok(())
}

/// Wait for Ctrl-C (all platforms) or SIGTERM (Unix) for graceful shutdown.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

// ---------------------------------------------------------------------------
// ort smoke
// ---------------------------------------------------------------------------

/// The `ort` crate is wired in for the v1 shim runtime
/// (see `project_cortex_v1_shim_api.md`). #5 lands the registry +
/// `/v1/shims/infer`; this file is the link surface.
#[cfg(test)]
mod ort_smoke {
    /// Construct an ort `SessionBuilder` to confirm the crate is linked
    /// and the ONNX runtime native library loads. We don't load a model
    /// — that's #5. If this test fails to even start (DLL missing),
    /// that's a build-environment problem, not a code problem.
    #[test]
    fn ort_session_builder_constructs() {
        // Result<SessionBuilder, ort::Error>; either branch is fine for
        // a link smoke. The point is symbols resolve and the ORT
        // initializer runs.
        let _ = ort::session::Session::builder();
    }
}
