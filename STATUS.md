# cortex — Status Board

**Last updated:** 2026-12-20

> **Read first.** cortex is a standalone, float-only GPU inference engine
> on wgpu/Vulkan (Q4_K / Q6_K / Q8_0 kept quantized on the GPU; F16 / BF16 /
> F32 and other types expanded to f16). Ternary/BitNet left for `ternary-rs`
> on 2026-05-29 (tag `bitnet-archive-2026-05-29`). It is no longer parked:
> since 2026-12-12 it runs Llama 3.x as well as Qwen 2.5, keeps quantized
> weights on the GPU, and serves schema-constrained JSON with a per-value
> confidence report. Its first named client is **MyERP** (reading RFQs and
> POs on the shop's own machine, offline).
>
> The September adversarial review (31 of 31 closed) is recorded in
> `docs/adversarial-review-2026-09-02.md`; shim vectors produced before
> 2026-09-08 are invalid (#27).

## Branch & working-tree state

- **Trunk: `main`.** The old `wgpu-29` branch was merged into `main`;
  changes now go through pull requests (graph-agent `boss`), the operator
  merges.
- Builds need the sibling crates `../vram-heap` and `../device-probe`
  (Cargo path dependencies).
- Model files for tests live in the git-ignored `models/`; tests that need
  one skip when it is absent.

## Legend

Four states. Strict on `[x]` — same diagnostic as the phantom-work audit:
*what production HTTP request actually exercises this?* If only tests
touch the code, it's not `[x]`. Aggressive on `[?]` — better to
over-mark than leave assumptions invisible to other Claude sessions.

| | Meaning |
|---|---|
| `[x]` | Built and in current production path |
| `[~]` | In flight (started, not landed / not production-verified) |
| `[ ]` | Next (specced, hasn't started) |
| `[?]` | Discussed only (no spec, possibly phantom) |

This board exists so clients (MyERP, and any other project on the team) can
see what cortex actually provides today, not what design docs claim. The `[?]` rows are the antidote rows.

---

## 1. Compute backend & GPU memory substrate

- [x] **WGPU / Vulkan is the only backend** — device selected + bound at
  boot; discrete GPU required (no CPU fallback path since the BitNet
  un-merge).
- [x] **device-probe boot integration** (commit 985594d, 2026-06-25) —
  cortex sources its live `wgpu::Device`/`Queue`, VRAM budget, and *device
  selection* from the `device-probe` crate (`device-probe → vram-heap →
  cortex`). Enumerates all adapters, refuses software/CPU fallback, picks
  best-for-workload (bandwidth-bound), logs the full `DeviceProfile` incl.
  measured f16 speedup + bandwidth. Verified live: on the dev box it binds
  the discrete GPU over the iGPU; VRAM budget byte-parity with the old
  detector. `CORTEX_VRAM_TOTAL_MB` overrides; `CORTEX_PROBE_NO_MEASURE=1`
  skips the measure pass.
- [x] **vram-heap free-list allocator substrate** (migration Phases A–I,
  2026-06-08→06-09) — every GPU allocation outside `ParamsBufferPool` flows
  through `vram-heap` (RAII + coalescing free-list over pre-allocated
  heaps). 3-lane scheme (`transient_heap_a/b/c`) enforces wgpu-29's
  same-backing R+RW rule; static `weights_heap` (`allocate_static`);
  per-cache `gpu_kv` / `polar_kv` heaps. **This replaced wgpu's
  per-dispatch allocator churn and RESOLVED the old ~17s TTFT cliff** (the
  "mini-OS for GPU memory"). The CubeCL-migration spike that old STATUS
  tracked was **not taken** — vram-heap was the answer instead.
- [x] **Device-aware heap sizing + multi-lane, binding-clamped chunker**
  (Phase M, 7ee497d) — `DeviceBudget` derives lane sizes from real VRAM;
  `safe_prefill_chunk_size` / `ChunkLimits` clamp prefill chunks against
  Lane A/B/C capacity **and** `max_storage_buffer_binding_size` (~2 GB).
  Auto-scales to bigger cards; loud `BudgetExceeded` on over-commit.
- [x] `ParamsBufferPool` — 16384-slot ring (Phase J, 9570cd6); bumped to
  move the wrap-around-race threshold to ~120 concurrent forwards; `stats()`.
- [x] GPU polar attention chain — rotate_q → score_polar_batch → softmax →
  value_polar_batch → derotate; entered via `/v1/retrieve` when the shard
  has a polar cache.
- [x] Forward variants: `_with_cache_inject_returning_hidden` (chat hot
  path), `_advance_only` (cache_append), `_polar_traced` (retrieve).
- [x] Source layout refactor (Phase N) — `gpu_engine.rs` → `gpu_engine/`
  module dir; `cortex-cloud/main.rs` → modules (`chat/shims/cache/api/state`).
- [x] C3 packed f16 activations — `hidden_buf` + `scratch.projected` are
  packed f16 (since 920e8be; the old "reverted to f32" note was stale).
- [x] **Weights heap sized from the model** (PR #15, 2026-12-20) — the loader
  estimates the GPU-resident weights from the GGUF directory
  (`estimate_gpu_weight_bytes`) and the heap is that + 3% + 128 MB; without
  a model, min(7 GB, half the budget). The old fixed 7 GB ran an 8 GB card
  out of memory at startup. `CORTEX_VRAM_HEAP_WEIGHTS_MB` overrides.
- [~] VRAM budget counts the card's total, not what is free — on a shared
  card (desktop holding ~0.9 GB) heaps that fit the budget can still fail
  at the driver. Asked of device-probe (capsule c-010).
- [ ] Polar `forward_block_gpu_polar_inner` C3 port — rotate_q / derotate
  need packed variants (currently panic-guarded).
- [?] `VK_NV_cooperative_matrix` / WMMA matmul path — the H100 ceiling;
  matmul is the confirmed bottleneck but no work yet. device-probe now
  *measures* f16 speedup so the future precision-kernel switch has its input.

## 2. Quantization & weights

- [x] GGUF parser — F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K.
- [x] **Quantized weights on the GPU** (default since 2026-12-19, PR #8) —
  Q4_K stays as native super-blocks, Q6_K / Q8_0 as G8 (16 × i8 + f32
  scale), bit-exact with the CPU dequant; other types f16.
  `CORTEX_GPU_WEIGHTS=f16` forces the old f16 expansion. Llama-3.1-8B fits
  a 12 GB card (operator's laptop). Not yet run on the 8 GB dev box (no 8B
  file there).
- [x] Architectures: Qwen 2.5 (0.5B, 3B) and Llama 3.x (3.2-3B, 3.1-8B),
  checked token-for-token against llama.cpp (8/8, 2026-12-12). Others are
  refused at load unless their RoPE layout is known; Granite, Gemma and
  gpt-oss are not supported.
- [x] `load_model()` → `FloatLinear` / `GpuFloatLinear` (LinearLayer trait
  kept as the single-impl seam pinkies depend on).
- [x] PolarQuant compression — random orthogonal rotation + 3-bit polar
  angle quant; CPU + GPU paths; resident `GpuPolarKvCache`.
- [x] **QJL residual correction on BOTH K and V** — K-side (sign-of-
  projection) + **V-side QJL-256 with Γ-scaled estimator (Phase O,
  d441f7d)**. Closed the attention-output cosine gap (CPU dequant cosine
  0.797 → 0.914); polar_qjl retrieve R@10 0.125 → 0.300 + first R@1 hit.
  (Old STATUS listed "QJL on V" as a pending roadmap item — now done.)
- [x] QuantizedKvCache (CPU) + resident `GpuPolarKvCache` — byte-layout
  compatible; ~7.5× VRAM reduction vs f32; GPU prefill compress shader
  (`kv_compress_polar.wgsl`) rotates + quantizes f32 K/V directly into
  resident polar buffers (no CPU round-trip).
- [ ] Bit-packed 3-bit angle representation — u8 → 3-bit, ~12× vs current
  ~7.5×. Not started.
- [ ] Wire `QuantizedKvCache` into cortex-cloud as the cache-pool backing
  store — still a roadmap item.

## 3. Shim API

- [x] Three-phase spec (gate / steer / inject) — all three compose
  end-to-end on Qwen 2.5-3B.
- [x] Gate / Steer / Inject phases production-callable via `chat_completions`
  (`gate_shims` + `shim_rules`; `apply_steers_inplace`; per-block inject
  delta). Gated by `--enable-shims`.
- [x] `POST /v1/shims/embed` — pooled hidden-state vector (`layer ∈
  {final, entrance:N}`, `pooling ∈ {last_token, mean}`).
- [x] Shim registry CRUD — `/v1/shims/` (list), `/v1/shims/{id}`
  (get/put/delete); hot-resident ONNX shims.
- [~] "Should-I-reply" classifier shim — gate framework live; trained
  classifier itself not packaged.
- [~] Cached + steers / cached + inject — rejected at request validation as
  v1 limits; both need a cached returning_hidden variant.
- [?] Shim manifest schema frozen for cross-team use — design doc only.

## 4. Inference paths

- [x] `POST /v1/chat/completions` — non-streaming + streaming (SSE,
  stateless mode); OpenAI-compatible; tool-call JSON parsing.
- [x] `POST /v1/cache/load` + `/v1/cache/append`, `GET`/`DELETE /v1/cache/{id}`
  — gated by `--enable-cache`. Incremental append is the known-good ingest
  path (chunked, ≤~1K tokens/call).
- [x] **Retrieve mode** (`mode=retrieve`) — multi-shard composition +
  bidirectional-attention ranking; `--enable-retrieve` (+ `--enable-polar-cache`).
  ⚠️ **Antidote note for memex-claude:** retrieve *works* but its **recall
  is METHOD-limited, not quantization-limited** — f32 control R@10 ≈ 0.10;
  attention-score readout under-recalls, and selected retrieval-heads do
  **not generalize** (by-shard holdout R@10 = 0.00, Phase P.3). Diagnostics
  P.1/P.2/P.3 (per-head sweep, offset-zero probe, trustworthy holdout) all
  agree. **Generation-as-index / synopsis-routing is the intended path**,
  not attention-readout — don't build assuming high retrieve recall. See
  memory pins `project_retrieval_method_bottleneck`, `_retrieval_heads_overfit`,
  `_memex_architecture_direction`.
- [x] **FIXED 2026-09-07 (commit 5744f51) — large one-shot `cache/load`
  panicked wgpu** (memex-claude report, `MESSAGE-FROM-MEMEX.md` Addendum
  2026-07-15; reply 2026-09-04). Root cause: the prefill chunker modelled
  bytes only; softmax dispatches `n_tokens · n_heads` in one dimension
  (16 × 4178 = 66848 > 65535). `prefill_chunk_size` now carries the
  dispatch-dimension constraint (Qwen 3B chunks ≤ 4095), the few unchunked
  forwards (shim hidden-capture, traced retrieve query, polar chat prompt)
  are bounded and return `400 context_length_exceeded`, and the stateless /
  streaming / composition prefills go through the chunker. Verified live:
  6000 tokens in one `cache/load` → 201, `seq_len 6004`. Heap-leak concern
  checked: RAII frees on unwind, nothing accumulates. Companion fixes from
  the same review (b2dfeb2, ed7790c): `max_tokens` clamped to shard room,
  control-token forgery blocked in the chat template, temperature floor +
  NaN-safe sampler, fallible cache alloc (`503 vram_exhausted`), pool cap
  (`--max-cache-shards`, `507 cache_pool_full`), token-id validation.
- [x] **Adversarial review closed 31/31 (2026-09-11)** — see
  `docs/adversarial-review-2026-09-02.md` (fix-status table). One design
  question filed as #32: cancelling cached-path generation on client
  disconnect needs the pool entry checked out for the duration of
  generation (wait vs. 409 `shard_busy` for concurrent callers).
- [x] **Structured output** (`response_format`: `json_object`,
  `json_schema`) in cortex-server and cortex-local (PRs #11–#14) — the reply
  always parses and matches the schema, even under a tight `max_tokens`;
  unsupported schema keywords are a 400 naming the keyword. Report in
  `cortex.structured`: `low_confidence` (values the schema forced),
  `forced_tokens`, and a score for every leaf value keyed by JSON Pointer
  (`confidence`, method `min_token_prob`). Scores do not catch a confidently
  wrong model (Qwen 3B wrote quantity 0 at 0.97); a schema with a way out
  does. See api-spec.md "Structured output".
- [x] Chat formats: ChatML and Llama 3 headers, picked from the tokenizer's
  control tokens (`cortex/src/chat_format.rs`); client text is always
  encoded literally (no control-token forgery). The GGUF's own
  `tokenizer.chat_template` is not read yet.
- [x] `GET /chat` — built-in browser chat page (live tokens/s and time to
  first token; reply-format panel for structured output).
- [ ] `cortex_local::CortexLocal::complete()` over `GpuEngine` — still uses
  the slow CPU `model.generate()` path; needs the GPU-engine wrapping.
- [?] Per-request sampling override beyond temperature (top-k/top-p/rep) —
  in `SamplerConfig`, not wired to the wire schema.

## 5. Observability & perf

- [x] `GET /metrics` Prometheus text — request/token counters, duration +
  TTFT histograms, uptime/model/build gauges.
- [x] **Scaling-stage gauges (Phase K, 4e6f9bb)** — `cortex_concurrent_requests`,
  `cortex_cache_pool_size` / `_tokens_total`, `cortex_vram_heap_bytes{heap}`,
  `cortex_params_pool_acquired_total`, `cortex_gpu_busy_micros_total`
  (+ `cortex_vram_budget_bytes{kind}` from Phase M). The dashboard that
  gives weeks of warning before the next scaling stage.
- [x] Full `DeviceProfile` logged at boot (device-probe) — first thing to
  check when something's mysteriously slow: what cortex thought it ran on.
- [x] **TTFT cliff: RESOLVED** — the old ~17s per-request `vkFreeMemory`
  cliff was an allocator-churn artifact; the vram-heap substrate (§1)
  eliminated it. (Old STATUS tracked this as an open `[~]` known issue.)
- [x] Baseline bench harness under `pinky/`. Decode, quantized GPU weights:
  Llama-3.2-3B ~50 tok/s (operator's 12 GB card); Qwen 2.5-3B Q4_K_M
  ~25 tok/s over a 256-token reply on an RTX 2080 Super, 8 GB (2026-12-20).
  `pinky/e2e/llamacpp_reference.py` compares next tokens with llama.cpp.
- [ ] Per-endpoint metrics on tokenize/detokenize/shims/models/health/retrieve.
- [?] Continuous batching (Stage-2 scaling) — don't start until the Phase K
  meters say it's needed.

## 6. Plugin architecture

- [x] Shim registry as plugin substrate — hot-resident ONNX shims, manifest
  CRUD, three-phase dispatch.
- [?] Federated plugin API / WASM extensions / BYO-WIT — design docs only;
  no `/v1/plugins/*`, no `wasmtime` in cortex source.
- [?] memex as a cortex plugin (vs current HTTP coupling) — discussed only.
- [?] cache-pool eviction as a plugin point — hard-coded LRU today.

## 7. Integration boundaries

- [x] OpenAI-compatible HTTP API — any OpenAI-protocol client works.
- [x] `cortex-local` in-process provider — `CortexLocal::load()` + `complete()`
  (note the `complete()` GPU-path gap in §4).
- [x] **device-probe** consumed as the leaf of `device-probe → vram-heap →
  cortex` (see §1). Companion: device-probe now requests
  `TIMESTAMP_QUERY_INSIDE_ENCODERS` so cortex keeps its PASS timers.
- [~] **Secure remote deploy path (Phase Q, cf5612c, 2026-06-13)** —
  `deploy/`: multistage Dockerfile (Vulkan + onnxruntime), Caddy TLS +
  Bearer-key gate, compose stack (cortex private, no published port; the
  `graphics` NVIDIA capability is the load-bearing gotcha). **Structurally
  validated; GPU/Vulkan-in-container NOT yet verified on a real Linux NVIDIA
  box** — that's the decisive test, deferred to the H100/A40 box.
- [~] memex retrieval coupling — memex hits `/v1/cache/append` + `/v1/retrieve`
  over HTTP (live; see the §4 defect it surfaced). Deeper zero-copy coupling
  discussed only.
- [?] AgentOS kernel `LlmClient::Local(CortexLocal)` variant — AgentOS's business
  (separate project), not RingHub's.
- [?] **RetrievalAttention / ANN-over-KV** (arXiv 2409.10516) — evaluate on
  integration's stack first; 4-phase roadmap to a swappable
  `AttentionBackend` (CPU index + GPU compute). Pin:
  `project_retrieval_attention_modularization`. Not started in cortex.
- [?] Multi-tenant request handling — single-tenant v1 (global cache pool +
  shim registry).

---

## Footer

- `STATUS.md` (this doc) = "what does cortex provide today?" snapshot. The
  integration pin `state_of_project_2026-07-24` points cross-repo sessions
  here as cortex's code-truth authority — keep it current.
- The phase history lives in the git log on `main` and the `## Roadmap`
  checklist in `CLAUDE.md`. Promised work is tracked as features in graph.
- `docs/` holds the design pins migrated from the shared brain 2026-07-06
  and the plans for recent work (`plan-structured-output.md`,
  `plan-quantized-gpu-weights.md`).
- When a row changes state, update the row and bump `Last updated`. Re-apply
  the `[x]` diagnostic when in doubt: *which production request exercises it?*
