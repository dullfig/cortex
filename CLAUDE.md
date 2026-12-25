> **If something has happened to Daniel:** read `C:\src\CARETAKER.md` — the project's caretaker-handoff document.
>
> **2026-05-29: BitNet un-merge.** The ternary/BitNet inference path moved out of cortex into the sibling `ternary-rs` crate. Cortex is now a float-only Qwen-class GPU transformer (Q4_K_M, F16, BF16, F32). Architectural rationale: `project_training_time_representation.md` (pinned in integration repo) — representation choices belong at training time, not runtime polymorphism. Pre-excision cortex is preserved at git tag `bitnet-archive-2026-05-29` (commit e1e2dc1); GPU port artifacts went to `ternary-rs/incoming-cortex-gpu/` for ternary-rs's Stage 1.
>
> **2026-11-16: standalone project.** cortex is a top-level, general-purpose inference engine with its own API (OpenAI wire via `cortex-server`, in-process via `cortex-local`). It lives at `F:\src\cortex` (moved from `C:\src` on 2026-12-25) with its sibling crates `vram-heap` and `device-probe` beside it (the Cargo paths depend on that layout). It is not part of RingHub: RingHub/Bob (and memex) are possible future *clients*, should they run on a local model. AgentOS is a separate project. RingHub's pin bank is RingHub's record; cite it only where a specific RingHub decision bears on cortex.

# cortex

Float transformer inference engine with persistent memory. Targets Qwen-class GGUF models on GPU via wgpu.

## Workspace

Cargo workspace with three crates:

| Crate | Path | Purpose |
|-------|------|---------|
| `cortex` | `cortex/` | Core engine — tensor ops, GGUF loader, transformer stack, memory |
| `cortex-cloud` | `cortex-cloud/` | HTTP server: OpenAI-compatible `/v1/chat/completions` (axum) |
| `cortex-local` | `cortex-local/` | In-process provider for AgentOS — same types, no HTTP hop |

### cortex-cloud

Serves the OpenAI wire format so any client (AgentOS `OpenAiClient`, curl, etc.) can hit cortex as a drop-in backend. Binary: `cortex-server`. See `api-spec.md` for the full API contract.

```bash
cortex-server --model path/to/model.gguf --port 8080
```

Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, and `GET /chat`: a built-in browser chat page for trying the loaded model, with live tokens/s and time to first token

### cortex-local

Library crate that AgentOS can depend on directly. `CortexLocal::load()` returns a provider with `complete()` / `complete_with_tools()` — same semantics as the HTTP API but in-process.

```rust
let provider = cortex_local::CortexLocal::load("model.gguf", 4096)?;
let response = provider.complete(&request)?;
```

(AgentOS is a separate project; that hookup is its business.)

## Lineage

cortex absorbs and generalizes:
- **engram** → compressed KV cache (PolarQuant + QJL CPU side, DONE);
  tiered memory + bidirectional-attention retrieval + consolidation (TODO)
- **neuralkv-core** (GPU path) → WGPU shaders for matmul, attention, FFN (DONE for matmul/attention/FFN)

Ternary/BitNet inference: see `ternary-rs` (un-merged 2026-05-29).

## Architecture (cortex core)

### Core
- **Tensor** (`cortex/src/tensor.rs`) — `FloatTensor` (f32)
- **GGUF** (`cortex/src/gguf.rs`) — Parser for Q4_K, Q5_K, Q6_K, F16, F32, BF16
- **Loader** (`cortex/src/loader.rs`) — `load_model()`: GGUF → FloatLinear → go

### Layers
- **LinearLayer trait** (`cortex/src/layers/linear.rs`) — single-impl seam (effectively `FloatLinear` only); kept for the trait shape pinkies depend on
- **FloatLinear** (`cortex/src/layers/floatlinear.rs`) — dequantized float linear (Q4_K, F16, F32)
- **GpuFloatLinear** (`cortex/src/layers/gpu_floatlinear.rs`) — GPU-resident weights, GPU matmul. Q4_K stays packed as native super-blocks, Q6_K/Q8_0 as G8 (16 x i8 + f32 scale), everything else f16 (`cortex/src/ops/gpu_quant.rs`; `CORTEX_GPU_WEIGHTS=f16` forces f16). Each matmul kernel has a per-format variant; decode uses hand-written kernels that multiply raw codes and scale once per block
- **Attention** (`cortex/src/layers/attention.rs`) — GQA with RoPE, causal mask, KV cache
- **SwiGLU** (`cortex/src/layers/swiglu.rs`) — gated FFN (SiLU)
- **TransformerModel** (`cortex/src/layers/model.rs`) — full forward pass, generate, forward_cached
- **Memory trait** (`cortex/src/layers/memory.rs`) — TransformerMemory: ingest, retrieve, consolidate

### Compute Backends
- **WGPU** (`cortex/src/compute/wgpu_backend.rs`) — GPU via Vulkan/DX12/Metal (the only backend now; CPU scalar/AVX2 backends were ternary-only and left with the BitNet un-merge)

### TurboQuant KV compression (from engram)
- **PolarQuant** (`cortex/src/ops/polar.rs`) — random orthogonal rotation +
  3-bit polar angle quantization. Stage 1: ~7.5x reduction.
- **QJL** (`cortex/src/ops/qjl.rs`) — 1-bit sign-of-projection residual
  correction. Stage 2: refines attention dot products.
- **QuantizedKvCache** (`cortex/src/layers/quantized_kv_cache.rs`) —
  per-layer compressed cache: append, dot in compressed domain, dequant
  on demand, lossless tier migration via `CompressedEntry`.

### Memory (further engram ports, TODO)
- **HierarchicalCache** — L1 working / L2 session / L3 archive
- **Retrieval** — bidirectional attention (no causal mask), returns ranked spans
- **Consolidation** — entropy-driven sleep: evict noise, migrate summaries L1→L2→L3

## Key Invariants

- Memory uses the SAME model's Q/K projections — one embedding space
- GGUF: Q4_K/Q6_K/Q8_0 stay quantized on the GPU (bit-exact with the CPU dequant); other types → f16 on the GPU / f32 on the CPU (dequantized at load)
- All f32 at layer boundaries (activations may be packed-f16 internally for bandwidth)
- Zero unsafe
- **A model file is untrusted input.** `load_model` returns `Err` naming the field on any malformed GGUF (sizes checked against the file before allocation, checked size arithmetic, config validated before any tensor, every tensor shape checked against the config); it never aborts or panics on file contents. Review batch 4 (2026-09-10).

## Public API

```rust
// Core engine
let model = cortex::load_model("model.gguf")?;
let tokens = model.tokenizer.encode("Hello");
let logits = model.model.forward(&tokens, 0);
let generated = model.model.generate(&tokens, &sampler, 256);

// In-process provider (AgentOS)
let provider = cortex_local::CortexLocal::load("model.gguf", 4096)?;
let response = provider.complete(&request)?;
```

## Testing

Workspace tests cover: GGUF parsing, layer forward passes, attention,
RoPE, SwiGLU, full model forward, sampler, retrieval (forward_traced +
attention-score ranking), TurboQuant compression (PolarQuant + QJL +
QuantizedKvCache + GPU score/value/derotate shaders + algorithm-quality
cosine pinning + resident GpuPolarKvCache storage + resident dispatchers
byte-equal to oneshot + GPU prefill compress shader + GPU-only f32→polar
conversion + multi-token causal-masked batch shaders + polar trace
forward through full model), hidden-state extraction hooks (per-block +
final post-norm) for shim runtime, ort link smoke.

For GPU-heavy tests, prefer `cargo test --workspace -- --test-threads=1`
to avoid VRAM contention between concurrently-running GPU tests on a
shared discrete GPU.

Run all: `cargo test --workspace`

## Roadmap

- [x] Full transformer forward pass (float)
- [x] KV cache for autoregressive generation
- [x] Token sampler (top-k, top-p, temperature)
- [x] TransformerMemory trait definition
- [x] cortex-cloud: OpenAI-compatible HTTP server
- [x] cortex-local: in-process provider for AgentOS
- [x] Move QuantizedKvCache from engram into cortex (CPU side)
- [x] GPU polar attention pipeline (compress / score / value / derotate)
- [x] cortex-cloud retrieve cache_load → polar backend wiring
      (`--enable-polar-cache`)
- [x] Shim phase dispatch — gate / steer / inject (all three phases compose)
- [x] `POST /v1/shims/embed` — text → pooled hidden-state vector
- [x] f16-activations rollout (Phases A → C3): KV cache + hidden_buf
      + per-block scratch packed f16
- [x] BitNet un-merge: ternary path moved to ternary-rs (2026-05-29).
      Tag: bitnet-archive-2026-05-29 (commit e1e2dc1).
- [x] Llama 3.x support + llama.cpp next-token reference check (8/8 on Llama-3.2-3B, Llama-3.1-8B, Qwen2.5-3B, Qwen2.5-0.5B), 2026-12-12
- [x] Quantized weights on the GPU (default 2026-12-19): Llama-3.1-8B fits a 12 GB card; decode Llama-3.2-3B 40 → 50 tok/s
- [x] Structured output: `response_format` (json_object / json_schema) in cortex-server and cortex-local; constrained generation that always parses, budget-aware close, low-confidence report (`cortex/src/structured/`, api-spec "Structured output"), 2026-12-20
- [x] C3 packed perf for Qwen (hidden_buf + scratch.projected packed f16
      again since 920e8be, 2026-05-29; the stale "reverted to f32" note
      was removed 2026-09-11)
- [ ] Polar variant `forward_block_gpu_polar_inner` C3 port (rotate_q /
      derotate need packed variants; currently panic-guarded)
- [ ] QJL correction on V dequant (currently K-only) to close the cosine-
      similarity gap on attention output (PolarQuant alone hits ~0.84)
- [ ] Bit-pack 3-bit angle representation (u8 → 3-bits, ~12x compression)
- [ ] Wire QuantizedKvCache into cortex-cloud as the cache_pool backing store
- [ ] Move retrieval (bidirectional attention) from engram into cortex
- [ ] Move HierarchicalCache + consolidation from engram
- [ ] project_qk() method on TransformerModel for memory integration
- ~~Wire into AgentOS as `handler: cortex` organism listener~~ dropped 2026-11-11: AgentOS is not Bob's platform
