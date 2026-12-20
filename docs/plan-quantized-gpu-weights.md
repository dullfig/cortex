# Plan: keep weights quantized on the GPU

**Status:** APPROVED by the operator 2026-12-12 (all four phases, one PR
each, quantized path off by default until phase 4).

## Why

Today `GpuFloatLinear` expands every weight to f16 at load. A Q4_K_M file
already holds 4-bit weights, so the f16 copy adds no precision: it only
costs 4x the memory and 4x the memory bandwidth.

- **Memory:** Llama-3.1-8B needs ~16 GB as f16, so it does not fit a 12 GB
  card (OOM at layer 17/32). As 4-bit it is ~5–6 GB.
- **Speed:** decode reads every weight once per token, so its speed is set by
  bytes read. Baseline today, Llama-3.2-3B on an RTX 4080 Laptop: **~40 tok/s**
  decode (50-word prompt), **~33 tok/s** at 500 words
  (`pinky/tools/bench_baseline.py`).
- **Room:** memory freed from weights goes to KV caches (more concurrent
  conversations).

## Format: repack at load, not raw Q4_K

*Revised in phase 1:* Q6_K has a scale per 16 weights, so it cannot be held
exactly in 32-weight blocks with one scale. And a Q4_K super-block is 144
bytes = 36 words, already GPU-aligned. So (`cortex/src/ops/gpu_quant.rs`):

| Source | GPU format | Bits/weight | Exactness |
|---|---|---|---|
| Q4_K | **Q4K**: the GGUF super-block unchanged (36 words / 256 weights); sub-scales unpacked once per 32 weights | 4.5 | bit-identical to `dequant_q4_k` |
| Q6_K, Q8_0 | **G8**: 16 x i8 codes + f32 scale per 16 weights | 10 | bit-identical to `dequant_q6_k` / `dequant_q8_0` |
| everything else | f16 (unchanged path) | 16 | unchanged |

Row-major, rows contiguous. Packed sizes (all 2-D weights): Llama-3.1-8B
16.06 GB -> **5.57 GB** (fits the 7.2 GB weight budget on the 12 GB
laptop); Llama-3.2-3B 6.43 -> 2.35 GB; Qwen2.5-3B 6.17 -> 2.24 GB.
Qwen2.5-0.5B 0.99 -> 0.77 GB (its Q5_0 tensors stay f16; add Q5_0 to G8
if wanted).

## Kernels

The 7 matmul pipelines get a quantized variant that dequantizes in registers
(decode) or into shared memory tiles (prefill). The rest of the engine is
unchanged: inputs and outputs keep their current packed-f16 / f32 layouts.

1. Decode matvec: `matmul_pin`, `matmul_pin_pout`: the bandwidth win.
2. Prefill tiled: `matmul_shared*`, `matmul_gate_up_shared`: dequant a tile
   to shared f16, then the existing inner loop.
3. LM head: the same matvec on its own (or tied embedding) weights.

## Validation (every phase)

- **Repack parity:** dequantizing G4/G8 on the CPU equals cortex's current
  dequant to within f16 scale rounding (exact for every quant value).
- **Shader parity:** quantized GPU matmul vs the f16 GPU matmul on real
  tensors from a GGUF.
- **End to end:** `pinky/e2e/llamacpp_reference.py` stays 8/8 on Llama-3.2-3B,
  Qwen2.5-0.5B and Qwen2.5-3B, and top-1 probabilities stay within 0.005 of
  today's cortex.
- **Speed:** `bench_baseline.py` before/after on Llama-3.2-3B.
- **8B:** Llama-3.1-8B loads on the 12 GB laptop and passes the reference.

## Phases (one PR each; quantized path behind `CORTEX_GPU_WEIGHTS=quant`, default f16 until phase 4)

1. **Repack + CPU parity.** G4/G8 formats, `GpuQuantLinear` storage; no shaders.
2. **Decode kernels** for G4/G8 + dispatch routing; parity tests; bench.
3. **Prefill + fused gate/up + LM head** kernels; parity tests.
4. **Flip the default** to quantized after reference 8/8 + bench; validate 8B;
   update STATUS/ROADMAP.

## Progress

- **Phase 1 (PR #5):** formats + bit-exact CPU reference. Done.
- **Phase 2 (this PR) = old phases 2 + 3:** every matmul kernel (decode,
  prefill, fused gate/up, LM head, matvec) gets a Q4K and a G8 variant,
  generated from its f16 source by swapping the weight read for a decode
  function (`quant_shader_variant`). Loader packs behind
  `CORTEX_GPU_WEIGHTS=quant`. Results:
  - llama.cpp reference 8/8 on Llama-3.2-3B, Qwen2.5-3B, Qwen2.5-0.5B and
    **Llama-3.1-8B**, which now runs on the 12 GB laptop.
  - Decode: 3B 38.6 tok/s (f16: 40.5); 8B 20.6 tok/s. **Memory win, no speed
    win yet**: the per-pair decode recomputes Q4_K sub-scales with a div/mod
    per weight pair, so decode is now ALU-bound, not bandwidth-bound.
- **Phase 3: fast decode kernels** (`matmul_pin_q4k.wgsl`, `matmul_pin_g8.wgsl`).
  Hand-written for the decode slots (`matmul_pin`, `matmul_pin_pout`): the
  weights are never rebuilt. Per block, `sum(w*x) = scale*sum(code*x) -
  min*sum(x)`, so threads multiply raw codes and apply each block's scale
  once; shifts and masks, no div/mod. Results: llama.cpp reference 8/8 on all
  four models; decode tok/s (50 / 500-word prompt):

  | Model | f16 | phase 2 | **phase 3** |
  |---|---|---|---|
  | Llama-3.2-3B | 40.5 / 32.9 | 38.6 / 31.8 | **49.6 / 39.1** |
  | Llama-3.1-8B | does not fit | 20.6 / 18.2 | **27.7 / 23.4** |

  Still well short of the bandwidth bound (3B reads 2.35 GB/token, ~170
  tok/s at the laptop's ~400 GB/s): per-token fixed costs (dispatch count,
  params buffers, readback, attention) now dominate. That is an engine-wide
  perf item, not a weights one. Time to first token is unchanged by this
  work (prompt kernels are the step-2 generated ones) and noisy on the 8B
  near the VRAM limit (6.3–10.4 s for a 500-word prompt).
- **Phase 4 (this PR):** quantized is the default; `CORTEX_GPU_WEIGHTS=f16` opts out. Validated with the default (no env var): llama.cpp reference 8/8 on four models, workspace tests.

## Not in scope

- Tensor-core / cooperative-matrix matmul (separate perf item).
- New quant formats beyond what GGUF files already carry (no requantizing).
- The weight-OOM panic becoming an error: small, done separately.
