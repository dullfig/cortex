//! Prefill scratch buffers + chunk-size math (split from gpu_engine.rs, Phase N).
//!
//! `BlockScratch` / `PolarBlockScratch` lane-colored per-forward scratch,
//! `ChunkLimits` + the pure chunk-size solvers, and
//! `GpuEngine::safe_prefill_chunk_size`.

use super::*;

/// All sizing inputs for one prefill chunk decision. Filled by
/// [`GpuEngine::safe_prefill_chunk_size`] from model dims, the three
/// transient-lane capacities, and the device's storage-binding limit;
/// kept as a plain struct so the math is unit-testable without a GPU.
pub struct ChunkLimits {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub embed: usize,
    pub intermediate: usize,
    /// Usable Lane A budget in bytes (post-slack). Holds `attn_out`,
    /// `gate`, `up` — all linear in n_tokens.
    pub lane_a: u64,
    /// Usable Lane B budget in bytes (post-slack). Holds `normed`,
    /// `activated` (linear) and `scores` (quadratic via the attention
    /// window `start_pos + n`).
    pub lane_b: u64,
    /// Usable Lane C budget in bytes (post-slack). Holds `q`, `k`, `v`,
    /// `projected` — all linear in n_tokens.
    pub lane_c: u64,
    /// `wgpu::Limits::max_storage_buffer_binding_size` — the hard cap on
    /// any single storage binding (~2 GB on typical hardware). `scores`
    /// is bound as ONE storage buffer, so it must fit this regardless of
    /// how large Lane B is. (`max_buffer_size` is effectively unbounded
    /// on this hardware; the binding limit is the real ceiling.)
    pub binding_max: u64,
    /// Bytes reserved on Lane C independent of `n` (review #23/#31): the
    /// greedy-argmax forwards' decode scratch — last-token row
    /// (`embed·2`), logits (`vocab·4`) and the token id (4). Budgeted on
    /// every path so there is one formula.
    pub fixed_c: u64,
}

/// wgpu's hard cap on any single `dispatch_workgroups` dimension
/// (`maxComputeWorkgroupsPerDimension`). Vulkan itself allows 2^31 on x,
/// but wgpu-hal takes the min over the three dimensions, so 65535 is the
/// effective limit even with `required_limits: adapter.limits()`.
pub const WGPU_MAX_WORKGROUPS_PER_DIM: usize = 65_535;

/// Largest per-token workgroup count over every dispatch whose x-dimension
/// scales with `n_tokens` (adversarial review 2026-09-02, #4). A prefill
/// chunk of `n` tokens must satisfy `n · max_workgroups_per_token ≤ 65535`
/// or wgpu rejects the dispatch — that was the memex-reported one-shot
/// `cache/load` crash: softmax dispatches `n_tokens · n_heads` in ONE
/// dimension, and a 4178-token chunk × 16 heads = 66848.
///
/// Mirrors the group formulas at the dispatch sites — keep in sync. Sites
/// that are already 2-D (`matmul*`, `silu_mul`, `kv_write`: `dx.min(65535)`
/// + `dy`, the shader folding `gid.y` back in — `kv_write` only since
/// review #26) need nothing. The attention-score x-dims scale with the
/// attention WIDTH (`n_heads·(start+n)/256`), not the chunk, and only
/// approach the cap beyond ~1M tokens of context. The y-dim sites
/// (`attn_score`, fused attention) are 1 group/token and are covered by
/// the `max ≥ 1` floor.
pub fn max_workgroups_per_token(n_heads: usize, head_dim: usize, embed: usize) -> usize {
    let ceil = |a: usize, b: usize| (a + b - 1) / b;
    let n_proj = crate::ops::qjl::DEFAULT_V_N_PROJECTIONS;
    [
        // softmax_batch (f32 dispatch.rs + polar forward_polar.rs): n·n_heads
        n_heads,
        // qjl_value_weights (gpu_polar.rs): n·n_heads·n_proj / 256
        ceil(n_heads * n_proj, 256),
        // rope_batch f32 (dispatch.rs, legacy path): n·n_heads·half_dim / 64
        ceil(n_heads * (head_dim / 2), 64),
        // attn_value (+polar, +qjl), rotate_q_packed, kv_compress: n·n_heads·head_dim / 256
        ceil(n_heads * head_dim, 256),
        // rope_batch_packed: n·n_heads·(half_dim/2) / 64
        ceil(n_heads * (head_dim / 4), 64),
        // derotate_packed: n·n_heads·(head_dim/2) / 256
        ceil(n_heads * head_dim / 2, 256),
        // add_batch f32: n·embed / 256
        ceil(embed, 256),
        // bias_add_packed, add_packed, add_broadcast: n·(embed/2) / 256
        ceil(embed / 2, 256),
        // rmsnorm / final_norm x-dim; attn_score / fused-attn y-dim
        1,
    ]
    .into_iter()
    .max()
    .unwrap()
}

/// Largest `n` satisfying `A·n² + (A·start + lin_coeff)·n ≤ budget`,
/// where `A = n_heads·4` is the scores quadratic coefficient (scores =
/// n · n_heads · (start + n) · 4 bytes). With `lin_coeff = 0` this
/// degenerates to "scores alone ≤ budget" — used for the binding clamp.
fn scores_quad_max_n(start_pos: usize, n_heads: usize, lin_coeff: usize, budget: u64) -> usize {
    scores_quad_max_n_k(start_pos, n_heads, 1, lin_coeff, budget)
}

/// [`scores_quad_max_n`] for `n_grids` score-sized grids at once
/// (`n_grids·scores(n) + lin_coeff·n ≤ budget`): the scratch grid plus one
/// capture per traced layer on Lane B, or the captures alone on the
/// readback heap. `n_grids == 0` is the purely linear bound.
fn scores_quad_max_n_k(
    start_pos: usize,
    n_heads: usize,
    n_grids: usize,
    lin_coeff: usize,
    budget: u64,
) -> usize {
    if n_grids == 0 {
        return if lin_coeff == 0 {
            usize::MAX
        } else {
            (budget / lin_coeff as u64).min(usize::MAX as u64) as usize
        }
        .max(1);
    }
    let a = (n_heads * 4 * n_grids) as f64;
    let lin = a * start_pos as f64 + lin_coeff as f64;
    let n = ((-lin + (lin * lin + 4.0 * a * budget as f64).sqrt()) / (2.0 * a)).floor();
    (n as usize).max(1)
}

/// Per-token Lane B bytes that are linear in `n` on the f32 path: the
/// scratch `normed` + `activated`, plus the forward's own post-norm
/// hidden (review #23/#31: `normed_buf` lives on Lane B).
fn lane_b_linear(lim: &ChunkLimits) -> usize {
    (lim.embed + lim.intermediate) * 2 + lim.embed * 2
}

/// Per-token Lane A bytes on the f32 path: the scratch `attn_out`, `gate`,
/// `up`, plus the forward's packed hidden (review #23/#31).
fn lane_a_linear(lim: &ChunkLimits) -> usize {
    lim.n_heads * lim.head_dim * 2 + lim.intermediate * 4 + lim.embed * 2
}

/// Pure prefill chunk-size math: the largest token count whose f32
/// `BlockScratch` — plus the forward's own per-call buffers, which since
/// review #23/#31 live on the same lanes — fits EVERY constraint at
/// attention `start_pos`:
///
/// ```text
///   Lane B (quadratic): normed(n·embed·2) + activated(n·intermediate·2)
///                       + post-norm hidden(n·embed·2)
///                       + scores(n·n_heads·(start+n)·4) ≤ lane_b
///   Binding (quadratic): scores ≤ binding_max          (single binding)
///   Lane A (linear): attn_out(n·n_heads·head_dim·2)
///                    + gate(n·intermediate·2) + up(n·intermediate·2)
///                    + packed hidden(n·embed·2) ≤ lane_a
///   Lane C (linear): q(n·n_heads·head_dim·2) + k + v (n·n_kv_heads·head_dim·2 each)
///                    + projected(n·embed·2) ≤ lane_c − fixed_c
/// ```
///
/// Phase L checked Lane B only — safe while all three lanes shared the
/// same 128 MB default (B always bound first). Phase M sizes lanes
/// independently from the device budget, so each constraint must be
/// checked; the chunk is the min. Always returns at least 1.
fn prefill_chunk_size(start_pos: usize, lim: &ChunkLimits) -> usize {
    // Lane B: scores + normed + activated (Phase L quadratic) + the
    // forward's normed.
    let n_b = scores_quad_max_n(start_pos, lim.n_heads, lane_b_linear(lim), lim.lane_b);
    // Binding cap: scores alone, no linear term.
    let n_bind = scores_quad_max_n(start_pos, lim.n_heads, 0, lim.binding_max);
    // Lane A: attn_out + gate + up + the forward's packed hidden, all linear.
    let n_a = (lim.lane_a / lane_a_linear(lim) as u64).max(1) as usize;
    // Lane C: q + k + v + projected, all linear, after the fixed argmax scratch.
    let cc = (lim.n_heads * lim.head_dim * 2
        + lim.n_kv_heads * lim.head_dim * 4
        + lim.embed * 2) as u64;
    let n_c = (lim.lane_c.saturating_sub(lim.fixed_c) / cc).max(1) as usize;
    // Dispatch limit (review #4): wgpu caps each dispatch_workgroups
    // dimension at 65535, and several batch shaders dispatch
    // (n_tokens × per-token groups) in ONE dimension. Bytes alone would
    // allow a 4178-token chunk on a 12 GB card; 16 heads × 4178 = 66848
    // groups → wgpu validation error → panic. Qwen 3B: n ≤ 4095.
    let n_dispatch = (WGPU_MAX_WORKGROUPS_PER_DIM
        / max_workgroups_per_token(lim.n_heads, lim.head_dim, lim.embed))
    .max(1);
    n_b.min(n_bind).min(n_a).min(n_c).min(n_dispatch).max(1)
}

/// Review #12 / #23: largest query `n` for ONE unchunked f32 traced
/// forward (`forward_full_gpu_with_cache_traced`, `forward_full_gpu_traced`)
/// against a `start_pos`-token shard capturing `n_capture_layers` layers.
/// A prefill chunk's constraints ([`prefill_chunk_size`]) plus:
/// - Lane A holds the `n_capture_layers` score captures next to its linear
///   scratch (`attn_out`, `gate`, `up`, hidden): `L·scores + linear ≤ lane_a`
///   — Lane A, not Lane B, because a capture is a copy out of
///   `scratch.scores` on Lane B and wgpu rejects a copy within one buffer;
/// - the readback span holds every capture plus the post-norm hidden:
///   `L·scores + n·embed·2 ≤ readback`.
pub fn f32_traced_query_max(
    start_pos: usize,
    lim: &ChunkLimits,
    n_capture_layers: usize,
    readback: u64,
) -> usize {
    let n_chunk = prefill_chunk_size(start_pos, lim);
    let n_a = scores_quad_max_n_k(
        start_pos, lim.n_heads, n_capture_layers, lane_a_linear(lim), lim.lane_a,
    );
    let n_rb = scores_quad_max_n_k(start_pos, lim.n_heads, n_capture_layers, lim.embed * 2, readback);
    n_chunk.min(n_a).min(n_rb).max(1)
}

/// Review #23: largest `n` for ONE unchunked hidden-capture forward
/// (`forward_full_gpu_with_hidden_capture`, `start_pos = 0`) capturing
/// `n_capture_layers` post-block hidden states. A prefill chunk's
/// constraints plus `L` packed-hidden captures (`n·embed·2` each) on Lane
/// B and `(1 + L)` of them in the readback span.
pub fn hidden_capture_max_n(lim: &ChunkLimits, n_capture_layers: usize, readback: u64) -> usize {
    let n_chunk = prefill_chunk_size(0, lim);
    let n_b = scores_quad_max_n(
        0, lim.n_heads, lane_b_linear(lim) + n_capture_layers * lim.embed * 2, lim.lane_b,
    );
    let per_token_rb = ((1 + n_capture_layers) * lim.embed * 2) as u64;
    let n_rb = (readback / per_token_rb).min(usize::MAX as u64) as usize;
    n_chunk.min(n_b).min(n_rb).max(1)
}

/// Layout of a readback span: `sizes` tiled back to back, each region
/// aligned to [`READBACK_ALIGNMENT`]. Returns `(offset, len)` per region
/// and the span's total length. Pure so the tiling is unit-testable.
pub(super) fn tile_regions(sizes: &[u64]) -> (Vec<(u64, u64)>, u64) {
    let mut regions = Vec::with_capacity(sizes.len());
    let mut total = 0u64;
    for &size in sizes {
        total = total.div_ceil(READBACK_ALIGNMENT) * READBACK_ALIGNMENT;
        regions.push((total, size));
        total += size;
    }
    (regions, total)
}

/// Per-block scratch buffers reused across all dispatches inside a single
/// `forward_block_gpu` call.
///
/// Phase I (vram-heap): the f32 path's BlockScratch fields are sub-
/// allocations of three lane-colored device-local heaps so dispatches
/// inside `forward_block_gpu_inner` never bind R and RW on the same
/// backing buffer.
///
/// Lane assignment differs from `PolarBlockScratch` in one place:
/// `attn_out` lives on Lane A here, not Lane B. The f32 path's
/// `attn_value_batch` dispatch reads scores and writes attn_out
/// directly (the polar path goes through a rotated_buf intermediate),
/// so if both were on Lane B that would be a same-backing R+RW
/// conflict. Moving attn_out to Lane A keeps the conflict graph
/// resolvable.
///
/// - **Lane A (`transient_heap_a`)**: `attn_out`, `gate`, `up`.
/// - **Lane B (`transient_heap_b`)**: `normed`, `activated`, `scores`.
/// - **Lane C (`transient_heap_c`)**: `q`, `k`, `v`, `projected`.
pub struct BlockScratch {
    pub normed: ::vram_heap::VramAllocation,    // [n_tokens, embed_dim] post-rmsnorm scratch
    pub q: ::vram_heap::VramAllocation,         // [n_tokens, n_heads * head_dim]
    pub k: ::vram_heap::VramAllocation,         // [n_tokens, n_kv_heads * head_dim]
    pub v: ::vram_heap::VramAllocation,         // [n_tokens, n_kv_heads * head_dim]
    pub attn_out: ::vram_heap::VramAllocation,  // [n_tokens, n_heads * head_dim]
    pub scores: ::vram_heap::VramAllocation,    // [n_tokens, n_heads, max_seq] attention scores
    pub gate: ::vram_heap::VramAllocation,      // [n_tokens, intermediate]
    pub up: ::vram_heap::VramAllocation,        // [n_tokens, intermediate]
    pub activated: ::vram_heap::VramAllocation, // [n_tokens, intermediate] SiLU(gate)*up
    pub projected: ::vram_heap::VramAllocation, // [n_tokens, embed_dim] both attn-out-proj and FFN-down output reuse this
}

/// Phase D vram-heap variant of `BlockScratch`. Same 10 fields, but
/// each is a sub-allocation of a lane-colored device-local heap so
/// dispatches inside `forward_block_gpu_polar_inner` never bind R and
/// RW on the same backing buffer.
///
/// Lane assignment (lane = which heap the field lives on):
///
/// - **Lane A (`transient_heap_a`)**: shares with `hidden_buf`,
///   `rotated_buf` (Phase C). Fields: `gate`, `up`.
/// - **Lane B (`transient_heap_b`)**: `normed`, `activated`,
///   `attn_out`, `scores`.
/// - **Lane C (`transient_heap_c`, added in Phase D)**: `q`, `k`,
///   `v`, `projected`.
///
/// The coloring solves the conflict graph where each edge is a
/// (R buffer, RW buffer) pair appearing in one dispatch. With
/// hidden + rotated pinned to lane A from Phase C, the graph is not
/// 2-colorable (normed ↔ hidden forces normed off A; q ↔ rotated
/// forces q off A; normed ↔ q forces them apart — three colors
/// needed). See the Phase D plan section in
/// `~/.claude/plans/giggly-chasing-melody.md` for the full derivation.
///
/// RAII Drop on each `VramAllocation` returns the range to its
/// heap's free-list at function exit; coalesce restores each lane to
/// a single full span between polar forward calls.
pub struct PolarBlockScratch {
    pub normed: ::vram_heap::VramAllocation,
    pub q: ::vram_heap::VramAllocation,
    pub k: ::vram_heap::VramAllocation,
    pub v: ::vram_heap::VramAllocation,
    pub attn_out: ::vram_heap::VramAllocation,
    pub scores: ::vram_heap::VramAllocation,
    pub gate: ::vram_heap::VramAllocation,
    pub up: ::vram_heap::VramAllocation,
    pub activated: ::vram_heap::VramAllocation,
    pub projected: ::vram_heap::VramAllocation,
}

impl PolarBlockScratch {
    /// Allocate the 10 polar-path scratch buffers across the 3-lane
    /// heap scheme. See struct docs for lane assignment. Sizes mirror
    /// `BlockScratch::allocate` exactly.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        gpu: &GpuDevice,
        n_tokens: usize,
        embed_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        max_seq: usize,
    ) -> Self {
        let align = ::vram_heap::STORAGE_BUFFER_OFFSET_ALIGNMENT_NVIDIA;
        let f32_bytes = std::mem::size_of::<f32>() as u64;

        let gate = gpu.transient_heap_a.allocate(
            (n_tokens * intermediate * 2) as u64, align, "polar_scratch.gate",
        ).expect("transient_heap_a capacity for polar_scratch.gate");
        let up = gpu.transient_heap_a.allocate(
            (n_tokens * intermediate * 2) as u64, align, "polar_scratch.up",
        ).expect("transient_heap_a capacity for polar_scratch.up");

        let normed = gpu.transient_heap_b.allocate(
            (n_tokens * embed_dim * 2) as u64, align, "polar_scratch.normed",
        ).expect("transient_heap_b capacity for polar_scratch.normed");
        let activated = gpu.transient_heap_b.allocate(
            (n_tokens * intermediate * 2) as u64, align, "polar_scratch.activated",
        ).expect("transient_heap_b capacity for polar_scratch.activated");
        let attn_out = gpu.transient_heap_b.allocate(
            (n_tokens * n_heads * head_dim * 2) as u64, align, "polar_scratch.attn_out",
        ).expect("transient_heap_b capacity for polar_scratch.attn_out");
        let scores = gpu.transient_heap_b.allocate(
            (n_tokens * n_heads * max_seq) as u64 * f32_bytes, align, "polar_scratch.scores",
        ).expect("transient_heap_b capacity for polar_scratch.scores");

        let q = gpu.transient_heap_c.allocate(
            (n_tokens * n_heads * head_dim * 2) as u64, align, "polar_scratch.q",
        ).expect("transient_heap_c capacity for polar_scratch.q");
        let k = gpu.transient_heap_c.allocate(
            (n_tokens * n_kv_heads * head_dim * 2) as u64, align, "polar_scratch.k",
        ).expect("transient_heap_c capacity for polar_scratch.k");
        let v = gpu.transient_heap_c.allocate(
            (n_tokens * n_kv_heads * head_dim * 2) as u64, align, "polar_scratch.v",
        ).expect("transient_heap_c capacity for polar_scratch.v");
        let projected = gpu.transient_heap_c.allocate(
            (n_tokens * embed_dim * 2) as u64, align, "polar_scratch.projected",
        ).expect("transient_heap_c capacity for polar_scratch.projected");

        Self { normed, q, k, v, attn_out, scores, gate, up, activated, projected }
    }
}

impl BlockScratch {
    /// Allocate scratch buffers sized for a single forward of `n_tokens`.
    pub fn allocate(
        gpu: &GpuDevice,
        n_tokens: usize,
        embed_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        max_seq: usize,
    ) -> Self {
        let align = ::vram_heap::STORAGE_BUFFER_OFFSET_ALIGNMENT_NVIDIA;
        let f32_bytes = std::mem::size_of::<f32>() as u64;

        // Lane A: attn_out, gate, up
        let attn_out = gpu.transient_heap_a.allocate(
            (n_tokens * n_heads * head_dim * 2) as u64, align, "scratch.attn_out",
        ).expect("transient_heap_a capacity for scratch.attn_out");
        let gate = gpu.transient_heap_a.allocate(
            (n_tokens * intermediate * 2) as u64, align, "scratch.gate",
        ).expect("transient_heap_a capacity for scratch.gate");
        let up = gpu.transient_heap_a.allocate(
            (n_tokens * intermediate * 2) as u64, align, "scratch.up",
        ).expect("transient_heap_a capacity for scratch.up");

        // Lane B: normed, activated, scores
        let normed = gpu.transient_heap_b.allocate(
            (n_tokens * embed_dim * 2) as u64, align, "scratch.normed",
        ).expect("transient_heap_b capacity for scratch.normed");
        let activated = gpu.transient_heap_b.allocate(
            (n_tokens * intermediate * 2) as u64, align, "scratch.activated",
        ).expect("transient_heap_b capacity for scratch.activated");
        let scores = gpu.transient_heap_b.allocate(
            (n_tokens * n_heads * max_seq) as u64 * f32_bytes, align, "scratch.scores",
        ).expect("transient_heap_b capacity for scratch.scores");

        // Lane C: q, k, v, projected
        let q = gpu.transient_heap_c.allocate(
            (n_tokens * n_heads * head_dim * 2) as u64, align, "scratch.q",
        ).expect("transient_heap_c capacity for scratch.q");
        let k = gpu.transient_heap_c.allocate(
            (n_tokens * n_kv_heads * head_dim * 2) as u64, align, "scratch.k",
        ).expect("transient_heap_c capacity for scratch.k");
        let v = gpu.transient_heap_c.allocate(
            (n_tokens * n_kv_heads * head_dim * 2) as u64, align, "scratch.v",
        ).expect("transient_heap_c capacity for scratch.v");
        let projected = gpu.transient_heap_c.allocate(
            (n_tokens * embed_dim * 2) as u64, align, "scratch.projected",
        ).expect("transient_heap_c capacity for scratch.projected");

        Self { normed, q, k, v, attn_out, scores, gate, up, activated, projected }
    }
}

/// Pure-math tests for the Lane-B prefill chunker. GPU-free — they
/// exercise `lane_b_chunk_size` directly, so they run on CI without a
/// device (unlike the gated parity tests below).
#[cfg(test)]
mod chunk_size_tests {
    use super::{
        f32_traced_query_max, hidden_capture_max_n, max_workgroups_per_token,
        polar_traced_query_max, prefill_chunk_size, tile_regions, ChunkLimits,
        PolarTraceLimits, READBACK_ALIGNMENT, WGPU_MAX_WORKGROUPS_PER_DIM,
    };

    /// Qwen 2.5 3B dims with all lanes at the Phase L 128 MB default and
    /// a typical ~2 GB storage-binding cap.
    fn qwen_limits() -> ChunkLimits {
        ChunkLimits {
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 128,
            embed: 2048,
            intermediate: 11008,
            lane_a: 128 * 1024 * 1024 * 97 / 100,
            lane_b: 128 * 1024 * 1024 * 97 / 100,
            lane_c: 128 * 1024 * 1024 * 97 / 100,
            binding_max: 2 * 1024 * 1024 * 1024 - 4096, // ~2 GiB, typical NVIDIA
            fixed_c: QWEN_FIXED_C,
        }
    }

    /// Qwen 2.5 3B argmax scratch: last-token row + 151936-entry logits + id.
    const QWEN_FIXED_C: u64 = 2048 * 2 + 151_936 * 4 + 4;

    /// The same dims on 12 GB-card lanes (A 512 MiB, B 1.2 GiB, C 256 MiB)
    /// with the default 256 MiB readback heap, at the engine's 97 % slack.
    fn qwen_limits_12gb() -> (ChunkLimits, u64) {
        let lim = ChunkLimits {
            lane_a: (512u64 << 20) * 97 / 100,
            lane_b: (1200u64 << 20) * 97 / 100,
            lane_c: (256u64 << 20) * 97 / 100,
            binding_max: 2u64 << 30,
            ..qwen_limits()
        };
        (lim, (256u64 << 20) * 97 / 100)
    }

    /// Exact per-lane footprints (bytes) of an f32 BlockScratch for `n`
    /// tokens at attention `start`, mirroring `BlockScratch::allocate`.
    fn lane_a_bytes(n: usize, lim: &ChunkLimits) -> u64 {
        let attn_out = (n * lim.n_heads * lim.head_dim * 2) as u64;
        let gate_up = (n * lim.intermediate * 2 * 2) as u64;
        let hidden = (n * lim.embed * 2) as u64; // review #23: packed hidden on Lane A
        attn_out + gate_up + hidden
    }
    fn lane_b_bytes(n: usize, start: usize, lim: &ChunkLimits) -> u64 {
        let normed = (n * lim.embed * 2) as u64;
        let activated = (n * lim.intermediate * 2) as u64;
        let post_norm = (n * lim.embed * 2) as u64; // review #23: normed_buf on Lane B
        scores_bytes(n, start, lim) + normed + activated + post_norm
    }
    fn lane_c_bytes(n: usize, lim: &ChunkLimits) -> u64 {
        let q = (n * lim.n_heads * lim.head_dim * 2) as u64;
        let kv = (n * lim.n_kv_heads * lim.head_dim * 2 * 2) as u64;
        let projected = (n * lim.embed * 2) as u64;
        q + kv + projected + lim.fixed_c // review #23: argmax scratch on Lane C
    }
    fn scores_bytes(n: usize, start: usize, lim: &ChunkLimits) -> u64 {
        (n * lim.n_heads * (start + n) * 4) as u64
    }

    /// Per-token workgroup factor for the fixture's dims (review #4).
    fn wg_per_token(lim: &ChunkLimits) -> usize {
        max_workgroups_per_token(lim.n_heads, lim.head_dim, lim.embed)
    }

    /// True iff a chunk of `n` tokens at `start` violates no constraint —
    /// the three lanes, the single-binding cap, and (review #4) wgpu's
    /// 65535-per-dimension dispatch limit.
    /// Qwen 2.5 3B dims with 12 GB-card lanes (A 512 MiB, B 1.2 GiB,
    /// C 256 MiB), a 2 GiB binding cap and the default 256 MiB readback
    /// heap, all already at the engine's 97 % slack.
    fn qwen_polar_limits(n_capture_layers: usize) -> PolarTraceLimits {
        PolarTraceLimits {
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 128,
            embed: 2048,
            intermediate: 11008,
            lane_a: (512u64 << 20) * 97 / 100,
            lane_b: (1200u64 << 20) * 97 / 100,
            lane_c: (256u64 << 20) * 97 / 100,
            binding_max: 2u64 << 30,
            readback: (256u64 << 20) * 97 / 100,
            n_capture_layers,
        }
    }

    /// Recompute every polar traced-forward constraint from first principles.
    fn polar_fits(n: usize, start: usize, lim: &PolarTraceLimits) -> bool {
        let hh = lim.n_heads * lim.head_dim;
        let scores = (n * lim.n_heads * (start + n) * 4) as u64;
        // Lane A: the linear scratch + one capture per traced layer (review #23).
        let a = scores * lim.n_capture_layers as u64
            + (n * (lim.intermediate * 4 + lim.embed * 2 + hh * 4)) as u64;
        let b = scores + (n * (lim.embed * 2 + lim.intermediate * 2 + hh * 2)) as u64;
        let c = (n * (hh * 2 + lim.n_kv_heads * lim.head_dim * 4 + lim.embed * 2)) as u64;
        let wg = max_workgroups_per_token(lim.n_heads, lim.head_dim, lim.embed);
        a <= lim.lane_a
            && b <= lim.lane_b
            && scores <= lim.binding_max
            && c <= lim.lane_c
            && n * wg <= WGPU_MAX_WORKGROUPS_PER_DIM
            && (lim.n_capture_layers as u64) * scores <= lim.readback
    }

    #[test]
    fn polar_traced_bound_is_maximal_against_every_constraint() {
        let lim = qwen_polar_limits(4);
        for start in [0usize, 100, 1000, 4096, 8000, 30000] {
            let n = polar_traced_query_max(start, &lim);
            assert!(polar_fits(n, start, &lim), "start {start}: n={n} does not fit");
            assert!(!polar_fits(n + 1, start, &lim), "start {start}: n={n} is not maximal");
        }
    }

    #[test]
    fn polar_traced_bound_is_readback_limited_at_the_memex_shape() {
        // Review #12's arithmetic: 4 layers x n x 16 x (4096+n) x 4 B against
        // 0.97 x 256 MiB -> n ~ 234 (the review said ~245 without slack).
        let lim = qwen_polar_limits(4);
        let n = polar_traced_query_max(4096, &lim);
        assert!((220..=250).contains(&n), "n={n}");
        // The readback term is the binding one: with the heap 4x larger the
        // bound grows, with one captured layer it grows too.
        let mut roomy = lim;
        roomy.readback *= 4;
        assert!(polar_traced_query_max(4096, &roomy) > n);
        assert!(polar_traced_query_max(4096, &qwen_polar_limits(1)) > n);
        // Monotone non-increasing in corpus length, never zero.
        let mut prev = usize::MAX;
        for start in (0..32768).step_by(1024) {
            let cur = polar_traced_query_max(start, &lim);
            assert!(cur >= 1 && cur <= prev, "start {start}: {cur} > {prev}");
            prev = cur;
        }
    }

    fn fits_all(n: usize, start: usize, lim: &ChunkLimits) -> bool {
        lane_a_bytes(n, lim) <= lim.lane_a
            && lane_b_bytes(n, start, lim) <= lim.lane_b
            && lane_c_bytes(n, lim) <= lim.lane_c
            && scores_bytes(n, start, lim) <= lim.binding_max
            && n * wg_per_token(lim) <= WGPU_MAX_WORKGROUPS_PER_DIM
    }

    // --- Review #23/#31: the per-forward buffers moved onto the lanes ------

    /// f32 traced forward: a chunk's constraints + L score captures on Lane
    /// A + the readback span `[normed | scores × L]`.
    fn f32_traced_fits(n: usize, start: usize, l: usize, lim: &ChunkLimits, readback: u64) -> bool {
        let scores = scores_bytes(n, start, lim);
        let hidden = (n * lim.embed * 2) as u64;
        fits_all(n, start, lim)
            && lane_a_bytes(n, lim) + scores * l as u64 <= lim.lane_a
            && scores * l as u64 + hidden <= readback
    }

    #[test]
    fn f32_traced_bound_is_maximal_against_every_constraint() {
        let (lim, readback) = qwen_limits_12gb();
        for &l in &[0usize, 1, 4, 36] {
            let mut prev = usize::MAX;
            for &start in &[0usize, 256, 1000, 4096, 16384] {
                let n = f32_traced_query_max(start, &lim, l, readback);
                assert!(n >= 1);
                assert!(f32_traced_fits(n, start, l, &lim, readback), "L={l} start={start}: n={n} overflows");
                if n > 1 {
                    assert!(!f32_traced_fits(n + 1, start, l, &lim, readback), "L={l} start={start}: n={n} not maximal");
                }
                assert!(n <= prev, "L={l} start={start}: {n} > {prev}");
                prev = n;
            }
        }
        // With no captures the bound is exactly a prefill chunk's (the
        // readback holds only the post-norm hidden, never the binding term
        // at these sizes).
        assert_eq!(f32_traced_query_max(4096, &lim, 0, readback), prefill_chunk_size(4096, &lim));
        // Four captured layers against a 4096-token shard: the readback
        // heap binds well below the chunk size, as review #12 found for
        // the polar path.
        let n4 = f32_traced_query_max(4096, &lim, 4, readback);
        assert!(n4 < prefill_chunk_size(4096, &lim), "captures should bind: {n4}");
        assert!(n4 >= 200, "4-layer retrieve query bound collapsed to {n4}");
    }

    /// Hidden-capture forward: a chunk's constraints at start 0 + L packed
    /// hidden captures on Lane B + `(1 + L)` of them in the readback span.
    fn hidden_capture_fits(n: usize, l: usize, lim: &ChunkLimits, readback: u64) -> bool {
        let hidden = (n * lim.embed * 2) as u64;
        fits_all(n, 0, lim)
            && lane_b_bytes(n, 0, lim) + hidden * l as u64 <= lim.lane_b
            && hidden * (1 + l as u64) <= readback
    }

    #[test]
    fn hidden_capture_bound_is_maximal_against_every_constraint() {
        let (lim, readback) = qwen_limits_12gb();
        for &l in &[0usize, 1, 4, 36] {
            let n = hidden_capture_max_n(&lim, l, readback);
            assert!(n >= 1);
            assert!(hidden_capture_fits(n, l, &lim, readback), "L={l}: n={n} overflows");
            if n > 1 {
                assert!(!hidden_capture_fits(n + 1, l, &lim, readback), "L={l}: n={n} not maximal");
            }
        }
        // A gate/steer shim (no per-layer captures, just the post-norm
        // hidden) keeps the full single-dispatch window on a 12 GB card.
        assert_eq!(hidden_capture_max_n(&lim, 0, readback), 4095);
        // Capturing every layer is readback-bound: 37 × 4 KiB per token
        // into 248 MiB.
        let all = hidden_capture_max_n(&lim, 36, readback);
        assert!(all < 4095 && all > 1000, "{all}");
    }

    #[test]
    fn readback_span_tiles_regions_aligned_and_disjoint() {
        let sizes = [4096u64, 68, 100, 0, 8, 1_000_004];
        let (regions, total) = tile_regions(&sizes);
        assert_eq!(regions.len(), sizes.len());
        let mut end = 0u64;
        for (i, &(off, len)) in regions.iter().enumerate() {
            assert_eq!(len, sizes[i]);
            assert_eq!(off % READBACK_ALIGNMENT, 0, "region {i} offset {off} unaligned");
            assert!(off >= end, "region {i} overlaps its predecessor");
            end = off + len;
        }
        assert_eq!(total, end);
        assert_eq!(total % 4, 0, "span length must be copy-aligned");
        // An empty layout is legal (no captured layers).
        assert_eq!(tile_regions(&[]), (Vec::new(), 0));
    }

    #[test]
    fn fits_all_constraints_is_maximal_and_shrinks() {
        let lim = qwen_limits();
        let mut prev = usize::MAX;
        for &start in &[0usize, 256, 1000, 2000, 4000, 50_000] {
            let n = prefill_chunk_size(start, &lim);

            // (a) never zero.
            assert!(n >= 1, "start={start}: chunk size starved to 0");

            // (b) the chosen chunk fits EVERY constraint...
            assert!(fits_all(n, start, &lim), "start={start}: chunk n={n} overflows");
            // ...and is maximal — one more token violates something
            // (above the n>=1 floor).
            if n > 1 {
                assert!(!fits_all(n + 1, start, &lim), "start={start}: chunk n={n} not maximal");
            }

            // (c) monotonically non-increasing as the attention window grows.
            assert!(n <= prev, "start={start}: chunk n={n} grew vs prev {prev}");
            prev = n;
        }
    }

    #[test]
    fn scales_with_lane_b_budget() {
        let mut small = qwen_limits();
        small.lane_b = 128 * 1024 * 1024;
        let mut big = qwen_limits();
        big.lane_b = 512 * 1024 * 1024;
        // Open up A/C so Lane B is the binding constraint in both cases.
        big.lane_a = u64::MAX;
        big.lane_c = u64::MAX;
        small.lane_a = u64::MAX;
        small.lane_c = u64::MAX;
        let n_small = prefill_chunk_size(0, &small);
        let n_big = prefill_chunk_size(0, &big);
        assert!(n_big > n_small, "bigger Lane B should allow a bigger chunk: {n_big} vs {n_small}");
    }

    #[test]
    fn binding_cap_clamps_when_lane_b_is_huge() {
        // Phase M scenario: device-derived Lane B larger than the ~2 GB
        // single-binding limit. The scores binding must still fit it.
        let mut lim = qwen_limits();
        // Review #4: with Qwen's 16 heads the dispatch limit (n ≤ 4095) is
        // tighter than a ~2 GB binding cap (~5.8k tokens at start 0) — at
        // this geometry the dispatch bound always wins. Use a smaller
        // illustrative cap (256 MiB → 2048 tokens at start 0) so this test
        // keeps exercising the binding constraint specifically.
        lim.binding_max = 256 * 1024 * 1024;
        lim.lane_b = 16 * 1024 * 1024 * 1024; // 16 GB lane
        lim.lane_a = u64::MAX;
        lim.lane_c = u64::MAX;
        for &start in &[0usize, 1000, 10_000] {
            let n = prefill_chunk_size(start, &lim);
            assert!(
                scores_bytes(n, start, &lim) <= lim.binding_max,
                "start={start}: scores binding {} exceeds cap {}",
                scores_bytes(n, start, &lim),
                lim.binding_max,
            );
            // Maximality against the binding cap specifically.
            assert!(
                scores_bytes(n + 1, start, &lim) > lim.binding_max,
                "start={start}: n={n} not maximal against binding cap",
            );
        }
    }

    #[test]
    fn small_lane_a_binds_before_lane_b() {
        // Lane A holds gate+up (~44 KB/token at Qwen 3B) — with a small
        // Lane A and a huge Lane B, the linear Lane A constraint must win.
        let mut lim = qwen_limits();
        lim.lane_a = 64 * 1024 * 1024;
        lim.lane_b = 4 * 1024 * 1024 * 1024;
        let n = prefill_chunk_size(0, &lim);
        assert!(lane_a_bytes(n, &lim) <= lim.lane_a, "chunk n={n} overflows Lane A");
        assert!(
            lane_a_bytes(n + 1, &lim) > lim.lane_a,
            "n={n} not maximal against Lane A",
        );
    }

    // --- Review #4: the wgpu 65535 dispatch-dimension limit ---------------

    #[test]
    fn workgroups_per_token_pins_the_dispatch_formulas() {
        // Qwen 2.5 3B: softmax's n·n_heads is the worst site → 16/token.
        assert_eq!(max_workgroups_per_token(16, 128, 2048), 16);
        // A wide, few-headed model is embed-bound: add_batch n·embed/256 → 64.
        assert_eq!(max_workgroups_per_token(8, 128, 16384), 64);
        // Never zero (the chunker divides by it).
        assert!(max_workgroups_per_token(1, 2, 2) >= 1);
    }

    #[test]
    fn dispatch_limit_clamps_when_lanes_are_huge() {
        // The memex scenario: a 12 GB card's derived Lane B allowed a
        // 4178-token chunk; 16 × 4178 = 66848 > 65535 → wgpu panic. With
        // every byte budget effectively unlimited, the dispatch limit must
        // be what binds: 65535 / 16 = 4095.
        let mut lim = qwen_limits();
        lim.lane_a = 16 * 1024 * 1024 * 1024;
        lim.lane_b = 16 * 1024 * 1024 * 1024;
        lim.lane_c = 16 * 1024 * 1024 * 1024;
        lim.binding_max = 16 * 1024 * 1024 * 1024;
        for &start in &[0usize, 1000] {
            let n = prefill_chunk_size(start, &lim);
            assert_eq!(n, 4095, "start={start}: dispatch limit should bind at 4095, got {n}");
            assert!(n * 16 <= WGPU_MAX_WORKGROUPS_PER_DIM);
            assert!((n + 1) * 16 > WGPU_MAX_WORKGROUPS_PER_DIM);
            assert!(fits_all(n, start, &lim) && !fits_all(n + 1, start, &lim));
        }
        // And the embed-bound model gets the tighter bound: 65535 / 64 = 1023.
        lim.n_heads = 8;
        lim.embed = 16384;
        assert_eq!(prefill_chunk_size(0, &lim), 1023);
    }

    #[test]
    fn default_prefill_time_caps_bound_wide_and_long_context_submissions() {
        use super::{
            default_prefill_time_cap_at, DEFAULT_PREFILL_MAX_CHUNK,
            WIDE_MODEL_LONG_CTX_PREFILL_MAX_CHUNK, WIDE_MODEL_PREFILL_MAX_CHUNK,
        };
        // Compact models (< 3072 embed_dim, e.g. Qwen 0.5B..3B) default to 64.
        assert_eq!(default_prefill_time_cap_at(896, 0), DEFAULT_PREFILL_MAX_CHUNK);
        assert_eq!(default_prefill_time_cap_at(2048, 4096), DEFAULT_PREFILL_MAX_CHUNK);
        // 7B/8B+ models (embed_dim >= 3072: Phi-3 3072, Qwen 7B 3584,
        // Ministral/Llama 8B 4096, Qwen 14B 5120) cap to 16 (`TILE_N = 16`)
        // below 2048 context tokens and 8 at >= 2048 context tokens so WDDM
        // 2.0s TDR never trips on 8 GB Windows GPUs (`c-085`).
        assert_eq!(default_prefill_time_cap_at(3584, 0), WIDE_MODEL_PREFILL_MAX_CHUNK);
        assert_eq!(default_prefill_time_cap_at(4096, 2047), WIDE_MODEL_PREFILL_MAX_CHUNK);
        assert_eq!(
            default_prefill_time_cap_at(4096, 2048),
            WIDE_MODEL_LONG_CTX_PREFILL_MAX_CHUNK
        );
        assert_eq!(
            default_prefill_time_cap_at(5120, 8192),
            WIDE_MODEL_LONG_CTX_PREFILL_MAX_CHUNK
        );
    }
}

/// Default upper bound on tokens per prefill submission for compact models
/// (`embed_dim < 3072`; see [`prefill_time_cap_at`]).
pub const DEFAULT_PREFILL_MAX_CHUNK: usize = 64;
/// Default prefill chunk cap for 7B/8B+ models (`embed_dim >= 3072`, matching
/// `matmul_shared`'s `TILE_N = 16` tile width) below `2048` context tokens.
/// Measured on RTX 2080 SUPER + `Ministral-3-8B` (`c-085`): 64-token chunks
/// reached `1.68s` at `start_pos = 1536` and crossed Windows' 2.0s WDDM TDR
/// reset past `start_pos ≈ 2000`; 16-token chunks keep submissions at
/// `280..915 ms` with `<1%` submit overhead.
pub const WIDE_MODEL_PREFILL_MAX_CHUNK: usize = 16;
/// Long-context (`start_pos >= 2048`) prefill chunk cap for 7B/8B+ models
/// (`embed_dim >= 3072`), keeping per-submit GPU hold time `< 1.1s` even when
/// an 8K KV slab experiences WDDM PCIe paging on an 8 GB Windows GPU.
pub const WIDE_MODEL_LONG_CTX_PREFILL_MAX_CHUNK: usize = 8;

const WIDE_MODEL_EMBED_THRESHOLD: usize = 3072;
const WIDE_MODEL_LONG_CTX_START_POS: usize = 2048;

fn default_prefill_time_cap_at(embed_dim: usize, start_pos: usize) -> usize {
    if embed_dim >= WIDE_MODEL_EMBED_THRESHOLD {
        if start_pos >= WIDE_MODEL_LONG_CTX_START_POS {
            WIDE_MODEL_LONG_CTX_PREFILL_MAX_CHUNK
        } else {
            WIDE_MODEL_PREFILL_MAX_CHUNK
        }
    } else {
        DEFAULT_PREFILL_MAX_CHUNK
    }
}

/// Upper bound on tokens per prefill GPU submission, by TIME rather than
/// memory. One submission cannot be interrupted; on Windows, holding the
/// GPU for seconds starves other clients (the browser drawing the chat
/// page, the desktop), and the driver watchdog (TDR, ~2 s) resets the
/// whole GPU: "device lost". `CORTEX_PREFILL_MAX_CHUNK` overrides (minimum 1).
#[allow(dead_code)]
pub fn prefill_time_cap() -> usize {
    prefill_time_cap_for(0)
}

/// Width-aware [`prefill_time_cap`] at `start_pos = 0`.
pub fn prefill_time_cap_for(embed_dim: usize) -> usize {
    prefill_time_cap_at(embed_dim, 0)
}

/// Width- and context-position-aware [`prefill_time_cap`]: defaults to `16`
/// tokens (`8` once `start_pos >= 2048`) when `embed_dim >= 3072` (7B/8B+
/// models) and `64` otherwise, unless overridden by `CORTEX_PREFILL_MAX_CHUNK`.
pub fn prefill_time_cap_at(embed_dim: usize, start_pos: usize) -> usize {
    let default_cap = default_prefill_time_cap_at(embed_dim, start_pos);
    std::env::var("CORTEX_PREFILL_MAX_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_cap)
        .max(1)
}

impl GpuEngine {
    /// Largest token count whose f32 `BlockScratch` fits ALL transient
    /// lanes AND the device's single-binding limit at the given attention
    /// start position. See [`prefill_chunk_size`] for the four constraints.
    ///
    /// Phase L replaced the stale 512 MB `SCORES_BUDGET_BYTES` constant
    /// (cortex-cloud's old `safe_chunk_size`) with a live read of Lane B
    /// capacity. Phase M extends it: lanes are now sized independently
    /// from the device budget, so Lane A/C linear footprints and
    /// `max_storage_buffer_binding_size` (~2 GB; the cap on the single
    /// `scores` binding) are checked too. The chunker auto-adapts to
    /// whatever the heaps are sized to, on any GPU.
    pub fn safe_prefill_chunk_size(&self, start_pos: usize) -> usize {
        prefill_chunk_size(start_pos, &self.chunk_limits(false))
            .min(prefill_time_cap_at(self.embed_dim(), start_pos))
    }

    /// The f32 lane geometry for this model. `from_capacity` sizes the
    /// lanes from their nominal capacity (pure geometry — the number the
    /// HTTP layer and an engine assert must agree on); otherwise from what
    /// is free right now. ~3% slack against alignment padding /
    /// fragmentation. With one forward at a time (cortex-cloud's gpu_gate,
    /// review #7) the lanes are freshly empty at a forward's start (RAII
    /// dropped the prior scratch) and the two agree; sizing chunks from
    /// what is actually free means a caller that runs outside the gate at
    /// least gets chunks that fit next to whatever is resident, instead of
    /// a lane-capacity panic in BlockScratch.
    fn chunk_limits(&self, from_capacity: bool) -> ChunkLimits {
        let attn0 = self.cpu.blocks()[0].attention();
        let embed = self.embed_dim();
        let intermediate = self.cpu.blocks()[0]
            .ffn()
            .as_any()
            .downcast_ref::<crate::layers::swiglu::SwiGLU>()
            .map(|f| f.intermediate_size())
            .unwrap_or(embed * 4);
        let lane = |heap: &::vram_heap::VramHeap| {
            if from_capacity { heap.capacity() } else { heap.available() }
        };
        ChunkLimits {
            n_heads: attn0.n_heads(),
            n_kv_heads: attn0.n_kv_heads(),
            head_dim: attn0.head_dim(),
            embed,
            intermediate,
            lane_a: lane(&self.gpu.transient_heap_a) * 97 / 100,
            lane_b: lane(&self.gpu.transient_heap_b) * 97 / 100,
            lane_c: lane(&self.gpu.transient_heap_c) * 97 / 100,
            binding_max: self.gpu.device.limits().max_storage_buffer_binding_size as u64,
            // Review #23: the greedy forwards' argmax scratch on Lane C.
            fixed_c: (embed * 2 + self.cpu.vocab_size() * 4 + 4) as u64,
        }
    }

    /// `host_readback_heap` bytes a forward may tile into its readback
    /// span, at the same 97 % slack as the lanes.
    fn readback_budget(&self) -> u64 {
        self.gpu.host_readback_heap.capacity() * 97 / 100
    }

    /// Review #23: largest input (in tokens) ONE unchunked hidden-capture
    /// forward (`forward_full_gpu_with_hidden_capture`) may carry while
    /// capturing `n_capture_layers` post-block hidden states — the shim
    /// embed / gate / steer prefill. Includes the single-dispatch cap
    /// (review #4). The HTTP layer converts it to 400
    /// `context_length_exceeded`; the forward asserts it as a backstop.
    pub fn max_hidden_capture_tokens(&self, n_capture_layers: usize) -> usize {
        hidden_capture_max_n(&self.chunk_limits(true), n_capture_layers, self.readback_budget())
    }

    /// Largest token count a SINGLE unchunked forward may carry before
    /// some batch shader's dispatch exceeds wgpu's 65535-per-dimension cap
    /// (review #4). Chunked prefills get this bound automatically via
    /// [`Self::safe_prefill_chunk_size`]; callers that run one forward
    /// (hidden-capture shims, the polar traced retrieve query, the polar
    /// chat prompt) must bound their input by this. Qwen 2.5 3B: 4095.
    pub fn max_single_dispatch_tokens(&self) -> usize {
        let attn0 = self.cpu.blocks()[0].attention();
        (WGPU_MAX_WORKGROUPS_PER_DIM
            / max_workgroups_per_token(attn0.n_heads(), attn0.head_dim(), self.embed_dim()))
        .max(1)
    }

    /// Review #12: largest retrieve query (in tokens) that ONE unchunked
    /// traced forward can run against a `corpus_len`-token shard while
    /// capturing `n_capture_layers` layers of pre-softmax scores.
    ///
    /// * `polar = false` (`forward_full_gpu_with_cache_traced`): the forward
    ///   allocates one f32 `BlockScratch` at `start_pos = corpus_len`, one
    ///   score capture per traced layer on Lane A and a readback span for
    ///   them — [`f32_traced_query_max`]. (Before review #23 the captures
    ///   and stagings were raw, unbudgeted buffers and the bound was just
    ///   a prefill chunk's.)
    /// * `polar = true` (`forward_full_gpu_polar_traced`): the polar
    ///   scratch layout plus one `host_readback_heap` staging of
    ///   `n·n_heads·(corpus+n)·4` bytes PER captured layer —
    ///   [`polar_traced_query_max`]. Before #12 the engine bounded a single
    ///   layer's scores against lane B only; the stagings for four layers
    ///   exhausted the 256 MiB readback heap at ~245 query tokens against a
    ///   4096-token shard and panicked the worker.
    ///
    /// The HTTP layer converts this to `400 context_length_exceeded`; the
    /// traced forwards assert against the same number as a backstop. Both
    /// bounds are computed from lane *capacity* (pure geometry) because
    /// the HTTP layer evaluates them outside the GPU region — both sides
    /// must agree on one number.
    pub fn max_traced_query_tokens(
        &self,
        corpus_len: usize,
        n_capture_layers: usize,
        polar: bool,
    ) -> usize {
        if !polar {
            return f32_traced_query_max(
                corpus_len, &self.chunk_limits(true), n_capture_layers, self.readback_budget(),
            );
        }
        let attn0 = self.cpu.blocks()[0].attention();
        let embed = self.embed_dim();
        let intermediate = self.cpu.blocks()[0]
            .ffn()
            .as_any()
            .downcast_ref::<crate::layers::swiglu::SwiGLU>()
            .map(|f| f.intermediate_size())
            .unwrap_or(embed * 4);
        let lim = PolarTraceLimits {
            n_heads: attn0.n_heads(),
            n_kv_heads: attn0.n_kv_heads(),
            head_dim: attn0.head_dim(),
            embed,
            intermediate,
            lane_a: self.gpu.transient_heap_a.capacity() * 97 / 100,
            lane_b: self.gpu.transient_heap_b.capacity() * 97 / 100,
            lane_c: self.gpu.transient_heap_c.capacity() * 97 / 100,
            binding_max: self.gpu.device.limits().max_storage_buffer_binding_size as u64,
            readback: self.gpu.host_readback_heap.capacity() * 97 / 100,
            n_capture_layers,
        };
        polar_traced_query_max(corpus_len, &lim)
    }
}

/// Review #12: lane / heap geometry of one unchunked polar traced forward
/// (`forward_full_gpu_polar_traced`). Mirrors `PolarBlockScratch::allocate`
/// plus that function's own per-call buffers (packed hidden and `rotated`
/// on Lane A; one readback staging per captured layer). Keep in sync.
#[derive(Clone, Copy, Debug)]
pub struct PolarTraceLimits {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub embed: usize,
    pub intermediate: usize,
    pub lane_a: u64,
    pub lane_b: u64,
    pub lane_c: u64,
    pub binding_max: u64,
    /// `host_readback_heap` bytes available to the score stagings.
    pub readback: u64,
    pub n_capture_layers: usize,
}

/// Largest query length `n` whose polar traced forward fits every
/// constraint at corpus length `start_pos` (scores = `n·n_heads·(start+n)·4`):
/// - Lane A: gate + up (`inter·2` each), packed hidden (`embed·2`),
///   rotated (`n_heads·head_dim·4`) linear, plus — review #23 — one
///   score-sized capture per traced layer;
/// - Lane B: normed (`embed·2`) + activated (`inter·2`) + attn_out
///   (`n_heads·head_dim·2`) linear, plus scores;
/// - storage-binding cap: scores alone (bound as one buffer);
/// - Lane C, linear: q + k + v + projected (same as the f32 layout);
/// - dispatch: `n ≤ 65535 / max_workgroups_per_token`;
/// - readback: `n_capture_layers · scores ≤ readback`.
pub fn polar_traced_query_max(start_pos: usize, lim: &PolarTraceLimits) -> usize {
    let hh = lim.n_heads * lim.head_dim;
    let n_b = scores_quad_max_n(
        start_pos, lim.n_heads, lim.embed * 2 + lim.intermediate * 2 + hh * 2, lim.lane_b,
    );
    let n_bind = scores_quad_max_n(start_pos, lim.n_heads, 0, lim.binding_max);
    // Lane A: the linear scratch plus one capture per traced layer (review
    // #23 — a capture is a copy out of Lane B's `scratch.scores`, and wgpu
    // rejects a copy within one buffer, so it cannot live on Lane B).
    let n_a = scores_quad_max_n_k(
        start_pos, lim.n_heads, lim.n_capture_layers,
        lim.intermediate * 4 + lim.embed * 2 + hh * 4, lim.lane_a,
    );
    let cc = (hh * 2 + lim.n_kv_heads * lim.head_dim * 4 + lim.embed * 2) as u64;
    let n_c = (lim.lane_c / cc).max(1) as usize;
    let n_dispatch = (WGPU_MAX_WORKGROUPS_PER_DIM
        / max_workgroups_per_token(lim.n_heads, lim.head_dim, lim.embed))
    .max(1);
    let per_layer = lim.readback / lim.n_capture_layers.max(1) as u64;
    let n_rb = scores_quad_max_n(start_pos, lim.n_heads, 0, per_layer);
    n_b.min(n_bind).min(n_a).min(n_c).min(n_dispatch).min(n_rb).max(1)
}
