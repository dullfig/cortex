// Flash-Decoding Pass 1: split-KV online-softmax decode attention (n_tokens == 1, head_dim <= 256).
// Dispatched as (n_heads, N_SPLITS / 4, 1) with @workgroup_size(128) = 4 warps of 32 lanes.
// Each 32-lane warp owns ONE (head, split) pair (N_SPLITS = 32 -> 1,024 warps on a 32-head model):
//   - Q and running online-softmax accumulators (m, l, o) stay 100% in registers.
//   - Zero shared memory and zero workgroupBarrier()s in the entire pass.
//   - 100% coalesced 128-byte K and V cache loads along head_dim.
//   - Zero intermediate `scores` buffer writes/reads.
// Writes unnormalized partial output `o` [n_heads, N_SPLITS, head_dim] f32 and
// partial softmax state `(m, l)` [n_heads, N_SPLITS, 2] f32 for Pass 2.
// Requires subgroup_size == 32.

struct Params {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scores_stride: u32,  // unused in flash path (kept for uniform ABI parity)
    heads_per_kv: u32,
    kv_dim_half: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read>       q:          array<u32>;
@group(0) @binding(1) var<storage, read>       k_cache:    array<u32>;
@group(0) @binding(2) var<storage, read>       v_cache:    array<u32>;
@group(0) @binding(3) var<storage, read_write> partial_o:  array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_ml: array<vec2<f32>>;
@group(0) @binding(5) var<uniform>             params:     Params;

const N_SPLITS: u32 = 32u;

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= params.n_heads) { return; }

    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let split = wid.y * 4u + warp;
    if (split >= N_SPLITS) { return; }

    let seq_len = params.seq_len;
    let chunk = (seq_len + N_SPLITS - 1u) / N_SPLITS;
    let t_start = split * chunk;
    let t_end = min(t_start + chunk, seq_len);

    let ml_idx = head * N_SPLITS + split;
    if (t_start >= t_end) {
        if (lane == 0u) {
            partial_ml[ml_idx] = vec2<f32>(-1.0e30, 0.0);
        }
        return;
    }

    let hd_half = params.head_dim >> 1u;
    let kv_h = head / params.heads_per_kv;
    let kv_off = kv_h * hd_half;
    let q_base = head * hd_half;

    let i0 = lane;
    let i1 = lane + 32u;
    let i2 = lane + 64u;
    let i3 = lane + 96u;
    let has0 = i0 < hd_half;
    let has1 = i1 < hd_half;
    let has2 = i2 < hd_half;
    let has3 = i3 < hd_half;

    // Load Q into per-lane registers once (supports head_dim <= 256).
    let q0 = select(vec2<f32>(0.0), unpack2x16float(q[q_base + select(0u, i0, has0)]), has0);
    let q1 = select(vec2<f32>(0.0), unpack2x16float(q[q_base + select(0u, i1, has1)]), has1);
    let q2 = select(vec2<f32>(0.0), unpack2x16float(q[q_base + select(0u, i2, has2)]), has2);
    let q3 = select(vec2<f32>(0.0), unpack2x16float(q[q_base + select(0u, i3, has3)]), has3);

    var m: f32 = -1.0e30;
    var l: f32 = 0.0;
    var o0 = vec2<f32>(0.0);
    var o1 = vec2<f32>(0.0);
    var o2 = vec2<f32>(0.0);
    var o3 = vec2<f32>(0.0);

    for (var t: u32 = t_start; t < t_end; t = t + 1u) {
        let kv_base = t * params.kv_dim_half + kv_off;

        // 1. Coalesced K load + partial Q·K dot in registers.
        var dot_part: f32 = 0.0;
        if (has0) {
            let k0 = unpack2x16float(k_cache[kv_base + i0]);
            dot_part = fma(q0.x, k0.x, fma(q0.y, k0.y, dot_part));
        }
        if (has1) {
            let k1 = unpack2x16float(k_cache[kv_base + i1]);
            dot_part = fma(q1.x, k1.x, fma(q1.y, k1.y, dot_part));
        }
        if (has2) {
            let k2 = unpack2x16float(k_cache[kv_base + i2]);
            dot_part = fma(q2.x, k2.x, fma(q2.y, k2.y, dot_part));
        }
        if (has3) {
            let k3 = unpack2x16float(k_cache[kv_base + i3]);
            dot_part = fma(q3.x, k3.x, fma(q3.y, k3.y, dot_part));
        }

        // Warp-uniform attention logit + online softmax update.
        let s = subgroupAdd(dot_part) * params.scale;
        let m_new = max(m, s);
        let alpha = exp(m - m_new);
        let beta = exp(s - m_new);
        l = l * alpha + beta;
        m = m_new;

        // 2. Coalesced V load + rescaled accumulation in registers.
        if (has0) {
            let v0 = unpack2x16float(v_cache[kv_base + i0]);
            o0 = o0 * alpha + v0 * beta;
        }
        if (has1) {
            let v1 = unpack2x16float(v_cache[kv_base + i1]);
            o1 = o1 * alpha + v1 * beta;
        }
        if (has2) {
            let v2 = unpack2x16float(v_cache[kv_base + i2]);
            o2 = o2 * alpha + v2 * beta;
        }
        if (has3) {
            let v3 = unpack2x16float(v_cache[kv_base + i3]);
            o3 = o3 * alpha + v3 * beta;
        }
    }

    // Write unnormalized partial output and (m, l) for Pass 2.
    let o_base = ml_idx * params.head_dim;
    if (has0) {
        partial_o[o_base + (i0 << 1u)]      = o0.x;
        partial_o[o_base + (i0 << 1u) + 1u] = o0.y;
    }
    if (has1) {
        partial_o[o_base + (i1 << 1u)]      = o1.x;
        partial_o[o_base + (i1 << 1u) + 1u] = o1.y;
    }
    if (has2) {
        partial_o[o_base + (i2 << 1u)]      = o2.x;
        partial_o[o_base + (i2 << 1u) + 1u] = o2.y;
    }
    if (has3) {
        partial_o[o_base + (i3 << 1u)]      = o3.x;
        partial_o[o_base + (i3 << 1u) + 1u] = o3.y;
    }
    if (lane == 0u) {
        partial_ml[ml_idx] = vec2<f32>(m, l);
    }
}
