// Single-pass decode GQA attention (n_tokens == 1, head_dim <= 256).
// Collapses attn_score + softmax + attn_value into ONE compute dispatch
// (saving 2 passes per layer = 48–72 passes per decode token) and
// parallelizes V-accumulation across both d_pair AND time (split-K within
// the 256-thread workgroup).
//
// Buffers:
//   q:       packed f16 [n_heads, head_dim/2] u32
//   k_cache: packed f16 [max_seq, n_kv_heads * head_dim/2] u32
//   v_cache: packed f16 [max_seq, n_kv_heads * head_dim/2] u32
//   scores:  f32 [n_heads, scores_stride] scratch (holds per-head scores/weights)
//   output:  packed f16 [n_heads, head_dim/2] u32

struct Params {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,        // start_pos + 1
    scores_stride: u32,  // >= seq_len
    heads_per_kv: u32,
    kv_dim_half: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read>       q:       array<u32>;
@group(0) @binding(1) var<storage, read>       k_cache: array<u32>;
@group(0) @binding(2) var<storage, read>       v_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores:  array<f32>;
@group(0) @binding(4) var<storage, read_write> output:  array<u32>;
@group(0) @binding(5) var<uniform>             params:  Params;

const WG: u32 = 256u;
var<workgroup> q_lo: array<f32, 128>;
var<workgroup> q_hi: array<f32, 128>;
var<workgroup> red:  array<f32, WG>;
// Split-K V accumulation scratch (max 256 threads = 256 pairs of f32).
var<workgroup> v_lo: array<f32, WG>;
var<workgroup> v_hi: array<f32, WG>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= params.n_heads) { return; }

    let tid = lid.x;
    let hd_half = params.head_dim >> 1u;
    let kv_h = head / params.heads_per_kv;
    let kv_off = kv_h * hd_half;
    let score_base = head * params.scores_stride;
    let seq_len = params.seq_len;

    // 1. Load Q into shared memory once.
    if (tid < hd_half) {
        let qp = unpack2x16float(q[head * hd_half + tid]);
        q_lo[tid] = qp.x;
        q_hi[tid] = qp.y;
    }
    workgroupBarrier();

    // 2. Scores: s_t = (Q · K_t) * scale, tracking local max.
    var local_max: f32 = -1.0e30;
    var t = tid;
    while (t < seq_len) {
        let k_base = t * params.kv_dim_half + kv_off;
        var dot_val: f32 = 0.0;
        for (var i: u32 = 0u; i < hd_half; i = i + 1u) {
            let kp = unpack2x16float(k_cache[k_base + i]);
            dot_val = fma(q_lo[i], kp.x, fma(q_hi[i], kp.y, dot_val));
        }
        let s = dot_val * params.scale;
        scores[score_base + t] = s;
        local_max = max(local_max, s);
        t += WG;
    }
    red[tid] = local_max;
    workgroupBarrier();

    var stride = WG >> 1u;
    while (stride > 0u) {
        if (tid < stride) {
            red[tid] = max(red[tid], red[tid + stride]);
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let row_max = red[0u];
    workgroupBarrier();

    // 3. Softmax exp + sum.
    var local_sum: f32 = 0.0;
    t = tid;
    while (t < seq_len) {
        let e = exp(scores[score_base + t] - row_max);
        scores[score_base + t] = e;
        local_sum += e;
        t += WG;
    }
    red[tid] = local_sum;
    workgroupBarrier();

    stride = WG >> 1u;
    while (stride > 0u) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let inv_sum = select(0.0, 1.0 / red[0u], red[0u] > 0.0);
    workgroupBarrier();

    // 4. Split-K parallel weighted V sum across all 256 threads.
    // Partition 256 threads as (split, d_pair) where n_splits = WG / hd_half.
    // (For head_dim=128 → hd_half=64 → 4 splits; head_dim=64 → 8 splits.)
    let n_splits = WG / hd_half;
    let active_threads = n_splits * hd_half;
    var acc_lo: f32 = 0.0;
    var acc_hi: f32 = 0.0;
    if (tid < active_threads) {
        let split = tid / hd_half;
        let d_pair = tid % hd_half;
        let v_col = kv_off + d_pair;
        var tt = split;
        while (tt < seq_len) {
            let w = scores[score_base + tt];
            let vp = unpack2x16float(v_cache[tt * params.kv_dim_half + v_col]);
            acc_lo = fma(w, vp.x, acc_lo);
            acc_hi = fma(w, vp.y, acc_hi);
            tt += n_splits;
        }
    }
    v_lo[tid] = acc_lo;
    v_hi[tid] = acc_hi;
    workgroupBarrier();

    if (tid < hd_half) {
        var sum_lo: f32 = 0.0;
        var sum_hi: f32 = 0.0;
        for (var s: u32 = 0u; s < n_splits; s = s + 1u) {
            let idx = s * hd_half + tid;
            sum_lo += v_lo[idx];
            sum_hi += v_hi[idx];
        }
        output[head * hd_half + tid] = pack2x16float(vec2<f32>(sum_lo * inv_sum, sum_hi * inv_sum));
    }
}
