// Subgroup-accelerated single-pass decode GQA attention (n_tokens == 1, head_dim <= 256).
// Fixes the 32x uncoalesced K-cache stride of the portable attn_decode.wgsl:
//   - 8 warps of 32 lanes per workgroup (256 threads).
//   - Phase 2 (Q · K): each 32-lane warp collaborates on ONE timestep `t`, with
//     consecutive lanes reading consecutive `k_cache[t, kv_h, i]` words
//     (100% coalesced 128-byte cache lines) and reducing via `subgroupAdd`.
//   - Phase 3 (softmax): warp-level `subgroupAdd` reduces barrier count from 9 to 2.
//   - Phase 4 (weighted V): coalesced split-K across `d_pair = tid % hd_half`.
// Requires subgroup_size == 32.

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
const WARPS: u32 = 8u;

var<workgroup> q_lo: array<f32, 128>;
var<workgroup> q_hi: array<f32, 128>;
var<workgroup> warp_red: array<f32, WARPS>;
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
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let hd_half = params.head_dim >> 1u;
    let kv_h = head / params.heads_per_kv;
    let kv_off = kv_h * hd_half;
    let score_base = head * params.scores_stride;
    let seq_len = params.seq_len;

    // 1. Load Q into shared memory once (coalesced).
    if (tid < hd_half) {
        let qp = unpack2x16float(q[head * hd_half + tid]);
        q_lo[tid] = qp.x;
        q_hi[tid] = qp.y;
    }
    workgroupBarrier();

    // 2. Scores: 8 warps process 8 timesteps in parallel; within each warp,
    //    32 consecutive lanes read consecutive head_dim/2 words of K_t
    //    (100% coalesced 128-byte loads) and sum via subgroupAdd.
    var warp_max: f32 = -1.0e30;
    var t = warp;
    while (t < seq_len) {
        let k_base = t * params.kv_dim_half + kv_off;
        var dot_part: f32 = 0.0;
        var i = lane;
        while (i < hd_half) {
            let kp = unpack2x16float(k_cache[k_base + i]);
            dot_part = fma(q_lo[i], kp.x, fma(q_hi[i], kp.y, dot_part));
            i += 32u;
        }
        let s = subgroupAdd(dot_part) * params.scale;
        if (lane == 0u) {
            scores[score_base + t] = s;
            warp_max = max(warp_max, s);
        }
        t += WARPS;
    }
    if (lane == 0u) {
        warp_red[warp] = warp_max;
    }
    workgroupBarrier();

    var row_max: f32 = warp_red[0u];
    for (var w: u32 = 1u; w < WARPS; w = w + 1u) {
        row_max = max(row_max, warp_red[w]);
    }
    // Every warp must finish reading the maxima before lane 0 of any warp
    // overwrites warp_red with its partial sum (audit 2026-12-25, #14).
    workgroupBarrier();

    // 3. Softmax exp + sum (coalesced across 256 threads, subgroup-reduced).
    var local_sum: f32 = 0.0;
    var st = tid;
    while (st < seq_len) {
        let e = exp(scores[score_base + st] - row_max);
        scores[score_base + st] = e;
        local_sum += e;
        st += WG;
    }
    let w_sum = subgroupAdd(local_sum);
    if (lane == 0u) {
        warp_red[warp] = w_sum;
    }
    workgroupBarrier();

    var total_sum: f32 = 0.0;
    for (var w: u32 = 0u; w < WARPS; w = w + 1u) {
        total_sum += warp_red[w];
    }
    let inv_sum = select(0.0, 1.0 / total_sum, total_sum > 0.0);

    // 4. Split-K parallel weighted V sum (already coalesced along d_pair).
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
