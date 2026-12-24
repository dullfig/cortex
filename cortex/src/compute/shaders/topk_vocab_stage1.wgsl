// Stage 1 of exact 2-stage GPU top-64 extraction over `[vocab_size]` f32 logits.
// Dispatched as 64 workgroups of 64 threads (4,096 threads total). Each workgroup
// strides through the vocabulary in coalesced 64-element chunks, keeping an exact
// descending top-64 in shared memory via 64+64 bitonic merge, with a fast-skip
// check against `top_v[63]` that skips >95% of chunks after warm-up.
// Writes 64*64 = 4,096 surviving (val, idx) pairs to `out_cands`.

struct Params {
    n: u32,
    _pad: u32,
}

struct Candidate {
    val: f32,
    idx: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_cands: array<Candidate>;
@group(0) @binding(2) var<uniform> params: Params;

const K: u32 = 64u;
const GROUPS: u32 = 64u;
const SENTINEL_VAL: f32 = -3.4028235e38;
const SENTINEL_IDX: u32 = 0xffffffffu;

var<workgroup> top_v: array<f32, 64>;
var<workgroup> top_i: array<u32, 64>;
var<workgroup> cand_v: array<f32, 64>;
var<workgroup> cand_i: array<u32, 64>;
var<workgroup> any_better: atomic<u32>;

fn comes_before(av: f32, ai: u32, bv: f32, bi: u32) -> bool {
    return av > bv || (av == bv && ai < bi);
}

fn sort_top_desc(tid: u32) {
    for (var size: u32 = 2u; size <= K; size = size << 1u) {
        let desc = (tid & size) == 0u;
        for (var stride: u32 = size >> 1u; stride > 0u; stride = stride >> 1u) {
            let partner = tid ^ stride;
            if (partner > tid) {
                let av = top_v[tid];
                let ai = top_i[tid];
                let bv = top_v[partner];
                let bi = top_i[partner];
                let b_before_a = comes_before(bv, bi, av, ai);
                let a_before_b = comes_before(av, ai, bv, bi);
                if (select(a_before_b, b_before_a, desc)) {
                    top_v[tid] = bv;
                    top_i[tid] = bi;
                    top_v[partner] = av;
                    top_i[partner] = ai;
                }
            }
            workgroupBarrier();
        }
    }
}

fn merge_cand_into_top(tid: u32) {
    // Sort cand[0..64] ascending so concat(top[desc], cand[asc]) is bitonic.
    for (var size: u32 = 2u; size <= K; size = size << 1u) {
        let asc = (tid & size) == 0u;
        for (var stride: u32 = size >> 1u; stride > 0u; stride = stride >> 1u) {
            let partner = tid ^ stride;
            if (partner > tid) {
                let av = cand_v[tid];
                let ai = cand_i[tid];
                let bv = cand_v[partner];
                let bi = cand_i[partner];
                let a_before_b = comes_before(av, ai, bv, bi);
                let b_before_a = comes_before(bv, bi, av, ai);
                if (select(b_before_a, a_before_b, asc)) {
                    cand_v[tid] = bv;
                    cand_i[tid] = bi;
                    cand_v[partner] = av;
                    cand_i[partner] = ai;
                }
            }
            workgroupBarrier();
        }
    }

    // First half of 128-element descending bitonic merge: max(top[tid], cand[tid]).
    if (comes_before(cand_v[tid], cand_i[tid], top_v[tid], top_i[tid])) {
        top_v[tid] = cand_v[tid];
        top_i[tid] = cand_i[tid];
    }
    workgroupBarrier();

    // Remaining 6 stages of descending bitonic merge restore sorted order.
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        let partner = tid ^ stride;
        if (partner > tid) {
            let av = top_v[tid];
            let ai = top_i[tid];
            let bv = top_v[partner];
            let bi = top_i[partner];
            if (comes_before(bv, bi, av, ai)) {
                top_v[tid] = bv;
                top_i[tid] = bi;
                top_v[partner] = av;
                top_i[partner] = ai;
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x;
    let step = GROUPS * K; // 4096

    // Load initial chunk into top[0..64] and sort descending.
    let idx0 = g * K + tid;
    if (idx0 < params.n) {
        top_v[tid] = logits[idx0];
        top_i[tid] = idx0;
    } else {
        top_v[tid] = SENTINEL_VAL;
        top_i[tid] = SENTINEL_IDX;
    }
    workgroupBarrier();
    sort_top_desc(tid);

    // Stride over remaining chunks with fast-skip against top[63].
    var base = idx0 + step;
    while (base - tid < params.n) {
        var v = SENTINEL_VAL;
        var idx = SENTINEL_IDX;
        if (base < params.n) {
            v = logits[base];
            idx = base;
        }
        let beats = comes_before(v, idx, top_v[63u], top_i[63u]);
        if (tid == 0u) {
            atomicStore(&any_better, 0u);
        }
        workgroupBarrier();
        if (beats) {
            atomicStore(&any_better, 1u);
        }
        workgroupBarrier();
        if (atomicLoad(&any_better) != 0u) {
            cand_v[tid] = v;
            cand_i[tid] = idx;
            workgroupBarrier();
            merge_cand_into_top(tid);
        }
        base += step;
    }

    out_cands[g * K + tid] = Candidate(top_v[tid], top_i[tid]);
}
