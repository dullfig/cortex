// Stage 2 of exact 2-stage GPU top-64 extraction.
// Dispatched as 1 workgroup of 64 threads: reduces the 64*64 = 4,096 surviving
// candidates from Stage 1 into the exact global descending top-64 (512 bytes).

struct Candidate {
    val: f32,
    idx: u32,
}

@group(0) @binding(0) var<storage, read> in_cands: array<Candidate>;
@group(0) @binding(1) var<storage, read_write> out_cands: array<Candidate>;

const K: u32 = 64u;
const GROUPS: u32 = 64u;

var<workgroup> top_v: array<f32, 64>;
var<workgroup> top_i: array<u32, 64>;
var<workgroup> cand_v: array<f32, 64>;
var<workgroup> cand_i: array<u32, 64>;
var<workgroup> any_better: atomic<u32>;

fn comes_before(av: f32, ai: u32, bv: f32, bi: u32) -> bool {
    return av > bv || (av == bv && ai < bi);
}

fn merge_cand_into_top(tid: u32) {
    // Stage 1 already wrote each 64-element group sorted descending, so
    // reversing index (`63 - tid`) puts cand[0..64] in ascending order in O(1)!
    if (comes_before(cand_v[tid], cand_i[tid], top_v[tid], top_i[tid])) {
        top_v[tid] = cand_v[tid];
        top_i[tid] = cand_i[tid];
    }
    workgroupBarrier();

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
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;

    // Group 0 is already sorted descending by stage 1.
    let c0 = in_cands[tid];
    top_v[tid] = c0.val;
    top_i[tid] = c0.idx;
    workgroupBarrier();

    for (var g: u32 = 1u; g < GROUPS; g = g + 1u) {
        // Group g is sorted descending -> load reversed so cand[0..64] is ascending!
        let c = in_cands[g * K + (63u - tid)];
        let beats = comes_before(c.val, c.idx, top_v[63u], top_i[63u]);
        if (tid == 0u) {
            atomicStore(&any_better, 0u);
        }
        workgroupBarrier();
        if (beats) {
            atomicStore(&any_better, 1u);
        }
        workgroupBarrier();
        if (atomicLoad(&any_better) != 0u) {
            cand_v[tid] = c.val;
            cand_i[tid] = c.idx;
            workgroupBarrier();
            merge_cand_into_top(tid);
        }
    }

    out_cands[tid] = Candidate(top_v[tid], top_i[tid]);
}
