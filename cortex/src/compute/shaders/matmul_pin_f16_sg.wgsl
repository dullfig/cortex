// Subgroup-accelerated decode-path matmul on F16-packed weights.
// One 32-lane warp processes 4 output rows simultaneously (16 rows/WG) in both
// main_fout and main_pout for 4x activation reuse and memory-level parallelism.
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn compute_4rows(
    r0: u32,
    tok: u32,
    lane: u32,
    has1: bool,
    has2: bool,
    has3: bool,
) -> vec4<f32> {
    let half_cols = params.cols >> 1u;
    let wb0 = r0 * half_cols;
    let wb1 = select(wb0, (r0 + 1u) * half_cols, has1);
    let wb2 = select(wb0, (r0 + 2u) * half_cols, has2);
    let wb3 = select(wb0, (r0 + 3u) * half_cols, has3);
    let in_base = tok * half_cols;

    var sum0: f32 = 0.0;
    var sum1: f32 = 0.0;
    var sum2: f32 = 0.0;
    var sum3: f32 = 0.0;
    var i = lane;
    while (i < half_cols) {
        let a = unpack2x16float(input_mat[in_base + i]);
        let w0 = unpack2x16float(weights[wb0 + i]);
        let w1 = unpack2x16float(weights[wb1 + i]);
        let w2 = unpack2x16float(weights[wb2 + i]);
        let w3 = unpack2x16float(weights[wb3 + i]);
        sum0 = fma(w0.x, a.x, fma(w0.y, a.y, sum0));
        sum1 = fma(w1.x, a.x, fma(w1.y, a.y, sum1));
        sum2 = fma(w2.x, a.x, fma(w2.y, a.y, sum2));
        sum3 = fma(w3.x, a.x, fma(w3.y, a.y, sum3));
        i += 32u;
    }

    return vec4<f32>(
        subgroupAdd(sum0),
        subgroupAdd(sum1),
        subgroupAdd(sum2),
        subgroupAdd(sum3),
    );
}

@compute @workgroup_size(128)
fn main_fout(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let r0 = ((wid.x + wid.y * 65535u) * 4u + warp) * 4u;
    let tok = wid.z;
    if (r0 >= params.rows || tok >= params.n_tokens) { return; }

    let has1 = (r0 + 1u) < params.rows;
    let has2 = (r0 + 2u) < params.rows;
    let has3 = (r0 + 3u) < params.rows;
    let res = compute_4rows(r0, tok, lane, has1, has2, has3);

    if (lane == 0u) {
        let base_out = tok * params.rows + r0;
        output_mat[base_out] = bitcast<u32>(res.x);
        if (has1) { output_mat[base_out + 1u] = bitcast<u32>(res.y); }
        if (has2) { output_mat[base_out + 2u] = bitcast<u32>(res.z); }
        if (has3) { output_mat[base_out + 3u] = bitcast<u32>(res.w); }
    }
}

@compute @workgroup_size(128)
fn main_pout(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let pair0 = ((wid.x + wid.y * 65535u) * 4u + warp) * 2u;
    let tok = wid.z;
    let r0 = pair0 * 2u;
    if (r0 >= params.rows || tok >= params.n_tokens) { return; }

    let has1 = (r0 + 1u) < params.rows;
    let has2 = (r0 + 2u) < params.rows;
    let has3 = (r0 + 3u) < params.rows;
    let res = compute_4rows(r0, tok, lane, has1, has2, has3);

    if (lane == 0u) {
        let out_stride = (params.rows + 1u) >> 1u;
        let base_out = tok * out_stride + pair0;
        output_mat[base_out] = pack2x16float(vec2<f32>(res.x, select(0.0, res.y, has1)));
        if (has2) {
            output_mat[base_out + 1u] = pack2x16float(vec2<f32>(res.z, select(0.0, res.w, has3)));
        }
    }
}
