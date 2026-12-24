// Subgroup-accelerated decode-path matmul on F16-packed weights.
// One 32-lane warp per output row (main_fout: 4 rows/WG) or output row-pair
// (main_pout: 4 row-pairs = 8 rows/WG, loading each activation pair once).
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(128)
fn main_fout(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let row = (wid.x + wid.y * 65535u) * 4u + warp;
    let tok = wid.z;
    if (row >= params.rows || tok >= params.n_tokens) { return; }

    let half_cols = params.cols >> 1u;
    let w_base = row * half_cols;
    let in_base = tok * half_cols;

    var sum: f32 = 0.0;
    var i = lane;
    while (i < half_cols) {
        let a = unpack2x16float(input_mat[in_base + i]);
        let w = unpack2x16float(weights[w_base + i]);
        sum = fma(w.x, a.x, fma(w.y, a.y, sum));
        i += 32u;
    }

    let total = subgroupAdd(sum);
    if (lane == 0u) {
        output_mat[tok * params.rows + row] = bitcast<u32>(total);
    }
}

@compute @workgroup_size(128)
fn main_pout(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let row_pair = (wid.x + wid.y * 65535u) * 4u + warp;
    let tok = wid.z;
    let row_a = row_pair * 2u;
    let row_b = row_a + 1u;
    if (row_a >= params.rows || tok >= params.n_tokens) { return; }

    let half_cols = params.cols >> 1u;
    let w_base_a = row_a * half_cols;
    let w_base_b = row_b * half_cols;
    let in_base = tok * half_cols;
    let has_b = row_b < params.rows;

    var sum_a: f32 = 0.0;
    var sum_b: f32 = 0.0;
    var i = lane;
    while (i < half_cols) {
        let a = unpack2x16float(input_mat[in_base + i]);
        let wa = unpack2x16float(weights[w_base_a + i]);
        sum_a = fma(wa.x, a.x, fma(wa.y, a.y, sum_a));
        if (has_b) {
            let wb = unpack2x16float(weights[w_base_b + i]);
            sum_b = fma(wb.x, a.x, fma(wb.y, a.y, sum_b));
        }
        i += 32u;
    }

    let fa = subgroupAdd(sum_a);
    let fb = subgroupAdd(sum_b);
    if (lane == 0u) {
        let out_stride = (params.rows + 1u) >> 1u;
        output_mat[tok * out_stride + row_pair] = pack2x16float(vec2<f32>(fa, fb));
    }
}
