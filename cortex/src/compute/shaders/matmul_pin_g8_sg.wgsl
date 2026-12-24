// Subgroup-accelerated decode-path matmul on packed G8 weights (Q6_K, Q8_0, Q5_0).
// 4 lanes per 16-weight G8 group (8 groups = 128 weights per warp step):
// consecutive lanes read consecutive u32 code words and packed f16 inputs
// (coalesced), with 2x activation reuse across (row_a, row_b) in main_pout.
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn codes4(w: u32) -> vec4<f32> {
    let s = bitcast<i32>(w);
    return vec4<f32>(
        f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)),
        f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)));
}

fn inputs4(p: u32) -> vec4<f32> {
    let a = unpack2x16float(input_mat[p]);
    let b = unpack2x16float(input_mat[p + 1u]);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}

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

    let sub = lane & 3u;
    let g_off = lane >> 2u;
    let groups = params.cols >> 4u;
    let row_base = row * groups * 5u;
    let in_base = tok * (params.cols >> 1u);

    var acc: f32 = 0.0;
    var g = g_off;
    while (g < groups) {
        let base = row_base + g * 5u;
        let p = in_base + (g << 3u) + (sub << 1u);
        let x = inputs4(p);
        let scale = bitcast<f32>(weights[base + 4u]);
        acc = fma(scale, dot(codes4(weights[base + sub]), x), acc);
        g += 8u;
    }

    let total = subgroupAdd(acc);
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

    let sub = lane & 3u;
    let g_off = lane >> 2u;
    let groups = params.cols >> 4u;
    let row_base_a = row_a * groups * 5u;
    let row_base_b = row_b * groups * 5u;
    let in_base = tok * (params.cols >> 1u);
    let has_b = row_b < params.rows;

    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    var g = g_off;
    while (g < groups) {
        let p = in_base + (g << 3u) + (sub << 1u);
        let x = inputs4(p);
        let base_a = row_base_a + g * 5u;
        acc_a = fma(bitcast<f32>(weights[base_a + 4u]), dot(codes4(weights[base_a + sub]), x), acc_a);
        if (has_b) {
            let base_b = row_base_b + g * 5u;
            acc_b = fma(bitcast<f32>(weights[base_b + 4u]), dot(codes4(weights[base_b + sub]), x), acc_b);
        }
        g += 8u;
    }

    let fa = subgroupAdd(acc_a);
    let fb = subgroupAdd(acc_b);
    if (lane == 0u) {
        let out_stride = (params.rows + 1u) >> 1u;
        output_mat[tok * out_stride + row_pair] = pack2x16float(vec2<f32>(fa, fb));
    }
}
