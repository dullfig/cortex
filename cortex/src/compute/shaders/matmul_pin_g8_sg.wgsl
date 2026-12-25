// Subgroup-accelerated decode-path matmul on packed G8 weights (Q8_0, Q5_0).
// One 32-lane warp processes 4 output rows simultaneously (16 rows/WG):
// 4 lanes per 16-weight G8 group (8 groups = 128 weights per warp step),
// 4x activation reuse across rows, and 4x memory-level parallelism.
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

fn compute_4rows(
    r0: u32,
    tok: u32,
    lane: u32,
    has1: bool,
    has2: bool,
    has3: bool,
) -> vec4<f32> {
    let sub = lane & 3u;
    let g_off = lane >> 2u;
    let groups = params.cols >> 4u;
    let row_stride = groups * 5u;
    let rb0 = r0 * row_stride;
    let rb1 = select(rb0, (r0 + 1u) * row_stride, has1);
    let rb2 = select(rb0, (r0 + 2u) * row_stride, has2);
    let rb3 = select(rb0, (r0 + 3u) * row_stride, has3);
    let in_base = tok * (params.cols >> 1u);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var g = g_off;
    while (g < groups) {
        let p = in_base + (g << 3u) + (sub << 1u);
        let x = inputs4(p);
        let goff = g * 5u;
        let b0 = rb0 + goff;
        let b1 = rb1 + goff;
        let b2 = rb2 + goff;
        let b3 = rb3 + goff;
        acc0 = fma(bitcast<f32>(weights[b0 + 4u]), dot(codes4(weights[b0 + sub]), x), acc0);
        acc1 = fma(bitcast<f32>(weights[b1 + 4u]), dot(codes4(weights[b1 + sub]), x), acc1);
        acc2 = fma(bitcast<f32>(weights[b2 + 4u]), dot(codes4(weights[b2 + sub]), x), acc2);
        acc3 = fma(bitcast<f32>(weights[b3 + 4u]), dot(codes4(weights[b3 + sub]), x), acc3);
        g += 8u;
    }

    return vec4<f32>(
        subgroupAdd(acc0),
        subgroupAdd(acc1),
        subgroupAdd(acc2),
        subgroupAdd(acc3),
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
