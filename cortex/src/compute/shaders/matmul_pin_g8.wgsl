// Decode-path matmul on packed G8 weights (quant-gpu phase 3): 16 x i8
// codes + an f32 scale per group; sum(w*x) = scale * sum(code*x), so the
// scale is applied once per group. Entry points and dispatch as in
// matmul_pin_q4k.wgsl (main_fout: f32 out, main_pout: packed-f16 out).

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

const WG: u32 = 256u;
var<workgroup> red_a: array<f32, WG>;
var<workgroup> red_b: array<f32, WG>;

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

fn partial_dot(row: u32, tok: u32, tid: u32) -> f32 {
    let groups = params.cols >> 4u;
    let row_base = row * groups * 5u;
    let in_base = tok * (params.cols >> 1u);
    var acc = 0.0;
    var g = tid;
    while (g < groups) {
        let base = row_base + g * 5u;
        let p = in_base + (g << 3u);   // 16 inputs = 8 packed pairs
        let s = dot(codes4(weights[base]), inputs4(p))
              + dot(codes4(weights[base + 1u]), inputs4(p + 2u))
              + dot(codes4(weights[base + 2u]), inputs4(p + 4u))
              + dot(codes4(weights[base + 3u]), inputs4(p + 6u));
        acc += bitcast<f32>(weights[base + 4u]) * s;
        g += WG;
    }
    return acc;
}

fn reduce2(tid: u32) {
    workgroupBarrier();
    var s = WG / 2u;
    while (s > 0u) {
        if (tid < s) {
            red_a[tid] += red_a[tid + s];
            red_b[tid] += red_b[tid + s];
        }
        workgroupBarrier();
        s >>= 1u;
    }
}

@compute @workgroup_size(256)
fn main_fout(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tok = wid.z;
    if (row >= params.rows || tok >= params.n_tokens) { return; }
    red_a[lid.x] = partial_dot(row, tok, lid.x);
    red_b[lid.x] = 0.0;
    reduce2(lid.x);
    if (lid.x == 0u) {
        output_mat[tok * params.rows + row] = bitcast<u32>(red_a[0u]);
    }
}

@compute @workgroup_size(256)
fn main_pout(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let row_pair = wid.x + wid.y * 65535u;
    let tok = wid.z;
    let row_a = row_pair * 2u;
    let row_b = row_a + 1u;
    if (row_a >= params.rows || tok >= params.n_tokens) { return; }
    red_a[lid.x] = partial_dot(row_a, tok, lid.x);
    red_b[lid.x] = select(0.0, partial_dot(row_b, tok, lid.x), row_b < params.rows);
    reduce2(lid.x);
    if (lid.x == 0u) {
        output_mat[tok * (params.rows / 2u) + row_pair] = pack2x16float(vec2<f32>(red_a[0u], red_b[0u]));
    }
}
