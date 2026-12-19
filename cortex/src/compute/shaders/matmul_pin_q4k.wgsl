// Decode-path matmul on packed Q4_K weights (quant-gpu phase 3).
// Packed-f16 input; two entry points:
//   main_fout: one WG per (row, tok), f32 output (bitcast into u32 slots)
//   main_pout: one WG per (row_pair, tok), packed-f16 output
// Same dispatch shapes and Params as matmul_pin / matmul_pin_pout.
//
// The weights are never rebuilt. Per Q4_K sub-block of 32 weights,
// w = dl*q - ml, so  sum(w*x) = dl*sum(q*x) - ml*sum(x): each thread
// multiplies raw 4-bit codes by the inputs and applies the sub-block's
// scale/min once. Work unit = one word of codes = 4 bytes = 8 weights:
// elements l..l+3 of sub-block 2c (low nibbles) and of sub-block 2c+1
// (high nibbles). No div/mod: 32 code words per super-block.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

const WG: u32 = 256u;
var<workgroup> red_a: array<f32, WG>;
var<workgroup> red_b: array<f32, WG>;

// (scale, min) 6-bit codes of sub-block `sub` (llama.cpp get_scale_min_k4).
fn scale_min(base: u32, sub: u32) -> vec2<f32> {
    var sc: u32;
    var mn: u32;
    if (sub < 4u) {
        sc = extractBits(weights[base + 1u], sub * 8u, 6u);
        mn = extractBits(weights[base + 2u], sub * 8u, 6u);
    } else {
        let s = sub - 4u;
        let hi = extractBits(weights[base + 3u], s * 8u, 8u);
        sc = (hi & 15u) | (extractBits(weights[base + 1u], s * 8u + 6u, 2u) << 4u);
        mn = (hi >> 4u) | (extractBits(weights[base + 2u], s * 8u + 6u, 2u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

// One thread's partial dot product of `row` with token `tok`.
fn partial_dot(row: u32, tok: u32, tid: u32) -> f32 {
    let n_blocks = params.cols >> 8u;
    let row_base = row * n_blocks * 36u;
    let in_base = tok * (params.cols >> 1u);
    let units = n_blocks * 32u;
    var acc = 0.0;
    var u = tid;
    while (u < units) {
        let blk = u >> 5u;
        let qw = u & 31u;
        let c = qw >> 3u;            // chunk: sub-blocks 2c, 2c+1
        let l = (qw & 7u) << 2u;     // first element within the sub-block
        let base = row_base + blk * 36u;
        let dm = unpack2x16float(weights[base]);
        let sm0 = scale_min(base, 2u * c);
        let sm1 = scale_min(base, 2u * c + 1u);
        let word = weights[base + 4u + qw];

        // Inputs: e0 = blk*256 + c*64 + l (sub 2c), e0 + 32 (sub 2c+1).
        let p0 = in_base + ((blk << 8u) + (c << 6u) + l) / 2u;
        let xa = unpack2x16float(input_mat[p0]);
        let xb = unpack2x16float(input_mat[p0 + 1u]);
        let xc = unpack2x16float(input_mat[p0 + 16u]);
        let xd = unpack2x16float(input_mat[p0 + 17u]);

        let q0 = vec4<f32>(
            f32(extractBits(word, 0u, 4u)), f32(extractBits(word, 8u, 4u)),
            f32(extractBits(word, 16u, 4u)), f32(extractBits(word, 24u, 4u)));
        let q1 = vec4<f32>(
            f32(extractBits(word, 4u, 4u)), f32(extractBits(word, 12u, 4u)),
            f32(extractBits(word, 20u, 4u)), f32(extractBits(word, 28u, 4u)));
        let x0 = vec4<f32>(xa.x, xa.y, xb.x, xb.y);
        let x1 = vec4<f32>(xc.x, xc.y, xd.x, xd.y);
        let one = vec4<f32>(1.0);

        acc += dm.x * sm0.x * dot(q0, x0) - dm.y * sm0.y * dot(one, x0);
        acc += dm.x * sm1.x * dot(q1, x1) - dm.y * sm1.y * dot(one, x1);
        u += WG;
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
