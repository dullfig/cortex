// Subgroup-accelerated decode-path matmul on packed Q4_K weights.
// One 32-lane warp processes one 256-weight Q4_K super-block (32 code words)
// per iteration: 100% coalesced weight reads (`base + 4 + lane`), warp-uniform
// block headers, 2x activation reuse across (row_a, row_b) in main_pout.
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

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

fn q4k_block_dot(base: u32, lane: u32, c: u32, x0: vec4<f32>, x1: vec4<f32>, sx0: f32, sx1: f32) -> f32 {
    let dm = unpack2x16float(weights[base]);
    let sm0 = scale_min(base, 2u * c);
    let sm1 = scale_min(base, 2u * c + 1u);
    let word = weights[base + 4u + lane];

    let q0 = vec4<f32>(
        f32(extractBits(word, 0u, 4u)), f32(extractBits(word, 8u, 4u)),
        f32(extractBits(word, 16u, 4u)), f32(extractBits(word, 24u, 4u)));
    let q1 = vec4<f32>(
        f32(extractBits(word, 4u, 4u)), f32(extractBits(word, 12u, 4u)),
        f32(extractBits(word, 20u, 4u)), f32(extractBits(word, 28u, 4u)));

    return (dm.x * sm0.x * dot(q0, x0) - dm.y * sm0.y * sx0)
         + (dm.x * sm1.x * dot(q1, x1) - dm.y * sm1.y * sx1);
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

    let c = lane >> 3u;
    let l = (lane & 7u) << 2u;
    let n_blocks = params.cols >> 8u;
    let row_base = row * n_blocks * 36u;
    let in_base = tok * (params.cols >> 1u);

    var acc: f32 = 0.0;
    for (var blk: u32 = 0u; blk < n_blocks; blk = blk + 1u) {
        let p0 = in_base + (((blk << 8u) + (c << 6u) + l) >> 1u);
        let xa = unpack2x16float(input_mat[p0]);
        let xb = unpack2x16float(input_mat[p0 + 1u]);
        let xc = unpack2x16float(input_mat[p0 + 16u]);
        let xd = unpack2x16float(input_mat[p0 + 17u]);
        let x0 = vec4<f32>(xa.x, xa.y, xb.x, xb.y);
        let x1 = vec4<f32>(xc.x, xc.y, xd.x, xd.y);
        let sx0 = (xa.x + xa.y) + (xb.x + xb.y);
        let sx1 = (xc.x + xc.y) + (xd.x + xd.y);
        acc += q4k_block_dot(row_base + blk * 36u, lane, c, x0, x1, sx0, sx1);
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

    let c = lane >> 3u;
    let l = (lane & 7u) << 2u;
    let n_blocks = params.cols >> 8u;
    let row_base_a = row_a * n_blocks * 36u;
    let row_base_b = row_b * n_blocks * 36u;
    let in_base = tok * (params.cols >> 1u);
    let has_b = row_b < params.rows;

    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    for (var blk: u32 = 0u; blk < n_blocks; blk = blk + 1u) {
        let p0 = in_base + (((blk << 8u) + (c << 6u) + l) >> 1u);
        let xa = unpack2x16float(input_mat[p0]);
        let xb = unpack2x16float(input_mat[p0 + 1u]);
        let xc = unpack2x16float(input_mat[p0 + 16u]);
        let xd = unpack2x16float(input_mat[p0 + 17u]);
        let x0 = vec4<f32>(xa.x, xa.y, xb.x, xb.y);
        let x1 = vec4<f32>(xc.x, xc.y, xd.x, xd.y);
        let sx0 = (xa.x + xa.y) + (xb.x + xb.y);
        let sx1 = (xc.x + xc.y) + (xd.x + xd.y);
        acc_a += q4k_block_dot(row_base_a + blk * 36u, lane, c, x0, x1, sx0, sx1);
        if (has_b) {
            acc_b += q4k_block_dot(row_base_b + blk * 36u, lane, c, x0, x1, sx0, sx1);
        }
    }

    let fa = subgroupAdd(acc_a);
    let fb = subgroupAdd(acc_b);
    if (lane == 0u) {
        let out_stride = (params.rows + 1u) >> 1u;
        output_mat[tok * out_stride + row_pair] = pack2x16float(vec2<f32>(fa, fb));
    }
}
