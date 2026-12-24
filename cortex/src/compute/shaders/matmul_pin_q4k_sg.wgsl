// Subgroup-accelerated decode-path matmul on packed Q4_K weights.
// One 32-lane warp processes 4 output rows simultaneously (16 rows/WG):
//   - 4x activation (input_mat) reuse across rows in both main_fout and main_pout
//   - 4x memory-level parallelism across independent weight rows
//   - subgroupBroadcast header sharing (4 lanes read the 4 header words once
//     instead of 32 lanes re-reading them)
//   - 100% coalesced code reads (`base + 4 + lane`)
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn q4k_block_dot(
    base: u32,
    lane: u32,
    c: u32,
    x0: vec4<f32>,
    x1: vec4<f32>,
    sx0: f32,
    sx1: f32,
) -> f32 {
    let hdr = weights[base + (lane & 3u)];
    let h0 = subgroupBroadcast(hdr, 0u);
    let h1 = subgroupBroadcast(hdr, 1u);
    let h2 = subgroupBroadcast(hdr, 2u);
    let h3 = subgroupBroadcast(hdr, 3u);
    let dm = unpack2x16float(h0);

    var sc0: u32;
    var mn0: u32;
    var sc1: u32;
    var mn1: u32;
    if (c < 2u) {
        let sh0 = c * 16u;
        let sh1 = sh0 + 8u;
        sc0 = extractBits(h1, sh0, 6u);
        mn0 = extractBits(h2, sh0, 6u);
        sc1 = extractBits(h1, sh1, 6u);
        mn1 = extractBits(h2, sh1, 6u);
    } else {
        let sh0 = (c - 2u) * 16u;
        let sh1 = sh0 + 8u;
        let hi0 = extractBits(h3, sh0, 8u);
        let hi1 = extractBits(h3, sh1, 8u);
        sc0 = (hi0 & 15u) | (extractBits(h1, sh0 + 6u, 2u) << 4u);
        mn0 = (hi0 >> 4u) | (extractBits(h2, sh0 + 6u, 2u) << 4u);
        sc1 = (hi1 & 15u) | (extractBits(h1, sh1 + 6u, 2u) << 4u);
        mn1 = (hi1 >> 4u) | (extractBits(h2, sh1 + 6u, 2u) << 4u);
    }

    let word = weights[base + 4u + lane];
    let q0 = vec4<f32>(
        f32(extractBits(word, 0u, 4u)), f32(extractBits(word, 8u, 4u)),
        f32(extractBits(word, 16u, 4u)), f32(extractBits(word, 24u, 4u)));
    let q1 = vec4<f32>(
        f32(extractBits(word, 4u, 4u)), f32(extractBits(word, 12u, 4u)),
        f32(extractBits(word, 20u, 4u)), f32(extractBits(word, 28u, 4u)));

    return dm.x * (f32(sc0) * dot(q0, x0) + f32(sc1) * dot(q1, x1))
         - dm.y * (f32(mn0) * sx0 + f32(mn1) * sx1);
}

fn compute_4rows(
    r0: u32,
    tok: u32,
    lane: u32,
    has1: bool,
    has2: bool,
    has3: bool,
) -> vec4<f32> {
    let c = lane >> 3u;
    let l = (lane & 7u) << 2u;
    let n_blocks = params.cols >> 8u;
    let row_stride = n_blocks * 36u;
    let rb0 = r0 * row_stride;
    let rb1 = select(rb0, (r0 + 1u) * row_stride, has1);
    let rb2 = select(rb0, (r0 + 2u) * row_stride, has2);
    let rb3 = select(rb0, (r0 + 3u) * row_stride, has3);
    let in_base = tok * (params.cols >> 1u);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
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
        let blk_off = blk * 36u;
        acc0 += q4k_block_dot(rb0 + blk_off, lane, c, x0, x1, sx0, sx1);
        acc1 += q4k_block_dot(rb1 + blk_off, lane, c, x0, x1, sx0, sx1);
        acc2 += q4k_block_dot(rb2 + blk_off, lane, c, x0, x1, sx0, sx1);
        acc3 += q4k_block_dot(rb3 + blk_off, lane, c, x0, x1, sx0, sx1);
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
