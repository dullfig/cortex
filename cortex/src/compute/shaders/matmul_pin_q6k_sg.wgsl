// Subgroup-accelerated decode-path matmul on native 4-byte-aligned Q6_K weights.
// Block layout: 53 u32 words per 256 weights (212 bytes = 6.625 bpw, vs 10 bpw G8):
//   words [0..32]  = raw GGUF ql (128 bytes, low 4 bits)
//   words [32..48] = raw GGUF qh (64 bytes, high 2 bits)
//   words [48..52] = raw GGUF scales (16 signed i8 sub-block scales)
//   word  [52]     = f32 super-block scale d
//
// One 32-lane warp processes 4 output rows simultaneously (16 rows/WG):
//   - 100% coalesced ql read (`base + lane`, 128 bytes/warp)
//   - 100% coalesced qh read (`base + 32 + half*8 + w`, 64 bytes/warp)
//   - subgroupBroadcast scale/d sharing (only lanes 0..4 read header words)
//   - 4x activation reuse across rows in both main_fout and main_pout
// Zero workgroupBarrier()s and zero shared memory; requires subgroup_size == 32.

struct Params { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_mat: array<u32>;   // packed f16
@group(0) @binding(2) var<storage, read_write> output_mat: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn q6k_block_dot(
    base: u32,
    lane: u32,
    half: u32,
    pair: u32,
    w: u32,
    x0: vec4<f32>,
    x1: vec4<f32>,
    sx0: f32,
    sx1: f32,
) -> f32 {
    let ql_w = weights[base + lane];
    let qh_w = weights[base + 32u + (half << 3u) + w];

    let hdr = weights[base + 48u + min(lane, 4u)];
    let sc_w0 = bitcast<i32>(subgroupBroadcast(hdr, 0u));
    let sc_w1 = bitcast<i32>(subgroupBroadcast(hdr, 1u));
    let sc_w2 = bitcast<i32>(subgroupBroadcast(hdr, 2u));
    let sc_w3 = bitcast<i32>(subgroupBroadcast(hdr, 3u));
    let d = bitcast<f32>(subgroupBroadcast(hdr, 4u));

    let sw0 = select(sc_w0, sc_w2, half == 1u);
    let sw1 = select(sc_w1, sc_w3, half == 1u);
    let sc_shift = ((pair << 1u) + (w >> 2u)) << 3u;
    let sc0 = f32(extractBits(sw0, sc_shift, 8u));
    let sc1 = f32(extractBits(sw1, sc_shift, 8u));

    let qh_sh0 = pair << 1u;
    let qh_sh1 = qh_sh0 + 4u;
    let u0 = vec4<f32>(
        f32(extractBits(ql_w, 0u, 4u)  | (extractBits(qh_w, qh_sh0, 2u) << 4u)),
        f32(extractBits(ql_w, 8u, 4u)  | (extractBits(qh_w, qh_sh0 + 8u, 2u) << 4u)),
        f32(extractBits(ql_w, 16u, 4u) | (extractBits(qh_w, qh_sh0 + 16u, 2u) << 4u)),
        f32(extractBits(ql_w, 24u, 4u) | (extractBits(qh_w, qh_sh0 + 24u, 2u) << 4u)),
    );
    let u1 = vec4<f32>(
        f32(extractBits(ql_w, 4u, 4u)  | (extractBits(qh_w, qh_sh1, 2u) << 4u)),
        f32(extractBits(ql_w, 12u, 4u) | (extractBits(qh_w, qh_sh1 + 8u, 2u) << 4u)),
        f32(extractBits(ql_w, 20u, 4u) | (extractBits(qh_w, qh_sh1 + 16u, 2u) << 4u)),
        f32(extractBits(ql_w, 28u, 4u) | (extractBits(qh_w, qh_sh1 + 24u, 2u) << 4u)),
    );

    return d * (sc0 * (dot(u0, x0) - 32.0 * sx0) + sc1 * (dot(u1, x1) - 32.0 * sx1));
}

fn compute_4rows(
    r0: u32,
    tok: u32,
    lane: u32,
    has1: bool,
    has2: bool,
    has3: bool,
) -> vec4<f32> {
    let half = lane >> 4u;
    let pair = (lane >> 3u) & 1u;
    let w = lane & 7u;
    let n_blocks = params.cols >> 8u;
    let row_stride = n_blocks * 53u;
    let rb0 = r0 * row_stride;
    let rb1 = select(rb0, (r0 + 1u) * row_stride, has1);
    let rb2 = select(rb0, (r0 + 2u) * row_stride, has2);
    let rb3 = select(rb0, (r0 + 3u) * row_stride, has3);
    let in_base = tok * (params.cols >> 1u);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    let lane_elem_off = (half << 7u) + (pair << 5u) + (w << 2u);
    for (var blk: u32 = 0u; blk < n_blocks; blk = blk + 1u) {
        let p0 = in_base + (((blk << 8u) + lane_elem_off) >> 1u);
        let xa = unpack2x16float(input_mat[p0]);
        let xb = unpack2x16float(input_mat[p0 + 1u]);
        let xc = unpack2x16float(input_mat[p0 + 32u]);
        let xd = unpack2x16float(input_mat[p0 + 33u]);
        let x0 = vec4<f32>(xa.x, xa.y, xb.x, xb.y);
        let x1 = vec4<f32>(xc.x, xc.y, xd.x, xd.y);
        let sx0 = (xa.x + xa.y) + (xb.x + xb.y);
        let sx1 = (xc.x + xc.y) + (xd.x + xd.y);
        let blk_off = blk * 53u;
        acc0 += q6k_block_dot(rb0 + blk_off, lane, half, pair, w, x0, x1, sx0, sx1);
        acc1 += q6k_block_dot(rb1 + blk_off, lane, half, pair, w, x0, x1, sx0, sx1);
        acc2 += q6k_block_dot(rb2 + blk_off, lane, half, pair, w, x0, x1, sx0, sx1);
        acc3 += q6k_block_dot(rb3 + blk_off, lane, half, pair, w, x0, x1, sx0, sx1);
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
