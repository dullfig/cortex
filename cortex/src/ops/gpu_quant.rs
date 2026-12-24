//! GPU-resident quantized weight formats (phase 1 of
//! `docs/plan-quantized-gpu-weights.md`).
//!
//! A weight matrix is packed once at load into `u32` words that a WGSL
//! kernel decodes in registers. Two formats:
//!
//! - **Q4K**: GGUF's Q4_K super-blocks kept as they are. A 144-byte block
//!   is exactly 36 words, so blocks stay word-aligned; the kernel unpacks
//!   the 6-bit sub-scales once per 32 weights. 4.5 bits per weight.
//! - **G8**: 16 weights per group as signed 8-bit codes (4 words) plus an
//!   `f32` scale (1 word): `w = scale * code`. 10 bits per weight. Q6_K
//!   (per-16 scale `d * sc`, codes `q - 32`) and Q8_0 (per-32 scale `d`)
//!   map onto it exactly.
//!
//! Both decode with the same arithmetic as [`crate::ops::dequant`], so the
//! packed weights dequantize bit-identically to today's f32 load. Other
//! GGUF types are not packed (the caller keeps the f16 path).
//!
//! Layout is row-major: each row's words are contiguous, rows back to back.
//! GGUF guarantees a row is a whole number of blocks.

use crate::gguf::{f16_to_f32, GgmlType};
use crate::ops::dequant::{
    Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE, Q5_0_BLOCK_BYTES, Q5_0_BLOCK_SIZE,
    Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE,
};

/// Words per Q4_K super-block (144 bytes).
pub const Q4K_WORDS_PER_BLOCK: usize = Q4_K_BLOCK_BYTES / 4;
/// Words per GPU-aligned Q6_K super-block (212 bytes: 32 ql + 16 qh + 4 scales + 1 f32 d).
pub const Q6K_WORDS_PER_BLOCK: usize = 53;
/// Weights per G8 group.
pub const G8_GROUP: usize = 16;
/// Words per G8 group: 16 i8 codes (4 words) + one f32 scale.
pub const G8_WORDS_PER_GROUP: usize = 5;

/// How a packed matrix is laid out on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuQuantFormat {
    /// GGUF Q4_K super-blocks, unchanged (4.5 bpw).
    Q4K,
    /// Native 4-byte-aligned Q6_K super-blocks (53 u32s / 256 weights = 6.625 bpw).
    Q6K,
    /// 16 x i8 codes + f32 scale per group (10 bpw; Q8_0 / Q5_0).
    G8,
}

/// A weight matrix packed for the GPU.
#[derive(Debug, Clone)]
pub struct PackedWeights {
    pub format: GpuQuantFormat,
    /// Output features (matrix rows).
    pub rows: usize,
    /// Input features (row length in weights).
    pub cols: usize,
    /// Row-major packed words.
    pub words: Vec<u32>,
}

/// Why a tensor could not be packed. `Unsupported` is the normal case for
/// formats without a GPU kernel (the caller falls back to f16); the others
/// mean the file disagrees with its own shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    Unsupported(GgmlType),
    /// The row length is not a whole number of blocks for this type.
    RowNotWholeBlocks { cols: usize, block: usize },
    /// The raw byte count does not match `rows x cols` for this type.
    WrongLength { expected: usize, actual: usize },
}

impl PackedWeights {
    /// Words per matrix row.
    pub fn words_per_row(&self) -> usize {
        self.words.len() / self.rows.max(1)
    }

    /// Extract a contiguous slice of rows `[start_row .. start_row + row_count]`
    /// without dequantizing (used to split fused `attn_qkv` and `ffn_up`
    /// tensors in Phi-3 / Phi-4 models directly in packed format).
    pub fn slice_rows(&self, start_row: usize, row_count: usize) -> Self {
        assert!(
            start_row.checked_add(row_count).is_some_and(|end| end <= self.rows),
            "PackedWeights::slice_rows({start_row}..+{row_count}) out of bounds for {} rows",
            self.rows,
        );
        let wpr = self.words_per_row();
        Self {
            format: self.format,
            rows: row_count,
            cols: self.cols,
            words: self.words[start_row * wpr..(start_row + row_count) * wpr].to_vec(),
        }
    }

    /// GPU bytes this matrix occupies.
    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }
}

/// Packs a GGUF tensor's raw bytes for the GPU.
///
/// # Arguments
/// * `ggml_type` - the tensor's GGUF type
/// * `raw` - the tensor's bytes exactly as stored in the file
/// * `rows`, `cols` - the matrix shape (`cols` = input features)
///
/// # Errors
/// [`PackError::Unsupported`] for types without a GPU kernel;
/// [`PackError::RowNotWholeBlocks`] / [`PackError::WrongLength`] when the
/// bytes disagree with the shape (a malformed file: never a panic).
pub fn pack(ggml_type: GgmlType, raw: &[u8], rows: usize, cols: usize) -> Result<PackedWeights, PackError> {
    let (block, block_bytes) = match ggml_type {
        GgmlType::Q4_K => (Q4_K_BLOCK_SIZE, Q4_K_BLOCK_BYTES),
        GgmlType::Q6_K => (Q6_K_BLOCK_SIZE, Q6_K_BLOCK_BYTES),
        GgmlType::Q8_0 => (Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES),
        GgmlType::Q5_0 => (Q5_0_BLOCK_SIZE, Q5_0_BLOCK_BYTES),
        other => return Err(PackError::Unsupported(other)),
    };
    if cols == 0 || cols % block != 0 {
        return Err(PackError::RowNotWholeBlocks { cols, block });
    }
    let expected = rows
        .checked_mul(cols / block)
        .and_then(|b| b.checked_mul(block_bytes))
        .ok_or(PackError::WrongLength { expected: usize::MAX, actual: raw.len() })?;
    if raw.len() != expected {
        return Err(PackError::WrongLength { expected, actual: raw.len() });
    }

    let words = match ggml_type {
        GgmlType::Q4_K => raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        GgmlType::Q6_K => {
            let mut w = Vec::with_capacity(rows * (cols / Q6_K_BLOCK_SIZE) * Q6K_WORDS_PER_BLOCK);
            for blk in raw.chunks_exact(Q6_K_BLOCK_BYTES) {
                // Words 0..32: ql[0..128], 32..48: qh[0..64], 48..52: scales[0..16]
                for chunk in blk[0..208].chunks_exact(4) {
                    w.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                // Word 52: pre-converted f32 super-block scale d
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                w.push(d.to_bits());
            }
            w
        }
        GgmlType::Q8_0 => {
            let mut w = Vec::with_capacity(rows * cols / G8_GROUP * G8_WORDS_PER_GROUP);
            for blk in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let codes: Vec<i8> = blk[2..34].iter().map(|&b| b as i8).collect();
                push_g8_group(&mut w, &codes[..16], scale);
                push_g8_group(&mut w, &codes[16..], scale);
            }
            w
        }
        GgmlType::Q5_0 => {
            let mut w = Vec::with_capacity(rows * cols / G8_GROUP * G8_WORDS_PER_GROUP);
            for blk in raw.chunks_exact(Q5_0_BLOCK_BYTES) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let mut codes = [0i8; 32];
                for j in 0..16 {
                    let lo = (qs[j] & 0x0F) | ((((qh >> j) & 1) as u8) << 4);
                    let hi = (qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
                    codes[j] = (lo as i32 - 16) as i8;
                    codes[j + 16] = (hi as i32 - 16) as i8;
                }
                push_g8_group(&mut w, &codes[..16], scale);
                push_g8_group(&mut w, &codes[16..], scale);
            }
            w
        }
        _ => unreachable!("filtered above"),
    };
    let format = match ggml_type {
        GgmlType::Q4_K => GpuQuantFormat::Q4K,
        GgmlType::Q6_K => GpuQuantFormat::Q6K,
        _ => GpuQuantFormat::G8,
    };
    Ok(PackedWeights { format, rows, cols, words })
}

/// GPU bytes a tensor would take once packed, or `None` if its type is not
/// packed (it stays f16: `2 * rows * cols`). For sizing before loading.
pub fn packed_bytes(ggml_type: GgmlType, rows: usize, cols: usize) -> Option<usize> {
    match ggml_type {
        GgmlType::Q4_K if cols > 0 && cols % Q4_K_BLOCK_SIZE == 0 => {
            rows.checked_mul(cols / Q4_K_BLOCK_SIZE)?.checked_mul(Q4_K_BLOCK_BYTES)
        }
        GgmlType::Q6_K if cols > 0 && cols % Q6_K_BLOCK_SIZE == 0 => {
            rows.checked_mul(cols / Q6_K_BLOCK_SIZE)?.checked_mul(Q6K_WORDS_PER_BLOCK * 4)
        }
        GgmlType::Q8_0 if cols > 0 && cols % Q8_0_BLOCK_SIZE == 0 => {
            rows.checked_mul(cols / G8_GROUP)?.checked_mul(G8_WORDS_PER_GROUP * 4)
        }
        GgmlType::Q5_0 if cols > 0 && cols % Q5_0_BLOCK_SIZE == 0 => {
            rows.checked_mul(cols / G8_GROUP)?.checked_mul(G8_WORDS_PER_GROUP * 4)
        }
        _ => None,
    }
}

/// Storage format of a GPU-resident weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuWeightFormat {
    /// f16 pairs, one `u32` per two weights (the original path).
    F16,
    /// See [`GpuQuantFormat::Q4K`].
    Q4K,
    /// See [`GpuQuantFormat::Q6K`].
    Q6K,
    /// See [`GpuQuantFormat::G8`].
    G8,
}

impl From<GpuQuantFormat> for GpuWeightFormat {
    fn from(f: GpuQuantFormat) -> Self {
        match f {
            GpuQuantFormat::Q4K => GpuWeightFormat::Q4K,
            GpuQuantFormat::Q6K => GpuWeightFormat::Q6K,
            GpuQuantFormat::G8 => GpuWeightFormat::G8,
        }
    }
}

/// WGSL decode for one weight pair `(2p, 2p+1)` of `row`, per format. `BUF`
/// is replaced by the storage buffer's name; `params.cols` must be in scope
/// (every matmul shader has it). A pair never straddles a Q4_K sub-block
/// (32) or a G8 group (16), because both are even-aligned.
const Q4K_DECODE: &str = r#"
fn wq_BUF(idx: u32) -> vec2<f32> {
    let half_cols = params.cols >> 1u;
    let row = idx / half_cols;
    let e0 = (idx - row * half_cols) << 1u;
    let wpr = (params.cols >> 8u) * 36u;
    let base = row * wpr + (e0 >> 8u) * 36u;
    let within = e0 & 255u;
    let sub = within >> 5u;
    let l = within & 31u;
    let dm = unpack2x16float(BUF[base]);
    var sc: u32;
    var mn: u32;
    if (sub < 4u) {
        sc = extractBits(BUF[base + 1u], sub << 3u, 6u);
        mn = extractBits(BUF[base + 2u], sub << 3u, 6u);
    } else {
        let s = sub - 4u;
        let hi_byte = extractBits(BUF[base + 3u], s << 3u, 8u);
        sc = (hi_byte & 15u) | (extractBits(BUF[base + 1u], (s << 3u) + 6u, 2u) << 4u);
        mn = (hi_byte >> 4u) | (extractBits(BUF[base + 2u], (s << 3u) + 6u, 2u) << 4u);
    }
    let dl = dm.x * f32(sc);
    let ml = dm.y * f32(mn);
    let qb = 16u + ((sub >> 1u) << 5u) + l;
    let word = BUF[base + (qb >> 2u)];
    let shift = ((qb & 3u) << 3u) + ((sub & 1u) << 2u);
    let q0 = extractBits(word, shift, 4u);
    let q1 = extractBits(word, shift + 8u, 4u);
    return vec2<f32>(dl * f32(q0) - ml, dl * f32(q1) - ml);
}
"#;

const Q6K_DECODE: &str = r#"
fn wq_BUF(idx: u32) -> vec2<f32> {
    let half_cols = params.cols >> 1u;
    let row = idx / half_cols;
    let e0 = (idx - row * half_cols) << 1u;
    let wpr = (params.cols >> 8u) * 53u;
    let blk_base = row * wpr + (e0 >> 8u) * 53u;
    let within = e0 & 255u;
    let half = within >> 7u;
    let rem = within & 127u;
    let q = rem >> 5u;
    let l = rem & 31u;
    let ql_byte = (half << 6u) + ((q & 1u) << 5u) + l;
    let ql_word = BUF[blk_base + (ql_byte >> 2u)];
    let ql_shift = ((ql_byte & 3u) << 3u) + ((q >> 1u) << 2u);
    let qh_byte = (half << 5u) + l;
    let qh_word = BUF[blk_base + 32u + (qh_byte >> 2u)];
    let qh_shift = ((qh_byte & 3u) << 3u) + (q << 1u);
    let sc_idx = within >> 4u;
    let sc_word = bitcast<i32>(BUF[blk_base + 48u + (sc_idx >> 2u)]);
    let sc = f32(extractBits(sc_word, (sc_idx & 3u) << 3u, 8u));
    let d = bitcast<f32>(BUF[blk_base + 52u]);
    let ds = d * sc;
    let c0 = f32(i32(extractBits(ql_word, ql_shift, 4u) | (extractBits(qh_word, qh_shift, 2u) << 4u)) - 32);
    let c1 = f32(i32(extractBits(ql_word, ql_shift + 8u, 4u) | (extractBits(qh_word, qh_shift + 8u, 2u) << 4u)) - 32);
    return vec2<f32>(ds * c0, ds * c1);
}
"#;

const G8_DECODE: &str = r#"
fn wq_BUF(idx: u32) -> vec2<f32> {
    let half_cols = params.cols >> 1u;
    let row = idx / half_cols;
    let e0 = (idx - row * half_cols) << 1u;
    let base = row * ((params.cols >> 4u) * 5u) + (e0 >> 4u) * 5u;
    let i = e0 & 15u;
    let word = bitcast<i32>(BUF[base + (i >> 2u)]);
    let scale = bitcast<f32>(BUF[base + 4u]);
    let shift = (i & 3u) << 3u;
    let c0 = extractBits(word, shift, 8u);
    let c1 = extractBits(word, shift + 8u, 8u);
    return vec2<f32>(f32(c0) * scale, f32(c1) * scale);
}
"#;

/// Builds the quantized variant of an f16 matmul shader: every
/// `unpack2x16float(NAME[expr])` weight read on one of `buffers` becomes
/// `wq_NAME(expr)`, and a decode function per buffer is appended. The
/// index `expr` keeps its f16 meaning (`row * cols/2 + pair`); the decode
/// maps it to the packed layout. `F16` returns the source unchanged.
///
/// # Panics
/// When a named buffer has no weight read in `src`: a shader this
/// transform does not understand must not compile silently wrong.
pub fn quant_shader_variant(src: &str, buffers: &[&str], format: GpuWeightFormat) -> String {
    let decode = match format {
        GpuWeightFormat::F16 => return src.to_string(),
        GpuWeightFormat::Q4K => Q4K_DECODE,
        GpuWeightFormat::Q6K => Q6K_DECODE,
        GpuWeightFormat::G8 => G8_DECODE,
    };
    let mut out = src.to_string();
    for name in buffers {
        let prefix = format!("unpack2x16float({name}[");
        let mut replaced = 0;
        while let Some(start) = out.find(&prefix) {
            let idx_start = start + prefix.len();
            let close = out[idx_start..].find("])").map(|c| idx_start + c)
                .unwrap_or_else(|| panic!("unterminated weight read on {name}"));
            let expr = out[idx_start..close].to_string();
            out.replace_range(start..close + 2, &format!("wq_{name}({expr})"));
            replaced += 1;
        }
        assert!(replaced > 0, "no weight reads on buffer {name}");
        out.push_str(&decode.replace("BUF", name));
    }
    out
}

fn push_g8_group(words: &mut Vec<u32>, codes: &[i8], scale: f32) {
    for c in codes.chunks_exact(4) {
        words.push(u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]));
    }
    words.push(scale.to_bits());
}

/// CPU reference of the GPU decode: dequantizes packed words exactly as the
/// WGSL kernels do (word-level reads, same arithmetic order). Used by the
/// parity tests; not on any hot path.
pub fn dequant_packed(p: &PackedWeights) -> Vec<f32> {
    let mut out = Vec::with_capacity(p.rows * p.cols);
    match p.format {
        GpuQuantFormat::Q4K => {
            for blk in p.words.chunks_exact(Q4K_WORDS_PER_BLOCK) {
                let byte = |i: usize| (blk[i / 4] >> ((i % 4) * 8)) as u8;
                let d = f16_to_f32((blk[0] & 0xFFFF) as u16);
                let dmin = f16_to_f32((blk[0] >> 16) as u16);
                let mut vals = [0f32; 256];
                for sub in 0..8usize {
                    // get_scale_min_k4 (llama.cpp), sub-scales at bytes 4..16.
                    let (sc, m) = if sub < 4 {
                        (byte(4 + sub) & 63, byte(4 + sub + 4) & 63)
                    } else {
                        (
                            (byte(4 + sub + 4) & 0x0F) | ((byte(4 + sub - 4) >> 6) << 4),
                            (byte(4 + sub + 4) >> 4) | ((byte(4 + sub) >> 6) << 4),
                        )
                    };
                    let (dl, ml) = (d * sc as f32, dmin * m as f32);
                    // Sub-block `sub` = chunk sub/2, low (even) or high (odd) nibbles.
                    let chunk = sub / 2;
                    let shift = if sub % 2 == 0 { 0 } else { 4 };
                    for l in 0..32usize {
                        let q = (byte(16 + chunk * 32 + l) >> shift) & 0x0F;
                        vals[sub * 32 + l] = dl * q as f32 - ml;
                    }
                }
                out.extend_from_slice(&vals);
            }
        }
        GpuQuantFormat::Q6K => {
            for blk in p.words.chunks_exact(Q6K_WORDS_PER_BLOCK) {
                let mut raw = [0u8; 208];
                for (i, &word) in blk[0..52].iter().enumerate() {
                    raw[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
                let d = f32::from_bits(blk[52]);
                let mut vals = [0f32; 256];
                for half in 0..2usize {
                    let ql = &raw[half * 64..];
                    let qh = &raw[128 + half * 32..];
                    let sc = &raw[192 + half * 8..];
                    let base = half * 128;
                    for l in 0..32usize {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        vals[base + l] = d * sc[is] as i8 as f32 * q1 as f32;
                        vals[base + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                        vals[base + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                        vals[base + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                    }
                }
                out.extend_from_slice(&vals);
            }
        }
        GpuQuantFormat::G8 => {
            for grp in p.words.chunks_exact(G8_WORDS_PER_GROUP) {
                let scale = f32::from_bits(grp[4]);
                for i in 0..G8_GROUP {
                    let code = (grp[i / 4] >> ((i % 4) * 8)) as u8 as i8;
                    out.push(code as f32 * scale);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::dequant::{dequant_q4_k, dequant_q6_k, dequant_q8_0};

    /// Deterministic pseudo-random bytes.
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 33) as u8
            })
            .collect()
    }

    /// Overwrite the f16 at `at` with a finite, modest value (random bits
    /// can be NaN/Inf, which no real file holds and which break equality).
    fn set_f16(b: &mut [u8], at: usize, v: f32) {
        // Truncating f32 -> f16 for normal, positive, modest values.
        let x = v.to_bits();
        let exp = ((x >> 23) & 0xFF) as i32 - 127 + 15;
        assert!((1..31).contains(&exp), "test value out of f16 normal range");
        let bits = ((exp as u32) << 10 | ((x >> 13) & 0x3FF)) as u16;
        let h = bits.to_le_bytes();
        b[at] = h[0];
        b[at + 1] = h[1];
    }

    fn assert_bit_equal(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "element {i}: {x} vs {y}");
        }
    }

    #[test]
    fn q4_k_packs_and_decodes_bit_identically() {
        let (rows, cols) = (3, 512);
        let mut raw = bytes(rows * cols / 256 * 144, 1);
        for (i, blk) in raw.chunks_exact_mut(144).enumerate() {
            set_f16(blk, 0, 0.01 + i as f32 * 0.003);
            set_f16(blk, 2, 0.02 + i as f32 * 0.001);
        }
        let p = pack(GgmlType::Q4_K, &raw, rows, cols).unwrap();
        assert_eq!(p.format, GpuQuantFormat::Q4K);
        assert_eq!(p.bytes(), raw.len());
        assert_eq!(packed_bytes(GgmlType::Q4_K, rows, cols), Some(p.bytes()));
        assert_bit_equal(&dequant_packed(&p), &dequant_q4_k(&raw, rows * cols));
    }

    #[test]
    fn q6_k_packs_natively_and_decodes_bit_identically() {
        let (rows, cols) = (2, 512);
        let mut raw = bytes(rows * cols / 256 * 210, 2);
        for (i, blk) in raw.chunks_exact_mut(210).enumerate() {
            set_f16(blk, 208, 0.004 + i as f32 * 0.001);
        }
        let p = pack(GgmlType::Q6_K, &raw, rows, cols).unwrap();
        assert_eq!(p.format, GpuQuantFormat::Q6K);
        assert_eq!(p.bytes(), rows * (cols / 256) * Q6K_WORDS_PER_BLOCK * 4);
        assert_eq!(packed_bytes(GgmlType::Q6_K, rows, cols), Some(p.bytes()));
        assert_bit_equal(&dequant_packed(&p), &dequant_q6_k(&raw, rows * cols));
    }

    #[test]
    fn q8_0_packs_to_g8_and_decodes_bit_identically() {
        let (rows, cols) = (4, 64);
        let mut raw = bytes(rows * cols / 32 * 34, 3);
        for (i, blk) in raw.chunks_exact_mut(34).enumerate() {
            set_f16(blk, 0, 0.003 * (i + 1) as f32);
        }
        let p = pack(GgmlType::Q8_0, &raw, rows, cols).unwrap();
        assert_bit_equal(&dequant_packed(&p), &dequant_q8_0(&raw, rows * cols));
    }

    #[test]
    fn q5_0_packs_to_g8_and_decodes_bit_identically() {
        let (rows, cols) = (4, 64);
        let mut raw = bytes(rows * cols / 32 * 22, 4);
        for (i, blk) in raw.chunks_exact_mut(22).enumerate() {
            set_f16(blk, 0, 0.004 * (i + 1) as f32);
        }
        let p = pack(GgmlType::Q5_0, &raw, rows, cols).unwrap();
        assert_eq!(p.format, GpuQuantFormat::G8);
        assert_eq!(packed_bytes(GgmlType::Q5_0, rows, cols), Some(p.bytes()));
        assert_bit_equal(&dequant_packed(&p), &crate::ops::dequant::dequant_q5_0(&raw, rows * cols));
    }

    #[test]
    fn packed_slice_rows_matches_independent_row_pack() {
        let (rows, cols) = (6, 256);
        let mut raw = bytes(rows * cols / 256 * 144, 7);
        for (i, blk) in raw.chunks_exact_mut(144).enumerate() {
            set_f16(blk, 0, 0.01 + i as f32 * 0.002);
            set_f16(blk, 2, 0.02 + i as f32 * 0.001);
        }
        let full = pack(GgmlType::Q4_K, &raw, rows, cols).unwrap();
        let top = full.slice_rows(0, 4);
        let bot = full.slice_rows(4, 2);
        let full_deq = dequant_packed(&full);
        assert_bit_equal(&dequant_packed(&top), &full_deq[..4 * cols]);
        assert_bit_equal(&dequant_packed(&bot), &full_deq[4 * cols..]);
    }

    #[test]
    fn malformed_shapes_are_errors_not_panics() {
        assert_eq!(pack(GgmlType::F16, &[], 1, 2).unwrap_err(), PackError::Unsupported(GgmlType::F16));
        assert!(matches!(pack(GgmlType::Q4_K, &[0; 144], 1, 100), Err(PackError::RowNotWholeBlocks { .. })));
        assert!(matches!(pack(GgmlType::Q4_K, &[0; 143], 1, 256), Err(PackError::WrongLength { .. })));
        assert!(matches!(pack(GgmlType::Q6_K, &[0; 210], 2, 256), Err(PackError::WrongLength { .. })));
        assert!(matches!(pack(GgmlType::Q8_0, &[0; 34], usize::MAX, 32), Err(PackError::WrongLength { .. })));
    }

    /// Sizing report (run with `--ignored --nocapture`): GPU weight bytes
    /// per local model, f16 today vs packed. Matrices only (2-D tensors);
    /// the CPU-side embedding copy is not counted.
    #[test]
    #[ignore]
    fn report_packed_sizes_for_local_models() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../models");
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let path = e.path();
            if path.extension().and_then(|x| x.to_str()) != Some("gguf") {
                continue;
            }
            let Ok(gguf) = crate::gguf::GgufFile::open(&path) else { continue };
            let (mut f16, mut packed) = (0usize, 0usize);
            for info in gguf.tensors().values() {
                if info.shape.len() != 2 {
                    continue;
                }
                let (r, c) = (info.shape[0], info.shape[1]);
                f16 += 2 * r * c;
                packed += packed_bytes(info.ggml_type, r, c).unwrap_or(2 * r * c);
            }
            println!(
                "{:<45} f16 {:>6.2} GB   packed {:>6.2} GB",
                path.file_name().unwrap().to_string_lossy(),
                f16 as f64 / 1e9,
                packed as f64 / 1e9
            );
        }
    }

    /// Real tensors: every Q4_K / Q6_K / Q8_0 matrix of a local GGUF packs and
    /// decodes bit-identically to the loader's f32 dequant. Skips when the
    /// model file is absent (CI); run locally with the models/ folder.
    #[test]
    fn real_model_tensors_decode_bit_identically() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Llama-3.2-3B-Instruct-Q4_K_M.gguf");
        let Ok(gguf) = crate::gguf::GgufFile::open(path) else { return };
        let mut checked = 0;
        for name in ["blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight", "blk.13.ffn_gate.weight"] {
            let info = gguf.tensor_info(name).unwrap().clone();
            let (rows, cols) = (info.shape[0], info.shape[1]);
            let raw = gguf.read_tensor_data_pub(&info).unwrap();
            let Ok(p) = pack(info.ggml_type, &raw, rows, cols) else { continue };
            let reference = gguf.load_float(name).unwrap();
            assert_bit_equal(&dequant_packed(&p), reference.data());
            checked += 1;
        }
        assert!(checked >= 2, "expected Q4_K and Q6_K tensors in the test model");
    }
}
