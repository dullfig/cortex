//! GGUF model file parser for cortex float weights.
//!
//! Implements the GGUF v3 format. Supports F32 / F16 / BF16 and the
//! Q4_K / Q5_K / Q6_K block-quantized types (dequantized to f32 at
//! load time). Ternary (TQ1_0 / TQ2_0 / I2S) was removed 2026-05-29
//! when BitNet inference moved to the ternary-rs crate.
//!
//! No mmap, no unsafe, no external ML deps — just std + thiserror.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use thiserror::Error;
use tracing::{debug, info};

use crate::tensor::FloatTensor;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// GGUF magic: "GGUF" in little-endian.
const GGUF_MAGIC: u32 = 0x46554747; // 'G','G','U','F' as little-endian u32

/// Supported GGUF version.
const GGUF_VERSION: u32 = 3;

/// Default tensor data alignment in bytes.
const DEFAULT_ALIGNMENT: usize = 32;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors that can occur while parsing a GGUF file.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("bad magic number: expected 0x{GGUF_MAGIC:08X} ('GGUF'), got 0x{0:08X}")]
    BadMagic(u32),

    // Review #13–#16: every size the file declares is checked against the
    // file before it is allocated, indexed or seeked to. A hostile or
    // corrupt file is an `Err` from `load_model`, never an abort or panic.
    #[error("truncated or inconsistent file: {what} needs {needed} bytes at offset {offset} but the file is {file_len} bytes")]
    Truncated { what: String, needed: u64, offset: u64, file_len: u64 },

    #[error("{what} count {count} cannot fit in the remaining {remaining} bytes (at most {max} entries)")]
    CountTooLarge { what: &'static str, count: u64, remaining: u64, max: u64 },

    #[error("tensor '{name}' declares {n_dims} dimensions; GGUF allows 1..=4")]
    BadDimensionCount { name: String, n_dims: u32 },

    #[error("tensor '{name}' declares a zero dimension: {dims:?}")]
    ZeroDimension { name: String, dims: Vec<u64> },

    #[error("tensor '{name}' is too large: dimensions {dims:?} overflow the element or byte count")]
    TensorTooLarge { name: String, dims: Vec<u64> },

    #[error("invalid general.alignment {0}: must be a non-zero power of two")]
    InvalidAlignment(u64),

    #[error("metadata key '{0}' is an array of arrays, which is not supported")]
    NestedArrayUnsupported(String),

    // Review #17/#19: the loader rejects a config or tensor shape it would
    // otherwise divide by, allocate from, or assert on — at load, naming
    // the field, never on the first request.
    #[error("invalid model config: {key} = {value}: {reason}")]
    InvalidConfig { key: String, value: String, reason: &'static str },

    #[error("tensor '{tensor}' has shape {actual:?}, expected {expected:?}")]
    DimensionMismatch { tensor: String, expected: Vec<usize>, actual: Vec<usize> },

    #[error("failed to upload tensor '{tensor}' to GPU weights heap: {reason}")]
    GpuUpload { tensor: String, reason: String },

    // Review #21: tokenizer metadata that does not describe the vocabulary
    // (mismatched array lengths, out-of-range ids, wrong element types).
    #[error("invalid tokenizer metadata: {field}: {message}")]
    InvalidTokenizer { field: &'static str, message: String },

    #[error("unsupported GGUF version: {0} (expected {GGUF_VERSION})")]
    UnsupportedVersion(u32),

    #[error("invalid metadata value type: {0}")]
    InvalidValueType(u32),

    #[error("invalid UTF-8 string in GGUF metadata")]
    InvalidString(#[from] std::string::FromUtf8Error),

    #[error("unsupported tensor type code: {0}")]
    UnsupportedTensorType(u32),

    #[error("tensor shape mismatch: expected {expected} elements, got {actual}")]
    TensorShapeMismatch { expected: u64, actual: u64 },

    #[error("missing metadata key: {0}")]
    MissingMetadata(String),

    #[error("metadata type mismatch for key '{key}': expected {expected}")]
    MetadataTypeMismatch {
        key: String,
        expected: &'static str,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, GgufError>;

// ---------------------------------------------------------------------------
// GGML tensor types
// ---------------------------------------------------------------------------

/// Tensor element types supported by GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    /// 4-bit quantized, 32-element blocks.
    Q4_0 = 2,
    /// 4-bit quantized with min, 32-element blocks.
    Q4_1 = 3,
    /// 5-bit quantized, 32-element blocks.
    Q5_0 = 6,
    /// 5-bit quantized with min, 32-element blocks.
    Q5_1 = 7,
    /// 8-bit quantized, 32-element blocks.
    Q8_0 = 8,
    /// 2-bit K-quant, 256-element super-blocks.
    Q2_K = 10,
    /// 3-bit K-quant, 256-element super-blocks.
    Q3_K = 11,
    /// 4-bit K-quant, 256-element super-blocks. Most popular HuggingFace format.
    Q4_K = 12,
    /// 5-bit K-quant, 256-element super-blocks.
    Q5_K = 13,
    /// 6-bit K-quant, 256-element super-blocks.
    Q6_K = 14,
    /// Brain floating point 16.
    BF16 = 30,
}

impl GgmlType {
    /// Whether this type is a standard quantized format (needs dequantization).
    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K
            | GgmlType::Q5_K | GgmlType::Q6_K
        )
    }

    /// Whether this type is a plain float format (F32/F16/BF16).
    pub fn is_float(self) -> bool {
        matches!(self, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
    }
}

impl TryFrom<u32> for GgmlType {
    type Error = GgufError;

    fn try_from(v: u32) -> Result<Self> {
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            6 => Ok(GgmlType::Q5_0),
            7 => Ok(GgmlType::Q5_1),
            8 => Ok(GgmlType::Q8_0),
            10 => Ok(GgmlType::Q2_K),
            11 => Ok(GgmlType::Q3_K),
            12 => Ok(GgmlType::Q4_K),
            13 => Ok(GgmlType::Q5_K),
            14 => Ok(GgmlType::Q6_K),
            30 => Ok(GgmlType::BF16),
            // Ternary types (TQ1_0=34, TQ2_0=35, I2S=36) intentionally
            // not supported: cortex is float-only after the 2026-05-29
            // BitNet un-merge. Use the `ternary-rs` crate for BitNet
            // models. The error message guides callers there.
            34 | 35 | 36 => Err(GgufError::UnsupportedTensorType(v)),
            _ => Err(GgufError::UnsupportedTensorType(v)),
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata values
// ---------------------------------------------------------------------------

/// A typed metadata value from the GGUF header.
#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetadataValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match self {
            MetadataValue::I32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetadataValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    /// Any numeric metadata variant (`F32`, `F64`, or integer) widened/converted
    /// to `f32`. Some GGUF converters (e.g. Mistral 3 Tekken) emit zero-filled
    /// `tokenizer.ggml.scores` arrays as `I32` instead of `F32`.
    pub fn as_number_f32(&self) -> Option<f32> {
        match self {
            MetadataValue::F32(v) => Some(*v),
            MetadataValue::F64(v) => Some(*v as f32),
            other => other.as_int().map(|n| n as f32),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetadataValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            MetadataValue::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Any integer variant as `i64` (review #21: ids and token types are
    /// written with whatever width the converter chose; the strict
    /// `as_u32`/`as_i32` silently fell back to defaults on a mismatch).
    pub fn as_int(&self) -> Option<i64> {
        match self {
            MetadataValue::U8(v) => Some(*v as i64),
            MetadataValue::I8(v) => Some(*v as i64),
            MetadataValue::U16(v) => Some(*v as i64),
            MetadataValue::I16(v) => Some(*v as i64),
            MetadataValue::U32(v) => Some(*v as i64),
            MetadataValue::I32(v) => Some(*v as i64),
            MetadataValue::U64(v) => i64::try_from(*v).ok(),
            MetadataValue::I64(v) => Some(*v),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor info
// ---------------------------------------------------------------------------

/// Metadata about a single tensor in the GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Tensor name (e.g., "blk.0.attn_q.weight").
    pub name: String,
    /// Shape dimensions, outermost first (reversed from GGUF storage order).
    pub shape: Vec<usize>,
    /// Element type.
    pub ggml_type: GgmlType,
    /// Byte offset from start of tensor data section.
    pub offset: u64,
    /// Total number of elements.
    pub n_elements: u64,
}

// ---------------------------------------------------------------------------
// Model config
// ---------------------------------------------------------------------------

/// LLaMA-family hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: u32,
    pub embedding_dim: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub context_length: u32,
    pub intermediate_size: u32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// `{arch}.rope.scaling.type` as the GGUF spec stores it — a string
    /// ("linear", "yarn"; "none"/absent → `None`). Review #18: this used to
    /// be read as a u32 (always 0) and misused as the NORM/NEOX layout
    /// selector. The layout is a property of the architecture
    /// (`loader::rope_layout_for`); the scaling method is not implemented
    /// and is surfaced as a warning by the loader.
    pub rope_scaling: Option<String>,
    /// RoPE scaling factor (`{arch}.rope.scaling.factor`, e.g. 16.0 for Ministral-3 YaRN).
    pub rope_scaling_factor: Option<f32>,
    /// Original pre-scaling context length (`{arch}.rope.scaling.original_context_length`).
    pub rope_orig_context: Option<u32>,
    /// YaRN `beta_fast` (`{arch}.rope.scaling.yarn_beta_fast` / `beta_fast`, default 32.0).
    pub rope_yarn_beta_fast: Option<f32>,
    /// YaRN `beta_slow` (`{arch}.rope.scaling.yarn_beta_slow` / `beta_slow`, default 1.0).
    pub rope_yarn_beta_slow: Option<f32>,
    /// Hidden activation function name (e.g., "silu", "relu2", "gelu").
    /// Defaults to "silu" if not specified.
    pub hidden_act: String,
    /// Model name from `general.name` metadata (e.g., "Falcon3-7B-Instruct-1.58bit").
    pub model_name: Option<String>,
    /// Number of MoE experts per layer (None = dense model).
    pub expert_count: Option<u32>,
    /// Number of experts activated per token (top-k routing, default 2).
    pub expert_used_count: Option<u32>,
    /// Explicit per-head key/query dimension (`{arch}.attention.key_length`).
    /// `None` defaults to `embedding_dim / n_heads`. Models like Mistral Nemo
    /// (embed=5120, heads=32, key_length=128) set this explicitly.
    pub key_length: Option<u32>,
}

/// Upper bound on `block_count` / `expert_count` accepted at load. Real
/// models are well under 200 layers; the cap exists so a hostile value
/// cannot size a `Vec::with_capacity` into an allocation abort.
pub const MAX_LAYERS: u32 = 1024;
/// Upper bound on `attention.head_count` / `attention.head_count_kv`.
pub const MAX_HEADS: u32 = 4096;
/// Upper bound on per-head dimension (`attention.key_length` or `embedding_length / head_count`).
pub const MAX_HEAD_DIM: u32 = 4096;
/// Upper bound on `embedding_length`.
pub const MAX_EMBEDDING_DIM: u32 = 262_144;
/// Upper bound on `feed_forward_length`.
pub const MAX_INTERMEDIATE_SIZE: u32 = 1_048_576;
/// Upper bound on `vocab_size`.
pub const MAX_VOCAB_SIZE: u32 = 4_194_304;
/// Upper bound on `context_length` / `rope.scaling.original_context_length`.
pub const MAX_CONTEXT_LENGTH: u32 = 16_777_216;

impl ModelConfig {
    /// Per-head dimension: explicit `attention.key_length` when present, else
    /// `embedding_length / head_count`. Only meaningful after `validate()`.
    pub fn head_dim(&self) -> u32 {
        self.key_length.unwrap_or_else(|| self.embedding_dim / self.n_heads.max(1))
    }

    /// Review #17: everything the loader or the forward pass would divide
    /// by, allocate from, or assert on is checked here first, and a bad
    /// value is an `Err` naming the key. Called by `load_model` before any
    /// tensor is read.
    pub fn validate(&self) -> Result<()> {
        fn bad<T: std::fmt::Display>(key: &str, value: T, reason: &'static str) -> Result<()> {
            Err(GgufError::InvalidConfig { key: key.to_string(), value: value.to_string(), reason })
        }
        if self.n_heads == 0 || self.n_heads > MAX_HEADS {
            return bad("attention.head_count", self.n_heads, "must be in 1..=4096");
        }
        if self.n_kv_heads == 0 || self.n_kv_heads > MAX_HEADS {
            return bad("attention.head_count_kv", self.n_kv_heads, "must be in 1..=4096");
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return bad(
                "attention.head_count_kv",
                format!("{} (head_count {})", self.n_kv_heads, self.n_heads),
                "head_count must be a multiple of head_count_kv",
            );
        }
        if self.embedding_dim == 0 || self.embedding_dim > MAX_EMBEDDING_DIM {
            return bad("embedding_length", self.embedding_dim, "must be in 1..=262144");
        }
        let head_dim = match self.key_length {
            Some(kd) => {
                if kd == 0 || kd > MAX_HEAD_DIM || kd % 4 != 0 {
                    return bad(
                        "attention.key_length",
                        kd,
                        "must be a non-zero multiple of 4 up to 4096 (packed-f16 RoPE)",
                    );
                }
                kd
            }
            None => {
                if self.embedding_dim % self.n_heads != 0 {
                    return bad(
                        "embedding_length",
                        format!("{} (head_count {})", self.embedding_dim, self.n_heads),
                        "must be a multiple of head_count",
                    );
                }
                let hd = self.embedding_dim / self.n_heads;
                if hd > MAX_HEAD_DIM || hd % 4 != 0 {
                    return bad(
                        "embedding_length",
                        format!("{} (head_dim {hd})", self.embedding_dim),
                        "head_dim must be a multiple of 4 up to 4096 (packed-f16 RoPE)",
                    );
                }
                hd
            }
        };
        let _ = head_dim;
        // Audit 2026-12-25: activations are packed two f16 per u32, so an odd
        // width loads and then panics per request in pack_f16. With
        // key_length set, the multiple-of-head_count check above is skipped.
        if self.embedding_dim % 2 != 0 {
            return bad("embedding_length", self.embedding_dim, "must be even (packed-f16 activations)");
        }
        if self.n_layers == 0 || self.n_layers > MAX_LAYERS {
            return bad("block_count", self.n_layers, "must be in 1..=1024");
        }
        if self.intermediate_size == 0 || self.intermediate_size > MAX_INTERMEDIATE_SIZE || self.intermediate_size % 2 != 0 {
            return bad("feed_forward_length", self.intermediate_size, "must be even and in 2..=1048576 (packed-f16 activations)");
        }
        if self.vocab_size == 0 || self.vocab_size > MAX_VOCAB_SIZE {
            return bad("vocab_size", self.vocab_size, "must be in 1..=4194304");
        }
        if self.context_length == 0 || self.context_length > MAX_CONTEXT_LENGTH {
            return bad("context_length", self.context_length, "must be in 1..=16777216");
        }
        if let Some(n) = self.expert_count {
            if n == 0 || n > MAX_LAYERS {
                return bad("expert_count", n, "must be in 1..=1024");
            }
            let k = self.expert_used_count.unwrap_or(2);
            if k == 0 || k > n {
                return bad("expert_used_count", format!("{k} (expert_count {n})"), "must be in 1..=expert_count");
            }
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return bad("rope.freq_base", self.rope_theta, "must be finite and > 0");
        }
        if let Some(f) = self.rope_scaling_factor {
            if !(f.is_finite() && f > 0.0) {
                return bad("rope.scaling.factor", f, "must be finite and > 0");
            }
        }
        // Audit 2026-12-25 (both auditors): YaRN takes ln(base) and asserts
        // base > 1, so a base in (0, 1] must be an Err here, not a panic there.
        if self.rope_scaling.as_deref() == Some("yarn") && self.rope_theta <= 1.0 {
            return bad("rope.freq_base", self.rope_theta, "must be > 1 with yarn scaling");
        }
        if let Some(orig) = self.rope_orig_context {
            if orig == 0 || orig > MAX_CONTEXT_LENGTH {
                return bad("rope.scaling.original_context_length", orig, "must be in 1..=16777216");
            }
        }
        // Audit 2026-12-25 (claude #3): beta_fast / beta_slow <= 0 or
        // non-finite silently made YaRN a no-op or degenerated its ramp.
        if let Some(bf) = self.rope_yarn_beta_fast {
            if !(bf.is_finite() && bf > 0.0) {
                return bad("rope.scaling.yarn_beta_fast", bf, "must be finite and > 0");
            }
        }
        if let Some(bs) = self.rope_yarn_beta_slow {
            if !(bs.is_finite() && bs > 0.0) {
                return bad("rope.scaling.yarn_beta_slow", bs, "must be finite and > 0");
            }
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return bad("attention.layer_norm_rms_epsilon", self.rms_norm_eps, "must be finite and > 0");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GgufReader — generic little-endian binary reader
// ---------------------------------------------------------------------------

/// A little-endian binary reader over any `Read + Seek` source. Knows the
/// source's total length so every file-declared size can be bounded
/// (`ensure_available`) before anything is allocated from it.
struct GgufReader<R: Read + Seek> {
    inner: R,
    file_len: u64,
}

/// Smallest on-disk size of one metadata scalar of `type_id` (strings count
/// their 8-byte length prefix). `None` for unknown types and for arrays.
fn scalar_min_size(type_id: u32) -> Option<u64> {
    match type_id {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        8 | 10 | 11 | 12 => Some(8),
        _ => None,
    }
}

/// Smallest on-disk size of one metadata entry: 8-byte key length + empty
/// key + 4-byte type id + 1-byte value.
const MIN_METADATA_ENTRY_BYTES: u64 = 8 + 4 + 1;
/// Smallest on-disk size of one tensor info: 8-byte name length + empty
/// name + 4-byte n_dims + one 8-byte dim + 4-byte type + 8-byte offset.
const MIN_TENSOR_INFO_BYTES: u64 = 8 + 4 + 8 + 4 + 8;
/// GGUF's `GGML_MAX_DIMS`.
const MAX_DIMS: u32 = 4;

impl<R: Read + Seek> GgufReader<R> {
    /// Wrap a source, probing its total length once (the position is
    /// restored). Fallible because the probe seeks.
    fn new(mut inner: R) -> Result<Self> {
        let start = inner.stream_position()?;
        let file_len = inner.seek(SeekFrom::End(0))?;
        inner.seek(SeekFrom::Start(start))?;
        Ok(Self { inner, file_len })
    }

    fn remaining(&mut self) -> Result<u64> {
        Ok(self.file_len.saturating_sub(self.stream_position()?))
    }

    /// Refuse to proceed unless `needed` more bytes exist from the current
    /// position. Called before every allocation sized from file data.
    fn ensure_available(&mut self, needed: u64, what: &str) -> Result<()> {
        let offset = self.stream_position()?;
        match offset.checked_add(needed) {
            Some(end) if end <= self.file_len => Ok(()),
            _ => Err(GgufError::Truncated {
                what: what.to_string(),
                needed,
                offset,
                file_len: self.file_len,
            }),
        }
    }

    /// Bound a declared entry count by what the rest of the file could hold.
    fn check_count(&mut self, count: u64, min_entry_bytes: u64, what: &'static str) -> Result<()> {
        let remaining = self.remaining()?;
        let max = remaining / min_entry_bytes;
        if count > max {
            return Err(GgufError::CountTooLarge { what, count, remaining, max });
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.inner.read_exact(&mut buf)?;
        Ok(buf[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.inner.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let mut buf = [0u8; 2];
        self.inner.read_exact(&mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.inner.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let mut buf = [0u8; 4];
        self.inner.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.inner.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let mut buf = [0u8; 8];
        self.inner.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let mut buf = [0u8; 4];
        self.inner.read_exact(&mut buf)?;
        Ok(f32::from_le_bytes(buf))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let mut buf = [0u8; 8];
        self.inner.read_exact(&mut buf)?;
        Ok(f64::from_le_bytes(buf))
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    /// Read a GGUF string: u64 length prefix + UTF-8 bytes. The length is
    /// bounded by the file before the buffer exists (review #13).
    fn read_gguf_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        self.ensure_available(len, "string")?;
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        Ok(String::from_utf8(buf)?)
    }

    /// Read a metadata value given its type code. `key` is for error
    /// messages only.
    fn read_metadata_value(&mut self, type_id: u32, key: &str) -> Result<MetadataValue> {
        match type_id {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_bool()?)),
            8 => Ok(MetadataValue::String(self.read_gguf_string()?)),
            9 => {
                // Array: element_type (u32) + count (u64) + elements.
                // Review #15: an array of arrays would recurse once per
                // 12 bytes of input until the stack overflows (an abort,
                // not a panic). Nothing in this crate consumes one and
                // llama.cpp never writes one, so refuse it outright — the
                // element reader below is then never re-entered for type 9.
                let elem_type = self.read_u32()?;
                if elem_type == 9 {
                    return Err(GgufError::NestedArrayUnsupported(key.to_string()));
                }
                let min_elem = scalar_min_size(elem_type)
                    .ok_or(GgufError::InvalidValueType(elem_type))?;
                let count = self.read_u64()?;
                // Review #13: bound the count by the file before reserving
                // anything; the Vec then grows only with elements actually read.
                let needed = count.checked_mul(min_elem).ok_or(GgufError::CountTooLarge {
                    what: "array element",
                    count,
                    remaining: self.remaining()?,
                    max: self.remaining()? / min_elem,
                })?;
                self.ensure_available(needed, "array elements")?;
                let mut items = Vec::new();
                for _ in 0..count {
                    items.push(self.read_metadata_value(elem_type, key)?);
                }
                Ok(MetadataValue::Array(items))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            _ => Err(GgufError::InvalidValueType(type_id)),
        }
    }

    fn stream_position(&mut self) -> Result<u64> {
        Ok(self.inner.stream_position()?)
    }
}

// ---------------------------------------------------------------------------
// Float conversion helpers
// ---------------------------------------------------------------------------

/// Convert an IEEE 754 half-precision (f16) value to f32.
///
/// Layout: 1 sign | 5 exponent | 10 mantissa
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // Signed zero
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: convert to normalized f32
            // Value = (-1)^sign * 2^(-14) * (mant / 1024)
            let val = (mant as f32) / 1024.0 * (2.0f32).powi(-14);
            if sign == 1 { -val } else { val }
        }
    } else if exp == 31 {
        // Inf or NaN
        let f32_bits = (sign << 31) | (0xFF << 23) | (mant << 13);
        f32::from_bits(f32_bits)
    } else {
        // Normalized: rebias exponent from f16 bias (15) to f32 bias (127)
        let f32_exp = exp + 127 - 15;
        let f32_bits = (sign << 31) | (f32_exp << 23) | (mant << 13);
        f32::from_bits(f32_bits)
    }
}

/// Convert a BF16 value to f32. BF16 is just the upper 16 bits of f32.
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ---------------------------------------------------------------------------
// TQ2_0 unpacking
// ---------------------------------------------------------------------------

// Ternary unpacking (TQ1_0, TQ2_0, I2S) removed 2026-05-29 — see the
// ternary-rs crate. The matching enum variants reject at TryFrom<u32>
// above with UnsupportedTensorType.

// ---------------------------------------------------------------------------
// Float tensor loading
// ---------------------------------------------------------------------------

/// Load f32/f16/bf16 tensor data and convert to f32 vec.
fn load_float_data(data: &[u8], ggml_type: GgmlType, n_elements: u64) -> Vec<f32> {
    let n = n_elements as usize;
    match ggml_type {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let offset = i * 4;
                let bytes = [data[offset], data[offset + 1], data[offset + 2], data[offset + 3]];
                out.push(f32::from_le_bytes(bytes));
            }
            out
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let offset = i * 2;
                let bits = u16::from_le_bytes([data[offset], data[offset + 1]]);
                out.push(f16_to_f32(bits));
            }
            out
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let offset = i * 2;
                let bits = u16::from_le_bytes([data[offset], data[offset + 1]]);
                out.push(bf16_to_f32(bits));
            }
            out
        }
        // Quantized types — dequantize to f32
        GgmlType::Q8_0 => crate::ops::dequant::dequant_q8_0(data, n),
        GgmlType::Q4_0 => crate::ops::dequant::dequant_q4_0(data, n),
        GgmlType::Q4_K => crate::ops::dequant::dequant_q4_k(data, n),
        GgmlType::Q6_K => crate::ops::dequant::dequant_q6_k(data, n),
        GgmlType::Q5_K => crate::ops::dequant::dequant_q5_k(data, n),
        GgmlType::Q2_K => crate::ops::dequant::dequant_q2_k(data, n),
        GgmlType::Q3_K => crate::ops::dequant::dequant_q3_k(data, n),
        GgmlType::Q5_0 => crate::ops::dequant::dequant_q5_0(data, n),
        GgmlType::Q4_1 => crate::ops::dequant::dequant_q4_1(data, n),
        GgmlType::Q5_1 => crate::ops::dequant::dequant_q5_1(data, n),
        _ => panic!("load_float_data called with non-float type: {:?}", ggml_type),
    }
}

// ---------------------------------------------------------------------------
// GgufFile — main public API
// ---------------------------------------------------------------------------

/// A parsed GGUF file handle. Parses the header cheaply; tensor data is
/// loaded on demand via `load_ternary()` / `load_float()`.
pub struct GgufFile {
    metadata: HashMap<String, MetadataValue>,
    tensors: HashMap<String, TensorInfo>,
    tensor_data_offset: u64,
    alignment: usize,
    /// Total length of the source at open time; every tensor extent was
    /// checked against it (review #13).
    file_len: u64,
    path: PathBuf,
    /// In-memory source (`open_bytes`), used by tests that load a whole
    /// synthetic model without touching the filesystem.
    data: Option<Vec<u8>>,
}

impl GgufFile {
    /// Open and parse a GGUF file from disk.
    ///
    /// This reads only the header, metadata, and tensor info — no tensor data
    /// is loaded until `load_ternary()` or `load_float()` is called.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = std::fs::File::open(&path)?;
        let reader = std::io::BufReader::new(file);
        let mut gguf = Self::open_reader(reader)?;
        gguf.path = path;
        Ok(gguf)
    }

    /// Parse a GGUF held entirely in memory; tensor loads read from the
    /// same bytes. For synthetic models in tests.
    pub fn open_bytes(data: Vec<u8>) -> Result<Self> {
        let mut gguf = Self::open_reader(std::io::Cursor::new(&data))?;
        gguf.data = Some(data);
        Ok(gguf)
    }

    /// Parse GGUF from any `Read + Seek` source (enables in-memory testing).
    pub fn open_reader<R: Read + Seek>(reader: R) -> Result<Self> {
        let mut r = GgufReader::new(reader)?;

        // Header
        let magic = r.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }

        let version = r.read_u32()?;
        if version != GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = r.read_u64()?;
        let metadata_count = r.read_u64()?;

        debug!(
            tensor_count,
            metadata_count, "parsing GGUF v{version} header"
        );

        // Review #13: the counts bound the loops, never a pre-reservation —
        // `with_capacity(u64::MAX)` was an uncatchable abort.
        r.check_count(metadata_count, MIN_METADATA_ENTRY_BYTES, "metadata")?;

        // Metadata
        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = r.read_gguf_string()?;
            let type_id = r.read_u32()?;
            let value = r.read_metadata_value(type_id, &key)?;
            metadata.insert(key, value);
        }

        // Alignment (review #14): absent → default; present → must be a
        // non-zero power of two (llama.cpp's rule). Zero reached a
        // divide-by-zero in `align_offset`.
        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => {
                let a = v.as_u32().ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "general.alignment".to_string(),
                    expected: "u32",
                })? as u64;
                if a == 0 || !a.is_power_of_two() {
                    return Err(GgufError::InvalidAlignment(a));
                }
                a as usize
            }
        };

        r.check_count(tensor_count, MIN_TENSOR_INFO_BYTES, "tensor info")?;

        // Tensor infos
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = r.read_gguf_string()?;
            let n_dims = r.read_u32()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(GgufError::BadDimensionCount { name, n_dims });
            }

            // GGUF stores dimensions innermost-first; we reverse to outermost-first
            let mut dims_gguf: Vec<u64> = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims_gguf.push(r.read_u64()?);
            }
            if dims_gguf.iter().any(|&d| d == 0) {
                return Err(GgufError::ZeroDimension { name, dims: dims_gguf });
            }
            // Review #16: the element count is a checked product; a
            // `[2^63, 2]` shape wrapped to 0 and sailed through every
            // later length assert.
            let n_elements = dims_gguf
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .filter(|&n| n <= usize::MAX as u64)
                .ok_or_else(|| GgufError::TensorTooLarge { name: name.clone(), dims: dims_gguf.clone() })?;
            let mut shape_reversed: Vec<usize> = dims_gguf.iter().map(|&d| d as usize).collect();
            shape_reversed.reverse();

            let type_code = r.read_u32()?;
            let ggml_type = GgmlType::try_from(type_code)?;
            let offset = r.read_u64()?;

            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    shape: shape_reversed,
                    ggml_type,
                    offset,
                    n_elements,
                },
            );
        }

        // Compute tensor data start: align current position to alignment boundary
        let header_end = r.stream_position()?;
        let tensor_data_offset = align_offset(header_end, alignment);
        let file_len = r.file_len;
        if tensor_data_offset > file_len {
            return Err(GgufError::Truncated {
                what: "tensor data section".to_string(),
                needed: tensor_data_offset - header_end,
                offset: header_end,
                file_len,
            });
        }

        // Review #13: every tensor's byte extent must lie inside the file
        // BEFORE anything is loaded — a 200-byte file declaring a
        // `[2^34, 4]` F32 tensor used to zero-allocate 256 GB and abort.
        for info in tensors.values() {
            tensor_extent(info, tensor_data_offset, file_len)?;
        }

        info!(
            tensor_count,
            metadata_count,
            tensor_data_offset,
            alignment,
            file_len,
            "GGUF header parsed"
        );

        Ok(Self {
            metadata,
            tensors,
            tensor_data_offset,
            alignment,
            file_len,
            path: PathBuf::new(),
            data: None,
        })
    }

    /// All metadata key-value pairs.
    pub fn metadata(&self) -> &HashMap<String, MetadataValue> {
        &self.metadata
    }

    /// Get a specific metadata value by key.
    pub fn get_metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    /// Extract LLaMA model hyperparameters from metadata.
    pub fn model_config(&self) -> Result<ModelConfig> {
        // Detect architecture prefix: "llama" or "bitnet-b1.58" etc.
        let arch = self
            .get_metadata("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let get_u32 = |suffix: &str| -> Result<u32> {
            let key = format!("{arch}.{suffix}");
            self.metadata
                .get(&key)
                .ok_or_else(|| GgufError::MissingMetadata(key.clone()))?
                .as_u32()
                .ok_or(GgufError::MetadataTypeMismatch {
                    key,
                    expected: "u32",
                })
        };

        let get_f32 = |suffix: &str| -> Result<f32> {
            let key = format!("{arch}.{suffix}");
            self.metadata
                .get(&key)
                .ok_or_else(|| GgufError::MissingMetadata(key.clone()))?
                .as_f32()
                .ok_or(GgufError::MetadataTypeMismatch {
                    key,
                    expected: "f32",
                })
        };

        // `{arch}.rope.scaling.type` is a string ("none" | "linear" | "yarn").
        let rope_scaling = {
            let key = format!("{arch}.rope.scaling.type");
            match self.metadata.get(&key) {
                None => None,
                Some(v) => {
                    let s = v.as_str().ok_or_else(|| GgufError::MetadataTypeMismatch {
                        key: key.clone(),
                        expected: "string",
                    })?;
                    if s.is_empty() || s == "none" { None } else { Some(s.to_string()) }
                }
            }
        };

        // Hidden activation: check general.hidden_act or {arch}.hidden_act, default to "silu"
        let hidden_act = self
            .get_metadata("general.hidden_act")
            .or_else(|| {
                let key = format!("{arch}.hidden_act");
                self.metadata.get(&key)
            })
            .and_then(|v| v.as_str())
            .unwrap_or("silu")
            .to_string();

        let model_name = self
            .get_metadata("general.name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // vocab_size: try {arch}.vocab_size, fall back to tokenizer token count
        let vocab_size = get_u32("vocab_size").or_else(|_| {
            // Many models (Qwen2, etc.) don't store vocab_size in metadata —
            // derive it from the tokenizer token list length.
            let key = "tokenizer.ggml.tokens";
            self.metadata
                .get(key)
                .and_then(|v| v.as_array())
                .map(|arr| arr.len() as u32)
                .ok_or(GgufError::MissingMetadata(format!("{arch}.vocab_size")))
        })?;

        // MoE fields (optional — absent for dense models)
        let expert_count = get_u32("expert_count").ok();
        let expert_used_count = get_u32("expert_used_count").ok();
        let key_length = get_u32("attention.key_length").ok();
        let rope_scaling_factor = get_f32("rope.scaling.factor").ok();
        let rope_orig_context = get_u32("rope.scaling.original_context_length").ok();
        let rope_yarn_beta_fast = get_f32("rope.scaling.yarn_beta_fast")
            .or_else(|_| get_f32("rope.scaling.beta_fast"))
            .ok();
        let rope_yarn_beta_slow = get_f32("rope.scaling.yarn_beta_slow")
            .or_else(|_| get_f32("rope.scaling.beta_slow"))
            .ok();

        Ok(ModelConfig {
            vocab_size,
            embedding_dim: get_u32("embedding_length")?,
            n_layers: get_u32("block_count")?,
            n_heads: get_u32("attention.head_count")?,
            n_kv_heads: get_u32("attention.head_count_kv")?,
            context_length: get_u32("context_length")?,
            intermediate_size: get_u32("feed_forward_length")?,
            rope_theta: get_f32("rope.freq_base")?,
            rms_norm_eps: get_f32("attention.layer_norm_rms_epsilon")?,
            rope_scaling,
            rope_scaling_factor,
            rope_orig_context,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
            hidden_act,
            model_name,
            expert_count,
            expert_used_count,
            key_length,
        })
    }

    /// All tensor infos.
    pub fn tensors(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }

    /// Get tensor info by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Load a float tensor (F32, F16, or BF16) by name.
    pub fn load_float(&self, name: &str) -> Result<FloatTensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?;

        let data = self.read_tensor_data(info)?;
        let float_data = load_float_data(&data, info.ggml_type, info.n_elements);

        debug!(
            name,
            ?info.ggml_type,
            n_elements = info.n_elements,
            "loaded float tensor"
        );

        Ok(FloatTensor::new(float_data, info.shape.clone()))
    }

    /// Load the first `n` raw bytes of a tensor (for diagnostics).
    pub fn load_raw_bytes(&self, name: &str, n: usize) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?;

        if let Some(mem) = &self.data {
            let (abs_offset, byte_size) = self.checked_extent(info, mem.len() as u64)?;
            let read_len = (n as u64).min(byte_size) as usize;
            let start = abs_offset as usize;
            return Ok(mem[start..start + read_len].to_vec());
        }
        let mut file = std::fs::File::open(&self.path)?;
        let (abs_offset, byte_size) = self.checked_extent(info, file.metadata()?.len())?;
        let read_len = (n as u64).min(byte_size) as usize;
        file.seek(SeekFrom::Start(abs_offset))?;

        let mut buf = vec![0u8; read_len];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Absolute offset and byte size of a tensor, re-validated against the
    /// length of the source about to be read (the file may have changed
    /// since `open`): a tensor that does not fit is an `Err`, never an
    /// oversized allocation (review #13/#16).
    fn checked_extent(&self, info: &TensorInfo, source_len: u64) -> Result<(u64, u64)> {
        tensor_extent(info, self.tensor_data_offset, source_len)
    }

    /// Read raw tensor bytes from the file (or the in-memory source).
    fn read_tensor_data(&self, info: &TensorInfo) -> Result<Vec<u8>> {
        if let Some(mem) = &self.data {
            let (abs_offset, byte_size) = self.checked_extent(info, mem.len() as u64)?;
            let start = abs_offset as usize;
            return Ok(mem[start..start + byte_size as usize].to_vec());
        }
        let mut file = std::fs::File::open(&self.path)?;
        let (abs_offset, byte_size) = self.checked_extent(info, file.metadata()?.len())?;
        file.seek(SeekFrom::Start(abs_offset))?;

        let mut buf = vec![0u8; byte_size as usize];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Read raw tensor bytes (for diagnostic tools that need to try different interpretations).
    pub fn read_tensor_data_pub(&self, info: &TensorInfo) -> Result<Vec<u8>> {
        self.read_tensor_data(info)
    }

    /// Load a float tensor from an in-memory reader source.
    pub fn load_float_from_reader<R: Read + Seek>(
        &self,
        name: &str,
        mut reader: R,
    ) -> Result<FloatTensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?;

        let source_len = reader.seek(SeekFrom::End(0))?;
        let (abs_offset, byte_size) = self.checked_extent(info, source_len)?;
        reader.seek(SeekFrom::Start(abs_offset))?;

        let mut buf = vec![0u8; byte_size as usize];
        reader.read_exact(&mut buf)?;

        let float_data = load_float_data(&buf, info.ggml_type, info.n_elements);
        Ok(FloatTensor::new(float_data, info.shape.clone()))
    }

    /// Total length of the source at open time.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
}

/// Absolute offset and byte size of a tensor inside a source of
/// `source_len` bytes, with every step checked: the byte size is a checked
/// product of the element count and the type's block layout, the offset a
/// checked sum, and the extent must end inside the source.
fn tensor_extent(info: &TensorInfo, tensor_data_offset: u64, source_len: u64) -> Result<(u64, u64)> {
    let byte_size = tensor_byte_size(info)?;
    let truncated = |abs: u64| GgufError::Truncated {
        what: format!("tensor '{}' data", info.name),
        needed: byte_size,
        offset: abs,
        file_len: source_len,
    };
    let abs_offset = tensor_data_offset
        .checked_add(info.offset)
        .ok_or_else(|| truncated(u64::MAX))?;
    match abs_offset.checked_add(byte_size) {
        Some(end) if end <= source_len => Ok((abs_offset, byte_size)),
        _ => Err(truncated(abs_offset)),
    }
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GgufFile({}, {} metadata, {} tensors)",
            self.path.display(),
            self.metadata.len(),
            self.tensors.len()
        )
    }
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// Align an offset up to the given alignment boundary. `alignment` is a
/// validated non-zero power of two; the add saturates rather than wraps
/// (review #16) — an absurd result is then caught by the extent checks.
fn align_offset(offset: u64, alignment: usize) -> u64 {
    let a = alignment as u64;
    debug_assert!(a.is_power_of_two(), "alignment validated at open");
    offset.saturating_add(a - 1) / a * a
}

/// Byte size of a tensor's data, from its element count and the type's
/// block layout, in checked `u64` arithmetic (review #16: the unchecked
/// `n * 4` / `div_ceil * BYTES` wrapped silently in release and then sized
/// an allocation).
fn tensor_byte_size(info: &TensorInfo) -> Result<u64> {
    use crate::ops::dequant::*;
    let n = info.n_elements;
    let blocks = |block_size: usize, block_bytes: usize| -> Option<u64> {
        n.div_ceil(block_size as u64).checked_mul(block_bytes as u64)
    };
    let size = match info.ggml_type {
        GgmlType::F32 => n.checked_mul(4),
        GgmlType::F16 | GgmlType::BF16 => n.checked_mul(2),
        GgmlType::Q4_0 => blocks(Q4_0_BLOCK_SIZE, Q4_0_BLOCK_BYTES),
        GgmlType::Q4_1 => blocks(32, 20), // 32-element blocks, 20 bytes each
        GgmlType::Q5_0 => blocks(Q5_0_BLOCK_SIZE, Q5_0_BLOCK_BYTES),
        GgmlType::Q5_1 => blocks(32, 24), // 32-element blocks, 24 bytes each
        GgmlType::Q8_0 => blocks(Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES),
        GgmlType::Q2_K => blocks(Q2_K_BLOCK_SIZE, Q2_K_BLOCK_BYTES),
        GgmlType::Q3_K => blocks(Q3_K_BLOCK_SIZE, Q3_K_BLOCK_BYTES),
        GgmlType::Q4_K => blocks(Q4_K_BLOCK_SIZE, Q4_K_BLOCK_BYTES),
        GgmlType::Q5_K => blocks(Q5_K_BLOCK_SIZE, Q5_K_BLOCK_BYTES),
        GgmlType::Q6_K => blocks(Q6_K_BLOCK_SIZE, Q6_K_BLOCK_BYTES),
    };
    size.filter(|&s| s <= usize::MAX as u64).ok_or_else(|| GgufError::TensorTooLarge {
        name: info.name.clone(),
        dims: info.shape.iter().rev().map(|&d| d as u64).collect(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    // -- Helper: build a synthetic GGUF file in memory --

    pub(crate) struct GgufBuilder {
        metadata: Vec<(String, u32, Vec<u8>)>, // key, type_id, encoded value
        tensor_infos: Vec<(String, Vec<u64>, u32, Vec<u8>)>, // name, shape, type, data
        offset_overrides: Vec<Option<u64>>, // parallel to tensor_infos
    }

    /// Byte offsets of the header counts, for post-build patching.
    pub(crate) const TENSOR_COUNT_AT: usize = 8;
    pub(crate) const METADATA_COUNT_AT: usize = 16;

    pub(crate) fn patch(bytes: &mut [u8], at: usize, value: &[u8]) {
        bytes[at..at + value.len()].copy_from_slice(value);
    }

    impl GgufBuilder {
        pub(crate) fn new() -> Self {
            Self {
                metadata: Vec::new(),
                tensor_infos: Vec::new(),
                offset_overrides: Vec::new(),
            }
        }

        pub(crate) fn add_metadata_u32(&mut self, key: &str, val: u32) {
            self.metadata
                .push((key.to_string(), 4, val.to_le_bytes().to_vec()));
        }

        pub(crate) fn add_metadata_f32(&mut self, key: &str, val: f32) {
            self.metadata
                .push((key.to_string(), 6, val.to_le_bytes().to_vec()));
        }

        pub(crate) fn add_metadata_string(&mut self, key: &str, val: &str) {
            let mut encoded = Vec::new();
            encoded.extend_from_slice(&(val.len() as u64).to_le_bytes());
            encoded.extend_from_slice(val.as_bytes());
            self.metadata.push((key.to_string(), 8, encoded));
        }

        pub(crate) fn add_metadata_bool(&mut self, key: &str, val: bool) {
            self.metadata
                .push((key.to_string(), 7, vec![val as u8]));
        }

        pub(crate) fn add_metadata_array_u32(&mut self, key: &str, vals: &[u32]) {
            let mut encoded = Vec::new();
            encoded.extend_from_slice(&4u32.to_le_bytes()); // elem type = u32
            encoded.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                encoded.extend_from_slice(&v.to_le_bytes());
            }
            self.metadata.push((key.to_string(), 9, encoded));
        }

        pub(crate) fn add_metadata_array_i32(&mut self, key: &str, vals: &[i32]) {
            let mut encoded = Vec::new();
            encoded.extend_from_slice(&5u32.to_le_bytes()); // elem type = i32
            encoded.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                encoded.extend_from_slice(&v.to_le_bytes());
            }
            self.metadata.push((key.to_string(), 9, encoded));
        }

        pub(crate) fn add_metadata_array_f32(&mut self, key: &str, vals: &[f32]) {
            let mut encoded = Vec::new();
            encoded.extend_from_slice(&6u32.to_le_bytes()); // elem type = f32
            encoded.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                encoded.extend_from_slice(&v.to_le_bytes());
            }
            self.metadata.push((key.to_string(), 9, encoded));
        }

        pub(crate) fn add_metadata_array_string(&mut self, key: &str, vals: &[&str]) {
            let mut encoded = Vec::new();
            encoded.extend_from_slice(&8u32.to_le_bytes()); // elem type = string
            encoded.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                encoded.extend_from_slice(&(v.len() as u64).to_le_bytes());
                encoded.extend_from_slice(v.as_bytes());
            }
            self.metadata.push((key.to_string(), 9, encoded));
        }

        pub(crate) fn add_tensor(&mut self, name: &str, shape: &[u64], type_code: u32, data: Vec<u8>) {
            // Shape stored innermost-first in GGUF, so reverse our outermost-first
            let mut gguf_shape = shape.to_vec();
            gguf_shape.reverse();
            self.tensor_infos
                .push((name.to_string(), gguf_shape, type_code, data));
            self.offset_overrides.push(None);
        }

        // -- Hostile-fixture escape hatches (review #13–#16). The typed
        // helpers derive every length and count from real values, so they
        // cannot lie; these can. --

        /// A metadata entry with arbitrary value bytes for `type_id`.
        pub(crate) fn add_raw_metadata(&mut self, key: &str, type_id: u32, encoded: Vec<u8>) {
            self.metadata.push((key.to_string(), type_id, encoded));
        }

        /// Like `add_tensor`, but the info's offset field is `offset`
        /// instead of the computed one (the data is still written where the
        /// builder would have put it).
        pub(crate) fn add_tensor_at_offset(&mut self, name: &str, shape: &[u64], type_code: u32, data: Vec<u8>, offset: u64) {
            self.add_tensor(name, shape, type_code, data);
            *self.offset_overrides.last_mut().unwrap() = Some(offset);
        }

        pub(crate) fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            let alignment = DEFAULT_ALIGNMENT;

            // Magic + version
            out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            out.extend_from_slice(&GGUF_VERSION.to_le_bytes());

            // Tensor count + metadata count
            out.extend_from_slice(&(self.tensor_infos.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

            // Metadata
            for (key, type_id, encoded) in &self.metadata {
                // Key: u64 len + bytes
                out.extend_from_slice(&(key.len() as u64).to_le_bytes());
                out.extend_from_slice(key.as_bytes());
                // Type ID
                out.extend_from_slice(&type_id.to_le_bytes());
                // Value
                out.extend_from_slice(encoded);
            }

            // Tensor infos — compute offsets after we know the header size
            // First pass: write tensor info headers, use placeholder offsets
            let mut tensor_data_parts: Vec<&[u8]> = Vec::new();
            let mut offsets: Vec<u64> = Vec::new();
            let mut current_offset: u64 = 0;

            for (i, (name, shape, type_code, data)) in self.tensor_infos.iter().enumerate() {
                // Tensor name
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                // n_dims
                out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                // Shape (already in GGUF order)
                for &dim in shape {
                    out.extend_from_slice(&dim.to_le_bytes());
                }
                // Type
                out.extend_from_slice(&type_code.to_le_bytes());
                // Offset (relative to tensor data start), unless overridden
                offsets.push(current_offset);
                let written = self.offset_overrides[i].unwrap_or(current_offset);
                out.extend_from_slice(&written.to_le_bytes());

                // Align next tensor
                current_offset += data.len() as u64;
                let aligned = align_offset(current_offset, alignment);
                current_offset = aligned;

                tensor_data_parts.push(data.as_slice());
            }

            // Pad to alignment for tensor data start
            let header_end = out.len();
            let data_start = align_offset(header_end as u64, alignment) as usize;
            out.resize(data_start, 0);

            // Write tensor data with alignment padding
            for data in tensor_data_parts.iter() {
                // Should already be at the right position for tensor i
                out.extend_from_slice(data);
                // Pad to alignment
                let current = out.len() - data_start;
                let next_aligned = align_offset(current as u64, alignment) as usize;
                out.resize(data_start + next_aligned, 0);
            }

            out
        }
    }

    // -- Hostile files (review #13–#16): every one is an `Err`, never a
    //    panic or an abort. A test that aborted would kill this binary. --

    const F32_TYPE: u32 = 0;

    #[test]
    fn oversized_tensor_declaration_is_rejected_before_allocation() {
        // Review #13: a tiny file declaring a [2^34, 4] F32 tensor used to
        // zero-allocate 256 GB (`handle_alloc_error` abort).
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[1u64 << 34, 4], F32_TYPE, vec![0u8; 16]);
        let data = b.build();
        assert!(data.len() < 300, "fixture must be tiny: {}", data.len());
        let err = GgufFile::open_reader(Cursor::new(data)).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");
    }

    #[test]
    fn truncated_tensor_data_is_rejected_at_open_and_at_load() {
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[4], F32_TYPE, vec![0u8; 16]);
        let data = b.build();
        assert!(GgufFile::open_reader(Cursor::new(data.clone())).is_ok());
        // The builder pads the 16-byte tensor to the 32-byte alignment;
        // chop 24 bytes so the cut lands inside the tensor, not the padding.
        let short = data[..data.len() - 24].to_vec();
        let err = GgufFile::open_reader(Cursor::new(short.clone())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");
        // A file that shrank between open and load is caught by the
        // per-read extent check too.
        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let err = gguf.load_float_from_reader("t", Cursor::new(short)).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");
    }

    #[test]
    fn alignment_must_be_a_nonzero_power_of_two() {
        // Review #14: present-but-zero passed `unwrap_or(32)` and divided by zero.
        for (value, ok) in [(0u32, false), (3, false), (48, false), (8, true), (64, true)] {
            let mut b = GgufBuilder::new();
            b.add_metadata_u32("general.alignment", value);
            let r = GgufFile::open_reader(Cursor::new(b.build()));
            match (ok, r) {
                (true, Ok(_)) => {}
                (false, Err(GgufError::InvalidAlignment(v))) => assert_eq!(v, value as u64),
                (_, other) => panic!("alignment {value}: unexpected {:?}", other.map(|_| ())),
            }
        }
    }

    #[test]
    fn nested_arrays_are_rejected_without_recursing() {
        // Review #15: 100k levels of "array of array" is 1.2 MB of input
        // and, with a recursive reader, a stack overflow abort.
        let mut encoded = Vec::new();
        for _ in 0..100_000 {
            encoded.extend_from_slice(&9u32.to_le_bytes()); // elem type = array
            encoded.extend_from_slice(&1u64.to_le_bytes()); // one element
        }
        encoded.extend_from_slice(&4u32.to_le_bytes());
        encoded.extend_from_slice(&0u64.to_le_bytes());
        let mut b = GgufBuilder::new();
        b.add_raw_metadata("deep", 9, encoded);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::NestedArrayUnsupported(ref k) if k == "deep"), "{err}");
    }

    #[test]
    fn element_and_byte_count_overflow_is_rejected() {
        // Review #16: [2^63, 2] wrapped to 0 elements and passed every
        // later length assert; [2^62, 2] has 2^63 elements whose byte size
        // overflows.
        for shape in [[1u64 << 63, 2], [1u64 << 62, 2]] {
            let mut b = GgufBuilder::new();
            b.add_tensor("t", &shape, F32_TYPE, vec![0u8; 16]);
            let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
            assert!(matches!(err, GgufError::TensorTooLarge { .. }), "{shape:?}: {err}");
        }
    }

    #[test]
    fn dimension_count_and_zero_dimensions_are_rejected() {
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[1, 1, 1, 1, 1], F32_TYPE, vec![0u8; 4]);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::BadDimensionCount { n_dims: 5, .. }), "{err}");

        // n_dims = u32::MAX: patch the field of the only tensor ("t").
        // Layout: 24-byte header, 8-byte name length, 1-byte name, n_dims.
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[4], F32_TYPE, vec![0u8; 16]);
        let mut data = b.build();
        patch(&mut data, 24 + 8 + 1, &u32::MAX.to_le_bytes());
        let err = GgufFile::open_reader(Cursor::new(data)).err().expect("must fail");
        assert!(matches!(err, GgufError::BadDimensionCount { n_dims: u32::MAX, .. }), "{err}");

        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[0, 4], F32_TYPE, vec![]);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::ZeroDimension { .. }), "{err}");
    }

    #[test]
    fn string_and_array_lengths_are_bounded_by_the_file() {
        // A string claiming 2^40 bytes.
        let mut s = (1u64 << 40).to_le_bytes().to_vec();
        s.extend_from_slice(b"abc");
        let mut b = GgufBuilder::new();
        b.add_raw_metadata("s", 8, s);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");

        // A u32 array claiming 2^40 elements.
        let mut a = 4u32.to_le_bytes().to_vec();
        a.extend_from_slice(&(1u64 << 40).to_le_bytes());
        a.extend_from_slice(&[0u8; 8]);
        let mut b = GgufBuilder::new();
        b.add_raw_metadata("a", 9, a);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. } | GgufError::CountTooLarge { .. }), "{err}");

        // A u8 array claiming u64::MAX elements (the multiply cannot overflow
        // for 1-byte elements; the availability check must still catch it).
        let mut a = 0u32.to_le_bytes().to_vec();
        a.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut b = GgufBuilder::new();
        b.add_raw_metadata("a", 9, a);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. } | GgufError::CountTooLarge { .. }), "{err}");
    }

    #[test]
    fn entry_counts_are_bounded_by_the_file() {
        let mut b = GgufBuilder::new();
        b.add_metadata_u32("x", 1);
        let good = b.build();
        for at in [METADATA_COUNT_AT, TENSOR_COUNT_AT] {
            let mut data = good.clone();
            patch(&mut data, at, &u64::MAX.to_le_bytes());
            let err = GgufFile::open_reader(Cursor::new(data)).err().expect("must fail");
            assert!(matches!(err, GgufError::CountTooLarge { .. }), "at {at}: {err}");
        }
    }

    #[test]
    fn tensor_offset_past_eof_is_rejected() {
        let mut b = GgufBuilder::new();
        b.add_tensor_at_offset("t", &[4], F32_TYPE, vec![0u8; 16], u64::MAX - 1);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");

        let mut b = GgufBuilder::new();
        b.add_tensor_at_offset("t", &[4], F32_TYPE, vec![0u8; 16], 1 << 20);
        let err = GgufFile::open_reader(Cursor::new(b.build())).err().expect("must fail");
        assert!(matches!(err, GgufError::Truncated { .. }), "{err}");
    }

    // -- ModelConfig::validate (review #17) --

    fn qwen_like_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 151936,
            embedding_dim: 2048,
            n_layers: 36,
            n_heads: 16,
            n_kv_heads: 2,
            context_length: 32768,
            intermediate_size: 11008,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            rope_scaling: None,
            rope_scaling_factor: None,
            rope_orig_context: None,
            rope_yarn_beta_fast: None,
            rope_yarn_beta_slow: None,
            hidden_act: "silu".into(),
            model_name: None,
            expert_count: None,
            expert_used_count: None,
            key_length: None,
        }
    }

    fn invalid_key(r: Result<()>) -> String {
        match r {
            Err(GgufError::InvalidConfig { key, .. }) => key,
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn model_config_validate_accepts_qwen_and_names_the_bad_key() {
        assert!(qwen_like_config().validate().is_ok());
        assert_eq!(qwen_like_config().head_dim(), 128);

        let cases: Vec<(&str, Box<dyn Fn(&mut ModelConfig)>)> = vec![
            ("attention.head_count", Box::new(|c| c.n_heads = 0)),
            ("attention.head_count_kv", Box::new(|c| c.n_kv_heads = 0)),
            ("attention.head_count_kv", Box::new(|c| c.n_kv_heads = 3)),
            ("embedding_length", Box::new(|c| c.embedding_dim = 0)),
            ("embedding_length", Box::new(|c| c.embedding_dim = 2049)),
            ("embedding_length", Box::new(|c| { c.n_heads = 2; c.n_kv_heads = 2; c.embedding_dim = 20 })), // head_dim 10
            ("block_count", Box::new(|c| c.n_layers = 0)),
            ("block_count", Box::new(|c| c.n_layers = u32::MAX)),
            ("feed_forward_length", Box::new(|c| c.intermediate_size = 0)),
            ("feed_forward_length", Box::new(|c| c.intermediate_size = 5463)),
            ("embedding_length", Box::new(|c| { c.key_length = Some(128); c.embedding_dim = 2047 })),
            ("vocab_size", Box::new(|c| c.vocab_size = 0)),
            ("context_length", Box::new(|c| c.context_length = 0)),
            ("expert_count", Box::new(|c| c.expert_count = Some(0))),
            ("expert_count", Box::new(|c| c.expert_count = Some(u32::MAX))),
            ("expert_used_count", Box::new(|c| { c.expert_count = Some(8); c.expert_used_count = Some(9) })),
            ("rope.freq_base", Box::new(|c| c.rope_theta = 0.0)),
            ("rope.freq_base", Box::new(|c| c.rope_theta = f32::NAN)),
            ("rope.freq_base", Box::new(|c| { c.rope_scaling = Some("yarn".into()); c.rope_theta = 0.5 })),
            ("rope.freq_base", Box::new(|c| { c.rope_scaling = Some("yarn".into()); c.rope_theta = 1.0 })),
            ("rope.scaling.yarn_beta_fast", Box::new(|c| c.rope_yarn_beta_fast = Some(0.0))),
            ("rope.scaling.yarn_beta_fast", Box::new(|c| c.rope_yarn_beta_fast = Some(-1.0))),
            ("rope.scaling.yarn_beta_fast", Box::new(|c| c.rope_yarn_beta_fast = Some(f32::NAN))),
            ("rope.scaling.yarn_beta_slow", Box::new(|c| c.rope_yarn_beta_slow = Some(0.0))),
            ("rope.scaling.yarn_beta_slow", Box::new(|c| c.rope_yarn_beta_slow = Some(f32::INFINITY))),
            ("attention.head_count", Box::new(|c| c.n_heads = MAX_HEADS + 1)),
            ("attention.head_count_kv", Box::new(|c| { c.n_heads = MAX_HEADS; c.n_kv_heads = MAX_HEADS + 1 })),
            ("embedding_length", Box::new(|c| { c.key_length = Some(128); c.embedding_dim = MAX_EMBEDDING_DIM + 2 })),
            ("attention.key_length", Box::new(|c| c.key_length = Some(MAX_HEAD_DIM + 4))),
            ("embedding_length", Box::new(|c| { c.n_heads = 1; c.n_kv_heads = 1; c.embedding_dim = MAX_HEAD_DIM + 4 })),
            ("feed_forward_length", Box::new(|c| c.intermediate_size = MAX_INTERMEDIATE_SIZE + 2)),
            ("vocab_size", Box::new(|c| c.vocab_size = MAX_VOCAB_SIZE + 1)),
            ("context_length", Box::new(|c| c.context_length = MAX_CONTEXT_LENGTH + 1)),
            ("rope.scaling.original_context_length", Box::new(|c| c.rope_orig_context = Some(MAX_CONTEXT_LENGTH + 1))),
            ("attention.layer_norm_rms_epsilon", Box::new(|c| c.rms_norm_eps = -1.0)),
            ("attention.layer_norm_rms_epsilon", Box::new(|c| c.rms_norm_eps = f32::INFINITY)),
        ];
        for (expected_key, mutate) in cases {
            let mut c = qwen_like_config();
            mutate(&mut c);
            assert_eq!(invalid_key(c.validate()), expected_key);
        }
        // A valid MoE config passes.
        let mut c = qwen_like_config();
        c.expert_count = Some(8);
        c.expert_used_count = Some(2);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn well_formed_file_reports_its_length() {
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[4], F32_TYPE, vec![0u8; 16]);
        let data = b.build();
        let len = data.len() as u64;
        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        assert_eq!(gguf.file_len(), len);
    }

    // -- f16 conversion tests --

    #[test]
    fn f16_normal_values() {
        // f16 1.0 = 0x3C00
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < f32::EPSILON);
        // f16 -1.0 = 0xBC00
        assert!((f16_to_f32(0xBC00) - -1.0).abs() < f32::EPSILON);
        // f16 0.5 = 0x3800
        assert!((f16_to_f32(0x3800) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn f16_zero() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        // Negative zero
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn f16_infinity_and_nan() {
        let inf = f16_to_f32(0x7C00);
        assert!(inf.is_infinite() && inf > 0.0);

        let neg_inf = f16_to_f32(0xFC00);
        assert!(neg_inf.is_infinite() && neg_inf < 0.0);

        let nan = f16_to_f32(0x7C01);
        assert!(nan.is_nan());
    }

    #[test]
    fn f16_subnormals() {
        // Smallest positive subnormal: 0x0001 = 2^(-14) * (1/1024)
        let val = f16_to_f32(0x0001);
        let expected = 5.960464e-8; // 2^(-14) / 1024
        assert!((val - expected).abs() < 1e-12);
        assert!(val > 0.0);
    }

    #[test]
    fn bf16_conversion() {
        // BF16 1.0 = 0x3F80 (top 16 bits of f32 1.0 = 0x3F800000)
        assert!((bf16_to_f32(0x3F80) - 1.0).abs() < f32::EPSILON);
        assert!((bf16_to_f32(0xBF80) - -1.0).abs() < f32::EPSILON);
    }

    // Ternary tests (TQ2_0, TQ1_0, base-3) deleted with the ternary
    // unpackers 2026-05-29. See ternary-rs crate.

    // -- Header parsing tests --

    #[test]
    fn parse_valid_header() {
        let mut b = GgufBuilder::new();
        b.add_metadata_string("general.name", "test-model");
        b.add_metadata_u32("general.alignment", DEFAULT_ALIGNMENT as u32);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        assert_eq!(gguf.metadata.len(), 2);
        assert_eq!(
            gguf.get_metadata("general.name").unwrap().as_str().unwrap(),
            "test-model"
        );
        assert_eq!(gguf.alignment, DEFAULT_ALIGNMENT);
    }

    #[test]
    fn bad_magic_rejected() {
        let mut data = vec![0u8; 24];
        // Wrong magic
        data[0..4].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
        data[4..8].copy_from_slice(&GGUF_VERSION.to_le_bytes());

        let err = GgufFile::open_reader(Cursor::new(data)).unwrap_err();
        assert!(matches!(err, GgufError::BadMagic(0xDEADBEEF)));
    }

    #[test]
    fn bad_version_rejected() {
        let mut data = vec![0u8; 24];
        data[0..4].copy_from_slice(&GGUF_MAGIC.to_le_bytes());
        data[4..8].copy_from_slice(&99u32.to_le_bytes());
        data[8..16].copy_from_slice(&0u64.to_le_bytes()); // tensor count
        data[16..24].copy_from_slice(&0u64.to_le_bytes()); // metadata count

        let err = GgufFile::open_reader(Cursor::new(data)).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedVersion(99)));
    }

    // -- Metadata roundtrip tests --

    #[test]
    fn metadata_all_scalar_types() {
        let mut b = GgufBuilder::new();
        b.add_metadata_u32("test.u32", 42);
        b.add_metadata_f32("test.f32", 3.14);
        b.add_metadata_string("test.str", "hello");
        b.add_metadata_bool("test.bool", true);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        assert_eq!(gguf.get_metadata("test.u32").unwrap().as_u32().unwrap(), 42);
        assert!((gguf.get_metadata("test.f32").unwrap().as_f32().unwrap() - 3.14).abs() < 0.001);
        assert_eq!(
            gguf.get_metadata("test.str").unwrap().as_str().unwrap(),
            "hello"
        );
        assert_eq!(
            gguf.get_metadata("test.bool").unwrap().as_bool().unwrap(),
            true
        );
    }

    #[test]
    fn metadata_array_roundtrip() {
        let mut b = GgufBuilder::new();
        b.add_metadata_array_u32("test.arr", &[10, 20, 30]);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let arr = gguf
            .get_metadata("test.arr")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(arr[0].as_u32().unwrap(), 10);
        assert_eq!(arr[1].as_u32().unwrap(), 20);
        assert_eq!(arr[2].as_u32().unwrap(), 30);
    }

    // -- Tensor info parsing --

    #[test]
    fn tensor_info_shape_reversed() {
        let mut b = GgufBuilder::new();
        // Add a small F32 tensor: shape (2, 4) → stored as [4, 2] in GGUF
        let tensor_data = vec![0u8; 2 * 4 * 4]; // 8 f32 values
        b.add_tensor("test.weight", &[2, 4], GgmlType::F32 as u32, tensor_data);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let info = gguf.tensor_info("test.weight").unwrap();
        // Shape should be reversed back to outermost-first
        assert_eq!(info.shape, vec![2, 4]);
        assert_eq!(info.n_elements, 8);
        assert_eq!(info.ggml_type, GgmlType::F32);
    }

    #[test]
    fn tensor_type_parsing() {
        assert_eq!(GgmlType::try_from(0).unwrap(), GgmlType::F32);
        assert_eq!(GgmlType::try_from(1).unwrap(), GgmlType::F16);
        assert_eq!(GgmlType::try_from(30).unwrap(), GgmlType::BF16);
        // Ternary types 34/35/36 are explicitly rejected (moved to ternary-rs).
        assert!(GgmlType::try_from(34).is_err());
        assert!(GgmlType::try_from(35).is_err());
        assert!(GgmlType::try_from(36).is_err());
        assert!(GgmlType::try_from(99).is_err());
    }

    // -- ModelConfig extraction --

    #[test]
    fn model_config_extraction() {
        let mut b = GgufBuilder::new();
        b.add_metadata_u32("llama.vocab_size", 32000);
        b.add_metadata_u32("llama.embedding_length", 2048);
        b.add_metadata_u32("llama.block_count", 22);
        b.add_metadata_u32("llama.attention.head_count", 32);
        b.add_metadata_u32("llama.attention.head_count_kv", 4);
        b.add_metadata_u32("llama.context_length", 4096);
        b.add_metadata_u32("llama.feed_forward_length", 5632);
        b.add_metadata_f32("llama.rope.freq_base", 10000.0);
        b.add_metadata_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let config = gguf.model_config().unwrap();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.embedding_dim, 2048);
        assert_eq!(config.n_layers, 22);
        assert_eq!(config.n_heads, 32);
        assert_eq!(config.n_kv_heads, 4);
        assert_eq!(config.context_length, 4096);
        assert_eq!(config.intermediate_size, 5632);
        assert!((config.rope_theta - 10000.0).abs() < f32::EPSILON);
    }

    #[test]
    fn model_config_missing_key() {
        let b = GgufBuilder::new();
        let data = b.build();
        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let err = gguf.model_config().unwrap_err();
        assert!(matches!(err, GgufError::MissingMetadata(_)));
    }

    // -- End-to-end: synthetic GGUF with real tensor data --

    fn make_f16_bytes(val: f32) -> [u8; 2] {
        // Simple f32→f16 for test values (only handles normal values)
        let bits = val.to_bits();
        let sign = (bits >> 31) & 1;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        let f16 = if exp <= 0 {
            (sign << 15) as u16
        } else if exp >= 31 {
            ((sign << 15) | (0x1F << 10)) as u16
        } else {
            ((sign << 15) | ((exp as u32) << 10) | mant) as u16
        };
        f16.to_le_bytes()
    }

    #[test]
    fn end_to_end_f32_tensor() {
        let mut b = GgufBuilder::new();
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let mut tensor_data = Vec::new();
        for &v in &values {
            tensor_data.extend_from_slice(&v.to_le_bytes());
        }
        b.add_tensor("embed.weight", &[2, 2], GgmlType::F32 as u32, tensor_data);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data.clone())).unwrap();
        let ft = gguf
            .load_float_from_reader("embed.weight", Cursor::new(data))
            .unwrap();
        assert_eq!(ft.shape(), &[2, 2]);
        assert_eq!(ft.data(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn end_to_end_f16_tensor() {
        let mut b = GgufBuilder::new();
        let mut tensor_data = Vec::new();
        // f16 values: 1.0, -1.0
        tensor_data.extend_from_slice(&make_f16_bytes(1.0));
        tensor_data.extend_from_slice(&make_f16_bytes(-1.0));
        b.add_tensor("norm.weight", &[2], GgmlType::F16 as u32, tensor_data);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data.clone())).unwrap();
        let ft = gguf
            .load_float_from_reader("norm.weight", Cursor::new(data))
            .unwrap();
        assert_eq!(ft.shape(), &[2]);
        assert!((ft.data()[0] - 1.0).abs() < f32::EPSILON);
        assert!((ft.data()[1] - -1.0).abs() < f32::EPSILON);
    }

    // end_to_end_tq2_tensor and end_to_end_tq1_tensor deleted —
    // ternary tensor loading lives in ternary-rs.

    #[test]
    fn alignment_padding() {
        // Verify that tensor data starts at an aligned offset
        let mut b = GgufBuilder::new();
        b.add_metadata_string("general.name", "x");
        let tensor_data = vec![0u8; 4 * 4]; // 4 f32 values
        b.add_tensor("t", &[4], GgmlType::F32 as u32, tensor_data);
        let data = b.build();

        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        assert_eq!(gguf.tensor_data_offset % DEFAULT_ALIGNMENT as u64, 0);
    }

    // end_to_end_mixed_tensors deleted (referenced TQ2_0). The float
    // tensor load path is exercised by other tests.

    #[test]
    fn default_alignment_when_missing() {
        let b = GgufBuilder::new();
        let data = b.build();
        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        assert_eq!(gguf.alignment, DEFAULT_ALIGNMENT);
    }

    #[test]
    fn debug_format() {
        let b = GgufBuilder::new();
        let data = b.build();
        let gguf = GgufFile::open_reader(Cursor::new(data)).unwrap();
        let debug = format!("{:?}", gguf);
        assert!(debug.contains("GgufFile"));
        assert!(debug.contains("0 metadata"));
        assert!(debug.contains("0 tensors"));
    }
}
