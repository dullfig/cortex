//! Model loader — wires GGUF tensor data into a live TransformerModel.
//!
//! Float-only loader (Qwen-class GGUF). Ternary loading moved to the
//! ternary-rs crate on 2026-05-29 (see `bitnet-archive-2026-05-29`
//! cortex tag for the last loader.rs with the ternary path).
//!
//! LLaMA/Qwen GGUF tensor naming convention:
//!
//! - `token_embd.weight` — embedding table (float)
//! - `blk.{i}.attn_q.weight` — Q projection (Q4_K / F16 / F32)
//! - `blk.{i}.attn_k.weight` — K projection
//! - `blk.{i}.attn_v.weight` — V projection
//! - `blk.{i}.attn_output.weight` — O projection
//! - `blk.{i}.ffn_gate.weight` — SwiGLU gate
//! - `blk.{i}.ffn_up.weight` — SwiGLU up
//! - `blk.{i}.ffn_down.weight` — SwiGLU down
//! - `blk.{i}.attn_norm.weight` — attention RMSNorm
//! - `blk.{i}.ffn_norm.weight` — FFN RMSNorm
//! - `output_norm.weight` — final RMSNorm
//! - `output.weight` — output projection (or absent if tied)

use std::sync::Arc;

use tracing::info;

use crate::compute;
use crate::gguf::{GgufFile, GgufError, ModelConfig};
use crate::layers::attention::MultiHeadAttention;
use crate::layers::floatlinear::FloatLinear;
use crate::layers::linear::LinearLayer;
use crate::layers::model::{OutputProjection, TransformerModel};
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::rope::RoPELayout;
use crate::layers::swiglu::SwiGLU;
use crate::layers::transformer::TransformerBlock;
use crate::tokenizer::Tokenizer;

/// Bundles the compute resources passed to every layer constructor.
struct LoadCtx<'a> {
    #[cfg(feature = "gpu")]
    gpu: Option<&'a Arc<crate::compute::wgpu_backend::GpuDevice>>,
    #[cfg(not(feature = "gpu"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

/// Review #17/#19: a tensor whose shape disagrees with the model config is
/// an `Err` naming the tensor, checked BEFORE any layer is built from it —
/// the layer constructors' `assert!`s then only guard programming errors.
fn expect_shape(t: &crate::tensor::FloatTensor, name: &str, expected: &[usize]) -> Result<(), GgufError> {
    if t.shape() != expected {
        return Err(GgufError::DimensionMismatch {
            tensor: name.to_string(),
            expected: expected.to_vec(),
            actual: t.shape().to_vec(),
        });
    }
    Ok(())
}

/// A 1-D float vector of exactly `len` elements (norm weights, biases).
fn load_vector(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, GgufError> {
    let t = gguf.load_float(name)?;
    expect_shape(&t, name, &[len])?;
    Ok(t.data().to_vec())
}

/// Review #19: an RMSNorm whose weight length is checked against the
/// model dimension at load. A short weight used to be accepted, panic on
/// the CPU path's first forward, and on the GPU be read past its end under
/// robust-buffer clamping — silently wrong output.
fn load_norm(gguf: &GgufFile, name: &str, dim: usize, eps: f32) -> Result<RmsNorm, GgufError> {
    Ok(RmsNorm::new(load_vector(gguf, name, dim)?, eps))
}

/// Load a weight tensor as a LinearLayer. Float-only after the
/// 2026-05-29 BitNet un-merge: all weights are dequantized to f32 at
/// load time (Q4_K / Q5_K / Q6_K / F16 / BF16 / F32). The GPU-resident
/// path keeps weights on the device for the model's lifetime.
/// `expected` is `[out_features, in_features]` — GGUF stores dims
/// innermost-first, so the parsed shape is already `[out, in]`.
fn load_linear_layer(
    gguf: &GgufFile,
    name: &str,
    ctx: &LoadCtx,
    expected: [usize; 2],
) -> Result<Box<dyn LinearLayer>, GgufError> {
    let _info = gguf
        .tensor_info(name)
        .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?;

    load_qk_layer(gguf, name, ctx, expected, None)
}

/// Q4_K / Q6_K / Q8_0 weights stay packed on the GPU (`ops::gpu_quant`):
/// ~1/3 the memory of f16 and faster decode, validated against llama.cpp
/// on four models (docs/plan-quantized-gpu-weights.md). Default since
/// 2026-12-19; `CORTEX_GPU_WEIGHTS=f16` restores the f16 expansion (for
/// A/B checks or a GPU where the packed kernels misbehave).
fn gpu_quant_enabled() -> bool {
    !matches!(std::env::var("CORTEX_GPU_WEIGHTS").as_deref(), Ok("f16"))
}

/// A Q or K projection, with each head's output rows reordered by
/// `head_order` when given (interleaved-RoPE models; see
/// [`crate::layers::rope::deinterleave_order`]).
fn load_qk_layer(
    gguf: &GgufFile,
    name: &str,
    ctx: &LoadCtx,
    expected: [usize; 2],
    head_order: Option<&[usize]>,
) -> Result<Box<dyn LinearLayer>, GgufError> {
    #[cfg(feature = "gpu")]
    if let (Some(gpu), true) = (ctx.gpu, gpu_quant_enabled()) {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?
            .clone();
        if info.shape != expected {
            return Err(GgufError::DimensionMismatch {
                tensor: name.to_string(),
                expected: expected.to_vec(),
                actual: info.shape.clone(),
            });
        }
        let raw = gguf.read_tensor_data_pub(&info)?;
        match crate::ops::gpu_quant::pack(info.ggml_type, &raw, expected[0], expected[1]) {
            Ok(mut packed) => {
                if let Some(order) = head_order {
                    let row_len = packed.words_per_row();
                    reorder_head_rows(&mut packed.words, order, row_len);
                }
                return Ok(Box::new(
                    crate::layers::gpu_floatlinear::GpuFloatLinear::try_from_packed(
                        gpu.clone(),
                        packed,
                    )
                    .map_err(|e| GgufError::GpuUpload {
                        tensor: name.to_string(),
                        reason: e.to_string(),
                    })?,
                ));
            }
            Err(crate::ops::gpu_quant::PackError::Unsupported(_)) => {} // f16 below
            Err(e) => {
                return Err(GgufError::InvalidConfig {
                    key: name.to_string(),
                    value: format!("{e:?}"),
                    reason: "quantized tensor bytes do not match its shape",
                });
            }
        }
    }
    let mut tensor = gguf.load_float(name)?;
    expect_shape(&tensor, name, &expected)?;
    if let Some(order) = head_order {
        let cols = expected[1];
        reorder_head_rows(tensor.data_mut(), order, cols);
    }
    build_linear(tensor, name, ctx)
}

/// Load a fused 2-D weight tensor (such as Phi-3 / Phi-4's `attn_qkv.weight`
/// or `ffn_up.weight`) and split it row-wise into separate linear layers
/// without losing GPU quantization. Each entry in `splits` is
/// `(row_count, optional_head_order)`.
fn load_split_linear_layers(
    gguf: &GgufFile,
    name: &str,
    ctx: &LoadCtx,
    cols: usize,
    splits: &[(usize, Option<&[usize]>)],
) -> Result<Vec<Box<dyn LinearLayer>>, GgufError> {
    let total_rows: usize = splits.iter().map(|(r, _)| *r).sum();
    let expected = [total_rows, cols];

    #[cfg(feature = "gpu")]
    if let (Some(gpu), true) = (ctx.gpu, gpu_quant_enabled()) {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| GgufError::MissingMetadata(name.to_string()))?
            .clone();
        if info.shape != expected {
            return Err(GgufError::DimensionMismatch {
                tensor: name.to_string(),
                expected: expected.to_vec(),
                actual: info.shape.clone(),
            });
        }
        let raw = gguf.read_tensor_data_pub(&info)?;
        match crate::ops::gpu_quant::pack(info.ggml_type, &raw, total_rows, cols) {
            Ok(packed) => {
                let mut out = Vec::with_capacity(splits.len());
                let mut row_off = 0usize;
                for &(rows, head_order) in splits {
                    let mut slice = packed.slice_rows(row_off, rows);
                    if let Some(order) = head_order {
                        let row_len = slice.words_per_row();
                        reorder_head_rows(&mut slice.words, order, row_len);
                    }
                    out.push(Box::new(
                        crate::layers::gpu_floatlinear::GpuFloatLinear::try_from_packed(
                            gpu.clone(),
                            slice,
                        )
                        .map_err(|e| GgufError::GpuUpload {
                            tensor: name.to_string(),
                            reason: e.to_string(),
                        })?,
                    ) as Box<dyn LinearLayer>);
                    row_off += rows;
                }
                return Ok(out);
            }
            Err(crate::ops::gpu_quant::PackError::Unsupported(_)) => {} // f16 below
            Err(e) => {
                return Err(GgufError::InvalidConfig {
                    key: name.to_string(),
                    value: format!("{e:?}"),
                    reason: "quantized tensor bytes do not match its shape",
                });
            }
        }
    }

    let tensor = gguf.load_float(name)?;
    expect_shape(&tensor, name, &expected)?;
    let data = tensor.data();
    let mut out = Vec::with_capacity(splits.len());
    let mut row_off = 0usize;
    for &(rows, head_order) in splits {
        let mut slice = data[row_off * cols..(row_off + rows) * cols].to_vec();
        if let Some(order) = head_order {
            reorder_head_rows(&mut slice, order, cols);
        }
        let sub = crate::tensor::FloatTensor::new(slice, vec![rows, cols]);
        out.push(build_linear(sub, name, ctx)?);
        row_off += rows;
    }
    Ok(out)
}

/// Reorders rows within each head-sized block: destination row `i` of a
/// block takes source row `order[i]`. `row_len` is 1 for bias vectors.
/// The caller has checked the data is `n_heads * order.len()` rows long.
fn reorder_head_rows<T: Copy + Default>(data: &mut [T], order: &[usize], row_len: usize) {
    let block = order.len() * row_len;
    let mut src = vec![T::default(); block];
    for head in data.chunks_exact_mut(block) {
        src.copy_from_slice(head);
        for (dst_row, &src_row) in order.iter().enumerate() {
            head[dst_row * row_len..(dst_row + 1) * row_len]
                .copy_from_slice(&src[src_row * row_len..(src_row + 1) * row_len]);
        }
    }
}

fn build_linear(
    tensor: crate::tensor::FloatTensor,
    name: &str,
    ctx: &LoadCtx,
) -> Result<Box<dyn LinearLayer>, GgufError> {
    #[cfg(feature = "gpu")]
    if let Some(gpu) = ctx.gpu {
        // f16 packing requires even in_features; fall back to CPU if odd.
        if tensor.shape().len() == 2 && tensor.shape()[1] % 2 == 0 {
            return Ok(Box::new(
                crate::layers::gpu_floatlinear::GpuFloatLinear::try_from_float_tensor(
                    gpu.clone(),
                    tensor,
                )
                .map_err(|e| GgufError::GpuUpload {
                    tensor: name.to_string(),
                    reason: e.to_string(),
                })?,
            ));
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = (name, ctx);
    Ok(Box::new(FloatLinear::from_float_tensor(tensor)))
}

/// Room for the RoPE cos/sin tables in the weights heap. They are sized
/// by the serving context (`GpuEngine::with_max_seq`), not by the file;
/// this covers 128K positions at head_dim 256.
const ROPE_TABLES_ALLOWANCE: u64 = 128 * 1024 * 1024;

/// Bytes the model's weights will take in the GPU weights heap, from the
/// GGUF's tensor directory alone (nothing is read or allocated):
/// - 2-D block matrices and the output head (`output.weight` or tied
///   `token_embd.weight`): packed size when they stay quantized on the GPU
///   (Q4_K, Q6_K, Q8_0, unless `CORTEX_GPU_WEIGHTS=f16`), else f16;
/// - 1-D tensors in the blocks and the final norm (norms, biases): f32;
/// - a fixed allowance for the RoPE tables.
///
/// The token embedding stays on the CPU unless tied. Over-counting is
/// harmless (a little unused VRAM); under-counting fails the load.
pub fn estimate_gpu_weight_bytes(gguf: &GgufFile) -> u64 {
    let quant = gpu_quant_enabled();
    let matrix_bytes = |info: &crate::gguf::TensorInfo| -> u64 {
        let n = info.n_elements;
        if quant && info.shape.len() == 2 {
            if let Some(b) = crate::ops::gpu_quant::packed_bytes(info.ggml_type, info.shape[0], info.shape[1]) {
                return b as u64;
            }
        }
        n * 2
    };
    let mut total = ROPE_TABLES_ALLOWANCE;
    let mut head_seen = false;
    for (name, info) in gguf.tensors() {
        let n = info.n_elements;
        let bytes = if name == "output.weight" {
            head_seen = true;
            matrix_bytes(info)
        } else if name == "output_norm.weight" || (name.starts_with("blk.") && info.shape.len() < 2) {
            n * 4
        } else if name.starts_with("blk.") && info.shape.len() == 2 {
            matrix_bytes(info)
        } else {
            0
        };
        total = total.saturating_add(bytes);
    }
    if !head_seen {
        if let Some(e) = gguf.tensor_info("token_embd.weight") {
            total = total.saturating_add(matrix_bytes(e));
        }
    }
    total
}

/// Review #18: the RoPE layout is a property of the architecture — what
/// llama.cpp calls `LLAMA_ROPE_TYPE_NORM` (adjacent pairs, "interleaved")
/// versus `LLAMA_ROPE_TYPE_NEOX` (first half / second half, "halved") —
/// not of `rope.scaling.type`, which the old code read (as the wrong type)
/// and treated as this selector. An architecture this table does not
/// know is refused with a clear message rather than loaded with a
/// guessed layout, which produces fluent garbage with no error;
/// `CORTEX_ROPE_LAYOUT=halved|interleaved` overrides for experiments.
pub fn rope_layout_for(arch: &str) -> Result<RoPELayout, GgufError> {
    if let Ok(v) = std::env::var("CORTEX_ROPE_LAYOUT") {
        return match v.as_str() {
            "halved" | "neox" => Ok(RoPELayout::Halved),
            "interleaved" | "norm" => Ok(RoPELayout::Interleaved),
            other => Err(GgufError::InvalidConfig {
                key: "CORTEX_ROPE_LAYOUT".to_string(),
                value: other.to_string(),
                reason: "expected halved|neox or interleaved|norm",
            }),
        };
    }
    // llama.cpp `llama_model_rope_type` (NEOX list).
    const HALVED: &[&str] = &[
        "qwen", "qwen2", "qwen2moe", "qwen2vl", "qwen3", "qwen3moe",
        "phi2", "phi3", "phimoe", "gemma", "gemma2", "gemma3",
        "stablelm", "starcoder2", "gptneox", "falcon", "olmo2", "olmoe",
        "exaone", "nemotron", "orion", "codeshell", "dbrx", "grok", "plamo",
        "minicpm3", "openelm", "bitnet",
    ];
    // llama.cpp `LLAMA_ROPE_TYPE_NORM` list.
    const INTERLEAVED: &[&str] = &[
        "llama", "llama4", "mistral", "mistral3", "devstral", "mixtral", "deci", "baichuan",
        "starcoder", "internlm2", "minicpm", "xverse", "command-r", "cohere2",
        "olmo", "arctic", "deepseek", "deepseek2", "chatglm", "granite",
        "granitemoe", "chameleon", "bailingmoe",
    ];
    if HALVED.contains(&arch) {
        Ok(RoPELayout::Halved)
    } else if INTERLEAVED.contains(&arch) {
        Ok(RoPELayout::Interleaved)
    } else {
        Err(GgufError::InvalidConfig {
            key: "general.architecture".to_string(),
            value: arch.to_string(),
            reason: "unknown architecture: its RoPE layout (NORM vs NEOX) is not in loader::rope_layout_for; \
                     add it there, or set CORTEX_ROPE_LAYOUT=halved|interleaved to experiment",
        })
    }
}

/// A fully loaded model ready for inference.
pub struct LoadedModel {
    /// The transformer model.
    pub model: TransformerModel,
    /// The tokenizer.
    pub tokenizer: Tokenizer,
    /// Model hyperparameters.
    pub config: ModelConfig,
    /// Shared GPU context the model's layers are tied to (when GPU available).
    /// Callers building a `GpuEngine` MUST reuse this `Arc` rather than calling
    /// `compute::detect_gpu_device()` again — a second device produces
    /// cross-device buffer-binding errors that surface as confusing wgpu
    /// validation panics (see #16).
    #[cfg(feature = "gpu")]
    pub gpu: Option<std::sync::Arc<crate::compute::wgpu_backend::GpuDevice>>,
}

/// Load a transformer model and tokenizer from a GGUF file.
///
/// The model file is **untrusted input**: any malformed field is an
/// `Err` naming it (review #13–#19); this never aborts or panics on file
/// contents.
pub fn load_model(path: &str) -> Result<LoadedModel, GgufError> {
    // Hardware detection and boot banner
    let hw = crate::compute::device::HardwareInfo::detect();
    hw.print_boot_banner();

    let gguf = GgufFile::open(path)?;

    // If a discrete GPU is present, stand up a shared GpuDevice so
    // float weights can be uploaded once and stay resident, with its
    // weights heap sized for this model.
    #[cfg(feature = "gpu")]
    let gpu = {
        let weights = estimate_gpu_weight_bytes(&gguf);
        info!(weights_mb = weights / (1024 * 1024), "estimated GPU-resident weight size");
        compute::detect_gpu_device_for_weights(Some(weights))
    };
    #[cfg(feature = "gpu")]
    if gpu.is_some() {
        eprintln!("  [boot] Resident-weights runtime: enabled (GpuFloatLinear)");
        info!("GPU device available; float layers will be GPU-resident");
    }

    load_from_gguf(
        gguf,
        #[cfg(feature = "gpu")]
        gpu,
    )
}

/// Build the model and tokenizer from an already-parsed GGUF (any source —
/// file or `GgufFile::open_bytes`). `gpu = None` keeps every layer on the
/// CPU, which is how the loader's own tests run.
pub fn load_from_gguf(
    gguf: GgufFile,
    #[cfg(feature = "gpu")] gpu: Option<Arc<crate::compute::wgpu_backend::GpuDevice>>,
) -> Result<LoadedModel, GgufError> {
    let config = gguf.model_config()?;
    // Review #17: reject at load, before any allocation, anything the
    // loader or the forward pass would divide by or assert on.
    config.validate()?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    match crate::chat_format::ChatFormat::detect_with_source(&tokenizer) {
        (format, crate::chat_format::FormatSource::UnknownTemplate) => tracing::warn!(
            ?format,
            "the model's chat template is not a format cortex implements (ChatML, Phi4, Llama 3, Mistral); \
             prompts use the format guessed from its vocabulary and may not match its training"
        ),
        (format, source) => info!(?format, ?source, "chat format"),
    }

    info!(
        vocab_size = config.vocab_size,
        embed_dim = config.embedding_dim,
        n_layers = config.n_layers,
        n_heads = config.n_heads,
        n_kv_heads = config.n_kv_heads,
        intermediate = config.intermediate_size,
        rope_theta = config.rope_theta,
        context_length = config.context_length,
        "loading model (context_length is the trained window; the KV window is --max-seq-len)"
    );

    let vocab = config.vocab_size as usize;
    let embed_dim = config.embedding_dim as usize;
    let n_heads = config.n_heads as usize;
    let n_kv_heads = config.n_kv_heads as usize;
    let head_dim = config.head_dim() as usize;
    let intermediate = config.intermediate_size as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    // The tokenizer must describe exactly the rows the embedding has.
    // Checked here, before any tensor is loaded (it used to be an
    // `assert_eq!` after the whole model was resident).
    if tokenizer.vocab_size() != vocab {
        return Err(GgufError::DimensionMismatch {
            tensor: "tokenizer.ggml.tokens".to_string(),
            expected: vec![vocab],
            actual: vec![tokenizer.vocab_size()],
        });
    }

    let arch = gguf
        .get_metadata("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    // RoPE layout from the architecture (review #18).
    let rope_layout = rope_layout_for(arch)?;
    // The GPU RoPE shaders implement the halved (NEOX) pairing only. An
    // interleaved (NORM) model is served exactly by reordering each head's
    // Q/K rows (evens, then odds) and running halved RoPE: q.k is unchanged
    // and the rotation matches (rope::deinterleave_order). So every path,
    // CPU and GPU, runs halved.
    let qk_head_order: Option<Vec<usize>> = match rope_layout {
        RoPELayout::Interleaved => Some(crate::layers::rope::deinterleave_order(head_dim)),
        RoPELayout::Halved => None,
    };
    info!(arch, ?rope_layout, "RoPE layout");
    match config.rope_scaling.as_deref() {
        Some("yarn") => {
            let factor = config.rope_scaling_factor.unwrap_or(1.0);
            let orig_ctx = config.rope_orig_context.unwrap_or(config.context_length);
            let beta_fast = config.rope_yarn_beta_fast.unwrap_or(32.0);
            let beta_slow = config.rope_yarn_beta_slow.unwrap_or(1.0);
            info!(
                arch,
                factor,
                orig_ctx,
                beta_fast,
                beta_slow,
                "applying YaRN RoPE scaling"
            );
        }
        Some("linear") => {
            let factor = config.rope_scaling_factor.unwrap_or(1.0);
            info!(arch, factor, "applying linear RoPE scaling");
        }
        Some(scaling) => {
            tracing::warn!(
                arch,
                scaling = %scaling,
                context_length = config.context_length,
                "the model declares RoPE scaling that cortex does not implement; \
                 positions beyond the original (unscaled) context will degrade"
            );
        }
        None => {}
    }
    // The FFN is SiLU-gated on every path; a model that needs another
    // activation must not load silently wrong (review #18).
    match config.hidden_act.as_str() {
        "silu" | "swiglu" => {}
        other => {
            return Err(GgufError::InvalidConfig {
                key: "hidden_act".to_string(),
                value: other.to_string(),
                reason: "only SiLU-gated FFNs (silu / swiglu) are supported",
            });
        }
    }

    let ctx = LoadCtx {
        #[cfg(feature = "gpu")]
        gpu: gpu.as_ref(),
        #[cfg(not(feature = "gpu"))]
        _marker: std::marker::PhantomData,
    };

    // Embedding table: exactly [vocab, embed].
    let embedding = gguf.load_float("token_embd.weight")?;
    expect_shape(&embedding, "token_embd.weight", &[vocab, embed_dim])?;
    info!("loaded embedding: {:?}", embedding.shape());

    // Llama 3.1+ long-context RoPE: one factor per frequency pair, shared by
    // every layer. A model file is untrusted input, so the length and every
    // value are checked here (RoPE::apply_freq_factors only asserts).
    let rope_freq_factors = if gguf.tensor_info("rope_freqs.weight").is_some() {
        let factors = load_vector(&gguf, "rope_freqs.weight", head_dim / 2)?;
        if let Some(bad) = factors.iter().find(|k| !(k.is_finite() && **k > 0.0)) {
            return Err(GgufError::InvalidConfig {
                key: "rope_freqs.weight".to_string(),
                value: bad.to_string(),
                reason: "every RoPE frequency factor must be finite and > 0",
            });
        }
        info!(n = factors.len(), "applying RoPE frequency factors (rope_freqs.weight)");
        Some(factors)
    } else {
        None
    };

    // Transformer blocks (n_layers validated <= MAX_LAYERS)
    let mut blocks = Vec::with_capacity(config.n_layers as usize);

    for i in 0..config.n_layers as usize {
        let order = qk_head_order.as_deref();
        // Attention Q/K/V projections: separate (`attn_q`/`attn_k`/`attn_v`)
        // or fused (`attn_qkv`, as in Microsoft Phi-3 / Phi-4, stacked [Q; K; V]).
        let (q_proj, k_proj, v_proj) = if gguf.tensor_info(&format!("blk.{i}.attn_q.weight")).is_some() {
            let q = load_qk_layer(&gguf, &format!("blk.{i}.attn_q.weight"), &ctx, [q_dim, embed_dim], order)?;
            let k = load_qk_layer(&gguf, &format!("blk.{i}.attn_k.weight"), &ctx, [kv_dim, embed_dim], order)?;
            let v = load_linear_layer(&gguf, &format!("blk.{i}.attn_v.weight"), &ctx, [kv_dim, embed_dim])?;
            (q, k, v)
        } else if gguf.tensor_info(&format!("blk.{i}.attn_qkv.weight")).is_some() {
            if i == 0 {
                info!("splitting fused attn_qkv.weight into Q/K/V projections (Phi-3/Phi-4 layout)");
            }
            let mut parts = load_split_linear_layers(
                &gguf,
                &format!("blk.{i}.attn_qkv.weight"),
                &ctx,
                embed_dim,
                &[(q_dim, order), (kv_dim, order), (kv_dim, None)],
            )?;
            let v = parts.pop().unwrap();
            let k = parts.pop().unwrap();
            let q = parts.pop().unwrap();
            (q, k, v)
        } else {
            return Err(GgufError::MissingMetadata(format!("blk.{i}.attn_q.weight")));
        };
        let o_proj = load_linear_layer(&gguf, &format!("blk.{i}.attn_output.weight"), &ctx, [embed_dim, q_dim])?;

        let mut attention = MultiHeadAttention::with_rope_layout(
            q_proj, k_proj, v_proj, o_proj,
            n_heads, n_kv_heads, head_dim, config.rope_theta, RoPELayout::Halved,
        );

        if let Some(factors) = &rope_freq_factors {
            attention.set_rope_freq_factors(factors);
        }
        match config.rope_scaling.as_deref() {
            Some("yarn") => {
                let factor = config.rope_scaling_factor.unwrap_or(1.0);
                let orig_ctx = config.rope_orig_context.unwrap_or(config.context_length) as usize;
                let beta_fast = config.rope_yarn_beta_fast.unwrap_or(32.0);
                let beta_slow = config.rope_yarn_beta_slow.unwrap_or(1.0);
                if (factor - 1.0).abs() >= f32::EPSILON {
                    attention.set_rope_yarn_scaling(
                        config.rope_theta,
                        factor,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                    );
                }
            }
            Some("linear") => {
                let factor = config.rope_scaling_factor.unwrap_or(1.0);
                if (factor - 1.0).abs() >= f32::EPSILON {
                    attention.set_rope_linear_scaling(factor);
                }
            }
            _ => {}
        }

        // Optional attention biases (separate Q/K/V as in Qwen2, or fused attn_qkv.bias)
        if gguf.tensor_info(&format!("blk.{i}.attn_q.bias")).is_some() {
            let mut q_bias = load_vector(&gguf, &format!("blk.{i}.attn_q.bias"), q_dim)?;
            let mut k_bias = load_vector(&gguf, &format!("blk.{i}.attn_k.bias"), kv_dim)?;
            if let Some(order) = order {
                reorder_head_rows(&mut q_bias, order, 1);
                reorder_head_rows(&mut k_bias, order, 1);
            }
            let v_bias = load_vector(&gguf, &format!("blk.{i}.attn_v.bias"), kv_dim)?;
            if i == 0 {
                info!("loading attention biases (Q/K/V)");
            }
            attention.set_biases(q_bias, k_bias, v_bias);
        } else if gguf.tensor_info(&format!("blk.{i}.attn_qkv.bias")).is_some() {
            let qkv_bias = load_vector(&gguf, &format!("blk.{i}.attn_qkv.bias"), q_dim + 2 * kv_dim)?;
            let mut q_bias = qkv_bias[..q_dim].to_vec();
            let mut k_bias = qkv_bias[q_dim..q_dim + kv_dim].to_vec();
            let v_bias = qkv_bias[q_dim + kv_dim..].to_vec();
            if let Some(order) = order {
                reorder_head_rows(&mut q_bias, order, 1);
                reorder_head_rows(&mut k_bias, order, 1);
            }
            if i == 0 {
                info!("loading fused attention biases (attn_qkv.bias)");
            }
            attention.set_biases(q_bias, k_bias, v_bias);
        }

        // Build FFN: MoE or dense SwiGLU (separate ffn_gate + ffn_up, or fused
        // ffn_up of shape [2*intermediate, embed_dim] stacked [gate; up] as in
        // Microsoft Phi-3 / Phi-4).
        let ffn: Box<dyn crate::layers::ffn::FeedForward> = if let Some(n_experts) = config.expert_count {
            let n_experts = n_experts as usize;
            let top_k = config.expert_used_count.unwrap_or(2) as usize;
            let mut experts = Vec::with_capacity(n_experts);

            for e in 0..n_experts {
                let e_gate = load_linear_layer(&gguf, &format!("blk.{i}.ffn_gate.{e}.weight"), &ctx, [intermediate, embed_dim])?;
                let e_up = load_linear_layer(&gguf, &format!("blk.{i}.ffn_up.{e}.weight"), &ctx, [intermediate, embed_dim])?;
                let e_down = load_linear_layer(&gguf, &format!("blk.{i}.ffn_down.{e}.weight"), &ctx, [embed_dim, intermediate])?;
                experts.push(SwiGLU::new(e_gate, e_up, e_down));
            }

            let router = load_linear_layer(&gguf, &format!("blk.{i}.ffn_gate_inp.weight"), &ctx, [n_experts, embed_dim])?;

            if i == 0 {
                info!(n_experts, top_k, "loading MoE experts");
            }

            Box::new(crate::layers::moe::MoELayer::new(experts, router, top_k))
        } else if gguf.tensor_info(&format!("blk.{i}.ffn_gate.weight")).is_some() {
            let gate_proj = load_linear_layer(&gguf, &format!("blk.{i}.ffn_gate.weight"), &ctx, [intermediate, embed_dim])?;
            let up_proj = load_linear_layer(&gguf, &format!("blk.{i}.ffn_up.weight"), &ctx, [intermediate, embed_dim])?;
            let down_proj = load_linear_layer(&gguf, &format!("blk.{i}.ffn_down.weight"), &ctx, [embed_dim, intermediate])?;
            Box::new(SwiGLU::new(gate_proj, up_proj, down_proj))
        } else {
            if i == 0 {
                info!("splitting fused ffn_up.weight into gate/up projections (Phi-3/Phi-4 layout)");
            }
            let mut parts = load_split_linear_layers(
                &gguf,
                &format!("blk.{i}.ffn_up.weight"),
                &ctx,
                embed_dim,
                &[(intermediate, None), (intermediate, None)],
            )?;
            let up_proj = parts.pop().unwrap();
            let gate_proj = parts.pop().unwrap();
            let down_proj = load_linear_layer(&gguf, &format!("blk.{i}.ffn_down.weight"), &ctx, [embed_dim, intermediate])?;
            Box::new(SwiGLU::new(gate_proj, up_proj, down_proj))
        };

        // Norms (float), length-checked against the model dimension (#19)
        let attn_norm = load_norm(&gguf, &format!("blk.{i}.attn_norm.weight"), embed_dim, config.rms_norm_eps)?;
        let ffn_norm = load_norm(&gguf, &format!("blk.{i}.ffn_norm.weight"), embed_dim, config.rms_norm_eps)?;

        let block = TransformerBlock::new(attn_norm, attention, ffn_norm, ffn);
        blocks.push(block);

        // wgpu 29 mitigation: queue.write_buffer enqueues into wgpu's
        // staging belt; the staging chunks are NOT recycled until the
        // queue receives a submit that drains them. During model load
        // we never submit, so the belt accumulates unbounded — fix by
        // submitting an empty command buffer between block loads.
        #[cfg(feature = "gpu")]
        if let Some(gpu) = ctx.gpu.as_ref() {
            gpu.queue.submit(std::iter::empty());
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }

        info!(layer = i, "loaded transformer block {}/{}", i + 1, config.n_layers);
    }

    // Final norm (#19: length-checked; it was compared to nothing at all)
    let final_norm = load_norm(&gguf, "output_norm.weight", embed_dim, config.rms_norm_eps)?;

    // Output projection — keeps Q4_K / Q6_K / Q8_0 weights quantized on the
    // GPU (for both untied `output.weight` and tied `token_embd.weight`) so
    // the LM head avoids a 1–3 GB CPU f32 expansion and ~3x VRAM / bandwidth
    // overhead. CPU embedding lookup still reads `embedding` directly.
    let output_proj = if gguf.tensor_info("output.weight").is_some() {
        let layer = load_linear_layer(&gguf, "output.weight", &ctx, [vocab, embed_dim])?;
        info!(vocab, embed_dim, "loaded output projection");
        OutputProjection::Linear(layer)
    } else {
        #[cfg(feature = "gpu")]
        let tied_gpu = if let (Some(gpu), true) = (ctx.gpu, gpu_quant_enabled()) {
            let info = gguf
                .tensor_info("token_embd.weight")
                .ok_or_else(|| GgufError::MissingMetadata("token_embd.weight".to_string()))?
                .clone();
            let raw = gguf.read_tensor_data_pub(&info)?;
            match crate::ops::gpu_quant::pack(info.ggml_type, &raw, vocab, embed_dim) {
                Ok(packed) => {
                    info!(
                        format = ?packed.format,
                        bytes_mb = packed.bytes() / (1024 * 1024),
                        "using quantized GPU-resident tied embedding for output projection"
                    );
                    Some(OutputProjection::Linear(Box::new(
                        crate::layers::gpu_floatlinear::GpuFloatLinear::try_from_packed(
                            gpu.clone(),
                            packed,
                        )
                        .map_err(|e| GgufError::GpuUpload {
                            tensor: "token_embd.weight".to_string(),
                            reason: e.to_string(),
                        })?,
                    )))
                }
                Err(crate::ops::gpu_quant::PackError::Unsupported(_)) => None,
                Err(e) => {
                    return Err(GgufError::InvalidConfig {
                        key: "token_embd.weight".to_string(),
                        value: format!("{e:?}"),
                        reason: "quantized tensor bytes do not match its shape",
                    });
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "gpu"))]
        let tied_gpu: Option<OutputProjection> = None;

        if let Some(proj) = tied_gpu {
            proj
        } else {
            info!("using tied embedding for output projection");
            OutputProjection::TiedEmbedding
        }
    };

    // Drain wgpu's staging belt after uploading the LM head (up to ~1 GB).
    #[cfg(feature = "gpu")]
    if let Some(gpu) = ctx.gpu.as_ref() {
        gpu.queue.submit(std::iter::empty());
        let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    let model = TransformerModel::new(embedding, blocks, final_norm, output_proj);
    info!(
        vocab = model.vocab_size(),
        embed = model.embed_dim(),
        layers = model.n_layers(),
        "model loaded successfully"
    );

    debug_assert_eq!(model.vocab_size(), tokenizer.vocab_size(), "checked before loading");

    Ok(LoadedModel {
        model,
        tokenizer,
        config,
        #[cfg(feature = "gpu")]
        gpu,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::GgufBuilder;

    const F32: u32 = 0;

    /// Knobs for corrupting one field of the tiny model.
    #[derive(Default)]
    struct Corrupt {
        attn_norm_len: Option<usize>,
        final_norm_len: Option<usize>,
        q_shape: Option<[u64; 2]>,
        n_tokens: Option<usize>,
        head_count: Option<u32>,
        q_bias_len: Option<usize>,
        arch: Option<&'static str>,
        hidden_act: Option<&'static str>,
        rope_scaling: Option<&'static str>,
        rope_freqs: Option<Vec<f32>>,
    }

    /// A complete, loadable toy model: vocab 8, embed 8, 2 layers, 2 heads,
    /// 1 kv head (head_dim 4), intermediate 16, tied output, SentencePiece
    /// tokenizer with default ids. Every tensor is F32 zeros.
    fn tiny_model(c: &Corrupt) -> Vec<u8> {
        let (vocab, embed, inter, n_layers) = (8usize, 8usize, 16usize, 2u32);
        let zeros = |n: usize| vec![0u8; n * 4];
        let arch = c.arch.unwrap_or("llama");
        let mut b = GgufBuilder::new();
        b.add_metadata_string("general.architecture", arch);
        b.add_metadata_u32(&format!("{arch}.embedding_length"), embed as u32);
        b.add_metadata_u32(&format!("{arch}.block_count"), n_layers);
        b.add_metadata_u32(&format!("{arch}.attention.head_count"), c.head_count.unwrap_or(2));
        b.add_metadata_u32(&format!("{arch}.attention.head_count_kv"), 1);
        b.add_metadata_u32(&format!("{arch}.context_length"), 16);
        b.add_metadata_u32(&format!("{arch}.feed_forward_length"), inter as u32);
        b.add_metadata_f32(&format!("{arch}.rope.freq_base"), 10000.0);
        b.add_metadata_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        if let Some(act) = c.hidden_act {
            b.add_metadata_string("general.hidden_act", act);
        }
        if let Some(s) = c.rope_scaling {
            b.add_metadata_string(&format!("{arch}.rope.scaling.type"), s);
        }
        let names: Vec<String> = (0..c.n_tokens.unwrap_or(vocab)).map(|i| format!("t{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        b.add_metadata_array_string("tokenizer.ggml.tokens", &refs);
        b.add_metadata_string("tokenizer.ggml.model", "llama");

        b.add_tensor("token_embd.weight", &[vocab as u64, embed as u64], F32, zeros(vocab * embed));
        for i in 0..n_layers {
            let q = c.q_shape.unwrap_or([embed as u64, embed as u64]);
            b.add_tensor(&format!("blk.{i}.attn_q.weight"), &q, F32, zeros((q[0] * q[1]) as usize));
            b.add_tensor(&format!("blk.{i}.attn_k.weight"), &[4, embed as u64], F32, zeros(4 * embed));
            b.add_tensor(&format!("blk.{i}.attn_v.weight"), &[4, embed as u64], F32, zeros(4 * embed));
            b.add_tensor(&format!("blk.{i}.attn_output.weight"), &[embed as u64, embed as u64], F32, zeros(embed * embed));
            if let Some(n) = c.q_bias_len {
                b.add_tensor(&format!("blk.{i}.attn_q.bias"), &[n as u64], F32, zeros(n));
                b.add_tensor(&format!("blk.{i}.attn_k.bias"), &[4], F32, zeros(4));
                b.add_tensor(&format!("blk.{i}.attn_v.bias"), &[4], F32, zeros(4));
            }
            b.add_tensor(&format!("blk.{i}.ffn_gate.weight"), &[inter as u64, embed as u64], F32, zeros(inter * embed));
            b.add_tensor(&format!("blk.{i}.ffn_up.weight"), &[inter as u64, embed as u64], F32, zeros(inter * embed));
            b.add_tensor(&format!("blk.{i}.ffn_down.weight"), &[embed as u64, inter as u64], F32, zeros(embed * inter));
            let an = if i == 0 { c.attn_norm_len.unwrap_or(embed) } else { embed };
            b.add_tensor(&format!("blk.{i}.attn_norm.weight"), &[an as u64], F32, zeros(an));
            b.add_tensor(&format!("blk.{i}.ffn_norm.weight"), &[embed as u64], F32, zeros(embed));
        }
        if let Some(f) = &c.rope_freqs {
            let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.add_tensor("rope_freqs.weight", &[f.len() as u64], F32, bytes);
        }
        let fnl = c.final_norm_len.unwrap_or(embed);
        b.add_tensor("output_norm.weight", &[fnl as u64], F32, zeros(fnl));
        b.build()
    }

    fn load(bytes: Vec<u8>) -> Result<LoadedModel, GgufError> {
        let gguf = GgufFile::open_bytes(bytes)?;
        load_from_gguf(
            gguf,
            #[cfg(feature = "gpu")]
            None,
        )
    }

    #[test]
    fn reorder_head_rows_moves_whole_rows_per_head() {
        // 2 heads x head_dim 4, rows of length 2: row r holds [r, r + 0.5].
        let mut data: Vec<f32> = (0..8).flat_map(|r| [r as f32, r as f32 + 0.5]).collect();
        reorder_head_rows(&mut data, &crate::layers::rope::deinterleave_order(4), 2);
        let rows: Vec<f32> = data.chunks(2).map(|r| r[0]).collect();
        assert_eq!(rows, vec![0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
        assert!(data.chunks(2).all(|r| r[1] == r[0] + 0.5), "rows must move whole");
        // Bias vectors: row_len 1.
        let mut bias: Vec<f32> = (0..4).map(|v| v as f32).collect();
        reorder_head_rows(&mut bias, &crate::layers::rope::deinterleave_order(4), 1);
        assert_eq!(bias, vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn every_model_runs_halved_rope() {
        // Interleaved (llama) is converted at load; halved (qwen2) is native.
        for arch in ["llama", "qwen2"] {
            let m = load(tiny_model(&Corrupt { arch: Some(arch), q_bias_len: Some(8), ..Default::default() }))
                .unwrap_or_else(|e| panic!("{arch}: {e}"));
            for blk in m.model.blocks() {
                assert_eq!(blk.attention().rope().layout(), RoPELayout::Halved, "{arch}");
            }
        }
    }

    #[test]
    fn rope_freqs_scale_every_layer() {
        // head_dim 4 -> 2 frequency pairs; base 10000 -> inv_freq [1.0, 0.01].
        let m = load(tiny_model(&Corrupt { rope_freqs: Some(vec![1.0, 8.0]), ..Default::default() }))
            .expect("a model with valid rope_freqs must load");
        for blk in m.model.blocks() {
            let f = blk.attention().rope().inv_freq();
            assert!((f[0] - 1.0).abs() < 1e-6);
            assert!((f[1] - 0.01 / 8.0).abs() < 1e-9);
        }
    }

    #[test]
    fn malformed_rope_freqs_are_errors_not_panics() {
        for bad in [vec![1.0], vec![1.0, 0.0], vec![1.0, -2.0], vec![f32::NAN, 1.0], vec![1.0, f32::INFINITY]] {
            let r = load(tiny_model(&Corrupt { rope_freqs: Some(bad.clone()), ..Default::default() }));
            assert!(r.is_err(), "rope_freqs {bad:?} must be rejected");
        }
    }

    #[test]
    fn tiny_model_loads_on_the_cpu_path() {
        let m = load(tiny_model(&Corrupt::default())).expect("tiny model must load");
        assert_eq!(m.model.n_layers(), 2);
        assert_eq!(m.model.vocab_size(), 8);
        assert_eq!(m.model.embed_dim(), 8);
        assert_eq!(m.tokenizer.vocab_size(), 8);
        // With biases too.
        let m = load(tiny_model(&Corrupt { q_bias_len: Some(8), ..Default::default() })).unwrap();
        assert_eq!(m.model.n_layers(), 2);
    }

    fn mismatch_tensor(r: Result<LoadedModel, GgufError>) -> String {
        match r {
            Err(GgufError::DimensionMismatch { tensor, .. }) => tensor,
            Err(other) => panic!("expected DimensionMismatch, got {other}"),
            Ok(_) => panic!("expected DimensionMismatch, got Ok"),
        }
    }

    #[test]
    fn short_attn_norm_is_rejected_at_load() {
        // Review #19: this used to load and panic on the first forward.
        let t = mismatch_tensor(load(tiny_model(&Corrupt { attn_norm_len: Some(7), ..Default::default() })));
        assert_eq!(t, "blk.0.attn_norm.weight");
    }

    #[test]
    fn short_final_norm_is_rejected_at_load() {
        // Review #19: final_norm was compared to nothing at all.
        let t = mismatch_tensor(load(tiny_model(&Corrupt { final_norm_len: Some(7), ..Default::default() })));
        assert_eq!(t, "output_norm.weight");
    }

    #[test]
    fn wrong_projection_shape_is_rejected_at_load() {
        let t = mismatch_tensor(load(tiny_model(&Corrupt { q_shape: Some([8, 7]), ..Default::default() })));
        assert_eq!(t, "blk.0.attn_q.weight");
    }

    #[test]
    fn wrong_bias_length_is_rejected_at_load() {
        let t = mismatch_tensor(load(tiny_model(&Corrupt { q_bias_len: Some(6), ..Default::default() })));
        assert_eq!(t, "blk.0.attn_q.bias");
    }

    #[test]
    fn tokenizer_vocab_mismatch_is_rejected_before_any_tensor() {
        // vocab_size derives from the token list (9) but the embedding has
        // 8 rows: used to be an assert_eq! after the whole model was built.
        let t = mismatch_tensor(load(tiny_model(&Corrupt { n_tokens: Some(9), ..Default::default() })));
        assert_eq!(t, "token_embd.weight");
    }

    #[test]
    fn rope_layout_comes_from_the_architecture_table() {
        // Review #18: rope.scaling.type was read as a u32 (always 0) and only
        // an `arch.contains("qwen")` heuristic kept Qwen on NEOX.
        for a in ["qwen2", "qwen3", "phi3", "gemma2", "stablelm", "starcoder2", "gptneox", "olmo2"] {
            assert!(matches!(rope_layout_for(a), Ok(RoPELayout::Halved)), "{a}");
        }
        for a in ["llama", "mistral", "mistral3", "devstral", "deepseek2", "granite", "internlm2", "olmo", "command-r"] {
            assert!(matches!(rope_layout_for(a), Ok(RoPELayout::Interleaved)), "{a}");
        }
        match rope_layout_for("made-up-arch") {
            Err(GgufError::InvalidConfig { key, .. }) => assert_eq!(key, "general.architecture"),
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
        // An unknown architecture refuses to load (a guessed layout is
        // fluent garbage with no error).
        let mut arch_model = tiny_model(&Corrupt { arch: Some("made-up-arch"), ..Default::default() });
        match load(std::mem::take(&mut arch_model)) {
            Err(GgufError::InvalidConfig { key, .. }) => assert_eq!(key, "general.architecture"),
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
        // Known NEOX architecture loads.
        assert!(load(tiny_model(&Corrupt { arch: Some("qwen2"), ..Default::default() })).is_ok());
    }

    #[test]
    fn rope_scaling_is_read_as_a_string_and_only_warns() {
        let m = load(tiny_model(&Corrupt { rope_scaling: Some("yarn"), ..Default::default() })).unwrap();
        assert_eq!(m.config.rope_scaling.as_deref(), Some("yarn"));
        let m = load(tiny_model(&Corrupt { rope_scaling: Some("none"), ..Default::default() })).unwrap();
        assert_eq!(m.config.rope_scaling, None);
    }

    #[test]
    fn unsupported_hidden_act_is_rejected_at_load() {
        // A relu2 model used to load with a SiLU FFN and run silently wrong.
        match load(tiny_model(&Corrupt { hidden_act: Some("relu2"), ..Default::default() })) {
            Err(GgufError::InvalidConfig { key, value, .. }) => {
                assert_eq!(key, "hidden_act");
                assert_eq!(value, "relu2");
            }
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
        assert!(load(tiny_model(&Corrupt { hidden_act: Some("silu"), ..Default::default() })).is_ok());
    }

    #[test]
    fn invalid_config_is_rejected_before_any_tensor() {
        // Review #17: head_count = 0 used to divide by zero at loader.rs:114.
        match load(tiny_model(&Corrupt { head_count: Some(0), ..Default::default() })) {
            Err(GgufError::InvalidConfig { key, .. }) => assert_eq!(key, "attention.head_count"),
            other => panic!("expected InvalidConfig, got {:?}", other.map(|_| ())),
        }
    }

    /// Phi-4 (`phi3` architecture) stores fused `attn_qkv.weight` ([Q; K; V])
    /// and fused `ffn_up.weight` ([gate; up]). Verify loading them produces
    /// bit-identical CPU logits to an equivalent split-tensor model, and
    /// detects `ChatFormat::Phi4` from `<|im_sep|>`.
    #[test]
    fn phi4_fused_qkv_and_gate_up_matches_split_model() {
        let (vocab, embed, n_heads, n_kv_heads, head_dim, inter) = (16usize, 8usize, 2usize, 1usize, 4usize, 16usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut rng = 0x5048_4934_u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 33) as i32 % 200 - 100) as f32 * 0.01
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| next_f32()).collect() };

        let emb = mk(vocab * embed);
        let wq = mk(q_dim * embed);
        let wk = mk(kv_dim * embed);
        let wv = mk(kv_dim * embed);
        let wo = mk(embed * q_dim);
        let wgate = mk(inter * embed);
        let wup = mk(inter * embed);
        let wdown = mk(embed * inter);
        let anorm = vec![1.0f32; embed];
        let fnorm = vec![1.0f32; embed];
        let onorm = vec![1.0f32; embed];
        let out_w = mk(vocab * embed);

        let to_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };

        let build = |fused: bool| -> Vec<u8> {
            let mut b = GgufBuilder::new();
            b.add_metadata_string("general.architecture", "phi3");
            b.add_metadata_u32("phi3.embedding_length", embed as u32);
            b.add_metadata_u32("phi3.block_count", 1);
            b.add_metadata_u32("phi3.attention.head_count", n_heads as u32);
            b.add_metadata_u32("phi3.attention.head_count_kv", n_kv_heads as u32);
            b.add_metadata_u32("phi3.context_length", 128);
            b.add_metadata_u32("phi3.feed_forward_length", inter as u32);
            b.add_metadata_f32("phi3.rope.freq_base", 250_000.0);
            b.add_metadata_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5);
            b.add_metadata_string(
                "tokenizer.chat_template",
                "{% for m in messages %}<|im_start|>{{m.role}}<|im_sep|>{{m.content}}<|im_end|>{% endfor %}<|im_start|>assistant<|im_sep|>",
            );
            let mut toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
            toks[13] = "<|im_start|>".into();
            toks[14] = "<|im_sep|>".into();
            toks[15] = "<|im_end|>".into();
            let mut types = vec![1i32; vocab];
            types[13] = 3;
            types[14] = 3;
            types[15] = 3;
            let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            b.add_metadata_array_string("tokenizer.ggml.tokens", &tok_refs);
            b.add_metadata_array_i32("tokenizer.ggml.token_type", &types);

            b.add_tensor("token_embd.weight", &[vocab as u64, embed as u64], F32, to_bytes(&emb));
            b.add_tensor("blk.0.attn_norm.weight", &[embed as u64], F32, to_bytes(&anorm));
            if fused {
                let mut qkv = Vec::with_capacity((q_dim + 2 * kv_dim) * embed);
                qkv.extend_from_slice(&wq);
                qkv.extend_from_slice(&wk);
                qkv.extend_from_slice(&wv);
                b.add_tensor("blk.0.attn_qkv.weight", &[(q_dim + 2 * kv_dim) as u64, embed as u64], F32, to_bytes(&qkv));
            } else {
                b.add_tensor("blk.0.attn_q.weight", &[q_dim as u64, embed as u64], F32, to_bytes(&wq));
                b.add_tensor("blk.0.attn_k.weight", &[kv_dim as u64, embed as u64], F32, to_bytes(&wk));
                b.add_tensor("blk.0.attn_v.weight", &[kv_dim as u64, embed as u64], F32, to_bytes(&wv));
            }
            b.add_tensor("blk.0.attn_output.weight", &[embed as u64, q_dim as u64], F32, to_bytes(&wo));
            b.add_tensor("blk.0.ffn_norm.weight", &[embed as u64], F32, to_bytes(&fnorm));
            if fused {
                let mut gu = Vec::with_capacity(2 * inter * embed);
                gu.extend_from_slice(&wgate);
                gu.extend_from_slice(&wup);
                b.add_tensor("blk.0.ffn_up.weight", &[(2 * inter) as u64, embed as u64], F32, to_bytes(&gu));
            } else {
                b.add_tensor("blk.0.ffn_gate.weight", &[inter as u64, embed as u64], F32, to_bytes(&wgate));
                b.add_tensor("blk.0.ffn_up.weight", &[inter as u64, embed as u64], F32, to_bytes(&wup));
            }
            b.add_tensor("blk.0.ffn_down.weight", &[embed as u64, inter as u64], F32, to_bytes(&wdown));
            b.add_tensor("output_norm.weight", &[embed as u64], F32, to_bytes(&onorm));
            b.add_tensor("output.weight", &[vocab as u64, embed as u64], F32, to_bytes(&out_w));
            b.build()
        };

        let split_loaded = load(build(false)).expect("split phi3 model should load");
        let fused_loaded = load(build(true)).expect("fused phi4 model should load");

        assert_eq!(
            crate::chat_format::ChatFormat::detect_with_source(&fused_loaded.tokenizer),
            (crate::chat_format::ChatFormat::Phi4, crate::chat_format::FormatSource::Template),
        );

        let tokens = [1u32, 3, 7, 2];
        let split_logits = split_loaded.model.forward(&tokens, 0);
        let fused_logits = fused_loaded.model.forward(&tokens, 0);
        assert_eq!(split_logits.len(), fused_logits.len());
        for (i, (a, b)) in split_logits.iter().zip(&fused_logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "logit {i} differs: split={a} fused={b}");
        }

        // Also verify GPU-resident loading + DecodeCache 1-token decode parity.
        #[cfg(feature = "gpu")]
        if let Some(gpu) = crate::compute::wgpu_backend::GpuDevice::try_new() {
            let gpu = Arc::new(gpu);
            let gguf = GgufFile::open_bytes(build(true)).expect("open fused phi4 bytes");
            let loaded_gpu = load_from_gguf(gguf, Some(gpu.clone())).expect("gpu load fused phi4");
            let engine = crate::layers::gpu_engine::GpuEngine::with_max_seq(loaded_gpu.model, gpu.clone(), 16);
            let mut cache = crate::layers::gpu_kv_cache::GpuKvCache::new(gpu, 1, n_kv_heads, head_dim, 16);
            let mut gpu_last = Vec::new();
            for &tok in &tokens {
                gpu_last = engine
                    .forward_full_gpu_with_cache_inject_last_logits(&[tok], &mut cache, &[])
                    .expect("Phi-4 DecodeCache logits");
            }
            let cpu_last = &split_logits[(tokens.len() - 1) * vocab..];
            for (i, (c, g)) in cpu_last.iter().zip(&gpu_last).enumerate() {
                assert!((c - g).abs() < 2e-2, "GPU Phi-4 logit {i}: cpu={c} gpu={g}");
            }
        }
    }

    /// Ministral 3 (`mistral3` architecture): interleaved RoPE, explicit
    /// `attention.key_length` (where `n_heads * head_dim != embed_dim`),
    /// YaRN RoPE scaling, and `[SYSTEM_PROMPT]`/`[INST]` chat template.
    #[test]
    fn mistral3_yarn_key_length_and_chat_format_matches_gpu() {
        // embed=12, n_heads=2, key_length=4 => q_dim=8 != embed_dim=12!
        let (vocab, embed, n_heads, n_kv_heads, head_dim, inter) = (16usize, 12usize, 2usize, 1usize, 4usize, 16usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut rng = 0x4D33_5452_u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 33) as i32 % 200 - 100) as f32 * 0.01
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| next_f32()).collect() };
        let to_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };

        let emb = mk(vocab * embed);
        let wq = mk(q_dim * embed);
        let wk = mk(kv_dim * embed);
        let wv = mk(kv_dim * embed);
        let wo = mk(embed * q_dim);
        let wgate = mk(inter * embed);
        let wup = mk(inter * embed);
        let wdown = mk(embed * inter);
        let norm = vec![1.0f32; embed];
        let out_w = mk(vocab * embed);

        let build = || -> Vec<u8> {
            let mut b = GgufBuilder::new();
            b.add_metadata_string("general.architecture", "mistral3");
            b.add_metadata_u32("mistral3.embedding_length", embed as u32);
            b.add_metadata_u32("mistral3.block_count", 1);
            b.add_metadata_u32("mistral3.attention.head_count", n_heads as u32);
            b.add_metadata_u32("mistral3.attention.head_count_kv", n_kv_heads as u32);
            b.add_metadata_u32("mistral3.attention.key_length", head_dim as u32);
            b.add_metadata_u32("mistral3.context_length", 262_144);
            b.add_metadata_u32("mistral3.feed_forward_length", inter as u32);
            b.add_metadata_f32("mistral3.rope.freq_base", 1_000_000_000.0);
            b.add_metadata_f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5);
            b.add_metadata_string("mistral3.rope.scaling.type", "yarn");
            b.add_metadata_f32("mistral3.rope.scaling.factor", 16.0);
            b.add_metadata_u32("mistral3.rope.scaling.original_context_length", 16384);
            b.add_metadata_string("tokenizer.ggml.pre", "tekken");
            b.add_metadata_string(
                "tokenizer.chat_template",
                "[SYSTEM_PROMPT]{{sys}}[/SYSTEM_PROMPT][INST]{{user}}[/INST]",
            );
            let mut toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
            toks[12] = "[SYSTEM_PROMPT]".into();
            toks[13] = "[/SYSTEM_PROMPT]".into();
            toks[14] = "[INST]".into();
            toks[15] = "[/INST]".into();
            let mut types = vec![1i32; vocab];
            for idx in 12..16 { types[idx] = 3; }
            let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            b.add_metadata_array_string("tokenizer.ggml.tokens", &tok_refs);
            b.add_metadata_array_i32("tokenizer.ggml.token_type", &types);

            b.add_tensor("token_embd.weight", &[vocab as u64, embed as u64], F32, to_bytes(&emb));
            b.add_tensor("blk.0.attn_norm.weight", &[embed as u64], F32, to_bytes(&norm));
            b.add_tensor("blk.0.attn_q.weight", &[q_dim as u64, embed as u64], F32, to_bytes(&wq));
            b.add_tensor("blk.0.attn_k.weight", &[kv_dim as u64, embed as u64], F32, to_bytes(&wk));
            b.add_tensor("blk.0.attn_v.weight", &[kv_dim as u64, embed as u64], F32, to_bytes(&wv));
            b.add_tensor("blk.0.attn_output.weight", &[embed as u64, q_dim as u64], F32, to_bytes(&wo));
            b.add_tensor("blk.0.ffn_norm.weight", &[embed as u64], F32, to_bytes(&norm));
            b.add_tensor("blk.0.ffn_gate.weight", &[inter as u64, embed as u64], F32, to_bytes(&wgate));
            b.add_tensor("blk.0.ffn_up.weight", &[inter as u64, embed as u64], F32, to_bytes(&wup));
            b.add_tensor("blk.0.ffn_down.weight", &[embed as u64, inter as u64], F32, to_bytes(&wdown));
            b.add_tensor("output_norm.weight", &[embed as u64], F32, to_bytes(&norm));
            b.add_tensor("output.weight", &[vocab as u64, embed as u64], F32, to_bytes(&out_w));
            b.build()
        };

        let cpu_loaded = load(build()).expect("mistral3 cpu load");
        assert_eq!(cpu_loaded.config.head_dim(), 4);
        assert_eq!(cpu_loaded.config.rope_scaling.as_deref(), Some("yarn"));
        assert_eq!(
            crate::chat_format::ChatFormat::detect_with_source(&cpu_loaded.tokenizer),
            (crate::chat_format::ChatFormat::Mistral, crate::chat_format::FormatSource::Template),
        );
        // Verify YaRN actually scaled the lowest-frequency RoPE component.
        let unscaled = crate::layers::rope::RoPE::new(head_dim, 1_000_000_000.0);
        let scaled = cpu_loaded.model.blocks()[0].attention().rope().inv_freq();
        assert!(scaled[1] < unscaled.inv_freq()[1], "YaRN should scale low frequency");

        let tokens = [1u32, 4, 9, 2];
        let cpu_logits = cpu_loaded.model.forward(&tokens, 0);

        #[cfg(feature = "gpu")]
        if let Some(gpu) = crate::compute::wgpu_backend::GpuDevice::try_new() {
            let gpu = Arc::new(gpu);
            let gguf = GgufFile::open_bytes(build()).expect("open mistral3 bytes");
            let gpu_loaded = load_from_gguf(gguf, Some(gpu.clone())).expect("mistral3 gpu load");
            let engine = crate::layers::gpu_engine::GpuEngine::with_max_seq(gpu_loaded.model, gpu.clone(), 16);
            let mut cache = crate::layers::gpu_kv_cache::GpuKvCache::new(gpu, 1, n_kv_heads, head_dim, 16);
            let mut gpu_last = Vec::new();
            for &tok in &tokens {
                gpu_last = engine
                    .forward_full_gpu_with_cache_inject_last_logits(&[tok], &mut cache, &[])
                    .expect("Mistral3 DecodeCache logits");
            }
            let cpu_last = &cpu_logits[(tokens.len() - 1) * vocab..];
            for (i, (c, g)) in cpu_last.iter().zip(&gpu_last).enumerate() {
                assert!((c - g).abs() < 2e-2, "GPU Mistral3 logit {i}: cpu={c} gpu={g}");
            }
        }
    }
}
