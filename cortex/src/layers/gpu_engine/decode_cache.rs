//! Persistent single-token decode graph (`DecodeCache`).
//!
//! Eliminates per-token CPU submission overhead (~13 ms/token of `write_buffer`,
//! `create_bind_group`, transient heap allocation, and multi-pass recording):
//!
//! - Owns dedicated 1-token GPU scratch buffers (~2–4 MB total, distinct
//!   `wgpu::Buffer`s so zero intra-dispatch R/RW aliasing is possible).
//! - Pre-builds all static `wgpu::BindGroup`s once at lazy init (`OnceLock`).
//! - Writes ONE 1 KB dynamic uniform buffer + ONE packed-f16 embedding buffer
//!   per token (2 `queue.write_buffer` calls total, down from ~450–650).
//! - Caches per-`GpuKvCache` (`cache.id()`) `kv_write` and `attn_decode` bind
//!   groups so tokens 2..N of a generation do **zero** `create_bind_group` calls.
//! - Records every layer + `final_norm` + `lm_head` + optional `argmax` inside
//!   **ONE `wgpu::ComputePass`**.

use std::sync::Mutex;

use wgpu::util::DeviceExt;

use super::dispatch::{
    AddInplaceBatchParams, ArgmaxVocabParams, AttnDecodeParams, KvWriteBatchParams,
    RmsNormBatchParams, RopeBatchParams, SiluMulBatchParams,
};
use super::forward_f32::{DecodeReadback, LmHeadResult};
use super::{wait_for_gpu, GpuEngine, UnmapOnDrop};
use crate::compute::wgpu_backend::{GpuDevice, PARAMS_POOL_SLOT_BYTES};
use crate::layers::gpu_floatlinear::GpuFloatLinear;
use crate::layers::gpu_kv_cache::GpuKvCache;
use crate::layers::swiglu::SwiGLU;

const SLOT_BYTES: usize = PARAMS_POOL_SLOT_BYTES as usize; // 256
const DYN_SLOT_ROPE_Q: u64 = 0;
const DYN_SLOT_ROPE_K: u64 = PARAMS_POOL_SLOT_BYTES;
const DYN_SLOT_KV_WRITE: u64 = PARAMS_POOL_SLOT_BYTES * 2;
const DYN_SLOT_ATTN_DECODE: u64 = PARAMS_POOL_SLOT_BYTES * 3;
const DYN_PARAMS_BYTES: usize = SLOT_BYTES * 4;
const TOPK_K: usize = 64;
const TOPK_GROUPS: usize = 64;
const TOPK_CAND_BYTES: usize = 8; // { val: f32, idx: u32 }
const TOPK_OUT_BYTES: u64 = (TOPK_K * TOPK_CAND_BYTES) as u64; // 512 B
const TOPK_PARTIAL_BYTES: u64 = (TOPK_GROUPS * TOPK_K * TOPK_CAND_BYTES) as u64; // 32 KB
const FLASH_N_SPLITS: usize = 32;
const FLASH_SPLIT_GROUPS: u32 = (FLASH_N_SPLITS / 4) as u32; // 4 warps/WG -> 8 WGs/head

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MatmulParams {
    rows: u32,
    cols: u32,
    n_tokens: u32,
    _pad: u32,
}

struct DispatchStep {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dx: u32,
    dy: u32,
}

impl DispatchStep {
    #[inline]
    fn record<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.dx, self.dy, 1);
    }
}

struct StaticLayerBinds {
    attn_norm: DispatchStep,
    q_proj: DispatchStep,
    q_bias: Option<DispatchStep>,
    k_proj: DispatchStep,
    k_bias: Option<DispatchStep>,
    v_proj: DispatchStep,
    v_bias: Option<DispatchStep>,
    o_proj: DispatchStep,
    ffn_norm: DispatchStep,
    gate_proj: DispatchStep,
    up_proj: DispatchStep,
    down_proj: DispatchStep,
}

struct KvLayerBinds {
    kv_write: wgpu::BindGroup,
    attn_decode: wgpu::BindGroup,
}

struct CachedKvBinds {
    cache_id: u64,
    layers: Vec<KvLayerBinds>,
}

/// Persistent single-token decode state held behind `OnceLock` on `GpuEngine`.
pub(super) struct DecodeCache {
    // Persistent 1-token activation / output buffers (separate wgpu::Buffers).
    hidden: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    q: wgpu::Buffer,
    scores: wgpu::Buffer,
    flash_partial_o: Option<wgpu::Buffer>,
    flash_partial_ml: Option<wgpu::Buffer>,
    attn_out: wgpu::Buffer,
    logits: wgpu::Buffer,
    token_id: wgpu::Buffer,
    topk_out: wgpu::Buffer,
    // Keep alive for the static bind groups that reference them.
    _normed: wgpu::Buffer,
    _projected: wgpu::Buffer,
    _gate: wgpu::Buffer,
    _up: wgpu::Buffer,
    _activated: wgpu::Buffer,
    _final_normed: wgpu::Buffer,
    _topk_partial: wgpu::Buffer,
    _static_params: wgpu::Buffer,
    // Per-token dynamic uniform buffer (4 × 256 B slots).
    dyn_params: wgpu::Buffer,
    // Persistent host-visible readback staging buffers.
    readback_id: wgpu::Buffer,
    readback_topk: wgpu::Buffer,
    readback_logits: wgpu::Buffer,

    // Model dimensions & dispatch counts shared across layers.
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    scores_stride: usize,
    vocab_size: usize,
    scale: f32,
    kv_write_dx: u32,
    kv_write_dy: u32,

    // Pre-built static dispatch steps.
    layers: Vec<StaticLayerBinds>,
    rope_q: DispatchStep,
    rope_k: DispatchStep,
    attn_flash_p2: Option<DispatchStep>,
    add_residual: DispatchStep,
    silu_mul: DispatchStep,
    final_norm: DispatchStep,
    lm_head: DispatchStep,
    argmax: DispatchStep,
    topk_stage1: DispatchStep,
    topk_stage2: DispatchStep,

    // Serializes execution over the shared 1-token buffers and caches the
    // per-GpuKvCache bind groups (rebuilt only when `cache.id()` changes).
    kv_binds: Mutex<Option<CachedKvBinds>>,
}

struct StaticParamsBuilder {
    data: Vec<u8>,
}

impl StaticParamsBuilder {
    fn new() -> Self {
        Self { data: Vec::new() }
    }

    fn push<T: bytemuck::Pod>(&mut self, params: &T) -> u64 {
        let bytes = bytemuck::bytes_of(params);
        assert!(bytes.len() <= SLOT_BYTES);
        let offset = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        self.data.resize(offset as usize + SLOT_BYTES, 0);
        offset
    }

    fn finish(self, device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("decode_cache.static_params"),
            contents: &self.data,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }
}

fn slot_binding(buffer: &wgpu::Buffer, offset: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset,
        size: wgpu::BufferSize::new(PARAMS_POOL_SLOT_BYTES),
    })
}

fn make_storage(device: &wgpu::Device, size: u64, label: &str, copy_src: bool, copy_dst: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    if copy_dst {
        usage |= wgpu::BufferUsages::COPY_DST;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

impl DecodeCache {
    /// Drop the bind groups on the last-used KV cache. They hold that cache's
    /// buffers alive, so without this a deleted cache stays resident while
    /// its budget is credited back (audit 2026-12-25). The next decode
    /// rebuilds them.
    pub(super) fn release_kv_binds(&self) {
        *self.kv_binds.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Attempt to construct the persistent 1-token decode cache for `engine`.
    /// Returns `None` if diagnostic flags are active or the model architecture
    /// uses features not handled by the fast path (callers seamlessly fall
    /// through to the general path).
    pub(super) fn try_build(engine: &GpuEngine) -> Option<Self> {
        let lm_head = engine.lm_head.as_ref()?;
        let env = &engine.env;
        if env.attn_fused
            || env.skip_score
            || env.skip_softmax
            || env.skip_value
            || env.skip_block_forward
            || env.retrieve_offset_zero
            || env.debug_hidden_finite
            || env.gpu_timestamps
        {
            return None;
        }

        let blocks = engine.cpu.blocks();
        if blocks.is_empty() {
            return None;
        }

        let embed_dim = engine.embed_dim;
        let attn0 = blocks[0].attention();
        let n_heads = attn0.n_heads();
        let n_kv_heads = attn0.n_kv_heads();
        let head_dim = attn0.head_dim();
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let swiglu0 = blocks[0].ffn().as_any().downcast_ref::<SwiGLU>()?;
        let intermediate = swiglu0.intermediate_size();

        if embed_dim % 2 != 0
            || q_dim % 2 != 0
            || kv_dim % 2 != 0
            || intermediate % 2 != 0
            || head_dim == 0
            || head_dim > 256
            || head_dim % 4 != 0
            || n_heads % n_kv_heads != 0
        {
            return None;
        }

        // Validate every block is homogeneous SwiGLU + GpuFloatLinear with scale 1.0.
        struct LayerLinears<'a> {
            q: &'a GpuFloatLinear,
            k: &'a GpuFloatLinear,
            v: &'a GpuFloatLinear,
            o: &'a GpuFloatLinear,
            gate: &'a GpuFloatLinear,
            up: &'a GpuFloatLinear,
            down: &'a GpuFloatLinear,
        }
        let mut layer_linears = Vec::with_capacity(blocks.len());
        for blk in blocks {
            if (blk.attn_residual_scale() - 1.0).abs() >= f32::EPSILON
                || (blk.ffn_residual_scale() - 1.0).abs() >= f32::EPSILON
            {
                return None;
            }
            let a = blk.attention();
            if a.n_heads() != n_heads || a.n_kv_heads() != n_kv_heads || a.head_dim() != head_dim {
                return None;
            }
            let sw = blk.ffn().as_any().downcast_ref::<SwiGLU>()?;
            if sw.intermediate_size() != intermediate {
                return None;
            }
            layer_linears.push(LayerLinears {
                q: a.q_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                k: a.k_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                v: a.v_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                o: a.o_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                gate: sw.gate_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                up: sw.up_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
                down: sw.down_proj().as_any().downcast_ref::<GpuFloatLinear>()?,
            });
        }

        let use_flash = engine.gpu.pipelines.attn_decode_flash_p1.is_some()
            && engine.gpu.pipelines.attn_decode_flash_p2.is_some();
        let scores_stride = engine.rope_max_seq;
        let scores_bytes = if use_flash {
            16u64 // unused when Flash-Decoding is active
        } else {
            let b = (n_heads * scores_stride * std::mem::size_of::<f32>()) as u64;
            if b > engine.gpu.device.limits().max_storage_buffer_binding_size as u64 {
                return None;
            }
            b
        };

        let dev = &engine.gpu.device;
        let pipes = &engine.gpu.pipelines;
        let vocab_size = lm_head.vocab_size;
        let logits_bytes = (vocab_size * std::mem::size_of::<f32>()) as u64;
        if logits_bytes > dev.limits().max_storage_buffer_binding_size as u64 {
            return None;
        }

        // Dedicated 1-token activation buffers (packed f16 = 2 bytes/elem).
        let hidden = make_storage(dev, (embed_dim * 2) as u64, "decode_cache.hidden", false, true);
        let normed = make_storage(dev, (embed_dim * 2) as u64, "decode_cache.normed", false, false);
        let q = make_storage(dev, (q_dim * 2) as u64, "decode_cache.q", false, false);
        let k = make_storage(dev, (kv_dim * 2) as u64, "decode_cache.k", false, false);
        let v = make_storage(dev, (kv_dim * 2) as u64, "decode_cache.v", false, false);
        let scores = make_storage(dev, scores_bytes, "decode_cache.scores", false, false);
        let (flash_partial_o, flash_partial_ml) = if use_flash {
            let po_bytes = (n_heads * FLASH_N_SPLITS * head_dim * std::mem::size_of::<f32>()) as u64;
            let pml_bytes = (n_heads * FLASH_N_SPLITS * 2 * std::mem::size_of::<f32>()) as u64;
            (
                Some(make_storage(dev, po_bytes, "decode_cache.flash_partial_o", false, false)),
                Some(make_storage(dev, pml_bytes, "decode_cache.flash_partial_ml", false, false)),
            )
        } else {
            (None, None)
        };
        let attn_out = make_storage(dev, (q_dim * 2) as u64, "decode_cache.attn_out", false, false);
        let projected = make_storage(dev, (embed_dim * 2) as u64, "decode_cache.projected", false, false);
        let gate = make_storage(dev, (intermediate * 2) as u64, "decode_cache.gate", false, false);
        let up = make_storage(dev, (intermediate * 2) as u64, "decode_cache.up", false, false);
        let activated = make_storage(dev, (intermediate * 2) as u64, "decode_cache.activated", false, false);
        let final_normed = make_storage(dev, (embed_dim * 2) as u64, "decode_cache.final_normed", false, false);
        let logits = make_storage(dev, logits_bytes, "decode_cache.logits", true, false);
        let token_id = make_storage(dev, 16, "decode_cache.token_id", true, false);
        let topk_partial = make_storage(dev, TOPK_PARTIAL_BYTES, "decode_cache.topk_partial", false, false);
        let topk_out = make_storage(dev, TOPK_OUT_BYTES, "decode_cache.topk_out", true, false);

        let dyn_params = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_cache.dyn_params"),
            size: DYN_PARAMS_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_id = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_cache.readback_id"),
            size: wgpu::MAP_ALIGNMENT,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_topk_size =
            ((TOPK_OUT_BYTES + wgpu::MAP_ALIGNMENT - 1) / wgpu::MAP_ALIGNMENT) * wgpu::MAP_ALIGNMENT;
        let readback_topk = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_cache.readback_topk"),
            size: readback_topk_size.max(wgpu::MAP_ALIGNMENT),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_logits_size =
            ((logits_bytes + wgpu::MAP_ALIGNMENT - 1) / wgpu::MAP_ALIGNMENT) * wgpu::MAP_ALIGNMENT;
        let readback_logits = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_cache.readback_logits"),
            size: readback_logits_size.max(wgpu::MAP_ALIGNMENT),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Pack every constant uniform struct into one static uniform buffer.
        let mut pb = StaticParamsBuilder::new();
        let off_q_proj = pb.push(&MatmulParams { rows: q_dim as u32, cols: embed_dim as u32, n_tokens: 1, _pad: 0 });
        let off_kv_proj = pb.push(&MatmulParams { rows: kv_dim as u32, cols: embed_dim as u32, n_tokens: 1, _pad: 0 });
        let off_o_proj = pb.push(&MatmulParams { rows: embed_dim as u32, cols: q_dim as u32, n_tokens: 1, _pad: 0 });
        let off_gate_up = pb.push(&MatmulParams { rows: intermediate as u32, cols: embed_dim as u32, n_tokens: 1, _pad: 0 });
        let off_down = pb.push(&MatmulParams { rows: embed_dim as u32, cols: intermediate as u32, n_tokens: 1, _pad: 0 });
        let off_q_bias = pb.push(&AddInplaceBatchParams { n: q_dim as u32, n_tokens: 1 });
        let off_kv_bias = pb.push(&AddInplaceBatchParams { n: kv_dim as u32, n_tokens: 1 });
        let off_add_embed = pb.push(&AddInplaceBatchParams { n: embed_dim as u32, n_tokens: 1 });
        let off_silu = pb.push(&SiluMulBatchParams { n: intermediate as u32, n_tokens: 1 });
        let off_final_norm = pb.push(&RmsNormBatchParams { n: embed_dim as u32, eps: engine.final_norm_eps, n_tokens: 1, _pad: 0 });
        let off_lm_head = pb.push(&MatmulParams { rows: vocab_size as u32, cols: embed_dim as u32, n_tokens: 1, _pad: 0 });
        let off_argmax = pb.push(&ArgmaxVocabParams { n: vocab_size as u32, _pad: 0 });

        let mut layer_norm_offsets = Vec::with_capacity(blocks.len());
        for bg in &engine.blocks_gpu {
            let attn_off = pb.push(&RmsNormBatchParams {
                n: embed_dim as u32,
                eps: bg.attn_norm_eps,
                n_tokens: 1,
                _pad: 0,
            });
            let ffn_off = pb.push(&RmsNormBatchParams {
                n: embed_dim as u32,
                eps: bg.ffn_norm_eps,
                n_tokens: 1,
                _pad: 0,
            });
            layer_norm_offsets.push((attn_off, ffn_off));
        }
        let static_params = pb.finish(dev);

        // Pre-compute dispatch dimensions.
        let (q_dx, q_dy) = engine.decode_matmul_pout_groups((q_dim + 1) / 2);
        let (kv_dx, kv_dy) = engine.decode_matmul_pout_groups((kv_dim + 1) / 2);
        let (o_dx, o_dy) = engine.decode_matmul_pout_groups((embed_dim + 1) / 2);
        let (gu_dx, gu_dy) = engine.decode_matmul_pout_groups((intermediate + 1) / 2);
        let (down_dx, down_dy) = engine.decode_matmul_pout_groups((embed_dim + 1) / 2);
        let (lm_dx, lm_dy) = engine.decode_matmul_fout_groups(vocab_size);
        let q_bias_dx = ((q_dim / 2) as u32 + 255) / 256;
        let kv_bias_dx = ((kv_dim / 2) as u32 + 255) / 256;
        let add_dx = ((embed_dim / 2) as u32 + 255) / 256;
        let silu_groups = ((intermediate / 2) as u32 + 255) / 256;
        let silu_dx = silu_groups.min(65535);
        let silu_dy = (silu_groups + 65534) / 65535;
        let rope_q_dx = ((n_heads * (head_dim / 4)) as u32 + 63) / 64;
        let rope_k_dx = ((n_kv_heads * (head_dim / 4)) as u32 + 63) / 64;
        let kv_write_groups = ((kv_dim / 2) as u32 + 127) / 128;
        let kv_write_dx = kv_write_groups.min(65535);
        let kv_write_dy = (kv_write_groups + 65534) / 65535;

        let make_matmul_pout = |lin: &GpuFloatLinear, in_b: &wgpu::Buffer, out_b: &wgpu::Buffer, param_off: u64, dx: u32, dy: u32| {
            let pipeline = pipes.matmuls(lin.format()).matmul_pin_pout.clone();
            let bind_group = engine.gpu.make_bind_group_with(
                &pipeline,
                vec![
                    lin.weight_buffer().binding(),
                    in_b.as_entire_binding(),
                    out_b.as_entire_binding(),
                    slot_binding(&static_params, param_off),
                ],
            );
            DispatchStep { pipeline, bind_group, dx, dy }
        };

        let make_bias = |target: &wgpu::Buffer, bias: &::vram_heap::VramAllocation, param_off: u64, dx: u32| {
            let pipeline = pipes.bias_add_batch_packed.clone();
            let bind_group = engine.gpu.make_bind_group_with(
                &pipeline,
                vec![
                    target.as_entire_binding(),
                    bias.binding(),
                    slot_binding(&static_params, param_off),
                ],
            );
            DispatchStep { pipeline, bind_group, dx, dy: 1 }
        };

        let mut layers = Vec::with_capacity(blocks.len());
        for (i, lin) in layer_linears.iter().enumerate() {
            let bg = &engine.blocks_gpu[i];
            let (attn_norm_off, ffn_norm_off) = layer_norm_offsets[i];

            let attn_norm = DispatchStep {
                pipeline: pipes.rmsnorm_batch_packed_to_packed.clone(),
                bind_group: engine.gpu.make_bind_group_with(
                    &pipes.rmsnorm_batch_packed_to_packed,
                    vec![
                        hidden.as_entire_binding(),
                        bg.attn_norm_weight_buf.binding(),
                        normed.as_entire_binding(),
                        slot_binding(&static_params, attn_norm_off),
                    ],
                ),
                dx: 1,
                dy: 1,
            };
            let ffn_norm = DispatchStep {
                pipeline: pipes.rmsnorm_batch_packed_to_packed.clone(),
                bind_group: engine.gpu.make_bind_group_with(
                    &pipes.rmsnorm_batch_packed_to_packed,
                    vec![
                        hidden.as_entire_binding(),
                        bg.ffn_norm_weight_buf.binding(),
                        normed.as_entire_binding(),
                        slot_binding(&static_params, ffn_norm_off),
                    ],
                ),
                dx: 1,
                dy: 1,
            };

            layers.push(StaticLayerBinds {
                attn_norm,
                q_proj: make_matmul_pout(lin.q, &normed, &q, off_q_proj, q_dx, q_dy),
                q_bias: bg.q_bias_buf.as_ref().map(|b| make_bias(&q, b, off_q_bias, q_bias_dx)),
                k_proj: make_matmul_pout(lin.k, &normed, &k, off_kv_proj, kv_dx, kv_dy),
                k_bias: bg.k_bias_buf.as_ref().map(|b| make_bias(&k, b, off_kv_bias, kv_bias_dx)),
                v_proj: make_matmul_pout(lin.v, &normed, &v, off_kv_proj, kv_dx, kv_dy),
                v_bias: bg.v_bias_buf.as_ref().map(|b| make_bias(&v, b, off_kv_bias, kv_bias_dx)),
                o_proj: make_matmul_pout(lin.o, &attn_out, &projected, off_o_proj, o_dx, o_dy),
                ffn_norm,
                gate_proj: make_matmul_pout(lin.gate, &normed, &gate, off_gate_up, gu_dx, gu_dy),
                up_proj: make_matmul_pout(lin.up, &normed, &up, off_gate_up, gu_dx, gu_dy),
                down_proj: make_matmul_pout(lin.down, &activated, &projected, off_down, down_dx, down_dy),
            });
        }

        let rope_q = DispatchStep {
            pipeline: pipes.rope_batch_packed.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.rope_batch_packed,
                vec![
                    q.as_entire_binding(),
                    engine.rope_cos_buf.binding(),
                    engine.rope_sin_buf.binding(),
                    slot_binding(&dyn_params, DYN_SLOT_ROPE_Q),
                ],
            ),
            dx: rope_q_dx,
            dy: 1,
        };
        let rope_k = DispatchStep {
            pipeline: pipes.rope_batch_packed.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.rope_batch_packed,
                vec![
                    k.as_entire_binding(),
                    engine.rope_cos_buf.binding(),
                    engine.rope_sin_buf.binding(),
                    slot_binding(&dyn_params, DYN_SLOT_ROPE_K),
                ],
            ),
            dx: rope_k_dx,
            dy: 1,
        };
        let attn_flash_p2 = match (
            pipes.attn_decode_flash_p2.as_ref(),
            flash_partial_o.as_ref(),
            flash_partial_ml.as_ref(),
        ) {
            (Some(p2), Some(po), Some(pml)) => Some(DispatchStep {
                pipeline: p2.clone(),
                bind_group: engine.gpu.make_bind_group_with(
                    p2,
                    vec![
                        po.as_entire_binding(),
                        pml.as_entire_binding(),
                        attn_out.as_entire_binding(),
                        slot_binding(&dyn_params, DYN_SLOT_ATTN_DECODE),
                    ],
                ),
                dx: n_heads as u32,
                dy: 1,
            }),
            _ => None,
        };
        let add_residual = DispatchStep {
            pipeline: pipes.add_inplace_batch_packed.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.add_inplace_batch_packed,
                vec![
                    hidden.as_entire_binding(),
                    projected.as_entire_binding(),
                    slot_binding(&static_params, off_add_embed),
                ],
            ),
            dx: add_dx,
            dy: 1,
        };
        let silu_mul = DispatchStep {
            pipeline: pipes.silu_mul_batch_packed.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.silu_mul_batch_packed,
                vec![
                    gate.as_entire_binding(),
                    up.as_entire_binding(),
                    activated.as_entire_binding(),
                    slot_binding(&static_params, off_silu),
                ],
            ),
            dx: silu_dx,
            dy: silu_dy,
        };
        let final_norm = DispatchStep {
            pipeline: pipes.rmsnorm_batch_packed_to_packed.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.rmsnorm_batch_packed_to_packed,
                vec![
                    hidden.as_entire_binding(),
                    engine.final_norm_weight_buf.binding(),
                    final_normed.as_entire_binding(),
                    slot_binding(&static_params, off_final_norm),
                ],
            ),
            dx: 1,
            dy: 1,
        };
        let lm_head_pipe = pipes.matmuls(lm_head.format).matmul_pin.clone();
        let lm_head_step = DispatchStep {
            bind_group: engine.gpu.make_bind_group_with(
                &lm_head_pipe,
                vec![
                    lm_head.weight_buf.binding(),
                    final_normed.as_entire_binding(),
                    logits.as_entire_binding(),
                    slot_binding(&static_params, off_lm_head),
                ],
            ),
            pipeline: lm_head_pipe,
            dx: lm_dx,
            dy: lm_dy,
        };
        let argmax = DispatchStep {
            pipeline: pipes.argmax_vocab.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.argmax_vocab,
                vec![
                    logits.as_entire_binding(),
                    token_id.as_entire_binding(),
                    slot_binding(&static_params, off_argmax),
                ],
            ),
            dx: 1,
            dy: 1,
        };
        let topk_stage1 = DispatchStep {
            pipeline: pipes.topk_vocab_stage1.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.topk_vocab_stage1,
                vec![
                    logits.as_entire_binding(),
                    topk_partial.as_entire_binding(),
                    slot_binding(&static_params, off_argmax),
                ],
            ),
            dx: TOPK_GROUPS as u32,
            dy: 1,
        };
        let topk_stage2 = DispatchStep {
            pipeline: pipes.topk_vocab_stage2.clone(),
            bind_group: engine.gpu.make_bind_group_with(
                &pipes.topk_vocab_stage2,
                vec![
                    topk_partial.as_entire_binding(),
                    topk_out.as_entire_binding(),
                ],
            ),
            dx: 1,
            dy: 1,
        };

        tracing::info!(
            n_layers = layers.len(),
            embed_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            scores_stride,
            "initialized persistent single-pass DecodeCache",
        );

        Some(Self {
            hidden,
            k,
            v,
            q,
            scores,
            flash_partial_o,
            flash_partial_ml,
            attn_out,
            logits,
            token_id,
            topk_out,
            _normed: normed,
            _projected: projected,
            _gate: gate,
            _up: up,
            _activated: activated,
            _final_normed: final_normed,
            _topk_partial: topk_partial,
            _static_params: static_params,
            dyn_params,
            readback_id,
            readback_topk,
            readback_logits,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            scores_stride,
            vocab_size,
            scale: 1.0 / (head_dim as f32).sqrt(),
            kv_write_dx,
            kv_write_dy,
            layers,
            rope_q,
            rope_k,
            attn_flash_p2,
            add_residual,
            silu_mul,
            final_norm,
            lm_head: lm_head_step,
            argmax,
            topk_stage1,
            topk_stage2,
            kv_binds: Mutex::new(None),
        })
    }

    fn build_kv_binds(&self, gpu: &GpuDevice, cache: &GpuKvCache) -> CachedKvBinds {
        let pipes = &gpu.pipelines;
        let mut layers = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let kv_write = gpu.make_bind_group_with(
                &pipes.kv_write_batch,
                vec![
                    self.k.as_entire_binding(),
                    self.v.as_entire_binding(),
                    cache.k_layer(i).binding(),
                    cache.v_layer(i).binding(),
                    slot_binding(&self.dyn_params, DYN_SLOT_KV_WRITE),
                ],
            );
            let attn_decode = match (
                pipes.attn_decode_flash_p1.as_ref(),
                self.flash_partial_o.as_ref(),
                self.flash_partial_ml.as_ref(),
            ) {
                (Some(p1), Some(po), Some(pml)) => gpu.make_bind_group_with(
                    p1,
                    vec![
                        self.q.as_entire_binding(),
                        cache.k_layer(i).binding(),
                        cache.v_layer(i).binding(),
                        po.as_entire_binding(),
                        pml.as_entire_binding(),
                        slot_binding(&self.dyn_params, DYN_SLOT_ATTN_DECODE),
                    ],
                ),
                _ => gpu.make_bind_group_with(
                    &pipes.attn_decode,
                    vec![
                        self.q.as_entire_binding(),
                        cache.k_layer(i).binding(),
                        cache.v_layer(i).binding(),
                        self.scores.as_entire_binding(),
                        self.attn_out.as_entire_binding(),
                        slot_binding(&self.dyn_params, DYN_SLOT_ATTN_DECODE),
                    ],
                ),
            };
            layers.push(KvLayerBinds { kv_write, attn_decode });
        }
        CachedKvBinds {
            cache_id: cache.id(),
            layers,
        }
    }

    /// Execute one decode token (`n_tokens == 1`) in a single compute pass
    /// with 2 `queue.write_buffer` calls and 0 `create_bind_group` calls on
    /// repeat cache hits.
    pub(super) fn run_token(
        &self,
        engine: &GpuEngine,
        token: u32,
        cache: &mut GpuKvCache,
        mode: DecodeReadback,
    ) -> LmHeadResult {
        let gpu = &engine.gpu;
        let start_pos = cache.seq_len();
        let embed_data = engine.cpu.embedding_data();
        assert!((token as usize) < engine.cpu.vocab_size(), "token {token} out of vocab");
        let off = token as usize * engine.embed_dim;
        let hidden_packed = GpuDevice::pack_f16(&embed_data[off..off + engine.embed_dim]);

        // Pack all 4 per-token dynamic uniform slots into one 1 KB upload.
        let mut dyn_bytes = [0u8; DYN_PARAMS_BYTES];
        let half_dim = (self.head_dim / 2) as u32;
        let rope_q_p = RopeBatchParams {
            n_heads: self.n_heads as u32,
            head_dim: self.head_dim as u32,
            start_pos: start_pos as u32,
            half_dim,
            n_tokens: 1,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        };
        let rope_k_p = RopeBatchParams {
            n_heads: self.n_kv_heads as u32,
            head_dim: self.head_dim as u32,
            start_pos: start_pos as u32,
            half_dim,
            n_tokens: 1,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        };
        let kv_write_p = KvWriteBatchParams {
            kv_dim: self.kv_dim as u32,
            start_pos: start_pos as u32,
            n_tokens: 1,
            x_stride: 65535 * 128,
        };
        let attn_p = AttnDecodeParams {
            n_heads: self.n_heads as u32,
            n_kv_heads: self.n_kv_heads as u32,
            head_dim: self.head_dim as u32,
            seq_len: (start_pos + 1) as u32,
            scores_stride: self.scores_stride as u32,
            heads_per_kv: (self.n_heads / self.n_kv_heads) as u32,
            kv_dim_half: (self.kv_dim / 2) as u32,
            scale: self.scale,
        };

        let write_slot = |dst: &mut [u8], slot_off: u64, src: &[u8]| {
            let s = slot_off as usize;
            dst[s..s + src.len()].copy_from_slice(src);
        };
        write_slot(&mut dyn_bytes, DYN_SLOT_ROPE_Q, bytemuck::bytes_of(&rope_q_p));
        write_slot(&mut dyn_bytes, DYN_SLOT_ROPE_K, bytemuck::bytes_of(&rope_k_p));
        write_slot(&mut dyn_bytes, DYN_SLOT_KV_WRITE, bytemuck::bytes_of(&kv_write_p));
        write_slot(&mut dyn_bytes, DYN_SLOT_ATTN_DECODE, bytemuck::bytes_of(&attn_p));

        // Hold lock across upload, submit, and staging readback so concurrent
        // callers cannot race on the shared 1-token buffers.
        let mut kv_guard = self.kv_binds.lock().unwrap();
        let needs_rebuild = kv_guard.as_ref().map_or(true, |b| b.cache_id != cache.id());
        if needs_rebuild {
            *kv_guard = Some(self.build_kv_binds(gpu, cache));
        }
        let kv_layers = &kv_guard.as_ref().unwrap().layers;

        // 2 queue.write_buffer calls for the entire forward pass.
        gpu.queue.write_buffer(&self.hidden, 0, bytemuck::cast_slice(&hidden_packed));
        gpu.queue.write_buffer(&self.dyn_params, 0, &dyn_bytes);

        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("decode_cache.encoder"),
        });

        // ONE compute pass for the entire transformer + final_norm + lm_head + argmax.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("decode_cache.pass"),
                timestamp_writes: None,
            });
            let kv_write_pipe = &gpu.pipelines.kv_write_batch;
            let attn_pipe = &gpu.pipelines.attn_decode;
            let n_heads_u32 = self.n_heads as u32;

            for (layer, kv) in self.layers.iter().zip(kv_layers.iter()) {
                layer.attn_norm.record(&mut pass);
                layer.q_proj.record(&mut pass);
                if let Some(ref b) = layer.q_bias { b.record(&mut pass); }
                layer.k_proj.record(&mut pass);
                if let Some(ref b) = layer.k_bias { b.record(&mut pass); }
                layer.v_proj.record(&mut pass);
                if let Some(ref b) = layer.v_bias { b.record(&mut pass); }
                self.rope_q.record(&mut pass);
                self.rope_k.record(&mut pass);

                pass.set_pipeline(kv_write_pipe);
                pass.set_bind_group(0, &kv.kv_write, &[]);
                pass.dispatch_workgroups(self.kv_write_dx, self.kv_write_dy, 1);

                if let (Some(p1), Some(ref p2)) = (
                    gpu.pipelines.attn_decode_flash_p1.as_ref(),
                    &self.attn_flash_p2,
                ) {
                    pass.set_pipeline(p1);
                    pass.set_bind_group(0, &kv.attn_decode, &[]);
                    pass.dispatch_workgroups(n_heads_u32, FLASH_SPLIT_GROUPS, 1);
                    p2.record(&mut pass);
                } else {
                    pass.set_pipeline(attn_pipe);
                    pass.set_bind_group(0, &kv.attn_decode, &[]);
                    pass.dispatch_workgroups(n_heads_u32, 1, 1);
                }

                layer.o_proj.record(&mut pass);
                self.add_residual.record(&mut pass);

                layer.ffn_norm.record(&mut pass);
                layer.gate_proj.record(&mut pass);
                layer.up_proj.record(&mut pass);
                self.silu_mul.record(&mut pass);
                layer.down_proj.record(&mut pass);
                self.add_residual.record(&mut pass);
            }

            self.final_norm.record(&mut pass);
            self.lm_head.record(&mut pass);
            match mode {
                DecodeReadback::Argmax => self.argmax.record(&mut pass),
                DecodeReadback::TopK => {
                    self.topk_stage1.record(&mut pass);
                    self.topk_stage2.record(&mut pass);
                }
                DecodeReadback::Logits => {}
            }
        }

        let logits_bytes = (self.vocab_size * std::mem::size_of::<f32>()) as u64;
        match mode {
            DecodeReadback::Logits => {
                encoder.copy_buffer_to_buffer(&self.logits, 0, &self.readback_logits, 0, logits_bytes);
            }
            DecodeReadback::TopK => {
                encoder.copy_buffer_to_buffer(&self.topk_out, 0, &self.readback_topk, 0, TOPK_OUT_BYTES);
            }
            DecodeReadback::Argmax => {
                encoder.copy_buffer_to_buffer(&self.token_id, 0, &self.readback_id, 0, 4);
            }
        }

        gpu.queue.submit(Some(encoder.finish()));

        let result = match mode {
            DecodeReadback::Logits => {
                let slice = self.readback_logits.slice(0..logits_bytes);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
                let _unmap = UnmapOnDrop(&self.readback_logits);
                wait_for_gpu(gpu, "decode_cache.logits");
                rx.recv().expect("decode_cache readback channel closed").expect("decode_cache map failed");
                let view = slice.get_mapped_range();
                let logits_vec: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
                drop(view);
                LmHeadResult::Logits(logits_vec)
            }
            DecodeReadback::TopK => {
                let slice = self.readback_topk.slice(0..TOPK_OUT_BYTES);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
                let _unmap = UnmapOnDrop(&self.readback_topk);
                wait_for_gpu(gpu, "decode_cache.topk");
                rx.recv().expect("decode_cache readback channel closed").expect("decode_cache map failed");
                let view = slice.get_mapped_range();
                let mut pairs = Vec::with_capacity(TOPK_K.min(self.vocab_size));
                for chunk in view.chunks_exact(8) {
                    let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let idx = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    if idx != u32::MAX && (idx as usize) < self.vocab_size {
                        pairs.push((idx, val));
                    }
                }
                drop(view);
                LmHeadResult::TopK(pairs)
            }
            DecodeReadback::Argmax => {
                let slice = self.readback_id.slice(0..4);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
                let _unmap = UnmapOnDrop(&self.readback_id);
                wait_for_gpu(gpu, "decode_cache.argmax");
                rx.recv().expect("decode_cache readback channel closed").expect("decode_cache map failed");
                let view = slice.get_mapped_range();
                let id = u32::from_le_bytes([view[0], view[1], view[2], view[3]]);
                drop(view);
                LmHeadResult::Argmax(id)
            }
        };

        drop(kv_guard);
        cache.advance(1);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topk_vocab_gpu_matches_cpu_exact() {
        let Some(gpu) = GpuDevice::try_new() else { return };

        for vocab in [37usize, 4097usize, 131_072usize] {
            let mut logits = Vec::with_capacity(vocab);
            let mut s: u64 = 0x1234_5678_9ABC_DEF0 ^ (vocab as u64);
            for i in 0..vocab {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (((s >> 33) as i32) % 20000 - 10000) as f32 * 0.01;
                logits.push(v);
                // Inject deliberate ties among top values
                if i == 11 || i == vocab.saturating_sub(5) {
                    *logits.last_mut().unwrap() = 123.5;
                }
            }

            let logits_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("topk_test.logits"),
                contents: bytemuck::cast_slice(&logits),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let partial_buf = make_storage(&gpu.device, TOPK_PARTIAL_BYTES, "topk_test.partial", false, false);
            let out_buf = make_storage(&gpu.device, TOPK_OUT_BYTES, "topk_test.out", true, false);
            let stg = gpu.create_staging_buffer(TOPK_OUT_BYTES);
            let params = gpu.create_params_buffer(&ArgmaxVocabParams { n: vocab as u32, _pad: 0 });

            let bg1 = gpu.make_bind_group_with(&gpu.pipelines.topk_vocab_stage1, vec![
                logits_buf.as_entire_binding(),
                partial_buf.as_entire_binding(),
                params.as_entire_binding(),
            ]);
            let bg2 = gpu.make_bind_group_with(&gpu.pipelines.topk_vocab_stage2, vec![
                partial_buf.as_entire_binding(),
                out_buf.as_entire_binding(),
            ]);

            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&gpu.pipelines.topk_vocab_stage1);
                pass.set_bind_group(0, &bg1, &[]);
                pass.dispatch_workgroups(TOPK_GROUPS as u32, 1, 1);
                pass.set_pipeline(&gpu.pipelines.topk_vocab_stage2);
                pass.set_bind_group(0, &bg2, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &stg, 0, TOPK_OUT_BYTES);
            gpu.queue.submit(Some(enc.finish()));

            let sl = stg.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
            gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            rx.recv().unwrap().unwrap();
            let view = sl.get_mapped_range();
            let mut gpu_top = Vec::new();
            for c in view.chunks_exact(8) {
                let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let idx = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                if idx != u32::MAX {
                    gpu_top.push((idx, val));
                }
            }
            drop(view);
            stg.unmap();

            let mut cpu_top: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            cpu_top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cpu_top.truncate(TOPK_K.min(vocab));

            assert_eq!(gpu_top.len(), cpu_top.len(), "vocab={vocab}");
            for (rank, (g, c)) in gpu_top.iter().zip(&cpu_top).enumerate() {
                assert_eq!(g.0, c.0, "vocab={vocab} rank={rank}: idx gpu={g:?} cpu={c:?}");
                assert_eq!(g.1.to_bits(), c.1.to_bits(), "vocab={vocab} rank={rank}: val gpu={g:?} cpu={c:?}");
            }
        }
    }

    #[test]
    fn flash_decode_matches_cpu_exact() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let (Some(p1), Some(p2)) = (
            gpu.pipelines.attn_decode_flash_p1.as_ref(),
            gpu.pipelines.attn_decode_flash_p2.as_ref(),
        ) else {
            return;
        };

        for (n_heads, n_kv_heads, head_dim, seq_len) in [
            (8usize, 2usize, 64usize, 1usize),
            (8, 2, 64, 7),
            (8, 2, 64, 32),
            (8, 2, 64, 33),
            (16, 4, 128, 513),
            (16, 4, 128, 2500),
        ] {
            let kv_dim = n_kv_heads * head_dim;
            let q_dim = n_heads * head_dim;
            let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ (seq_len as u64) ^ ((head_dim as u64) << 16);
            let mut next_f = || -> f32 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 33) as i32) % 2000 - 1000) as f32 * 0.002
            };
            let q_f32: Vec<f32> = (0..q_dim).map(|_| next_f()).collect();
            let k_f32: Vec<f32> = (0..seq_len * kv_dim).map(|_| next_f()).collect();
            let v_f32: Vec<f32> = (0..seq_len * kv_dim).map(|_| next_f()).collect();

            // Round-trip through f16 so CPU reference matches the f16-stored cache.
            let q_p = GpuDevice::pack_f16(&q_f32);
            let k_p = GpuDevice::pack_f16(&k_f32);
            let v_p = GpuDevice::pack_f16(&v_f32);
            let unpack = |w: &[u32]| -> Vec<f32> {
                w.iter()
                    .flat_map(|&u| [
                        half::f16::from_bits((u & 0xFFFF) as u16).to_f32(),
                        half::f16::from_bits((u >> 16) as u16).to_f32(),
                    ])
                    .collect()
            };
            let q_ref = unpack(&q_p);
            let k_ref = unpack(&k_p);
            let v_ref = unpack(&v_p);

            let scale = 1.0 / (head_dim as f32).sqrt();
            let heads_per_kv = n_heads / n_kv_heads;
            let mut cpu_out = vec![0.0f32; q_dim];
            for h in 0..n_heads {
                let kvh = h / heads_per_kv;
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_ref[h * head_dim + d] * k_ref[t * kv_dim + kvh * head_dim + d];
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for t in 0..seq_len {
                        acc += (scores[t] / sum_e) * v_ref[t * kv_dim + kvh * head_dim + d];
                    }
                    cpu_out[h * head_dim + d] = acc;
                }
            }

            let q_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flash_test.q"),
                contents: bytemuck::cast_slice(&q_p),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let k_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flash_test.k"),
                contents: bytemuck::cast_slice(&k_p),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let v_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flash_test.v"),
                contents: bytemuck::cast_slice(&v_p),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let po_buf = make_storage(
                &gpu.device,
                (n_heads * FLASH_N_SPLITS * head_dim * 4) as u64,
                "flash_test.po",
                false,
                false,
            );
            let pml_buf = make_storage(
                &gpu.device,
                (n_heads * FLASH_N_SPLITS * 8) as u64,
                "flash_test.pml",
                false,
                false,
            );
            let out_bytes = (q_dim * 2) as u64;
            let out_buf = make_storage(&gpu.device, out_bytes, "flash_test.out", true, false);
            let stg = gpu.create_staging_buffer(out_bytes);
            let params = gpu.create_params_buffer(&AttnDecodeParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                seq_len: seq_len as u32,
                scores_stride: seq_len as u32,
                heads_per_kv: heads_per_kv as u32,
                kv_dim_half: (kv_dim / 2) as u32,
                scale,
            });

            let bg1 = gpu.make_bind_group_with(p1, vec![
                q_buf.as_entire_binding(),
                k_buf.as_entire_binding(),
                v_buf.as_entire_binding(),
                po_buf.as_entire_binding(),
                pml_buf.as_entire_binding(),
                params.as_entire_binding(),
            ]);
            let bg2 = gpu.make_bind_group_with(p2, vec![
                po_buf.as_entire_binding(),
                pml_buf.as_entire_binding(),
                out_buf.as_entire_binding(),
                params.as_entire_binding(),
            ]);

            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(p1);
                pass.set_bind_group(0, &bg1, &[]);
                pass.dispatch_workgroups(n_heads as u32, FLASH_SPLIT_GROUPS, 1);
                pass.set_pipeline(p2);
                pass.set_bind_group(0, &bg2, &[]);
                pass.dispatch_workgroups(n_heads as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &stg, 0, out_bytes);
            gpu.queue.submit(Some(enc.finish()));

            let sl = stg.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
            gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            rx.recv().unwrap().unwrap();
            let gpu_u32: Vec<u32> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
            stg.unmap();
            let gpu_out = unpack(&gpu_u32);

            let max_abs = cpu_out.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-4);
            for i in 0..q_dim {
                assert!(
                    (gpu_out[i] - cpu_out[i]).abs() <= 3e-3 * max_abs + 1e-4,
                    "flash_decode mismatch (hd={head_dim} seq={seq_len}) idx {i}: gpu={} cpu={}",
                    gpu_out[i], cpu_out[i],
                );
            }
        }
    }
}
