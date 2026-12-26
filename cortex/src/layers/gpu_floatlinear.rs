//! GpuFloatLinear — float linear layer with weights resident in GPU memory.
//!
//! Float-family counterpart to `GpuBitLinear`. Weights start as f32 (dequantized
//! from F16/BF16/Q4_K/etc. by the GGUF loader), then get packed into f16 pairs
//! and uploaded once to a `wgpu::Buffer` that stays resident for the model's
//! lifetime. Forward dispatches the existing `matvec` shader (f16-packed
//! weights × f32 activations → f32 output).
//!
//! Like `GpuBitLinear`, only the small activation vector moves per forward call
//! — the multi-MB weight tensor never re-uploads.

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::compute::wgpu_backend::GpuDevice;
use crate::layers::linear::LinearLayer;
use crate::ops::gpu_quant::{GpuWeightFormat, PackedWeights};
use crate::tensor::FloatTensor;

/// Params struct for the matvec shader (see `shaders/matvec.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MatvecParams {
    rows: u32,
    cols: u32,
}

/// A float linear layer with weights resident on the GPU.
///
/// Phase G (vram-heap): the resident weights are a static
/// sub-allocation of `gpu.weights_heap`. RAII drop is a no-op for
/// static allocations; the heap reclaims the underlying GPU memory
/// only when the heap itself drops (process exit).
pub struct GpuFloatLinear {
    gpu: Arc<GpuDevice>,
    /// Resident f16-packed weights (out_features × in_features / 2 u32s),
    /// sub-allocated on `gpu.weights_heap` via `allocate_static`.
    weight_buf: ::vram_heap::VramAllocation,
    /// How `weight_buf` is laid out: f16 pairs, or a packed quantized format
    /// (`ops::gpu_quant`). Every dispatcher picks its kernel by this.
    format: GpuWeightFormat,
    rows: usize,
    cols: usize,
}

impl GpuFloatLinear {
    /// Upload an f32 weight tensor to the GPU as f16-packed, resident for the layer's life.
    pub fn from_float_tensor(gpu: Arc<GpuDevice>, tensor: FloatTensor) -> Self {
        Self::try_from_float_tensor(gpu, tensor)
            .expect("weights_heap capacity for GpuFloatLinear weights")
    }

    /// Fallible [`Self::from_float_tensor`]: returns `Err` when `weights_heap`
    /// has no room instead of panicking at load (audit 2026-12-25).
    pub fn try_from_float_tensor(
        gpu: Arc<GpuDevice>,
        tensor: FloatTensor,
    ) -> Result<Self, ::vram_heap::Error> {
        assert_eq!(tensor.shape().len(), 2, "expected 2D tensor");
        let rows = tensor.shape()[0];
        let cols = tensor.shape()[1];
        assert!(
            cols % 2 == 0,
            "GpuFloatLinear requires even in_features (f16 packing); got cols={cols}"
        );

        let packed = GpuDevice::pack_f16(tensor.data());
        let bytes = bytemuck::cast_slice(&packed);

        let weight_buf = gpu.allocate_weight_static(
            bytes.len() as u64,
            ::vram_heap::STORAGE_BUFFER_OFFSET_ALIGNMENT_NVIDIA,
            "gpu_floatlinear.weights",
        )?;
        weight_buf.write(&gpu.queue, bytes);

        Ok(Self { gpu, weight_buf, format: GpuWeightFormat::F16, rows, cols })
    }

    /// Upload weights already packed for the GPU (`ops::gpu_quant::pack`),
    /// resident for the layer's life. The kernels decode them in registers,
    /// so the matrix stays 4.5 (Q4K) or 10 (G8) bits per weight on the GPU.
    ///
    /// # Panics
    /// When `weights_heap` has no room (same as `from_float_tensor`).
    pub fn from_packed(gpu: Arc<GpuDevice>, packed: PackedWeights) -> Self {
        Self::try_from_packed(gpu, packed)
            .expect("weights_heap capacity for GpuFloatLinear packed weights")
    }

    /// Fallible [`Self::from_packed`]: returns `Err` when `weights_heap` has
    /// no room instead of panicking at load (audit 2026-12-25).
    pub fn try_from_packed(
        gpu: Arc<GpuDevice>,
        packed: PackedWeights,
    ) -> Result<Self, ::vram_heap::Error> {
        let bytes: &[u8] = bytemuck::cast_slice(&packed.words);
        let weight_buf = gpu.allocate_weight_static(
            bytes.len() as u64,
            ::vram_heap::STORAGE_BUFFER_OFFSET_ALIGNMENT_NVIDIA,
            "gpu_floatlinear.weights.packed",
        )?;
        weight_buf.write(&gpu.queue, bytes);
        Ok(Self { gpu, weight_buf, format: packed.format.into(), rows: packed.rows, cols: packed.cols })
    }

    /// The weight storage format.
    pub fn format(&self) -> GpuWeightFormat {
        self.format
    }

    /// Bytes held in resident GPU memory by this layer's weights.
    pub fn resident_bytes(&self) -> u64 {
        self.weight_buf.size()
    }
}

impl LinearLayer for GpuFloatLinear {
    fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.cols, "input dimension mismatch");

        let act_buf = self.gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_floatlinear.activations"),
            contents: bytemuck::cast_slice(input),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let output_size = (self.rows * std::mem::size_of::<f32>()) as u64;
        let output_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_floatlinear.output"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buf = self.gpu.create_staging_buffer(output_size);

        let params = MatvecParams { rows: self.rows as u32, cols: self.cols as u32 };
        let params_buf = self.gpu.create_params_buffer(&params);

        let pipeline = &self.gpu.pipelines.matmuls(self.format).matvec;
        let bind_group = self.gpu.make_bind_group_with(
            pipeline,
            vec![
                self.weight_buf.binding(),
                act_buf.as_entire_binding(),
                output_buf.as_entire_binding(),
                params_buf.as_entire_binding(),
            ],
        );

        // The matvec shader computes row from `wid.x + wid.y * 65535`, so rows
        // above 65535 (vocab projections — Qwen2.5's vocab is 151k) need the
        // Y dimension to split the dispatch.
        let dispatch_x = self.rows.min(65535) as u32;
        let dispatch_y = ((self.rows + 65534) / 65535) as u32;

        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_floatlinear.encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_floatlinear.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, output_size);
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).ok();
        });
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        rx.recv().expect("GPU readback failed").expect("buffer map failed");

        let data = slice.get_mapped_range();
        let out: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(data);
        staging_buf.unmap();
        out
    }

    fn in_features(&self) -> usize { self.cols }
    fn out_features(&self) -> usize { self.rows }
    fn as_any(&self) -> &dyn std::any::Any { self }
}

impl GpuFloatLinear {
    /// Borrow the resident f16-packed weight buffer (sub-allocation on
    /// `gpu.weights_heap`).
    pub fn weight_buffer(&self) -> &::vram_heap::VramAllocation { &self.weight_buf }

    /// Shared GPU device handle.
    pub fn gpu(&self) -> &Arc<GpuDevice> { &self.gpu }
}

impl std::fmt::Debug for GpuFloatLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GpuFloatLinear({}→{}, {:?}, resident={}B)",
            self.cols,
            self.rows,
            self.format,
            self.weight_buf.size(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::floatlinear::FloatLinear;

    #[test]
    fn matches_cpu_floatlinear_identity() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        // 2x2 identity, cols even as required.
        let tensor = FloatTensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let cpu = FloatLinear::from_float_tensor(tensor.clone());
        let layer = GpuFloatLinear::from_float_tensor(gpu, tensor);

        let input = vec![3.0f32, -2.5];
        let cpu_out = cpu.forward(&input);
        let gpu_out = layer.forward(&input);

        for (c, g) in cpu_out.iter().zip(&gpu_out) {
            assert!((c - g).abs() < 0.01, "cpu={c} gpu={g}");
        }
    }

    #[test]
    fn matches_cpu_floatlinear_random() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let rows = 48;
        let cols = 128;
        let mut weights = Vec::with_capacity(rows * cols);
        let mut rng: u64 = 0xF00DCAFE;
        for _ in 0..(rows * cols) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            weights.push(((rng >> 33) as i32 % 1000 - 500) as f32 * 0.001);
        }
        let tensor = FloatTensor::new(weights, vec![rows, cols]);

        let mut input = Vec::with_capacity(cols);
        for _ in 0..cols {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            input.push(((rng >> 33) as i32 % 1000 - 500) as f32 * 0.001);
        }

        let cpu = FloatLinear::from_float_tensor(tensor.clone());
        let layer = GpuFloatLinear::from_float_tensor(gpu, tensor);

        let cpu_out = cpu.forward(&input);
        let gpu_out = layer.forward(&input);

        // f16 round-trip loses some precision; tolerance is generous.
        for (i, (c, g)) in cpu_out.iter().zip(&gpu_out).enumerate() {
            assert!((c - g).abs() < 1e-2, "row {i}: cpu={c} gpu={g}");
        }
    }

    #[test]
    fn weights_remain_resident_across_calls() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let tensor = FloatTensor::new(vec![0.5, -0.25, 0.125, 0.0625], vec![2, 2]);
        let layer = GpuFloatLinear::from_float_tensor(gpu, tensor);
        let resident_before = layer.resident_bytes();

        for _ in 0..10 {
            let _ = layer.forward(&[1.0, 0.5]);
        }

        assert_eq!(layer.resident_bytes(), resident_before);
        assert!(resident_before > 0);
    }

    /// Real Q4_K and Q6_K tensors: the packed layer (Q4K / G8 kernels) must
    /// match the f16 layer on the same weights. Both decode the same values;
    /// the f16 path rounds each weight to f16, so they agree to f16 noise.
    /// Skips when the model file is absent.
    #[test]
    fn packed_matches_f16_on_real_tensors() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Llama-3.2-3B-Instruct-Q4_K_M.gguf");
        let Ok(gguf) = crate::gguf::GgufFile::open(path) else { return };
        for (name, want) in [("blk.0.attn_q.weight", GpuWeightFormat::Q4K), ("blk.0.attn_v.weight", GpuWeightFormat::Q6K)] {
            let info = gguf.tensor_info(name).unwrap().clone();
            let (rows, cols) = (info.shape[0], info.shape[1]);
            let raw = gguf.read_tensor_data_pub(&info).unwrap();
            let packed = crate::ops::gpu_quant::pack(info.ggml_type, &raw, rows, cols).unwrap();
            let q = GpuFloatLinear::from_packed(gpu.clone(), packed);
            assert_eq!(q.format(), want, "{name}");
            let f = GpuFloatLinear::from_float_tensor(gpu.clone(), gguf.load_float(name).unwrap());
            assert!(q.resident_bytes() * 3 < f.resident_bytes() * 2, "{name}: packed must be smaller");

            let input: Vec<f32> = (0..cols).map(|i| ((i * 7919 % 1000) as f32 - 500.0) * 0.002).collect();
            let (a, b) = (q.forward(&input), f.forward(&input));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!((x - y).abs() <= 2e-3 * scale, "{name} row {i}: packed {x} vs f16 {y}");
            }
        }
    }

    #[test]
    fn handles_rows_above_65k() {
        // Smoke test for the dispatch-split logic (Qwen vocab projections are
        // 151k rows). Use a tiny cols so the test doesn't take forever.
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let rows = 70_000;
        let cols = 2;
        let weights = vec![1.0f32; rows * cols];
        let tensor = FloatTensor::new(weights, vec![rows, cols]);

        let layer = GpuFloatLinear::from_float_tensor(gpu, tensor);
        let out = layer.forward(&[1.0, 1.0]);

        assert_eq!(out.len(), rows);
        // Each row is [1.0, 1.0] · [1.0, 1.0] = 2.0 (within f16 tolerance).
        for (i, v) in out.iter().enumerate() {
            assert!((v - 2.0).abs() < 1e-2, "row {i}: got {v}");
        }
    }

    #[test]
    fn q6k_synthetic_gpu_decode_kernels_match_cpu() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        // Odd rows (37) exercises partial 4-row-per-warp tail masks (has1/has2/has3).
        let (rows, cols) = (37usize, 512usize);
        let n_blocks = rows * (cols / 256);
        let mut raw = vec![0u8; n_blocks * 210];
        let mut s: u64 = 0xCAFE_BABE_1234_5678;
        for b in &mut raw {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        // Set modest finite f16 d scales (0.005..0.02).
        for (i, blk) in raw.chunks_exact_mut(210).enumerate() {
            let v = 0.005f32 + (i % 17) as f32 * 0.0008;
            let bits = half::f16::from_f32(v).to_bits().to_le_bytes();
            blk[208] = bits[0];
            blk[209] = bits[1];
        }

        let packed = crate::ops::gpu_quant::pack(crate::gguf::GgmlType::Q6_K, &raw, rows, cols).unwrap();
        assert_eq!(packed.format, crate::ops::gpu_quant::GpuQuantFormat::Q6K);
        let ref_w = crate::ops::dequant::dequant_q6_k(&raw, rows * cols);

        let input: Vec<f32> = (0..cols).map(|i| ((i * 7919 % 1000) as f32 - 500.0) * 0.003).collect();
        let cpu_out: Vec<f32> = (0..rows)
            .map(|r| {
                ref_w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&input)
                    .map(|(w, x)| w * x)
                    .sum::<f32>()
            })
            .collect();
        let scale = cpu_out.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);

        let layer = GpuFloatLinear::from_packed(gpu.clone(), packed);
        assert_eq!(layer.format(), GpuWeightFormat::Q6K);

        // 1. Generic Q6K_DECODE path (matvec)
        let matvec_out = layer.forward(&input);
        for (i, (g, c)) in matvec_out.iter().zip(&cpu_out).enumerate() {
            assert!((g - c).abs() <= 2e-3 * scale, "Q6K matvec row {i}: gpu={g} cpu={c}");
        }

        // 2. Subgroup-32 decode kernels (main_fout + main_pout)
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct P { rows: u32, cols: u32, n_tokens: u32, _pad: u32 }
        let in_packed = GpuDevice::pack_f16(&input);
        let in_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("q6k_test.in"),
            contents: bytemuck::cast_slice(&in_packed),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params_buf = gpu.create_params_buffer(&P { rows: rows as u32, cols: cols as u32, n_tokens: 1, _pad: 0 });
        let out_f32_bytes = (rows * 4) as u64;
        let out_f32 = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q6k_test.fout"),
            size: out_f32_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let row_pairs = (rows + 1) / 2;
        let out_p_bytes = (row_pairs * 4) as u64;
        let out_p = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q6k_test.pout"),
            size: out_p_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg_f = gpu.create_staging_buffer(out_f32_bytes);
        let stg_p = gpu.create_staging_buffer(out_p_bytes);

        let set = gpu.pipelines.matmuls(GpuWeightFormat::Q6K);
        let bg_f = gpu.make_bind_group_with(&set.matmul_pin, vec![
            layer.weight_buffer().binding(), in_buf.as_entire_binding(),
            out_f32.as_entire_binding(), params_buf.as_entire_binding(),
        ]);
        let bg_p = gpu.make_bind_group_with(&set.matmul_pin_pout, vec![
            layer.weight_buffer().binding(), in_buf.as_entire_binding(),
            out_p.as_entire_binding(), params_buf.as_entire_binding(),
        ]);
        let groups_f = if gpu.use_subgroup_32 { (rows + 15) / 16 } else { rows } as u32;
        let groups_p = if gpu.use_subgroup_32 { (row_pairs + 7) / 8 } else { row_pairs } as u32;

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&set.matmul_pin);
            pass.set_bind_group(0, &bg_f, &[]);
            pass.dispatch_workgroups(groups_f, 1, 1);
            pass.set_pipeline(&set.matmul_pin_pout);
            pass.set_bind_group(0, &bg_p, &[]);
            pass.dispatch_workgroups(groups_p, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_f32, 0, &stg_f, 0, out_f32_bytes);
        enc.copy_buffer_to_buffer(&out_p, 0, &stg_p, 0, out_p_bytes);
        gpu.queue.submit(Some(enc.finish()));

        let read_u32s = |stg: &wgpu::Buffer| -> Vec<u32> {
            let sl = stg.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).ok(); });
            gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            rx.recv().unwrap().unwrap();
            let v = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
            stg.unmap();
            v
        };
        let fout_u32 = read_u32s(&stg_f);
        let fout: Vec<f32> = fout_u32.iter().map(|&u| f32::from_bits(u)).collect();
        let pout_u32 = read_u32s(&stg_p);
        let pout: Vec<f32> = pout_u32
            .iter()
            .flat_map(|&u| [
                half::f16::from_bits((u & 0xFFFF) as u16).to_f32(),
                half::f16::from_bits((u >> 16) as u16).to_f32(),
            ])
            .take(rows)
            .collect();

        for i in 0..rows {
            assert!((fout[i] - cpu_out[i]).abs() <= 5e-3 * scale, "Q6K main_fout row {i}: gpu={} cpu={}", fout[i], cpu_out[i]);
            assert!((pout[i] - cpu_out[i]).abs() <= 1e-2 * scale, "Q6K main_pout row {i}: gpu={} cpu={}", pout[i], cpu_out[i]);
        }
    }
}
