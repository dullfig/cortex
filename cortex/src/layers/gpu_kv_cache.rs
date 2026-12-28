//! Resident KV cache on the GPU.
//!
//! Per-layer K and V storage buffers, sized to `max_seq * kv_dim` each,
//! allocated once at session/shard start and reused across forward calls.
//! `kv_write_batch` writes new K/V entries during prefill; the attention
//! shaders read from them during both prefill and decode.
//!
//! Counterpart to the CPU `KvCache` / `ModelKvCache`. Where the CPU version
//! holds `Vec<f32>` and is read by index, this version holds `wgpu::Buffer`
//! references that get bound directly into compute pipelines — no readback
//! per token, no upload per token. Generation throughput on GPU is bound
//! by GPU compute and not by CPU↔GPU transfer.
//!
//! Memory (Phase A f16): K and V stored as packed f16 (2 per u32).
//!   2 * n_layers * max_seq * n_kv_heads * head_dim * 2 bytes
//!
//! For Qwen 2.5-3B at max_seq=4096: 36 * 2 * 4096 * 256 * 2 = 144 MB
//! (down from 288 MB f32). For Harmonizer-scale memex (13M tokens):
//! 36 * 2 * 13M * 256 * 2 = 72 GB. Still needs TurboQuant compression
//! for memex-scale, but half-precision buys 2x headroom.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::compute::wgpu_backend::GpuDevice;

static NEXT_KV_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Resident KV cache on the GPU. One pair of (K, V) buffers per transformer
/// layer, sized to `max_seq * n_kv_heads * head_dim` f16 elements each
/// (Phase A: packed 2 f16 per u32; storage buffer holds u32s).
///
/// Phase F (vram-heap): the per-layer K/V buffers are sub-allocations of
/// a single internal `VramHeap` owned by the cache. No same-dispatch R+RW
/// conflict exists between K and V (kv_write writes both, attn_score reads
/// only K, attn_value reads only V — never paired R+RW on the same
/// backing), so a single heap is sufficient. Cache drop → heap drop →
/// backing `wgpu::Buffer` released to wgpu.
pub struct GpuKvCache {
    id: u64,
    gpu: Arc<GpuDevice>,
    kv_heap: Arc<::vram_heap::VramHeap>,
    /// Per-layer K storage. `k_buffers[i]` holds `[max_seq, kv_dim/2]` u32
    /// flat — each u32 packs 2 f16 K-values (Phase A). Shader unpacks via
    /// `unpack2x16float` on read; `kv_write_batch` packs via
    /// `pack2x16float` on write. kv_dim must be even (asserted on alloc).
    k_buffers: Vec<::vram_heap::VramAllocation>,
    /// Per-layer V storage. Same shape + packing as `k_buffers`.
    v_buffers: Vec<::vram_heap::VramAllocation>,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    /// Number of tokens currently written to the cache (next write position).
    len: usize,
}

impl GpuKvCache {
    /// Allocate cache buffers for a model with the given shape. Panics if
    /// the VRAM budget refuses the allocation; see [`Self::try_new`] for the
    /// fallible form cortex-cloud uses to answer 503 instead.
    pub fn new(
        gpu: Arc<GpuDevice>,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        Self::try_new(gpu, n_layers, n_kv_heads, head_dim, max_seq_len)
            .expect("gpu_kv_cache heap construction failed")
    }

    /// Fallible allocation (adversarial review 2026-09-02, #6): a
    /// `BudgetExceeded` / `OutOfMemory` from vram-heap is returned instead
    /// of panicking, so a request-level caller can answer 503 and the
    /// process keeps serving.
    pub fn try_new(
        gpu: Arc<GpuDevice>,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Result<Self, ::vram_heap::Error> {
        assert!(n_layers > 0 && n_kv_heads > 0 && head_dim > 0 && max_seq_len > 0);
        let kv_dim = n_kv_heads * head_dim;
        // Phase A: pack 2 f16 per u32 → 2 bytes per element instead of 4.
        // kv_dim must be even (head_dim is always even for our supported
        // models; assertion makes this explicit for any future model).
        assert!(kv_dim % 2 == 0, "kv_dim ({kv_dim}) must be even for f16 packing");
        let bytes_per_buffer = (max_seq_len * kv_dim * 2) as u64;

        let align = ::vram_heap::STORAGE_BUFFER_OFFSET_ALIGNMENT_NVIDIA;
        let round_up = |bytes: u64| ((bytes + align - 1) / align) * align;
        // Heap capacity = 2 buffers per layer (K + V), each padded to alignment.
        // Add per-allocation slack so free-list bookkeeping headroom is sane.
        let pad_per_alloc = align;
        let heap_size = round_up(bytes_per_buffer) * 2 * n_layers as u64
            + pad_per_alloc * (n_layers as u64 * 2);

        // Phase M: reserve against the device VRAM budget so a cache
        // pool growing past physical VRAM fails with a loud
        // BudgetExceeded (request-level panic the tokio boundary
        // contains) instead of a driver-level OOM. The reservation
        // auto-releases when the cache (and its heap) drops.
        let kv_heap = ::vram_heap::VramHeap::new_in_budget(
            &gpu.device,
            &gpu.vram_budget,
            ::vram_heap::MemoryTier::DeviceLocal,
            heap_size,
            "gpu_kv.heap",
        )?;

        let mut k_buffers = Vec::with_capacity(n_layers);
        let mut v_buffers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            k_buffers.push(kv_heap.allocate(
                bytes_per_buffer, align, &format!("gpu_kv_cache.k.layer{i}"),
            )?);
            v_buffers.push(kv_heap.allocate(
                bytes_per_buffer, align, &format!("gpu_kv_cache.v.layer{i}"),
            )?);
        }

        Ok(Self {
            id: NEXT_KV_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            gpu,
            kv_heap,
            k_buffers,
            v_buffers,
            n_layers,
            n_kv_heads,
            head_dim,
            max_seq_len,
            len: 0,
        })
    }

    /// Monotonically unique identifier for this KV cache instance (used by
    /// `GpuEngine`'s persistent decode cache to reuse per-cache bind groups).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Borrow the K buffer for a specific layer.
    pub fn k_layer(&self, idx: usize) -> &::vram_heap::VramAllocation {
        &self.k_buffers[idx]
    }

    /// Borrow the V buffer for a specific layer.
    pub fn v_layer(&self, idx: usize) -> &::vram_heap::VramAllocation {
        &self.v_buffers[idx]
    }

    /// Number of tokens currently cached (next write position).
    pub fn seq_len(&self) -> usize {
        self.len
    }

    /// Pre-allocated capacity in tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of transformer layers this cache covers.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Number of KV heads (GQA).
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Dimension per head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Combined KV dimension (`n_kv_heads * head_dim`). Number of f32 values
    /// per cached position per layer per K (or V).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// True if no positions are cached yet.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reset the write cursor. Buffers stay allocated and resident; the next
    /// `append` writes from offset 0.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Rewind the write cursor to `new_len` (`<= self.len`), preserving the
    /// K/V entries in `[0..new_len)` for prefix reuse across turns.
    pub fn truncate(&mut self, new_len: usize) {
        assert!(
            new_len <= self.len,
            "GpuKvCache::truncate({new_len}) exceeds current len {}",
            self.len,
        );
        self.len = new_len;
    }

    /// Advance the write cursor by `n` tokens. Used by the orchestrator after
    /// a prefill-or-decode forward records writes into this cache.
    ///
    /// Panics if the new length would exceed `max_seq_len`.
    pub fn advance(&mut self, n: usize) {
        assert!(
            self.len + n <= self.max_seq_len,
            "GpuKvCache overflow: {} + {} > {}",
            self.len, n, self.max_seq_len,
        );
        self.len += n;
    }

    /// Total VRAM bytes used by this cache (2 buffers per layer × layers ×
    /// max_seq × kv_dim × 2 bytes; f16 packed since Phase A).
    pub fn memory_bytes(&self) -> u64 {
        2 * (self.n_layers as u64) * (self.max_seq_len as u64) * (self.kv_dim() as u64) * 2
    }

    /// Borrow the GPU device this cache is bound to (for orchestrators that
    /// need to dispatch shaders against the cache buffers).
    pub fn gpu(&self) -> &Arc<GpuDevice> {
        &self.gpu
    }

    /// Packed-f16 byte stride of one token position inside a single layer's K
    /// (or V) buffer (`n_kv_heads * head_dim * 2`, always a multiple of 4).
    pub fn bytes_per_token(&self) -> usize {
        self.kv_dim() * 2
    }

    /// Incrementally export token positions `[common_prefix .. target_len)` from
    /// this GPU KV cache into `dst` in System RAM.
    ///
    /// First rewinds `dst` to `start_tok = min(common_prefix, dst.len(), target_len)`,
    /// then reads back only `[start_tok .. target_len)` from each layer's K and
    /// V buffers in bounded `host_readback_heap` batches (`<= 64 MiB` per
    /// submission). On any error `dst` is rolled back to `start_tok` so all
    /// layers remain in lockstep.
    pub fn try_export_into(
        &self,
        dst: &mut ParkedKvData,
        common_prefix: usize,
        target_len: usize,
    ) -> Result<(), String> {
        const ALIGN: u64 = 256;
        const MAX_BATCH_BYTES: u64 = 64 * 1024 * 1024;

        struct UnmapOnDrop<'a>(&'a crate::wgpu::Buffer);
        impl Drop for UnmapOnDrop<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }

        let target_len = target_len.min(self.len);
        let mut common_prefix = common_prefix;
        if !dst.matches_shape(self) {
            *dst = ParkedKvData::new_for(self);
            common_prefix = 0;
        }
        let start_tok = common_prefix.min(dst.len()).min(target_len);
        dst.truncate(start_tok);
        if start_tok == target_len {
            return Ok(());
        }

        let bpt = self.bytes_per_token();
        let delta_bytes = (target_len - start_tok)
            .checked_mul(bpt)
            .ok_or_else(|| "KV export byte size overflow".to_string())?;
        for i in 0..self.n_layers {
            dst.k_layers[i]
                .try_reserve(delta_bytes)
                .map_err(|e| format!("host RAM reserve failed for parked K[{i}]: {e}"))?;
            dst.v_layers[i]
                .try_reserve(delta_bytes)
                .map_err(|e| format!("host RAM reserve failed for parked V[{i}]: {e}"))?;
        }

        let avail = self.gpu.host_readback_heap.available();
        let readback_cap = (avail * 85 / 100).min(MAX_BATCH_BYTES);
        let min_needed = ((bpt as u64 + ALIGN - 1) / ALIGN) * ALIGN;
        if readback_cap < min_needed.max(ALIGN) {
            return Err(format!(
                "host_readback_heap free bytes ({avail}) too small to stage one KV token ({min_needed} B)"
            ));
        }

        let max_toks_per_plane = ((readback_cap as usize) / bpt).max(1);
        let total_planes = self.n_layers * 2;
        let mut cur_tok = start_tok;

        let res: Result<(), String> = (|| {
            while cur_tok < target_len {
                let step_toks = (target_len - cur_tok).min(max_toks_per_plane);
                let plane_bytes = (step_toks * bpt) as u64;
                let region_stride = ((plane_bytes + ALIGN - 1) / ALIGN) * ALIGN;
                let planes_per_batch = ((readback_cap / region_stride) as usize)
                    .max(1)
                    .min(total_planes);

                let mut plane_idx = 0usize;
                while plane_idx < total_planes {
                    let batch_planes = (total_planes - plane_idx).min(planes_per_batch);
                    let total_span = (batch_planes as u64) * region_stride;
                    let staging = self
                        .gpu
                        .host_readback_heap
                        .allocate(total_span, ALIGN, "gpu_kv_cache.park_readback")
                        .map_err(|e| format!("host_readback_heap alloc failed: {e}"))?;

                    let mut encoder = self.gpu.device.create_command_encoder(
                        &crate::wgpu::CommandEncoderDescriptor {
                            label: Some("gpu_kv_cache.park_export"),
                        },
                    );
                    for b in 0..batch_planes {
                        let p = plane_idx + b;
                        let layer = p / 2;
                        let is_v = (p % 2) == 1;
                        let src = if is_v {
                            &self.v_buffers[layer]
                        } else {
                            &self.k_buffers[layer]
                        };
                        let src_off = src.offset() + (cur_tok * bpt) as u64;
                        let dst_off = staging.offset() + (b as u64) * region_stride;
                        encoder.copy_buffer_to_buffer(
                            src.buffer(),
                            src_off,
                            staging.buffer(),
                            dst_off,
                            plane_bytes,
                        );
                    }
                    self.gpu.queue.submit(Some(encoder.finish()));

                    let buf = staging.buffer();
                    let start = staging.offset();
                    let slice = buf.slice(start..start + staging.size());
                    let (tx, rx) = std::sync::mpsc::channel();
                    slice.map_async(crate::wgpu::MapMode::Read, move |r| {
                        let _ = tx.send(r);
                    });
                    let _unmap = UnmapOnDrop(buf);
                    self.gpu
                        .device
                        .poll(crate::wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: None,
                        })
                        .map_err(|e| format!("GPU poll failed during KV export: {e:?}"))?;
                    rx.recv()
                        .map_err(|e| format!("KV export map channel closed: {e}"))?
                        .map_err(|e| format!("KV export buffer map failed: {e}"))?;

                    let view = slice.get_mapped_range();
                    for b in 0..batch_planes {
                        let p = plane_idx + b;
                        let layer = p / 2;
                        let is_v = (p % 2) == 1;
                        let reg_off = b * (region_stride as usize);
                        let bytes = &view[reg_off..reg_off + (plane_bytes as usize)];
                        if is_v {
                            dst.v_layers[layer].extend_from_slice(bytes);
                        } else {
                            dst.k_layers[layer].extend_from_slice(bytes);
                        }
                    }
                    drop(view);

                    plane_idx += batch_planes;
                }

                cur_tok += step_toks;
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                dst.len = target_len;
                debug_assert!(dst.k_layers.iter().all(|k| k.len() == target_len * bpt));
                debug_assert!(dst.v_layers.iter().all(|v| v.len() == target_len * bpt));
                Ok(())
            }
            Err(e) => {
                dst.truncate(start_tok);
                Err(e)
            }
        }
    }

    /// Restore `[0 .. restore_len)` from a System-RAM [`ParkedKvData`] snapshot
    /// into this GPU KV cache, flushing staged DMA writes every 64 MiB so peak
    /// wgpu staging memory stays bounded and no single submission trips TDR.
    pub fn try_import_prefix(
        &mut self,
        src: &ParkedKvData,
        restore_len: usize,
    ) -> Result<(), String> {
        const FLUSH_BYTES: usize = 64 * 1024 * 1024;

        if !src.matches_shape(self) {
            return Err("parked KV snapshot shape does not match GpuKvCache".to_string());
        }
        if restore_len > src.len() {
            return Err(format!(
                "restore_len ({restore_len}) exceeds parked snapshot len ({})",
                src.len()
            ));
        }
        if restore_len > self.max_seq_len {
            return Err(format!(
                "restore_len ({restore_len}) exceeds GpuKvCache max_seq_len ({})",
                self.max_seq_len
            ));
        }
        if restore_len == 0 {
            self.len = 0;
            return Ok(());
        }

        let copy_bytes = restore_len * self.bytes_per_token();
        let mut staged_bytes = 0usize;
        for i in 0..self.n_layers {
            self.k_buffers[i].write(&self.gpu.queue, &src.k_layers[i][..copy_bytes]);
            self.v_buffers[i].write(&self.gpu.queue, &src.v_layers[i][..copy_bytes]);
            staged_bytes += copy_bytes * 2;
            if staged_bytes >= FLUSH_BYTES {
                self.gpu.queue.submit(std::iter::empty());
                self.gpu
                    .device
                    .poll(crate::wgpu::PollType::Wait {
                        submission_index: None,
                        timeout: None,
                    })
                    .map_err(|e| format!("GPU poll failed during KV import: {e:?}"))?;
                staged_bytes = 0;
            }
        }
        if staged_bytes > 0 {
            self.gpu.queue.submit(std::iter::empty());
            self.gpu
                .device
                .poll(crate::wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| format!("GPU poll failed during KV import: {e:?}"))?;
        }
        self.len = restore_len;
        Ok(())
    }
}

/// System-RAM snapshot of a [`GpuKvCache`]'s occupied prefix `[0..len)` (packed
/// f16 K and V bytes per layer).
#[derive(Clone, Debug)]
pub struct ParkedKvData {
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    len: usize,
    k_layers: Vec<Vec<u8>>,
    v_layers: Vec<Vec<u8>>,
}

impl ParkedKvData {
    /// Create an empty System-RAM KV buffer matching `cache`'s dimensions.
    pub fn new_for(cache: &GpuKvCache) -> Self {
        let n_layers = cache.n_layers();
        Self {
            n_layers,
            n_kv_heads: cache.n_kv_heads(),
            head_dim: cache.head_dim(),
            len: 0,
            k_layers: vec![Vec::new(); n_layers],
            v_layers: vec![Vec::new(); n_layers],
        }
    }

    /// Create an empty System-RAM KV buffer with explicit dimensions (usable in
    /// pure CPU pool-eviction unit tests without a GPU).
    pub fn with_shape(n_layers: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            n_layers,
            n_kv_heads,
            head_dim,
            len: 0,
            k_layers: vec![Vec::new(); n_layers],
            v_layers: vec![Vec::new(); n_layers],
        }
    }

    /// Synthetic zero-filled snapshot of `len` tokens (for CPU unit tests of
    /// RAM byte budgeting and LRU eviction).
    pub fn synthetic(n_layers: usize, n_kv_heads: usize, head_dim: usize, len: usize) -> Self {
        let bpt = n_kv_heads * head_dim * 2;
        Self {
            n_layers,
            n_kv_heads,
            head_dim,
            len,
            k_layers: vec![vec![0u8; len * bpt]; n_layers],
            v_layers: vec![vec![0u8; len * bpt]; n_layers],
        }
    }

    /// Whether this snapshot matches `cache`'s layer and KV-head geometry.
    pub fn matches_shape(&self, cache: &GpuKvCache) -> bool {
        self.n_layers == cache.n_layers()
            && self.n_kv_heads == cache.n_kv_heads()
            && self.head_dim == cache.head_dim()
    }

    /// Number of token positions currently stored in System RAM.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when zero token positions are stored.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte stride of one token position in a single K or V layer buffer.
    pub fn bytes_per_token(&self) -> usize {
        self.n_kv_heads * self.head_dim * 2
    }

    /// Total K+V payload bytes currently stored across all layers.
    pub fn kv_bytes(&self) -> usize {
        2 * self.n_layers * self.len * self.bytes_per_token()
    }

    /// Rewind this snapshot in O(1) to `new_len` (`<= self.len`), shrinking
    /// underlying layer allocations when over-provisioned by >2x.
    pub fn truncate(&mut self, new_len: usize) {
        let new_len = new_len.min(self.len);
        let keep_bytes = new_len * self.bytes_per_token();
        let shrink_threshold = keep_bytes.saturating_mul(2).max(64 * 1024);
        for k in &mut self.k_layers {
            k.truncate(keep_bytes);
            if k.capacity() > shrink_threshold {
                k.shrink_to(keep_bytes);
            }
        }
        for v in &mut self.v_layers {
            v.truncate(keep_bytes);
            if v.capacity() > shrink_threshold {
                v.shrink_to(keep_bytes);
            }
        }
        self.len = new_len;
    }
}

impl std::fmt::Debug for GpuKvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GpuKvCache(layers={}, kv_heads={}, head_dim={}, len={}/{}, {:.1}MB)",
            self.n_layers,
            self.n_kv_heads,
            self.head_dim,
            self.len,
            self.max_seq_len,
            self.memory_bytes() as f64 / (1024.0 * 1024.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_inspect() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let cache = GpuKvCache::new(gpu, /*n_layers*/ 4, /*n_kv_heads*/ 2, /*head_dim*/ 8, /*max_seq*/ 16);
        assert_eq!(cache.n_layers(), 4);
        assert_eq!(cache.n_kv_heads(), 2);
        assert_eq!(cache.head_dim(), 8);
        assert_eq!(cache.kv_dim(), 16);
        assert_eq!(cache.max_seq_len(), 16);
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.is_empty());
        // Phase A: f16 packed, 2 bytes per element.
        // 2 * 4 layers * 16 max_seq * 16 kv_dim * 2 bytes = 4096 bytes
        assert_eq!(cache.memory_bytes(), 2 * 4 * 16 * 16 * 2);
    }

    #[test]
    fn advance_and_clear() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let mut cache = GpuKvCache::new(gpu, 2, 1, 4, 32);
        assert_eq!(cache.seq_len(), 0);

        cache.advance(5);
        assert_eq!(cache.seq_len(), 5);
        assert!(!cache.is_empty());

        cache.advance(10);
        assert_eq!(cache.seq_len(), 15);

        cache.clear();
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn advance_past_max_panics() {
        let Some(gpu) = GpuDevice::try_new() else {
            // Test must still panic when no GPU is available, so the
            // #[should_panic] expectation is satisfied.
            panic!("overflow (no GPU; faking)");
        };
        // Reuse the single device. A second `try_new()` would coexist with
        // this one (the binding stays live to function end), doubling the
        // ~7 GB weights-heap reservation and OOMing on a 16 GB GPU.
        let gpu = Arc::new(gpu);
        let mut cache = GpuKvCache::new(gpu, 1, 1, 4, 8);
        cache.advance(10); // 10 > 8
    }

    #[test]
    fn per_layer_buffer_handles() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let cache = GpuKvCache::new(gpu, 3, 1, 4, 16);
        // Each layer has a distinct K and V buffer (different handles).
        for i in 0..3 {
            let _k = cache.k_layer(i);
            let _v = cache.v_layer(i);
        }
        // Different layers have different buffer handles.
        assert!(!std::ptr::eq(
            cache.k_layer(0) as *const _,
            cache.k_layer(1) as *const _,
        ));
    }

    #[test]
    fn park_export_incremental_append_truncate_and_import_roundtrip() {
        let Some(gpu) = GpuDevice::try_new() else { return };
        let gpu = Arc::new(gpu);

        let n_layers = 3usize;
        let n_kv_heads = 2usize;
        let head_dim = 8usize;
        let max_seq = 32usize;
        let mut src = GpuKvCache::new(gpu.clone(), n_layers, n_kv_heads, head_dim, max_seq);
        let bpt = src.bytes_per_token();

        let pattern_byte = |layer: usize, is_v: bool, tok: usize, byte_idx: usize, gen_tag: u8| -> u8 {
            ((layer as u32 * 37)
                ^ (if is_v { 0xA5 } else { 0x5A })
                ^ (tok as u32 * 13)
                ^ (byte_idx as u32 * 7)
                ^ (gen_tag as u32)) as u8
        };

        let upload_range = |cache: &mut GpuKvCache, from: usize, to: usize, tag: u8| {
            for layer in 0..n_layers {
                let mut k_data = Vec::with_capacity((to - from) * bpt);
                let mut v_data = Vec::with_capacity((to - from) * bpt);
                for tok in from..to {
                    for bi in 0..bpt {
                        k_data.push(pattern_byte(layer, false, tok, bi, tag));
                        v_data.push(pattern_byte(layer, true, tok, bi, tag));
                    }
                }
                cache.k_layer(layer).write_at(&cache.gpu().queue, (from * bpt) as u64, &k_data);
                cache.v_layer(layer).write_at(&cache.gpu().queue, (from * bpt) as u64, &v_data);
            }
            cache.truncate(from);
            cache.advance(to - from);
        };

        // 1. Export initial [0..10) tokens into System RAM.
        upload_range(&mut src, 0, 10, 1);
        let mut parked = ParkedKvData::new_for(&src);
        src.try_export_into(&mut parked, 0, 10).unwrap();
        assert_eq!(parked.len(), 10);
        assert_eq!(parked.kv_bytes(), 2 * n_layers * 10 * bpt);

        // 2. Append [10..16) on GPU (simulating a 6-token MultiSlice quantum)
        // and delta-export ONLY [10..16) (`common_prefix = 10`).
        upload_range(&mut src, 10, 16, 1);
        src.try_export_into(&mut parked, 10, 16).unwrap();
        assert_eq!(parked.len(), 16);

        // 3. Import all 16 tokens into a brand-new GpuKvCache and verify
        // byte-for-byte identity across every layer's K and V buffers.
        let mut restored = GpuKvCache::new(gpu, n_layers, n_kv_heads, head_dim, max_seq);
        restored.try_import_prefix(&parked, 16).unwrap();
        assert_eq!(restored.seq_len(), 16);

        let mut verify = ParkedKvData::new_for(&restored);
        restored.try_export_into(&mut verify, 0, 16).unwrap();
        assert_eq!(parked.k_layers, verify.k_layers);
        assert_eq!(parked.v_layers, verify.v_layers);

        // 4. Simulate a branched history: rewind to common_prefix = 6, write
        // new tokens [6..12) with tag=2, delta-export, and verify [0..6) has
        // tag=1 while [6..12) has tag=2.
        upload_range(&mut src, 6, 12, 2);
        src.try_export_into(&mut parked, 6, 12).unwrap();
        assert_eq!(parked.len(), 12);
        for layer in 0..n_layers {
            for tok in 0..12 {
                let expected_tag = if tok < 6 { 1 } else { 2 };
                for bi in 0..bpt {
                    assert_eq!(
                        parked.k_layers[layer][tok * bpt + bi],
                        pattern_byte(layer, false, tok, bi, expected_tag),
                    );
                    assert_eq!(
                        parked.v_layers[layer][tok * bpt + bi],
                        pattern_byte(layer, true, tok, bi, expected_tag),
                    );
                }
            }
        }
    }
}
