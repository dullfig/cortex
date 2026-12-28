//! Fast non-serving GPU + GGUF capability probe (`cortex-server --probe-json`).
//!
//! Designed for local UIs (`uni-graph` File -> Model Providers...) and
//! supervisors (`MultiSlice`) that want to display detected GPUs, usable VRAM,
//! and per-model fit (`green` / `amber` / `red`) in <100 ms without starting an
//! HTTP server, compiling WGSL pipelines, or loading multi-GB weight tensors.

use std::path::{Path, PathBuf};

use serde::Serialize;

use cortex::compute::wgpu_backend::{
    derive_transient_lane_mbs, usable_auto_vram_bytes, weights_heap_mb,
    DEFAULT_WINDOWS_OS_RESERVE_MB,
};
use cortex::device_probe::{self, Backend, DeviceProfile, DeviceType};
use cortex::{GgufError, GgufFile};

use crate::api::{CORTEX_API_VERSION, SUPPORTED_ARCHITECTURES};

const MB: u64 = 1024 * 1024;
const KV_ALIGN: u64 = 256;

#[derive(Debug, Serialize)]
pub(crate) struct ProbeReport {
    pub(crate) schema_version: u32,
    pub(crate) engine: &'static str,
    pub(crate) version: &'static str,
    pub(crate) os: &'static str,
    pub(crate) os_vram_reserve_mb: u64,
    pub(crate) selected_gpu_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) probe_error: Option<String>,
    pub(crate) gpus: Vec<GpuProbeEntry>,
    pub(crate) models: Vec<ModelProbeEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuProbeEntry {
    pub(crate) index: usize,
    pub(crate) name: String,
    pub(crate) backend: String,
    pub(crate) device_type: String,
    pub(crate) is_discrete: bool,
    pub(crate) is_software_fallback: bool,
    pub(crate) supports_shader_f16: bool,
    pub(crate) max_storage_binding_mb: u64,
    pub(crate) vram_total_bytes: Option<u64>,
    pub(crate) vram_total_mb: Option<u64>,
    pub(crate) vram_driver_budget_bytes: u64,
    pub(crate) vram_driver_budget_mb: u64,
    pub(crate) vram_usable_bytes: u64,
    pub(crate) vram_usable_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ModelProbeEntry {
    pub(crate) file_name: String,
    pub(crate) path: String,
    pub(crate) file_size_bytes: u64,
    pub(crate) file_size_mb: u64,
    pub(crate) supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) unsupported_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) model_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_layers: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_heads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_kv_heads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) head_dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) trained_context_length: Option<u32>,
    pub(crate) gpu_weight_bytes: u64,
    pub(crate) weights_heap_mb: u64,
    pub(crate) scratch_mb: u64,
    pub(crate) kv_bytes_per_token: u64,
    pub(crate) kv_mb_at_4096: u64,
    pub(crate) kv_mb_at_8192: u64,
    pub(crate) max_context_1_slot: usize,
    pub(crate) max_context_4_slots: usize,
    pub(crate) recommended_context: usize,
    /// `"green"` (>= 16K 1-slot context), `"amber"` (2K..16K tight fit), or
    /// `"red"` (unsupported, no GPU, or < 2K context fits).
    pub(crate) fit: &'static str,
    pub(crate) fit_reason: String,
}

fn default_os_reserve_mb() -> u64 {
    if cfg!(target_os = "windows") {
        DEFAULT_WINDOWS_OS_RESERVE_MB
    } else {
        0
    }
}

fn explicit_os_reserve_mb() -> Option<u64> {
    std::env::var("CORTEX_VRAM_OS_RESERVE_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
}

fn effective_usable_bytes(
    profile: &DeviceProfile,
    default_reserve_mb: u64,
    explicit_reserve_mb: Option<u64>,
) -> (u64, u64) {
    let driver_budget_bytes = profile.vram_budget_or(8192 * MB);
    if let Some(explicit_mb) = std::env::var("CORTEX_VRAM_TOTAL_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        return (driver_budget_bytes, explicit_mb.saturating_mul(MB));
    }
    let usable = usable_auto_vram_bytes(
        profile.vram_total_bytes,
        driver_budget_bytes,
        default_reserve_mb,
        explicit_reserve_mb,
    );
    (driver_budget_bytes, usable)
}

/// Pick the primary non-software GPU adapter matching `device-probe`'s
/// bandwidth-bound preference (discrete GPU first, then largest VRAM, preferring
/// Vulkan when tied).
pub(crate) fn choose_primary_gpu(profiles: &[DeviceProfile]) -> Option<usize> {
    profiles
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_software_fallback && p.device_type != DeviceType::Cpu)
        .max_by_key(|(_, p)| {
            (
                p.device_type == DeviceType::DiscreteGpu,
                p.vram_total_bytes.unwrap_or(0),
                p.backend == Backend::Vulkan,
            )
        })
        .map(|(idx, _)| idx)
}

/// Exact maximum `max_seq_len` that fits `n_slots` `GpuKvCache` instances inside
/// `kv_budget_bytes` (matching `GpuKvCache::try_new`'s 256-byte aligned heap
/// layout), capped by `trained_ctx`.
pub(crate) fn max_kv_context_for_slots(
    kv_budget_bytes: u64,
    n_slots: usize,
    n_layers: u32,
    n_kv_heads: u32,
    head_dim: u32,
    trained_ctx: u32,
) -> usize {
    if n_slots == 0 || n_layers == 0 || n_kv_heads == 0 || head_dim == 0 {
        return 0;
    }
    let per_slot_budget = kv_budget_bytes / (n_slots as u64);
    let planes = (n_layers as u64) * 2;
    let pad_overhead = KV_ALIGN * planes;
    if per_slot_budget <= pad_overhead {
        return 0;
    }
    let per_plane_aligned = ((per_slot_budget - pad_overhead) / planes / KV_ALIGN) * KV_ALIGN;
    let bpt = (n_kv_heads as u64) * (head_dim as u64) * 2;
    if bpt == 0 {
        return 0;
    }
    let raw_tokens = (per_plane_aligned / bpt).min(trained_ctx as u64) as usize;
    if raw_tokens >= 512 {
        (raw_tokens / 256) * 256
    } else {
        raw_tokens
    }
}

/// Pick a clean standard context window (`2048`..=`32768`) within `max_ctx_1_slot`.
pub(crate) fn recommend_context(max_ctx_1_slot: usize) -> usize {
    for &tier in &[32768usize, 16384, 8192, 4096, 2048] {
        if max_ctx_1_slot >= tier {
            return tier;
        }
    }
    0
}

/// Classify a model's fit (`"green"`, `"amber"`, `"red"`) given its validation
/// state and 1-slot maximum context tokens.
pub(crate) fn classify_model_fit(
    has_gpu: bool,
    supported: bool,
    unsupported_reason: Option<&str>,
    usable_mb: u64,
    weights_mb: u64,
    scratch_mb: u64,
    max_ctx_1_slot: usize,
) -> (&'static str, String) {
    if !supported {
        return (
            "red",
            unsupported_reason
                .unwrap_or("Unsupported GGUF model configuration")
                .to_string(),
        );
    }
    if !has_gpu {
        return (
            "red",
            "No discrete or hardware GPU adapter detected".to_string(),
        );
    }
    let base_mb = weights_mb.saturating_add(scratch_mb);
    if base_mb >= usable_mb || max_ctx_1_slot < 2048 {
        return (
            "red",
            format!(
                "Needs at least {} MiB for weights + scratch (+ KV cache), exceeding {} MiB usable VRAM",
                base_mb, usable_mb
            ),
        );
    }
    if max_ctx_1_slot < 16384 {
        (
            "amber",
            format!(
                "Tight fit in {} MiB usable VRAM ({} MiB weights): up to {} context tokens with 1 active VRAM slot + host RAM parking",
                usable_mb, weights_mb, max_ctx_1_slot
            ),
        )
    } else {
        (
            "green",
            format!(
                "Fits comfortably in {} MiB usable VRAM ({} MiB weights): up to {}+ context tokens",
                usable_mb, weights_mb, max_ctx_1_slot
            ),
        )
    }
}

fn dominant_weight_quantization(gguf: &GgufFile) -> Option<String> {
    use std::collections::HashMap;
    let mut counts: HashMap<u32, (cortex::GgmlType, u64)> = HashMap::new();
    for (name, info) in gguf.tensors() {
        if name.starts_with("blk.") && info.shape.len() == 2 {
            let entry = counts
                .entry(info.ggml_type as u32)
                .or_insert((info.ggml_type, 0));
            entry.1 += info.n_elements;
        }
    }
    counts
        .into_values()
        .max_by_key(|&(_, elems)| elems)
        .map(|(ty, _)| format!("{ty:?}"))
}

fn probe_one_gguf(path: &Path, has_gpu: bool, usable_bytes: u64) -> ModelProbeEntry {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned());
    let path_str = path.to_string_lossy().into_owned();
    let file_size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let file_size_mb = file_size_bytes.div_ceil(MB);
    let usable_mb = usable_bytes / MB;

    let fail_entry = |reason: String| -> ModelProbeEntry {
        ModelProbeEntry {
            file_name: file_name.clone(),
            path: path_str.clone(),
            file_size_bytes,
            file_size_mb,
            supported: false,
            unsupported_reason: Some(reason.clone()),
            architecture: None,
            quantization: None,
            model_name: None,
            n_layers: None,
            n_heads: None,
            n_kv_heads: None,
            head_dim: None,
            trained_context_length: None,
            gpu_weight_bytes: 0,
            weights_heap_mb: 0,
            scratch_mb: 0,
            kv_bytes_per_token: 0,
            kv_mb_at_4096: 0,
            kv_mb_at_8192: 0,
            max_context_1_slot: 0,
            max_context_4_slots: 0,
            recommended_context: 0,
            fit: "red",
            fit_reason: reason,
        }
    };

    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(GgufError::UnsupportedTensorType(code @ (34..=36))) => {
            return fail_entry(format!(
                "1.58-bit ternary quantization (ggml type {code}) is served by ternary-rs, not float cortex"
            ));
        }
        Err(e) => return fail_entry(format!("Invalid or unsupported GGUF header: {e}")),
    };
    let config = match gguf.model_config() {
        Ok(c) => c,
        Err(e) => return fail_entry(format!("Unsupported GGUF metadata: {e}")),
    };

    let arch = gguf
        .get_metadata("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_string();
    let quantization = dominant_weight_quantization(&gguf);

    let mut unsupported_reason: Option<String> = None;
    if arch == "bitnet"
        || gguf.tensor_info("blk.0.attn_sub_norm.weight").is_some()
        || gguf.tensor_info("blk.0.ffn_sub_norm.weight").is_some()
    {
        unsupported_reason = Some(
            "1.58-bit BitNet/SubLN architecture is served by ternary-rs, not float cortex"
                .to_string(),
        );
    } else if config.expert_count.is_some_and(|n| n > 0) {
        unsupported_reason = Some(
            "MoE models (expert_count > 0) are not yet supported on GpuEngine".to_string(),
        );
    } else if !SUPPORTED_ARCHITECTURES.contains(&arch.as_str()) {
        unsupported_reason = Some(format!(
            "Unsupported GGUF architecture '{arch}'"
        ));
    } else if let Err(e) = config.validate() {
        unsupported_reason = Some(e.to_string());
    } else if let Err(e) = cortex::loader::rope_layout_for(&arch) {
        unsupported_reason = Some(e.to_string());
    } else if !matches!(config.hidden_act.as_str(), "silu" | "swiglu") {
        unsupported_reason = Some(format!(
            "Unsupported FFN activation '{}' (only silu / swiglu supported)",
            config.hidden_act
        ));
    }
    let supported = unsupported_reason.is_none();

    let gpu_weight_bytes = cortex::loader::estimate_gpu_weight_bytes(&gguf);
    let w_mb = weights_heap_mb(Some(gpu_weight_bytes), usable_mb.max(128));
    let headroom_mb = usable_mb.saturating_sub(w_mb);
    let (la, lb, lc) = derive_transient_lane_mbs(headroom_mb);
    let scratch_mb = la + lb + lc;

    let head_dim = config.head_dim();
    let kv_bytes_per_token =
        2u64 * (config.n_layers as u64) * (config.n_kv_heads as u64) * (head_dim as u64) * 2;
    let kv_mb_at_4096 = (kv_bytes_per_token.saturating_mul(4096)).div_ceil(MB);
    let kv_mb_at_8192 = (kv_bytes_per_token.saturating_mul(8192)).div_ceil(MB);

    let kv_budget_bytes = if has_gpu {
        usable_bytes.saturating_sub(w_mb.saturating_add(scratch_mb).saturating_mul(MB))
    } else {
        0
    };

    let max_context_1_slot = if supported && has_gpu {
        max_kv_context_for_slots(
            kv_budget_bytes,
            1,
            config.n_layers,
            config.n_kv_heads,
            head_dim,
            config.context_length,
        )
    } else {
        0
    };
    let max_context_4_slots = if supported && has_gpu {
        max_kv_context_for_slots(
            kv_budget_bytes,
            4,
            config.n_layers,
            config.n_kv_heads,
            head_dim,
            config.context_length,
        )
    } else {
        0
    };
    let recommended_context = recommend_context(max_context_1_slot);
    let (fit, fit_reason) = classify_model_fit(
        has_gpu,
        supported,
        unsupported_reason.as_deref(),
        usable_mb,
        w_mb,
        scratch_mb,
        max_context_1_slot,
    );

    ModelProbeEntry {
        file_name,
        path: path_str,
        file_size_bytes,
        file_size_mb,
        supported,
        unsupported_reason,
        architecture: Some(arch),
        quantization,
        model_name: config.model_name,
        n_layers: Some(config.n_layers),
        n_heads: Some(config.n_heads),
        n_kv_heads: Some(config.n_kv_heads),
        head_dim: Some(head_dim),
        trained_context_length: Some(config.context_length),
        gpu_weight_bytes,
        weights_heap_mb: w_mb,
        scratch_mb,
        kv_bytes_per_token,
        kv_mb_at_4096,
        kv_mb_at_8192,
        max_context_1_slot,
        max_context_4_slots,
        recommended_context,
        fit,
        fit_reason,
    }
}

fn collect_gguf_paths(model: Option<&str>, models_dir: Option<&str>) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(m) = model {
        paths.push(PathBuf::from(m));
    }
    if let Some(dir) = models_dir {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut dir_ggufs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|de| de.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                })
                .collect();
            dir_ggufs.sort();
            for p in dir_ggufs {
                if !paths.iter().any(|existing| existing == &p) {
                    paths.push(p);
                }
            }
        }
    }
    paths
}

/// Run the fast GPU + optional GGUF header probe and print pretty JSON to stdout.
pub(crate) fn run_probe_json(
    model: Option<&str>,
    models_dir: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let def_reserve_mb = default_os_reserve_mb();
    let exp_reserve_mb = explicit_os_reserve_mb();
    let os_reserve_mb = exp_reserve_mb.unwrap_or(def_reserve_mb);
    let (profiles, probe_error) = match device_probe::profile_all() {
        Ok(list) => (list, None),
        Err(e) => (Vec::new(), Some(e.to_string())),
    };

    let selected_gpu_index = choose_primary_gpu(&profiles);
    let gpus: Vec<GpuProbeEntry> = profiles
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let (driver_budget_bytes, usable_bytes) =
                effective_usable_bytes(p, def_reserve_mb, exp_reserve_mb);
            GpuProbeEntry {
                index,
                name: p.adapter_name.clone(),
                backend: format!("{:?}", p.backend),
                device_type: format!("{:?}", p.device_type),
                is_discrete: p.device_type == DeviceType::DiscreteGpu,
                is_software_fallback: p.is_software_fallback,
                supports_shader_f16: p.supports_shader_f16,
                max_storage_binding_mb: (p.max_storage_buffer_binding_size as u64) / MB,
                vram_total_bytes: p.vram_total_bytes,
                vram_total_mb: p.vram_total_bytes.map(|b| b / MB),
                vram_driver_budget_bytes: driver_budget_bytes,
                vram_driver_budget_mb: driver_budget_bytes / MB,
                vram_usable_bytes: usable_bytes,
                vram_usable_mb: usable_bytes / MB,
            }
        })
        .collect();

    let (has_gpu, primary_usable_bytes) = match selected_gpu_index {
        Some(idx) => (true, gpus[idx].vram_usable_bytes),
        None => (false, 0),
    };

    let gguf_paths = collect_gguf_paths(model, models_dir);
    let models: Vec<ModelProbeEntry> = gguf_paths
        .iter()
        .map(|p| probe_one_gguf(p, has_gpu, primary_usable_bytes))
        .collect();

    let report = ProbeReport {
        schema_version: 1,
        engine: "cortex",
        version: CORTEX_API_VERSION,
        os: std::env::consts::OS,
        os_vram_reserve_mb: os_reserve_mb,
        selected_gpu_index,
        probe_error,
        gpus,
        models,
    };

    let json = serde_json::to_string_pretty(&report)?;
    println!("{json}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_classification_and_kv_slot_budget_math() {
        // Ministral-3-8B on an 8 GB Windows GPU:
        // usable = 7168 MiB, weights_heap = 5624 MiB, scratch = 384 MiB -> 1160 MiB KV budget.
        // 34 layers, 8 kv_heads, 128 head_dim -> 139,264 B/tok -> ~8,700 raw -> rounded 8,448 tokens (1 slot).
        let kv_budget = 1160 * MB;
        let ctx1 = max_kv_context_for_slots(kv_budget, 1, 34, 8, 128, 262_144);
        let ctx4 = max_kv_context_for_slots(kv_budget, 4, 34, 8, 128, 262_144);
        assert!((8192..16384).contains(&ctx1), "expected ~8.4K 1-slot context, got {ctx1}");
        assert_eq!(recommend_context(ctx1), 8192);
        assert!(ctx4 < 2500);

        let (fit, _) = classify_model_fit(true, true, None, 7168, 5624, 384, ctx1);
        assert_eq!(fit, "amber");

        // Same 8B model on a 16 GB RTX 5080 (15,360 MiB usable -> > 32K context) -> green.
        let roomy_kv = (15360 - 5624 - 1500) * MB;
        let roomy_ctx = max_kv_context_for_slots(roomy_kv, 1, 34, 8, 128, 262_144);
        assert!(roomy_ctx >= 32768);
        assert_eq!(recommend_context(roomy_ctx), 32768);
        let (fit_green, _) = classify_model_fit(true, true, None, 15360, 5624, 1500, roomy_ctx);
        assert_eq!(fit_green, "green");

        // 14B model (~9.6 GiB weights) on an 8 GB card -> red.
        let (fit_red, _) = classify_model_fit(true, true, None, 7168, 9600, 384, 0);
        assert_eq!(fit_red, "red");

        // Primary GPU selection prefers discrete GPU over integrated and skips software fallbacks.
        let igpu = DeviceProfile {
            adapter_name: "Intel UHD".into(),
            device_type: DeviceType::IntegratedGpu,
            is_software_fallback: false,
            vram_total_bytes: Some(1024 * MB),
            ..Default::default()
        };
        let sw = DeviceProfile {
            adapter_name: "llvmpipe".into(),
            device_type: DeviceType::Cpu,
            is_software_fallback: true,
            vram_total_bytes: Some(32768 * MB),
            ..Default::default()
        };
        let dgpu = DeviceProfile {
            adapter_name: "RTX 2080 SUPER".into(),
            device_type: DeviceType::DiscreteGpu,
            is_software_fallback: false,
            vram_total_bytes: Some(8192 * MB),
            ..Default::default()
        };
        assert_eq!(choose_primary_gpu(&[igpu, sw, dgpu]), Some(2));

        // Capabilities response serializes flat boolean features and excludes
        // 1.58-bit ternary architectures/quantizations served by ternary-rs.
        let caps = serde_json::to_value( crate::api::CapabilitiesResponse {
            engine: "cortex",
            version: CORTEX_API_VERSION,
            formats: vec!["gguf"],
            architectures: SUPPORTED_ARCHITECTURES.to_vec(),
            quantizations: crate::api::SUPPORTED_QUANTIZATIONS.to_vec(),
            features: crate::api::EngineFeatures {
                streaming: true,
                tools: true,
                response_format: true,
                tokenize: true,
                prefix_cache: true,
                ram_parking: true,
                time_slice: true,
            },
        })
        .unwrap();
        assert_eq!(caps["engine"], "cortex");
        assert_eq!(caps["version"], "1.2.0");
        assert_eq!(caps["formats"], serde_json::json!(["gguf"]));
        assert!(!SUPPORTED_ARCHITECTURES.contains(&"bitnet"));
        assert!(!crate::api::SUPPORTED_QUANTIZATIONS.contains(&"I2_S"));
        assert!(!crate::api::SUPPORTED_QUANTIZATIONS.contains(&"TQ1_0"));
        assert_eq!(caps["features"]["tools"], true);
        assert_eq!(caps["features"]["time_slice"], true);
        assert_eq!(caps["features"]["ram_parking"], true);
    }

    #[test]
    fn probe_rejects_ternary_ggml_types_cleanly() {
        // Minimal GGUF v3 header with 1 tensor whose ggml_type is 36 (`I2_S`).
        let name = b"blk.0.attn_q.weight";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        bytes.extend_from_slice(&0u64.to_le_bytes()); // kv_count = 0
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        bytes.extend_from_slice(&64u64.to_le_bytes());
        bytes.extend_from_slice(&64u64.to_le_bytes());
        bytes.extend_from_slice(&36u32.to_le_bytes()); // I2_S = 36
        bytes.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        bytes.resize(512, 0u8);

        let path = std::env::temp_dir()
            .join(format!("cortex-probe-ternary-{}.gguf", uuid::Uuid::new_v4()));
        std::fs::write(&path, &bytes).unwrap();
        let entry = probe_one_gguf(&path, true, 8192 * MB);
        let _ = std::fs::remove_file(&path);

        assert!(!entry.supported);
        assert_eq!(entry.fit, "red");
        assert!(
            entry
                .unsupported_reason
                .as_deref()
                .unwrap_or("")
                .contains("1.58-bit ternary quantization (ggml type 36)"),
            "unexpected unsupported_reason: {:?}",
            entry.unsupported_reason
        );
    }
}
