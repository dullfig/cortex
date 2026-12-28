//! cortex-local — in-process inference provider for AgentOS.
//!
//! Provides [`CortexLocal`], an in-process inference engine that speaks the same
//! types as the OpenAI wire format but without any HTTP overhead. AgentOS can
//! depend on this crate directly and call `complete()` / `complete_with_tools()`
//! as a `LlmClient::Local` variant.
//!
//! ```text
//! // In AgentOS:
//! let provider = CortexLocal::load("model.gguf")?;
//! let response = provider.complete(&request)?;
//! ```
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use cortex::layers::model::TransformerModel;
use cortex::layers::sampler::{Sampler, SamplerConfig};
use cortex::{ModelConfig, Tokenizer};
use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Public types — mirror the OpenAI wire format for zero-cost translation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    /// OpenAI-compatible structured output (`json_object` / `json_schema`):
    /// the reply is constrained to valid JSON matching the schema. Same
    /// semantics as cortex-server's `response_format`.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    /// When `true`, the final message must have `role == "assistant"` and is
    /// left open without an end-of-turn token so generation continues directly.
    #[serde(default)]
    pub continue_final_message: bool,
}

/// Below this share of the model's own probability on allowed tokens, a
/// structured-output value is reported as forced (review it).
pub const LOW_CONFIDENCE_THRESHOLD: f32 = 0.5;

fn default_max_tokens() -> u32 { 2048 }
fn default_temperature() -> f32 { 0.7 }
fn default_tool_parameters() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_tool_parameters")]
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    /// cortex extensions: `structured` (under `response_format`) lists the
    /// values the schema forced (`low_confidence`) and the tokens the
    /// budget-aware close forced. `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cortex: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum LocalError {
    #[error("model load failed: {0}")]
    Load(String),
    #[error("inference error: {0}")]
    Inference(String),
    /// The request cannot be served as asked (e.g. an unsupported
    /// `response_format` schema keyword); the message names the problem.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
}

// ---------------------------------------------------------------------------
// CortexLocal — the in-process provider
// ---------------------------------------------------------------------------

enum LocalBackend {
    #[cfg(feature = "gpu")]
    Gpu {
        engine: cortex::layers::gpu_engine::GpuEngine,
        /// Serializes GPU forwards against shared transient lanes and
        /// `ParamsBufferPool` so `CortexLocal` remains safe under concurrent callers.
        gate: Mutex<()>,
    },
    Cpu(TransformerModel),
}

/// In-process cortex inference engine.
///
/// Loads a GGUF model once, then serves completions directly — no HTTP, no
/// serialization overhead. Uses `GpuEngine` when a discrete GPU is available
/// (falling back to CPU `TransformerModel` otherwise).
pub struct CortexLocal {
    backend: LocalBackend,
    tokenizer: Tokenizer,
    #[allow(dead_code)]
    config: ModelConfig,
    model_name: String,
    max_seq_len: usize,
    /// Structured output's token index, built on first use.
    token_index: std::sync::OnceLock<Result<Arc<cortex::structured::TokenIndex>, String>>,
}

impl CortexLocal {
    /// Load a model from a GGUF file.
    pub fn load(path: &str, max_seq_len: usize) -> Result<Self, LocalError> {
        let loaded = cortex::load_model(path)
            .map_err(|e| LocalError::Load(e.to_string()))?;

        let model_name = loaded
            .config
            .model_name
            .clone()
            .unwrap_or_else(|| "cortex-local".to_string());

        #[cfg(feature = "gpu")]
        let backend = match loaded.gpu {
            Some(gpu) => {
                let engine = cortex::layers::gpu_engine::GpuEngine::try_with_max_seq(
                    loaded.model,
                    gpu,
                    max_seq_len,
                )
                .map_err(|e| LocalError::Load(format!("GPU engine init failed: {e}")))?;
                info!(
                    model = %model_name,
                    max_seq_len,
                    lm_head = ?engine.lm_head_format(),
                    "cortex-local ready (GpuEngine)"
                );
                LocalBackend::Gpu {
                    engine,
                    gate: Mutex::new(()),
                }
            }
            None => {
                info!(model = %model_name, max_seq_len, "cortex-local ready (CPU)");
                LocalBackend::Cpu(loaded.model)
            }
        };
        #[cfg(not(feature = "gpu"))]
        let backend = {
            info!(model = %model_name, max_seq_len, "cortex-local ready (CPU)");
            LocalBackend::Cpu(loaded.model)
        };

        Ok(Self {
            backend,
            tokenizer: loaded.tokenizer,
            config: loaded.config,
            model_name,
            max_seq_len,
            token_index: std::sync::OnceLock::new(),
        })
    }

    /// Model name (from GGUF metadata or default).
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Run a chat completion — the core interface.
    ///
    /// This is the equivalent of `POST /v1/chat/completions` but in-process.
    pub fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LocalError> {
        use cortex::structured::{response_format, Guide, TokenIndex};
        if req.messages.is_empty() {
            return Err(LocalError::InvalidRequest("messages must not be empty".into()));
        }
        if req.continue_final_message
            && req.messages.last().map(|m| m.role.as_str()) != Some("assistant")
        {
            return Err(LocalError::InvalidRequest(
                "continue_final_message=true requires the last message to have role 'assistant'".into(),
            ));
        }
        let structured = response_format::parse(req.response_format.as_ref()).map_err(LocalError::InvalidRequest)?;
        let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
        if structured.is_some() && has_tools {
            return Err(LocalError::InvalidRequest("response_format with tools is not supported (v1)".into()));
        }
        let mut messages = req.messages.clone();
        if let (Some(_), Some(rf)) = (&structured, &req.response_format) {
            let instruction = response_format::instruction(rf);
            match messages.first_mut().filter(|m| m.role == "system") {
                Some(first) => {
                    let c = first.content.get_or_insert_with(String::new);
                    if !c.is_empty() {
                        c.push_str("\n\n");
                    }
                    c.push_str(&instruction);
                }
                None => messages.insert(
                    0,
                    ChatMessage { role: "system".into(), content: Some(instruction), tool_calls: None, tool_call_id: None },
                ),
            }
        }
        let prompt_tokens = self.apply_chat_template_with_options(
            &messages,
            req.tools.as_deref(),
            req.continue_final_message,
        );
        let prompt_len = prompt_tokens.len() as u32;

        let sampler_config = if req.temperature <= 0.0 {
            SamplerConfig::greedy()
        } else {
            SamplerConfig {
                temperature: req.temperature,
                top_k: 40,
                top_p: 0.95,
                ..Default::default()
            }
        };

        let eos = self.tokenizer.eos_token_id();
        let seed = rand_seed();
        let max_tokens = req.max_tokens as usize;

        if prompt_tokens.is_empty() {
            return Err(LocalError::InvalidRequest("prompt produced no tokens".into()));
        }
        if prompt_tokens.len() > self.max_seq_len {
            return Err(LocalError::InvalidRequest(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_tokens.len(),
                self.max_seq_len
            )));
        }
        let room = self.max_seq_len - prompt_tokens.len();
        let effective_max_tokens = max_tokens.min(room);

        let mut guide = match &structured {
            Some(root) => {
                let index = self
                    .token_index
                    .get_or_init(|| TokenIndex::new(&self.tokenizer).map(Arc::new).map_err(|e| e.to_string()))
                    .as_ref()
                    .map_err(|e| LocalError::InvalidRequest(format!("response_format is not available for this model: {e}")))?;
                Some(
                    Guide::json(Arc::clone(index), Arc::clone(root), effective_max_tokens)
                        .map_err(|e| LocalError::InvalidRequest(format!("response_format: {e}")))?,
                )
            }
            None => None,
        };

        let generated_vec: Vec<u32> = if effective_max_tokens == 0 {
            Vec::new()
        } else {
            match &self.backend {
                #[cfg(feature = "gpu")]
                LocalBackend::Gpu { engine, gate } => {
                    let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
                    Self::generate_gpu(
                        engine,
                        &self.tokenizer,
                        &prompt_tokens,
                        effective_max_tokens,
                        sampler_config,
                        seed,
                        &mut guide,
                    )?
                }
                LocalBackend::Cpu(model) => {
                    let output_tokens = model.generate_with(
                        &prompt_tokens,
                        effective_max_tokens,
                        sampler_config,
                        seed,
                        Some(eos),
                        |sampler, logits| match guide.as_mut() {
                            None => sampler.sample(logits),
                            Some(g) => {
                                let step = g.mask_logits(logits);
                                let t = sampler.sample(logits);
                                // A token the guide rejects (a bug) ends the output.
                                if g.accept(t, step).is_ok() { t } else { eos }
                            }
                        },
                    );
                    output_tokens[prompt_tokens.len()..].to_vec()
                }
            }
        };
        let structured_report = guide.as_ref().map(|g| g.report(LOW_CONFIDENCE_THRESHOLD));

        let generated = &generated_vec[..];
        let completion_len = generated.len() as u32;
        let text = self.tokenizer.decode(generated);

        let forced_trunc = guide.as_ref().is_some_and(|g| g.forced_tokens() > 0);
        let (mut finish_reason, response_msg) = self.build_response_message(
            &text,
            completion_len,
            effective_max_tokens as u32,
            req.tools.as_deref(),
        );
        if forced_trunc && finish_reason == "stop" {
            finish_reason = "length".to_string();
        }

        Ok(ChatResponse {
            id: format!("cortex-{}", &uuid::Uuid::new_v4().to_string()[..12]),
            model: self.model_name.clone(),
            choices: vec![Choice {
                message: response_msg,
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: prompt_len,
                completion_tokens: completion_len,
            },
            cortex: structured_report,
        })
    }

    /// Convenience: complete with tools.
    pub fn complete_with_tools(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<Tool>,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<ChatResponse, LocalError> {
        self.complete(&ChatRequest {
            model: None,
            messages,
            max_tokens,
            temperature,
            tools: Some(tools),
            response_format: None,
            continue_final_message: false,
        })
    }

    // -- Internal helpers --

    #[cfg(feature = "gpu")]
    fn generate_gpu(
        engine: &cortex::layers::gpu_engine::GpuEngine,
        tokenizer: &Tokenizer,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sampler_config: SamplerConfig,
        seed: u64,
        guide: &mut Option<cortex::structured::Guide<cortex::structured::Matcher>>,
    ) -> Result<Vec<u32>, LocalError> {
        let eos = tokenizer.eos_token_id();
        let is_stop = |tok: u32, guide_active: bool| -> bool {
            if guide_active { tok == eos } else { tokenizer.is_stop_token(tok) }
        };
        let attn0 = engine.cpu().blocks()[0].attention();
        let needed_seq = (prompt_tokens.len() + max_tokens).max(1);
        let mut cache = cortex::layers::gpu_kv_cache::GpuKvCache::try_new(
            Arc::clone(engine.gpu()),
            engine.cpu().n_layers(),
            attn0.n_kv_heads(),
            attn0.head_dim(),
            needed_seq,
        )
        .map_err(|e| LocalError::Inference(format!("VRAM exhausted allocating KV cache: {e}")))?;

        let mut sampler = Sampler::new(sampler_config.clone(), seed);
        let greedy_gpu = guide.is_none()
            && (sampler_config.temperature <= 0.0 || sampler_config.top_k == 1)
            && (sampler_config.repetition_penalty - 1.0).abs() < f32::EPSILON;

        let sample_step = |sampler: &mut Sampler,
                           guide: &mut Option<cortex::structured::Guide<cortex::structured::Matcher>>,
                           logits: &mut [f32]| -> u32 {
            match guide.as_mut() {
                None => sampler.sample(logits),
                Some(g) => {
                    let step = g.mask_logits(logits);
                    let t = sampler.sample(logits);
                    if g.accept(t, step).is_ok() { t } else { eos }
                }
            }
        };

        // Chunked prefill of all but the final prompt token (no readback / sync).
        let n = prompt_tokens.len();
        if n > 1 {
            let mut rest = &prompt_tokens[..n - 1];
            while !rest.is_empty() {
                let chunk = engine.safe_prefill_chunk_size(cache.seq_len()).min(rest.len());
                engine.forward_full_gpu_with_cache_advance_only(&rest[..chunk], &mut cache);
                rest = &rest[chunk..];
            }
        }
        let last = &prompt_tokens[n - 1..];

        let mut next_token = if greedy_gpu {
            if let Some(tok) = engine.forward_full_gpu_with_cache_inject_argmax_greedy(last, &mut cache, &[]) {
                tok
            } else {
                let mut logits = engine.forward_full_gpu_with_cache(last, &mut cache);
                sample_step(&mut sampler, guide, &mut logits)
            }
        } else {
            let mut logits = engine.forward_full_gpu_with_cache(last, &mut cache);
            sample_step(&mut sampler, guide, &mut logits)
        };

        let mut out = Vec::new();
        if !is_stop(next_token, guide.is_some()) {
            out.push(next_token);
            for _ in 1..max_tokens {
                if cache.seq_len() >= cache.max_seq_len() {
                    break;
                }
                next_token = if greedy_gpu {
                    if let Some(tok) = engine.forward_full_gpu_with_cache_inject_argmax_greedy(
                        &[next_token], &mut cache, &[],
                    ) {
                        tok
                    } else {
                        let mut logits = engine.forward_full_gpu_with_cache(&[next_token], &mut cache);
                        sample_step(&mut sampler, guide, &mut logits)
                    }
                } else {
                    let mut logits = engine.forward_full_gpu_with_cache(&[next_token], &mut cache);
                    sample_step(&mut sampler, guide, &mut logits)
                };
                if is_stop(next_token, guide.is_some()) {
                    break;
                }
                out.push(next_token);
            }
        }

        // Release temporary KV cache and flush wgpu deferred destruction so
        // rapid back-to-back calls do not outrun VRAM reclamation.
        drop(cache);
        let _ = engine.gpu().device.poll(cortex::wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        Ok(out)
    }

    fn apply_chat_template_with_options(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        continue_final_message: bool,
    ) -> Vec<u32> {
        // Mirrors cortex-cloud: the format (ChatML, Llama 3, ...) is detected
        // from the tokenizer, and `cortex::ChatFormat::encode` keeps review
        // #2 (client strings encoded literally, never as control tokens).
        let tk = &self.tokenizer;
        let mut owned: Vec<(String, String)> = Vec::with_capacity(messages.len() + 1);
        for msg in messages {
            let mut content = msg.content.clone().unwrap_or_default();
            if msg.role == "tool" {
                if let Some(ref id) = msg.tool_call_id {
                    content.push_str(&format!("\n[tool_call_id: {id}]"));
                }
            }
            owned.push((msg.role.clone(), content));
        }

        if let Some(tools) = tools {
            if !tools.is_empty() {
                let mut body = String::new();
                body.push_str("You have access to the following tools. To call a tool, respond with a JSON object in this exact format:\n");
                body.push_str("{\"tool_call\": {\"name\": \"<function_name>\", \"arguments\": {<args>}}}\n\n");
                body.push_str("Available tools:\n");
                for tool in tools {
                    if let Ok(json) = serde_json::to_string_pretty(&tool.function) {
                        body.push_str(&json);
                        body.push('\n');
                    }
                }
                match owned.first_mut().filter(|(role, _)| role == "system") {
                    Some((_, sys)) => {
                        if !sys.is_empty() {
                            sys.push_str("\n\n");
                        }
                        sys.push_str(&body);
                    }
                    None => owned.insert(0, ("system".to_string(), body)),
                }
            }
        }

        let turns: Vec<cortex::Turn<'_>> = owned
            .iter()
            .map(|(role, content)| cortex::Turn { role, content })
            .collect();
        cortex::ChatFormat::detect(tk).encode_with_options(tk, &turns, continue_final_message)
    }

    fn build_response_message(
        &self,
        text: &str,
        completion_len: u32,
        max_tokens: u32,
        tools: Option<&[Tool]>,
    ) -> (String, ChatMessage) {
        let mut msg = ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: None,
            tool_call_id: None,
        };

        if let Some(tools_slice) = tools.filter(|t| !t.is_empty()) {
            if let Some((prose, tool_calls)) = parse_tool_calls_for(text, Some(tools_slice)) {
                msg.tool_calls = Some(tool_calls);
                if !prose.is_empty() {
                    msg.content = Some(prose);
                }
                return ("tool_calls".to_string(), msg);
            }
        }

        msg.content = Some(text.to_string());
        let reason = if completion_len >= max_tokens { "length" } else { "stop" };
        (reason.to_string(), msg)
    }
}

// ---------------------------------------------------------------------------
// Tool call parsing (shared logic)
// ---------------------------------------------------------------------------

fn normalize_tool_arguments(val: Option<&serde_json::Value>) -> String {
    match val {
        None | Some(serde_json::Value::Null) => "{}".to_string(),
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if v.is_object() {
                    serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string())
                } else {
                    serde_json::json!({ "value": v }).to_string()
                }
            } else {
                serde_json::json!({ "value": s }).to_string()
            }
        }
        Some(v @ serde_json::Value::Object(_)) => {
            serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
        }
        Some(other) => serde_json::json!({ "value": other }).to_string(),
    }
}

fn parse_tool_calls_for(text: &str, allowed_tools: Option<&[Tool]>) -> Option<(String, Vec<ToolCall>)> {
    let mut calls = Vec::new();
    let mut first_call_start: Option<usize> = None;
    let mut offset = 0usize;
    while offset < text.len() {
        let Some(rel) = text[offset..].find('{') else { break };
        let start = offset + rel;
        if let Some(obj) = extract_json_object(&text[start..]) {
            let obj_len = obj.len();
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&obj) {
                let extracted: Option<(String, Option<&serde_json::Value>)> =
                    if let Some(tc) = parsed.get("tool_call") {
                        tc.get("name")
                            .and_then(|v| v.as_str())
                            .filter(|n| !n.trim().is_empty())
                            .map(|name| {
                                (
                                    name.to_string(),
                                    tc.get("arguments").or_else(|| tc.get("parameters")),
                                )
                            })
                    } else if let (Some(map), Some(tools)) = (parsed.as_object(), allowed_tools) {
                        let only_tool_keys = map.keys().all(|k| {
                            matches!(k.as_str(), "name" | "arguments" | "parameters" | "type")
                        });
                        if only_tool_keys {
                            map.get("name")
                                .and_then(|v| v.as_str())
                                .filter(|name| tools.iter().any(|t| t.function.name == *name))
                                .map(|name| {
                                    (
                                        name.to_string(),
                                        map.get("arguments").or_else(|| map.get("parameters")),
                                    )
                                })
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                if let Some((name, raw_args)) = extracted {
                    first_call_start.get_or_insert(start);
                    let arguments = normalize_tool_arguments(raw_args);
                    calls.push(ToolCall {
                        id: format!("call_{}", &uuid::Uuid::new_v4().to_string()[..8]),
                        call_type: "function".to_string(),
                        function: ToolCallFunction { name, arguments },
                    });
                    offset = start + obj_len;
                    continue;
                }
            }
        }
        offset = start + 1;
    }
    if calls.is_empty() {
        None
    } else {
        let mut s = text[..first_call_start.unwrap_or(0)].trim_end();
        if let Some(stripped) = s.strip_suffix("<tool_call>") {
            s = stripped.trim_end();
        }
        if let Some(fence_pos) = s.rfind("```") {
            let after = &s[fence_pos + 3..];
            if after.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                s = s[..fence_pos].trim_end();
            }
        }
        Some((s.to_string(), calls))
    }
}

#[allow(dead_code)]
fn parse_tool_calls(text: &str) -> Option<Vec<ToolCall>> {
    parse_tool_calls_for(text, None).map(|(_, calls)| calls)
}

fn extract_json_object(s: &str) -> Option<String> {
    let start = s.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;

    for (i, ch) in s[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_string => escape = true,
            '"' => in_string = !in_string,
            '{' if !in_string => depth += 1,
            '}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    return Some(s[start..start + i + 1].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

fn rand_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> Option<CortexLocal> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        std::path::Path::new(path).exists().then(|| CortexLocal::load(path, 1024).expect("model loads"))
    }

    fn ask(content: &str, response_format: Option<serde_json::Value>) -> ChatRequest {
        ChatRequest {
            model: None,
            messages: vec![ChatMessage { role: "user".into(), content: Some(content.into()), tool_calls: None, tool_call_id: None }],
            max_tokens: 80,
            temperature: 0.0,
            tools: None,
            response_format,
            continue_final_message: false,
        }
    }

    /// In-process structured output: the reply parses and matches the
    /// schema, and the report comes back. Skips without the model file.
    #[test]
    fn response_format_constrains_in_process_generation() {
        let Some(local) = qwen() else { return };
        let schema = serde_json::json!({
            "type": "json_schema",
            "json_schema": {"schema": {
                "type": "object",
                "properties": {"part": {"type": "string"}, "quantity": {"type": "integer"}},
                "required": ["part", "quantity"]
            }}
        });
        let r = local.complete(&ask("PO line: 50 pcs of part 1042-B. Extract the part and quantity.", Some(schema))).unwrap();
        let text = r.choices[0].message.content.clone().unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"));
        assert!(v["part"].is_string() && v["quantity"].is_i64(), "{text}");
        assert_eq!(v.as_object().unwrap().len(), 2, "no extra properties: {text}");
        assert!(r.cortex.as_ref().is_some_and(|c| c["structured"]["low_confidence"].is_array()));
    }

    #[test]
    fn response_format_errors_are_invalid_request() {
        let Some(local) = qwen() else { return };
        let bad = serde_json::json!({"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "x"}}});
        match local.complete(&ask("hi", Some(bad))) {
            Err(LocalError::InvalidRequest(m)) => assert!(m.contains("pattern"), "{m}"),
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn extract_json_simple() {
        let input = r#"some text {"tool_call": {"name": "foo", "arguments": {"x": 1}}} more"#;
        let obj = extract_json_object(input).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&obj).unwrap();
        assert_eq!(parsed["tool_call"]["name"], "foo");
    }

    #[test]
    fn extract_json_nested_braces() {
        let input = r#"{"tool_call": {"name": "bar", "arguments": {"nested": {"a": 1}}}}"#;
        let obj = extract_json_object(input).unwrap();
        assert_eq!(obj, input);
    }

    #[test]
    fn extract_json_with_escaped_quotes() {
        let input = r#"{"tool_call": {"name": "baz", "arguments": {"q": "hello \"world\""}}}"#;
        let obj = extract_json_object(input).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&obj).unwrap();
        assert_eq!(parsed["tool_call"]["name"], "baz");
    }

    #[test]
    fn parse_tool_calls_found() {
        let text = r#"Let me search for that. {"tool_call": {"name": "search_events", "arguments": {"query": "tonight"}}}"#;
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "search_events");
        assert_eq!(calls[0].call_type, "function");
    }

    #[test]
    fn parse_tool_calls_not_found() {
        let text = "Just a regular response with no tool calls.";
        assert!(parse_tool_calls(text).is_none());
    }

    #[test]
    fn chat_message_serialization() {
        let msg = ChatMessage {
            role: "assistant".to_string(),
            content: Some("Hello!".to_string()),
            tool_calls: None,
            tool_call_id: None,
        };
        let json = serde_json::to_string(&msg).unwrap();
        assert!(!json.contains("tool_calls"));
        assert!(!json.contains("tool_call_id"));
    }
}
