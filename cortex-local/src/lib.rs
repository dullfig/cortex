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
    /// Optional OpenAI `tool_choice` (`"auto"`, `"none"`, `"required"`, or
    /// `{"type": "function", "function": {"name": "..."}}`).
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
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
        use cortex::structured::{
            response_format, Guide, TokenIndex, ToolChoice, ToolGrammarSession, ToolStepOutcome,
        };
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
        let tool_defs = validate_local_tools(req.tools.as_deref())?;
        let tool_choice = ToolChoice::from_value(req.tool_choice.as_ref(), &tool_defs)
            .map_err(LocalError::InvalidRequest)?;
        let has_tools = !tool_defs.is_empty() && !matches!(tool_choice, ToolChoice::None);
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
        let active_tools = if has_tools { req.tools.as_deref() } else { None };
        let prompt_tokens = self.apply_chat_template_with_options(
            &messages,
            active_tools,
            &tool_choice,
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
        let mut tool_session = if has_tools {
            let index_res = self
                .token_index
                .get_or_init(|| TokenIndex::new(&self.tokenizer).map(Arc::new).map_err(|e| e.to_string()));
            match index_res {
                Ok(index) => ToolGrammarSession::new(
                    Arc::clone(index),
                    &tool_defs,
                    tool_choice.clone(),
                    effective_max_tokens,
                )
                .map_err(LocalError::InvalidRequest)?,
                Err(e) => {
                    if matches!(tool_choice, ToolChoice::Required | ToolChoice::Function(_)) {
                        return Err(LocalError::InvalidRequest(format!(
                            "tool_choice grammar constraining is not available for this model: {e}"
                        )));
                    }
                    None
                }
            }
        } else {
            None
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
                        &mut tool_session,
                    )?
                }
                LocalBackend::Cpu(model) => {
                    let mut cpu_generated: Vec<u32> = Vec::new();
                    let output_tokens = model.generate_with(
                        &prompt_tokens,
                        effective_max_tokens,
                        sampler_config,
                        seed,
                        Some(eos),
                        |sampler, logits| {
                            if let Some(g) = guide.as_mut() {
                                let step = g.mask_logits(logits);
                                let t = sampler.sample(logits);
                                return if g.accept(t, step).is_ok() { t } else { eos };
                            }
                            if let Some(ts) = tool_session.as_mut() {
                                if let Some(step) = ts.mask_logits(logits) {
                                    let t = sampler.sample(logits);
                                    return match ts.accept_token(t, step) {
                                        Ok(ToolStepOutcome::Continue) => {
                                            if t != eos {
                                                cpu_generated.push(t);
                                            }
                                            t
                                        }
                                        Ok(ToolStepOutcome::StopTurn) | Err(_) => eos,
                                    };
                                }
                            }
                            let t = sampler.sample(logits);
                            if self.tokenizer.is_stop_token(t) {
                                return eos;
                            }
                            cpu_generated.push(t);
                            if let Some(ts) = tool_session.as_mut() {
                                let decoded = self.tokenizer.decode(&cpu_generated);
                                ts.observe_step(
                                    t,
                                    Some(self.tokenizer.token(t)),
                                    &decoded,
                                    effective_max_tokens.saturating_sub(cpu_generated.len()),
                                );
                            }
                            t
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
            active_tools,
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
            tool_choice: None,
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
        tool_session: &mut Option<cortex::structured::ToolGrammarSession>,
    ) -> Result<Vec<u32>, LocalError> {
        use cortex::structured::ToolStepOutcome;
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
        let greedy_eligible = (sampler_config.temperature <= 0.0 || sampler_config.top_k == 1)
            && (sampler_config.repetition_penalty - 1.0).abs() < f32::EPSILON;

        let sample_step = |sampler: &mut Sampler,
                           guide: &mut Option<cortex::structured::Guide<cortex::structured::Matcher>>,
                           tool_session: &mut Option<cortex::structured::ToolGrammarSession>,
                           logits: &mut [f32]| -> (u32, bool) {
            if let Some(g) = guide.as_mut() {
                let step = g.mask_logits(logits);
                let t = sampler.sample(logits);
                return if g.accept(t, step).is_ok() { (t, false) } else { (eos, true) };
            }
            if let Some(ts) = tool_session.as_mut() {
                if let Some(step) = ts.mask_logits(logits) {
                    let t = sampler.sample(logits);
                    return match ts.accept_token(t, step) {
                        Ok(ToolStepOutcome::Continue) => (t, false),
                        Ok(ToolStepOutcome::StopTurn) | Err(_) => (eos, true),
                    };
                }
            }
            (sampler.sample(logits), false)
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

        let prefill_constraining =
            guide.is_some() || tool_session.as_ref().is_some_and(|s| s.is_constraining());
        let (mut next_token, force_stop_0) = if !prefill_constraining && greedy_eligible {
            if let Some(tok) = engine.forward_full_gpu_with_cache_inject_argmax_greedy(last, &mut cache, &[]) {
                (tok, false)
            } else {
                let mut logits = engine.forward_full_gpu_with_cache(last, &mut cache);
                sample_step(&mut sampler, guide, tool_session, &mut logits)
            }
        } else {
            let mut logits = engine.forward_full_gpu_with_cache(last, &mut cache);
            sample_step(&mut sampler, guide, tool_session, &mut logits)
        };

        let mut out = Vec::new();
        if !force_stop_0 && !is_stop(next_token, prefill_constraining) {
            out.push(next_token);
            if !prefill_constraining {
                if let Some(ts) = tool_session.as_mut() {
                    let decoded = tokenizer.decode(&out);
                    ts.observe_step(
                        next_token,
                        Some(tokenizer.token(next_token)),
                        &decoded,
                        max_tokens.saturating_sub(out.len()),
                    );
                }
            }
            for _ in 1..max_tokens {
                if cache.seq_len() >= cache.max_seq_len() {
                    break;
                }
                let constraining_now =
                    guide.is_some() || tool_session.as_ref().is_some_and(|s| s.is_constraining());
                let force_stop;
                (next_token, force_stop) = if !constraining_now && greedy_eligible {
                    if let Some(tok) = engine.forward_full_gpu_with_cache_inject_argmax_greedy(
                        &[next_token], &mut cache, &[],
                    ) {
                        (tok, false)
                    } else {
                        let mut logits = engine.forward_full_gpu_with_cache(&[next_token], &mut cache);
                        sample_step(&mut sampler, guide, tool_session, &mut logits)
                    }
                } else {
                    let mut logits = engine.forward_full_gpu_with_cache(&[next_token], &mut cache);
                    sample_step(&mut sampler, guide, tool_session, &mut logits)
                };
                if force_stop || is_stop(next_token, constraining_now) {
                    break;
                }
                out.push(next_token);
                if !constraining_now {
                    if let Some(ts) = tool_session.as_mut() {
                        let decoded = tokenizer.decode(&out);
                        ts.observe_step(
                            next_token,
                            Some(tokenizer.token(next_token)),
                            &decoded,
                            max_tokens.saturating_sub(out.len()),
                        );
                    }
                }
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
        choice: &cortex::structured::ToolChoice,
        continue_final_message: bool,
    ) -> Vec<u32> {
        // Mirrors cortex-cloud via shared `cortex-grammar` tool helpers: the
        // format (ChatML, Llama 3, Phi-4, Mistral) is detected from the
        // tokenizer, and `cortex::ChatFormat::encode` keeps review #2 (client
        // strings encoded literally, never as control tokens).
        let tk = &self.tokenizer;
        let mut owned: Vec<(String, String)> = Vec::with_capacity(messages.len() + 1);
        for msg in messages {
            let content = if msg.role == "assistant" {
                if let Some(ref calls) = msg.tool_calls.as_ref().filter(|c| !c.is_empty()) {
                    let pairs: Vec<(&str, &str)> = calls
                        .iter()
                        .map(|c| (c.function.name.as_str(), c.function.arguments.as_str()))
                        .collect();
                    cortex::structured::tools::format_assistant_tool_calls(
                        msg.content.as_deref(),
                        &pairs,
                    )
                } else {
                    msg.content.clone().unwrap_or_default()
                }
            } else if msg.role == "tool" {
                cortex::structured::tools::format_tool_result(
                    msg.content.as_deref(),
                    msg.tool_call_id.as_deref(),
                )
            } else {
                msg.content.clone().unwrap_or_default()
            };
            owned.push((msg.role.clone(), content));
        }

        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            let defs = local_tools_to_defs_unchecked(tools);
            let body = cortex::structured::tools::system_instruction_with_choice(&defs, choice);
            if !body.is_empty() {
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
// Tool call validation & parsing (delegated to shared `cortex-grammar`)
// ---------------------------------------------------------------------------

fn local_tools_to_defs_unchecked(tools: &[Tool]) -> Vec<cortex::structured::ToolDef> {
    tools
        .iter()
        .map(|t| cortex::structured::ToolDef {
            name: t.function.name.clone(),
            description: t.function.description.clone(),
            parameters: if t.function.parameters.is_object() {
                t.function.parameters.clone()
            } else {
                serde_json::json!({ "type": "object", "properties": {} })
            },
        })
        .collect()
}

fn validate_local_tools(
    tools: Option<&[Tool]>,
) -> Result<Vec<cortex::structured::ToolDef>, LocalError> {
    let Some(list) = tools else { return Ok(Vec::new()) };
    for (i, tool) in list.iter().enumerate() {
        if tool.tool_type != "function" {
            return Err(LocalError::InvalidRequest(format!(
                "tools[{i}].type must be 'function', got '{}'",
                tool.tool_type
            )));
        }
        if tool.function.name.trim().is_empty() {
            return Err(LocalError::InvalidRequest(format!(
                "tools[{i}].function.name must not be empty"
            )));
        }
        if !tool.function.parameters.is_object() && !tool.function.parameters.is_null() {
            return Err(LocalError::InvalidRequest(format!(
                "tools[{i}].function.parameters must be a JSON Schema object"
            )));
        }
    }
    Ok(local_tools_to_defs_unchecked(list))
}

fn parse_tool_calls_for(text: &str, allowed_tools: Option<&[Tool]>) -> Option<(String, Vec<ToolCall>)> {
    let defs = allowed_tools.map(local_tools_to_defs_unchecked);
    let (prose, parsed) = cortex::structured::tools::parse_tool_calls(text, defs.as_deref())?;
    let calls = parsed
        .into_iter()
        .map(|c| ToolCall {
            id: format!("call_{}", &uuid::Uuid::new_v4().to_string()[..8]),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: c.name,
                arguments: c.arguments,
            },
        })
        .collect();
    Some((prose, calls))
}

#[allow(dead_code)]
fn parse_tool_calls(text: &str) -> Option<Vec<ToolCall>> {
    parse_tool_calls_for(text, None).map(|(_, calls)| calls)
}

#[allow(dead_code)]
fn extract_json_object(s: &str) -> Option<String> {
    cortex::structured::tools::extract_json_object(s)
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
            tool_choice: None,
            response_format,
            continue_final_message: false,
        }
    }

    /// Real Qwen 2.5 GGUF end-to-end test proving `tool_choice` + shared
    /// `cortex-grammar` schema constraining guarantees valid tool name,
    /// required keys, and JSON argument types!
    #[test]
    fn tool_choice_grammar_constrains_in_process_tool_arguments() {
        let Some(local) = qwen() else { return };
        let tools = vec![Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "lookup_part".into(),
                description: "Look up a shop part by part number and quantity".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "part": { "type": "string", "minLength": 1 },
                        "quantity": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["part", "quantity"]
                }),
            },
        }];
        let req = ChatRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("Look up 50 pcs of part 1042-B.".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            max_tokens: 80,
            temperature: 0.0,
            tools: Some(tools),
            tool_choice: Some(serde_json::json!("required")),
            response_format: None,
            continue_final_message: false,
        };
        let r = local.complete(&req).unwrap();
        assert_eq!(r.choices[0].finish_reason, "tool_calls");
        let calls = r.choices[0].message.tool_calls.as_ref().expect("tool_calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "lookup_part");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert!(args["part"].is_string() && args["quantity"].is_i64(), "args: {args}");
        assert_eq!(args.as_object().unwrap().len(), 2, "no hallucinated keys: {args}");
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
