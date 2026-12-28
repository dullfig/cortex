//! Shared OpenAI `tools` prompt formatting, tool-call union schema compilation,
//! mid-stream `<tool_call>` grammar constraining, streaming prose holdback,
//! preemptive critical-section detection, and tool-call extraction (`c-096`).
//!
//! Designed so **Cortex** (`cortex-server`, `cortex-local`) and **Ternary-rs**
//! (`bitnet-serve`) share one zero-duplication tool-calling implementation:
//!
//! 1. **Free prose + schema-guaranteed tool calls (`ToolChoice::Auto`):**
//!    The model generates freely at full unconstrained speed (GPU argmax/top-64
//!    in Cortex; 84+ tok/s SIMD in Ternary-rs). The instant the decoded text
//!    emits `<tool_call>` (or `{"tool_call":`), [`ToolGrammarSession`] switches
//!    on a compiled [`Guide<Matcher>`] for the union of declared tools so every
//!    tool name, argument key, JSON type, required field, and closing brace is
//!    100% schema-guaranteed. When the tool-call JSON closes (`}`), the session
//!    returns to watching mode so `</tool_call>` + EOS (or parallel tool calls)
//!    finish naturally.
//! 2. **Forced tool calls (`ToolChoice::Required` / `ToolChoice::Function`):**
//!    [`ToolGrammarSession`] starts constraining at token 0.
//! 3. **Zero-`serde_json` boundary helpers:**
//!    Engines with an internal JSON parser can pass raw `&str` slices via
//!    [`crate::tools::parse_tools_json_str`], [`ToolChoice::from_json_str`],
//!    [`crate::tools::system_instruction_from_str`], [`ToolGrammarSession::from_json_strs`],
//!    and serialize OpenAI `tool_calls` arrays via [`crate::tools::to_openai_tool_calls_json`]
//!    and [`crate::tools::to_openai_stream_delta_json`].

use std::sync::Arc;

use serde_json::Value;

use crate::guide::{Guide, Step, TokenIndex};
use crate::matcher::Matcher;
use crate::schema::{compile_permissive_for_tools, json_object, Node, Prop};

/// Standard OpenAI-compatible HTTP `400` error `type` for `tools` /
/// `tool_choice` validation failures.
///
/// # Arguments
/// Not applicable (constant).
///
/// # Returns
/// `"invalid_tools"`.
///
/// # Errors
/// None of its own.
pub const ERROR_TYPE: &str = "invalid_tools";

/// Opening tag triggering mid-stream tool-call JSON grammar constraining.
///
/// # Arguments
/// Not applicable (constant).
///
/// # Returns
/// `"<tool_call>"`.
///
/// # Errors
/// None of its own.
pub const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";

/// Closing tag emitted after a tool-call JSON payload.
///
/// # Arguments
/// Not applicable (constant).
///
/// # Returns
/// `"</tool_call>"`.
///
/// # Errors
/// None of its own.
pub const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";

/// Engine-agnostic definition of one callable function tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    /// Non-empty callable function name exposed to the model and matched during tool-call constraining.
    pub name: String,
    /// Plain-text description explaining to the model when and how to call the tool.
    pub description: String,
    /// JSON Schema object describing the tool's `arguments` payload.
    pub parameters: Value,
}

impl ToolDef {
    /// Build and validate a [`ToolDef`]. `Value::Null` is normalized to
    /// `{"type": "object", "properties": {}}`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Result<Self, String> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err("tool function.name must not be empty".to_string());
        }
        let params = if parameters.is_null() {
            serde_json::json!({ "type": "object", "properties": {} })
        } else if parameters.is_object() {
            parameters
        } else {
            return Err(format!(
                "tool '{name}' function.parameters must be a JSON Schema object"
            ));
        };
        Ok(Self {
            name,
            description: description.into(),
            parameters: params,
        })
    }

    /// Zero-`serde_json` constructor parsing `parameters_json` from `&str`.
    pub fn from_parameters_str(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters_json: Option<&str>,
    ) -> Result<Self, String> {
        let params = match parameters_json.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("null") => serde_json::json!({ "type": "object", "properties": {} }),
            Some(raw) => serde_json::from_str::<Value>(raw)
                .map_err(|e| format!("invalid tool parameters JSON: {e}"))?,
        };
        Self::new(name, description, params)
    }
}

/// Parses and validates an OpenAI `tools` JSON array (`[{"type":"function","function":{...}}]`).
///
/// # Arguments
/// * `val` - optional parsed JSON array of OpenAI tool definitions (`None` or `null` yields an empty list)
///
/// # Returns
/// `Ok(Vec<ToolDef>)` containing each validated function tool definition.
///
/// # Errors
/// Returns `Err(String)` when `val` is not an array, an entry's `type` is not `"function"`, `function.name` is blank, or `function.parameters` is neither `null` nor a JSON object.
pub fn parse_tools_value(val: Option<&Value>) -> Result<Vec<ToolDef>, String> {
    let Some(v) = val else { return Ok(Vec::new()) };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let arr = v
        .as_array()
        .ok_or_else(|| "tools must be an array of tool definitions".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("tools[{i}] must be an object"))?;
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "function" {
            return Err(format!("tools[{i}].type must be 'function', got '{ty}'"));
        }
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("tools[{i}].function must be an object"))?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if name.trim().is_empty() {
            return Err(format!("tools[{i}].function.name must not be empty"));
        }
        let description = func
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let params = match func.get("parameters") {
            None | Some(Value::Null) => serde_json::json!({ "type": "object", "properties": {} }),
            Some(p) if p.is_object() => p.clone(),
            Some(_) => {
                return Err(format!(
                    "tools[{i}].function.parameters must be a JSON Schema object"
                ));
            }
        };
        out.push(ToolDef {
            name,
            description,
            parameters: params,
        });
    }
    Ok(out)
}

/// Zero-`serde_json` `&str` entry point parsing an OpenAI `tools` JSON array.
///
/// # Arguments
/// * `tools_array_json` - optional raw UTF-8 JSON string of the `tools` array (`None`, empty, or `"null"` yields an empty list)
///
/// # Returns
/// `Ok(Vec<ToolDef>)` matching [`parse_tools_value`].
///
/// # Errors
/// Returns `Err(String)` on invalid JSON syntax or any validation failure from [`parse_tools_value`].
pub fn parse_tools_json_str(tools_array_json: Option<&str>) -> Result<Vec<ToolDef>, String> {
    let Some(raw) = tools_array_json.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    if raw == "null" {
        return Ok(Vec::new());
    }
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid tools JSON: {e}"))?;
    parse_tools_value(Some(&val))
}

/// OpenAI `tool_choice` policy.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// `"auto"` (default when `tools` is non-empty): prose or tool call(s).
    #[default]
    Auto,
    /// `"none"`: do not expose or constrain tool calls on this turn.
    None,
    /// `"required"`: force a valid tool call from token 0.
    Required,
    /// `{"type": "function", "function": {"name": "<name>"}}`: force a call to `<name>`.
    Function(String),
}

impl ToolChoice {
    /// Parse and validate `tool_choice` against `tools`.
    pub fn from_value(val: Option<&Value>, tools: &[ToolDef]) -> Result<Self, String> {
        let Some(v) = val else { return Ok(Self::Auto) };
        if v.is_null() {
            return Ok(Self::Auto);
        }
        if let Some(s) = v.as_str() {
            return match s {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" => {
                    if tools.is_empty() {
                        Err("tool_choice 'required' requires non-empty tools".to_string())
                    } else {
                        Ok(Self::Required)
                    }
                }
                other => Err(format!(
                    "unsupported tool_choice '{other}' (expected 'auto', 'none', 'required', or function object)"
                )),
            };
        }
        if let Some(obj) = v.as_object() {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if ty != "function" {
                return Err(format!(
                    "tool_choice.type must be 'function', got '{ty}'"
                ));
            }
            let name = obj
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())
                .ok_or_else(|| "tool_choice.function.name must be a non-empty string".to_string())?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(format!(
                    "tool_choice function '{name}' is not declared in tools"
                ));
            }
            return Ok(Self::Function(name.to_string()));
        }
        Err("tool_choice must be a string or an object".to_string())
    }

    /// Zero-`serde_json` `&str` parser for `tool_choice`.
    pub fn from_json_str(raw: Option<&str>, tools: &[ToolDef]) -> Result<Self, String> {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Auto);
        };
        if s == "null" {
            return Ok(Self::Auto);
        }
        // Accept either bare `"auto"` JSON literal or unquoted `auto` from simple extractors.
        if matches!(s, "auto" | "none" | "required") {
            let quoted = Value::String(s.to_string());
            return Self::from_value(Some(&quoted), tools);
        }
        let val: Value =
            serde_json::from_str(s).map_err(|e| format!("invalid tool_choice JSON: {e}"))?;
        Self::from_value(Some(&val), tools)
    }
}

// ---------------------------------------------------------------------------
// 1. Prompt & conversation-turn formatting helpers
// ---------------------------------------------------------------------------

/// Builds the system-prompt block teaching the model the `<tool_call>` wire
/// format and listing the available tools under [`ToolChoice::Auto`].
///
/// # Arguments
/// * `tools` - slice of declared callable tools
///
/// # Returns
/// Formatted system-prompt block, or an empty string when `tools` is empty.
///
/// # Errors
/// None.
pub fn system_instruction(tools: &[ToolDef]) -> String {
    system_instruction_with_choice(tools, &ToolChoice::Auto)
}

/// Builds the system-prompt block for `tools` and `choice`.
///
/// # Arguments
/// * `tools` - slice of declared callable tools
/// * `choice` - active [`ToolChoice`] policy (`Function(name)` filters the listing to `name`)
///
/// # Returns
/// Formatted system-prompt block, or an empty string when `tools.is_empty()` or `choice == ToolChoice::None`.
///
/// # Errors
/// None.
pub fn system_instruction_with_choice(tools: &[ToolDef], choice: &ToolChoice) -> String {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return String::new();
    }
    let mut body = String::new();
    body.push_str(
        "You have access to the following tools. To call a tool, emit a JSON object inside <tool_call></tool_call> tags in this exact format:\n",
    );
    body.push_str("<tool_call>\n{\"name\": \"<function_name>\", \"arguments\": {<args>}}\n</tool_call>\n\n");
    body.push_str("Available tools:\n");
    for tool in tools {
        if let ToolChoice::Function(target) = choice {
            if &tool.name != target {
                continue;
            }
        }
        let entry = serde_json::json!({
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        });
        if let Ok(line) = serde_json::to_string(&entry) {
            body.push_str(&line);
            body.push('\n');
        }
    }
    match choice {
        ToolChoice::Required => {
            body.push_str(
                "\nYou MUST call one of the available tools now. Respond directly with {\"name\": \"...\", \"arguments\": {...}}.\n",
            );
        }
        ToolChoice::Function(name) => {
            body.push_str(&format!(
                "\nYou MUST call the `{name}` tool now. Respond directly with {{\"name\": \"{name}\", \"arguments\": {{...}}}}.\n"
            ));
        }
        ToolChoice::Auto | ToolChoice::None => {}
    }
    body
}

/// Zero-`serde_json` `&str` helper returning the tool system-prompt block.
///
/// # Arguments
/// * `tools_array_json` - raw UTF-8 JSON array of OpenAI tool definitions
/// * `tool_choice_json` - optional raw JSON (or unquoted `"auto"` / `"none"` / `"required"`) for `tool_choice`
///
/// # Returns
/// `Ok(String)` containing the formatted system-prompt block.
///
/// # Errors
/// Returns `Err(String)` when `tools_array_json` or `tool_choice_json` fails parsing or validation.
pub fn system_instruction_from_str(
    tools_array_json: &str,
    tool_choice_json: Option<&str>,
) -> Result<String, String> {
    let tools = parse_tools_json_str(Some(tools_array_json))?;
    let choice = ToolChoice::from_json_str(tool_choice_json, &tools)?;
    Ok(system_instruction_with_choice(&tools, &choice))
}

/// Renders a historical `role: "assistant"` turn carrying optional `content`
/// and `(tool_name, arguments_json)` tool calls into `<tool_call>` wire format.
///
/// # Arguments
/// * `content` - optional assistant prose preceding the tool calls
/// * `calls` - slice of `(name, arguments_json)` pairs to embed as `<tool_call>` blocks
///
/// # Returns
/// Combined assistant text ready for chat-template rendering.
///
/// # Errors
/// None (non-object `arguments_json` values are safely wrapped as `{"value": ...}`).
pub fn format_assistant_tool_calls(
    content: Option<&str>,
    calls: &[(&str, &str)],
) -> String {
    let mut out = content.unwrap_or_default().to_string();
    for &(name, args_raw) in calls {
        if !out.is_empty() {
            out.push('\n');
        }
        let args_val: Value = serde_json::from_str(args_raw)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| {
                if args_raw.trim().is_empty() {
                    serde_json::json!({})
                } else {
                    serde_json::json!({ "value": args_raw })
                }
            });
        let obj = serde_json::json!({
            "name": name,
            "arguments": args_val,
        });
        out.push_str(TOOL_CALL_OPEN_TAG);
        out.push('\n');
        out.push_str(&obj.to_string());
        out.push('\n');
        out.push_str(TOOL_CALL_CLOSE_TAG);
    }
    out
}

/// Renders a `role: "tool"` result message with its optional `tool_call_id` tag.
///
/// # Arguments
/// * `content` - optional tool output text
/// * `tool_call_id` - optional call identifier correlating the result with an earlier tool call
///
/// # Returns
/// Formatted tool-result text with `[tool_call_id: <id>]` appended when `tool_call_id` is non-empty.
///
/// # Errors
/// None.
pub fn format_tool_result(content: Option<&str>, tool_call_id: Option<&str>) -> String {
    let mut out = content.unwrap_or_default().to_string();
    if let Some(id) = tool_call_id.filter(|s| !s.is_empty()) {
        out.push_str(&format!("\n[tool_call_id: {id}]"));
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Tool-call union JSON Schema compiler
// ---------------------------------------------------------------------------

fn prop(name: &str, node: Arc<Node>, required: bool) -> Prop {
    let mut key_tail = serde_json::to_string(name)
        .expect("a string serializes")
        .into_bytes();
    key_tail.remove(0);
    Prop {
        key_tail: key_tail.into(),
        node,
        required,
    }
}

/// Compiles the union schema accepting both single-object
/// `{"name": "<tool_i>", "arguments": <params_i>}` and array
/// `[{"name": ..., "arguments": ...}, ...]` (`1..=16`) payloads across all
/// tools permitted by `choice`.
///
/// # Arguments
/// * `tools` - slice of declared callable tools
/// * `choice` - active [`ToolChoice`] policy
///
/// # Returns
/// `Some(Arc<Node>)` for the compiled union schema, or `None` when `tools.is_empty()`, `choice == ToolChoice::None`, or no tool matches `ToolChoice::Function`.
///
/// # Errors
/// None.
pub fn compile_tool_call_union(tools: &[ToolDef], choice: &ToolChoice) -> Option<Arc<Node>> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    let mut branches: Vec<Arc<Node>> = Vec::new();
    for tool in tools {
        if let ToolChoice::Function(target) = choice {
            if &tool.name != target {
                continue;
            }
        }
        let name_lit: Arc<[u8]> = serde_json::to_vec(&Value::String(tool.name.clone()))
            .expect("string serializes")
            .into();
        let name_node = Arc::new(Node::Literals(vec![name_lit]));
        let raw_args_node = compile_permissive_for_tools(&tool.parameters);
        // Ensure `arguments` is always a JSON object (never a bare primitive).
        let args_node = match raw_args_node {
            Node::Object { .. } | Node::FreeObject { .. } => Arc::new(raw_args_node),
            _ => Arc::new(json_object()),
        };
        branches.push(Arc::new(Node::Object {
            props: vec![
                prop("name", name_node, true),
                prop("arguments", args_node, true),
            ],
        }));
    }
    let call_object = match branches.len() {
        0 => return None,
        1 => Arc::clone(&branches[0]),
        _ => Arc::new(Node::AnyOf(branches)),
    };
    // Accept BOTH single-object `{"name": ..., "arguments": ...}` (Qwen/ChatML)
    // AND array `[{"name": ..., "arguments": ...}, ...]` (Falcon-3 7B's native
    // `<tool_call>[{...}]</tool_call>` template and Mistral `[TOOL_CALLS][{...}]`,
    // `c-099`). `{` vs `[` is 100% disjoint on the first non-whitespace byte.
    let call_array = Arc::new(Node::Array {
        items: Arc::clone(&call_object),
        min: 1,
        max: Some(16),
    });
    Some(Arc::new(Node::AnyOf(vec![call_object, call_array])))
}

/// Wrap an unwrapped `{"name": ..., "arguments": ...}` union node inside
/// `{"tool_call": <union>}` for models that start `{"tool_call":` directly
/// without `<tool_call>` tags.
fn wrap_legacy_tool_call_node(unwrapped: Arc<Node>) -> Arc<Node> {
    Arc::new(Node::Object {
        props: vec![prop("tool_call", unwrapped, true)],
    })
}

// ---------------------------------------------------------------------------
// 3. Mid-stream grammar-constraining state machine (`ToolGrammarSession`)
// ---------------------------------------------------------------------------

/// Outcome after [`ToolGrammarSession::accept_token`] processes a constrained token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStepOutcome {
    /// Keep generating (either still inside the active JSON object or returned
    /// to watching mode after closing `<tool_call>{...}`).
    Continue,
    /// An allowed EOS token completed a forced (`Required` / `Function`) tool
    /// call; the engine should terminate generation now (`finish_reason = "tool_calls"`).
    StopTurn,
}

struct ActiveCallGuide {
    guide: Guide<Matcher>,
    /// True when triggered mid-stream by `<tool_call>` / `{"tool_call":` (returns
    /// to watching mode on `guide.is_closed()` so `</tool_call>` or a second
    /// parallel `<tool_call>` can follow); false when started at token 0 under
    /// `ToolChoice::Required` / `ToolChoice::Function` (stays in `Step::End`
    /// so the turn terminates cleanly on EOS).
    triggered_mid_stream: bool,
    /// Exact UTF-8 / raw byte count emitted into the constrained JSON payload
    /// since `scanned_up_to` (including any straddling bytes from the trigger
    /// token), so `scanned_up_to` advances to the exact byte after `}` on close.
    emitted_bytes: usize,
}

/// Per-request state machine combining unconstrained prose speed with
/// 100% schema-guaranteed tool-call JSON once `<tool_call>` (or
/// `tool_choice: "required"`) fires.
pub struct ToolGrammarSession {
    index: Arc<TokenIndex>,
    tools: Vec<ToolDef>,
    choice: ToolChoice,
    unwrapped_root: Arc<Node>,
    wrapped_root: Arc<Node>,
    active: Option<ActiveCallGuide>,
    /// Byte offset in decoded output up to which trigger tags have already been
    /// scanned or completed.
    scanned_up_to: usize,
    completed_calls: usize,
    forced_tokens: usize,
}

const LEGACY_TRIGGER: &str = "{\"tool_call\"";
const ALT_OPEN_TAG: &str = "<|tool_call|>";
const SPECIAL_CONTROL_TRIGGERS: &[&str] = &[
    "<tool_call>",
    "<|tool_call|>",
    "[TOOL_CALLS]",
    "<|tool_calls|>",
];

impl ToolGrammarSession {
    /// Build a per-request tool grammar session. Returns `Ok(None)` when
    /// `tools.is_empty()` or `choice == ToolChoice::None`.
    pub fn new(
        index: Arc<TokenIndex>,
        tools: &[ToolDef],
        choice: ToolChoice,
        initial_budget: usize,
    ) -> Result<Option<Self>, String> {
        let Some(unwrapped_root) = compile_tool_call_union(tools, &choice) else {
            return Ok(None);
        };
        let wrapped_root = wrap_legacy_tool_call_node(Arc::clone(&unwrapped_root));

        let active = match choice {
            ToolChoice::Required | ToolChoice::Function(_) => {
                let state = Matcher::new(Arc::clone(&unwrapped_root));
                let guide = Guide::from_matcher_clamped(
                    Arc::clone(&index),
                    &unwrapped_root,
                    state,
                    initial_budget,
                );
                Some(ActiveCallGuide {
                    guide,
                    triggered_mid_stream: false,
                    emitted_bytes: 0,
                })
            }
            ToolChoice::Auto => None,
            ToolChoice::None => return Ok(None),
        };

        Ok(Some(Self {
            index,
            tools: tools.to_vec(),
            choice,
            unwrapped_root,
            wrapped_root,
            active,
            scanned_up_to: 0,
            completed_calls: 0,
            forced_tokens: 0,
        }))
    }

    /// Zero-`serde_json` constructor from raw `tools` and `tool_choice` JSON strings.
    pub fn from_json_strs(
        index: Arc<TokenIndex>,
        tools_array_json: Option<&str>,
        tool_choice_json: Option<&str>,
        initial_budget: usize,
    ) -> Result<Option<Self>, String> {
        let tools = parse_tools_json_str(tools_array_json)?;
        let choice = ToolChoice::from_json_str(tool_choice_json, &tools)?;
        Self::new(index, &tools, choice, initial_budget)
    }

    /// Declared tools on this session.
    pub fn tools(&self) -> &[ToolDef] {
        &self.tools
    }

    /// Active `ToolChoice` policy.
    pub fn choice(&self) -> &ToolChoice {
        &self.choice
    }

    /// Whether the next token MUST be masked through [`Self::mask_logits`].
    /// When `false`, the engine can run its fast unconstrained decode path.
    pub fn is_constraining(&self) -> bool {
        self.active.is_some()
    }

    /// Number of schema-constrained tool-call JSON objects completed so far.
    pub fn completed_calls(&self) -> usize {
        self.completed_calls
    }

    /// Total tokens forced by budget-aware shortest closure across tool calls.
    pub fn forced_tokens(&self) -> usize {
        self.forced_tokens + self.active.as_ref().map_or(0, |a| a.guide.forced_tokens())
    }

    /// Observe a newly sampled token in watching mode (`!self.is_constraining()`),
    /// handling both dedicated control/special tool-opener tokens omitted from
    /// `decoded_text` (such as Qwen `<tool_call>`, Falcon-3 `<|tool_call|>`, or
    /// Mistral/Tekken `[TOOL_CALLS]`) and text-decoded `<tool_call>` /
    /// `{"tool_call"` sequences straddling 1..N normal BPE tokens.
    ///
    /// Returns `true` if grammar constraining just activated on this step.
    pub fn observe_step(
        &mut self,
        token_id: u32,
        raw_token_piece: Option<&str>,
        decoded_text: &str,
        remaining_budget: usize,
    ) -> bool {
        if self.active.is_some() {
            return false;
        }
        if self.index.token_bytes(token_id).is_none() {
            if let Some(piece) = raw_token_piece.map(str::trim) {
                if SPECIAL_CONTROL_TRIGGERS.contains(&piece) {
                    let m0 = Matcher::new_allowing_leading_ws(Arc::clone(&self.unwrapped_root));
                    let guide = Guide::from_matcher_clamped(
                        Arc::clone(&self.index),
                        &self.unwrapped_root,
                        m0,
                        remaining_budget,
                    );
                    self.active = Some(ActiveCallGuide {
                        guide,
                        triggered_mid_stream: true,
                        emitted_bytes: 0,
                    });
                    self.scanned_up_to = decoded_text.len();
                    return true;
                }
            }
        }
        self.observe_decoded_text(decoded_text, remaining_budget)
    }

    /// Inspect `decoded_text` while in watching mode (`!self.is_constraining()`).
    /// If `<tool_call>` / `<|tool_call|>` (or legacy `{"tool_call"`) just
    /// appeared at or after `self.scanned_up_to`, replays any trailing bytes
    /// from the triggering token into a fresh [`Matcher`] and activates grammar
    /// constraining for the subsequent tokens!
    ///
    /// Returns `true` if constraining just activated on this step.
    pub fn observe_decoded_text(&mut self, decoded_text: &str, remaining_budget: usize) -> bool {
        if self.active.is_some() {
            return false;
        }
        let mut scan_from = self.scanned_up_to.min(decoded_text.len());
        while scan_from < decoded_text.len() && !decoded_text.is_char_boundary(scan_from) {
            scan_from += 1;
        }
        let window = &decoded_text[scan_from..];

        // 1. Primary trigger: `<tool_call>` or `<|tool_call|>`
        let tag_hit = [TOOL_CALL_OPEN_TAG, ALT_OPEN_TAG]
            .into_iter()
            .filter_map(|tag| window.find(tag).map(|rel| (rel, tag)))
            .min_by_key(|&(rel, _)| rel);
        if let Some((rel, tag)) = tag_hit {
            let payload_start = scan_from + rel + tag.len();
            let tail = &decoded_text[payload_start..];
            let m0 = Matcher::new_allowing_leading_ws(Arc::clone(&self.unwrapped_root));
            if let Some(m_adv) = m0.feed(tail.as_bytes()) {
                if m_adv.is_closed() {
                    self.completed_calls += 1;
                    self.scanned_up_to = decoded_text.len();
                    return false;
                }
                let guide = Guide::from_matcher_clamped(
                    Arc::clone(&self.index),
                    &self.unwrapped_root,
                    m_adv,
                    remaining_budget,
                );
                self.active = Some(ActiveCallGuide {
                    guide,
                    triggered_mid_stream: true,
                    emitted_bytes: tail.len(),
                });
                self.scanned_up_to = payload_start;
                return true;
            } else {
                // False alarm in prose (e.g. `<tool_call> is a tag...`): advance past it.
                self.scanned_up_to = payload_start;
                return false;
            }
        }

        // 2. Fallback trigger: bare `{"tool_call"` without `<tool_call>`
        if let Some(rel) = window.find(LEGACY_TRIGGER) {
            let brace_start = scan_from + rel;
            let tail = &decoded_text[brace_start..];
            let m0 = Matcher::new(Arc::clone(&self.wrapped_root));
            if let Some(m_adv) = m0.feed(tail.as_bytes()) {
                if m_adv.is_closed() {
                    self.completed_calls += 1;
                    self.scanned_up_to = decoded_text.len();
                    return false;
                }
                let guide = Guide::from_matcher_clamped(
                    Arc::clone(&self.index),
                    &self.wrapped_root,
                    m_adv,
                    remaining_budget,
                );
                self.active = Some(ActiveCallGuide {
                    guide,
                    triggered_mid_stream: true,
                    emitted_bytes: tail.len(),
                });
                self.scanned_up_to = brace_start;
                return true;
            } else {
                self.scanned_up_to = brace_start + LEGACY_TRIGGER.len();
                return false;
            }
        }

        // Keep only a small tail window unscanned so multi-token `<tool_call>`
        // or `{"tool_call"` prefixes straddling token boundaries are caught
        // without rescanning kilobytes of leading prose.
        let keep_tail = TOOL_CALL_OPEN_TAG
            .len()
            .max(ALT_OPEN_TAG.len())
            .max(LEGACY_TRIGGER.len());
        if decoded_text.len() > keep_tail {
            let mut next_scan = decoded_text.len() - keep_tail;
            while next_scan > self.scanned_up_to && !decoded_text.is_char_boundary(next_scan) {
                next_scan -= 1;
            }
            self.scanned_up_to = self.scanned_up_to.max(next_scan);
        }
        false
    }

    /// Mask `logits` in place when constraining is active.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> Option<Step> {
        self.active.as_mut().map(|a| a.guide.mask_logits(logits))
    }

    /// Advance the active tool-call guide on `token` after `mask_logits`.
    pub fn accept_token(
        &mut self,
        token: u32,
        step: Step,
    ) -> Result<ToolStepOutcome, &'static str> {
        let Some(mut act) = self.active.take() else {
            return Ok(ToolStepOutcome::Continue);
        };
        let eos_done = act.guide.accept(token, step)?;
        if !self.index.is_eos(token) {
            act.emitted_bytes += self.index.token_bytes(token).map_or(0, <[u8]>::len);
        }
        if eos_done {
            self.completed_calls += 1;
            self.forced_tokens += act.guide.forced_tokens();
            self.scanned_up_to = self.scanned_up_to.saturating_add(act.emitted_bytes);
            return Ok(ToolStepOutcome::StopTurn);
        }
        if act.guide.is_closed() && act.triggered_mid_stream {
            // The JSON `{...}` inside `<tool_call>` is 100% closed! Advance
            // `scanned_up_to` to the exact byte after `}` (even if a string
            // argument inside `{...}` contained the literal text `<tool_call>`)
            // and return to watching mode so `</tool_call>` + EOS (or another
            // parallel `<tool_call>`) can run at full unconstrained speed.
            self.completed_calls += 1;
            self.forced_tokens += act.guide.forced_tokens();
            self.scanned_up_to = self.scanned_up_to.saturating_add(act.emitted_bytes);
            return Ok(ToolStepOutcome::Continue);
        }
        self.active = Some(act);
        Ok(ToolStepOutcome::Continue)
    }
}

// ---------------------------------------------------------------------------
// 4. Streaming holdback, critical-section check, and tool-call extraction
// ---------------------------------------------------------------------------

/// One parsed, normalized tool call ready for OpenAI JSON / SSE serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Sequential call identifier (such as `"call_0"`) returned to clients and replayed as `tool_call_id`.
    pub id: String,
    /// Name of the invoked tool function.
    pub name: String,
    /// Guaranteed compact JSON object string (`"{...}"`).
    pub arguments: String,
}

fn find_unclosed_bracket_start(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    let mut open_idx = None;
    for (i, ch) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_string => escape = true,
            '"' => in_string = !in_string,
            '[' if !in_string => {
                if depth == 0 {
                    open_idx = Some(i);
                }
                depth += 1;
            }
            ']' if !in_string => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        open_idx = None;
                    }
                }
            }
            _ => {}
        }
    }
    if depth > 0 { open_idx } else { None }
}

/// Returns the prefix of `s` guaranteed not to contain the start of a
/// tool-call JSON object (`{`), unclosed array wrapper (`[`), markdown code
/// fence (`` ` ``), or `<tool_call>` tag (`<`), for live SSE prose holdback.
///
/// # Arguments
/// * `s` - decoded assistant text accumulated so far during streaming
///
/// # Returns
/// Slice of `s` safe to emit immediately as prose content deltas.
///
/// # Errors
/// None.
pub fn stream_safe_prose_prefix(s: &str) -> &str {
    let cut_marker = s.find(['{', '`', '<']);
    let cut_bracket = find_unclosed_bracket_start(s);
    let cut = match (cut_marker, cut_bracket) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    match cut {
        Some(idx) => s[..idx].trim_end(),
        None => s,
    }
}

/// Normalizes a parsed tool-call `arguments` value so `function.arguments` is
/// always a compact JSON object string (`"{...}"`), never empty or
/// double-encoded.
///
/// # Arguments
/// * `val` - optional parsed JSON value from a tool call's `arguments` or `parameters` field
///
/// # Returns
/// Compact JSON object string (`"{}"` when absent/empty, or `{"value": ...}` for non-object values).
///
/// # Errors
/// None.
pub fn normalize_arguments(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                if v.is_object() {
                    serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string())
                } else {
                    serde_json::json!({ "value": v }).to_string()
                }
            } else {
                serde_json::json!({ "value": s }).to_string()
            }
        }
        Some(v @ Value::Object(_)) => {
            serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
        }
        Some(other) => serde_json::json!({ "value": other }).to_string(),
    }
}

/// Extracts the first balanced JSON object (`{...}`) starting from the first
/// `{` in `s`, respecting string literals and backslash escapes.
///
/// # Arguments
/// * `s` - text to scan for a balanced JSON object
///
/// # Returns
/// `Some(String)` containing the balanced `{...}` slice, or `None` if no complete object is found.
///
/// # Errors
/// None.
pub fn extract_json_object(s: &str) -> Option<String> {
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

fn clean_leading_tool_prose(raw: &str) -> String {
    let mut s = raw.trim_end();
    // Strip an opening `[` array wrapper before the first `{` (Falcon-3
    // `<tool_call>[{...}]</tool_call>` or Mistral `[TOOL_CALLS][{...}]`).
    if let Some(stripped) = s.strip_suffix('[') {
        s = stripped.trim_end();
    }
    for tag in SPECIAL_CONTROL_TRIGGERS {
        if let Some(stripped) = s.strip_suffix(tag) {
            s = stripped.trim_end();
        }
    }
    if let Some(fence_pos) = s.rfind("```") {
        let after = &s[fence_pos + 3..];
        if after
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            s = s[..fence_pos].trim_end();
        }
    }
    s.to_string()
}

fn extract_calls_from_value<'a>(
    parsed: &'a Value,
    allowed_tools: Option<&[ToolDef]>,
) -> Vec<(String, Option<&'a Value>)> {
    if let Some(tc) = parsed.get("tool_call") {
        if let Some(arr) = tc.as_array() {
            return arr
                .iter()
                .filter_map(|item| {
                    let name = item.get("name")?.as_str().filter(|n| !n.trim().is_empty())?;
                    Some((
                        name.to_string(),
                        item.get("arguments").or_else(|| item.get("parameters")),
                    ))
                })
                .collect();
        }
        return tc
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .map(|name| {
                vec![(
                    name.to_string(),
                    tc.get("arguments").or_else(|| tc.get("parameters")),
                )]
            })
            .unwrap_or_default();
    }
    if let (Some(map), Some(tools)) = (parsed.as_object(), allowed_tools) {
        let only_tool_keys = map
            .keys()
            .all(|k| matches!(k.as_str(), "name" | "arguments" | "parameters" | "type"));
        if only_tool_keys {
            if let Some(name) = map
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| tools.iter().any(|t| t.name == *name))
            {
                return vec![(
                    name.to_string(),
                    map.get("arguments").or_else(|| map.get("parameters")),
                )];
            }
        }
    }
    Vec::new()
}

/// Parses one or more tool calls from generated `text`, returning
/// `(leading_prose, calls)`.
///
/// Recognizes single-object `<tool_call>{"name": "...", "arguments": ...}</tool_call>`,
/// array `<tool_call>[{"name": "...", "arguments": ...}, ...]</tool_call>`
/// (Falcon-3 / Mistral), unwrapped `{"name": "...", "arguments": ...}` when
/// `allowed_tools` is provided and `name` matches a declared tool, and
/// explicit `{"tool_call": {"name": "...", "arguments"|"parameters": ...}}`
/// (or `{"tool_call": [...]}`).
///
/// # Arguments
/// * `text` - full generated assistant output
/// * `allowed_tools` - optional slice of declared tools used to validate bare `{"name", "arguments"}` payloads
///
/// # Returns
/// `Some((leading_prose, calls))` when at least one valid tool call is extracted, or `None` for plain prose.
///
/// # Errors
/// None.
pub fn parse_tool_calls(
    text: &str,
    allowed_tools: Option<&[ToolDef]>,
) -> Option<(String, Vec<ParsedToolCall>)> {
    let mut calls = Vec::new();
    let mut first_call_start: Option<usize> = None;
    let mut offset = 0usize;
    while offset < text.len() {
        let Some(rel) = text[offset..].find('{') else { break };
        let start = offset + rel;
        if let Some(obj) = extract_json_object(&text[start..]) {
            let obj_len = obj.len();
            if let Ok(parsed) = serde_json::from_str::<Value>(&obj) {
                let extracted = extract_calls_from_value(&parsed, allowed_tools);
                if !extracted.is_empty() {
                    first_call_start.get_or_insert(start);
                    for (name, raw_args) in extracted {
                        let arguments = normalize_arguments(raw_args);
                        let idx = calls.len();
                        calls.push(ParsedToolCall {
                            id: format!("call_{idx}"),
                            name,
                            arguments,
                        });
                    }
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
        let prose = clean_leading_tool_prose(&text[..first_call_start.unwrap_or(0)]);
        Some((prose, calls))
    }
}

/// Serializes `calls` as an OpenAI non-streaming `message.tool_calls` JSON
/// array for zero-`serde_json` engines.
///
/// # Arguments
/// * `calls` - slice of extracted [`ParsedToolCall`] values
///
/// # Returns
/// Compact JSON array string `[{"id":"...","type":"function","function":{"name":"...","arguments":"{...}"}}]`.
///
/// # Errors
/// None.
pub fn to_openai_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    let arr: Vec<Value> = calls
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.arguments,
                }
            })
        })
        .collect();
    Value::Array(arr).to_string()
}

/// Serializes `calls` as an OpenAI streaming `delta.tool_calls` JSON array
/// (with `"index": 0..N`) for zero-`serde_json` engines.
///
/// # Arguments
/// * `calls` - slice of extracted [`ParsedToolCall`] values
///
/// # Returns
/// Compact JSON array string suitable for SSE `choices[0].delta.tool_calls`.
///
/// # Errors
/// None.
pub fn to_openai_stream_delta_json(calls: &[ParsedToolCall]) -> String {
    let arr: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(index, c)| {
            serde_json::json!({
                "index": index,
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.arguments,
                }
            })
        })
        .collect();
    Value::Array(arr).to_string()
}

fn find_unclosed_json_start(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    let mut open_idx = None;
    for (i, ch) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_string => escape = true,
            '"' => in_string = !in_string,
            '{' if !in_string => {
                if depth == 0 {
                    open_idx = Some(i);
                }
                depth += 1;
            }
            '}' if !in_string => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        open_idx = None;
                    }
                }
            }
            _ => {}
        }
    }
    if depth > 0 { open_idx } else { None }
}

/// Reports whether `text` is currently mid-way through a tool-call JSON block
/// (unclosed `{"tool_call": ...`, declared `{"name": "<tool>", ...`, unclosed
/// `[` array wrapper, unclosed `<tool_call>` tag, or just-opened ```` ```json ````
/// fence), returning `false` for ordinary braces in prose or source code.
///
/// # Arguments
/// * `text` - decoded assistant text accumulated so far
/// * `allowed_tools` - optional slice of declared tools for matching `{"name": ...}` prefixes
///
/// # Returns
/// `true` when preempting now would split an active tool-call payload; `false` otherwise.
///
/// # Errors
/// None.
pub fn is_in_critical_section(text: &str, allowed_tools: Option<&[ToolDef]>) -> bool {
    if let Some(open_idx) = find_unclosed_json_start(text) {
        let inner = text[open_idx + 1..].trim_start();
        if inner.is_empty() {
            return true;
        }
        if "\"tool_call\"".starts_with(inner) || inner.starts_with("\"tool_call\"") {
            return true;
        }
        if let Some(tools) = allowed_tools.filter(|t| !t.is_empty()) {
            if "\"name\"".starts_with(inner) {
                return true;
            }
            if let Some(after_key) = inner.strip_prefix("\"name\"") {
                let after_key = after_key.trim_start();
                if after_key.is_empty() {
                    return true;
                }
                if let Some(after_colon) = after_key.strip_prefix(':') {
                    let val_start = after_colon.trim_start();
                    if val_start.is_empty() {
                        return true;
                    }
                    if let Some(name_rest) = val_start.strip_prefix('"') {
                        return match name_rest.find('"') {
                            Some(end_q) => {
                                let candidate = &name_rest[..end_q];
                                tools.iter().any(|t| t.name == candidate)
                            }
                            None => tools.iter().any(|t| t.name.starts_with(name_rest)),
                        };
                    }
                }
            }
        }
        return false;
    }

    if let Some(b_idx) = find_unclosed_bracket_start(text) {
        let inner = text[b_idx + 1..].trim_start();
        if inner.is_empty()
            || (inner.starts_with('{') && parse_tool_calls(inner, allowed_tools).is_some())
        {
            return true;
        }
    }
    if let Some(tag) = text.rfind(TOOL_CALL_OPEN_TAG) {
        let after = &text[tag + TOOL_CALL_OPEN_TAG.len()..];
        if !after.contains(TOOL_CALL_CLOSE_TAG) {
            return true;
        }
    }
    if let Some(lt) = text.rfind('<') {
        let tail = &text[lt..];
        if tail.len() < TOOL_CALL_OPEN_TAG.len() && TOOL_CALL_OPEN_TAG.starts_with(tail) {
            return true;
        }
    }
    if let Some(fence) = text.rfind("```") {
        let tail = &text[fence + 3..];
        if tail.len() <= 12 && (tail.trim().is_empty() || "json".starts_with(tail.trim())) {
            return true;
        }
    }
    false
}
