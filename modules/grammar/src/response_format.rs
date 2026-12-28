//! OpenAI-compatible `response_format`, shared across `cortex-server`,
//! `cortex-local`, and `ternary-rs` (`bitnet-serve`) so every engine enforces
//! identical JSON Schema semantics and error messages.

use std::sync::Arc;

use serde_json::Value;

use super::schema::{compile, json_object, Node};

/// Standard OpenAI-compatible HTTP `400` error `type` for `response_format`
/// validation failures.
///
/// # Arguments
/// Not applicable (constant).
///
/// # Returns
/// `"invalid_response_format"`.
///
/// # Errors
/// None of its own.
pub const ERROR_TYPE: &str = "invalid_response_format";

/// Parses and compiles an OpenAI `response_format` JSON value into a schema
/// root [`Node`].
///
/// # Arguments
/// * `rf` - optional parsed `response_format` JSON object: `None` or
///   `{"type": "text"}` disables constraining, `{"type": "json_object"}`
///   matches any JSON object, and
///   `{"type": "json_schema", "json_schema": {"schema": {...}}}` compiles the
///   given JSON Schema strictly
///
/// # Returns
/// `Ok(None)` for plain text, or `Ok(Some(Arc<Node>))` when structured JSON
/// constraining is active.
///
/// # Errors
/// Returns `Err(String)` naming the problem (missing/unknown `type`, missing
/// `json_schema.schema`, or an unsupported/invalid JSON Schema keyword).
/// Callers return it as an HTTP `400` with `error.type = ERROR_TYPE`.
pub fn parse(rf: Option<&Value>) -> Result<Option<Arc<Node>>, String> {
    let Some(rf) = rf else { return Ok(None) };
    let ty = rf
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or("response_format needs a string `type`")?;
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(Arc::new(json_object()))),
        "json_schema" => {
            let schema = rf
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .ok_or("response_format json_schema needs `json_schema.schema`")?;
            compile(schema)
                .map(|n| Some(Arc::new(n)))
                .map_err(|e| format!("response_format: {e}"))
        }
        other => Err(format!(
            "response_format type `{other}` is not supported (use text, json_object or json_schema)"
        )),
    }
}

/// Builds the system-prompt instruction added under structured output so the
/// model knows what JSON shape to emit while the grammar guarantees syntax.
///
/// # Arguments
/// * `rf` - parsed `response_format` JSON object (`json_object` or
///   `json_schema`)
///
/// # Returns
/// A prompt instruction string embedding the compact JSON Schema when
/// `json_schema.schema` is present, or a generic JSON-object instruction
/// otherwise.
///
/// # Errors
/// None.
pub fn instruction(rf: &Value) -> String {
    match rf.get("json_schema").and_then(|j| j.get("schema")) {
        Some(schema) => format!(
            "Respond with a single JSON value and nothing else. It must match this JSON Schema:\n{}",
            serde_json::to_string(schema).unwrap_or_default()
        ),
        None => "Respond with a single JSON object and nothing else.".to_string(),
    }
}

/// Zero-`serde_json` `&str` entry point for [`parse`] so engines with their
/// own request parser (such as `ternary-rs`) do not need `serde_json` in
/// their own `Cargo.toml`.
///
/// # Arguments
/// * `rf_json` - optional raw UTF-8 JSON string of the `response_format` field
///
/// # Returns
/// `Ok(None)` when `rf_json` is `None` or `{"type": "text"}`, or
/// `Ok(Some(Arc<Node>))` when structured output is active.
///
/// # Errors
/// Returns `Err(String)` when `rf_json` is invalid JSON or fails [`parse`].
pub fn parse_str(rf_json: Option<&str>) -> Result<Option<Arc<Node>>, String> {
    let Some(raw) = rf_json else { return Ok(None) };
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| format!("response_format: invalid JSON: {e}"))?;
    parse(Some(&val))
}

/// Zero-`serde_json` `&str` entry point for [`instruction`].
///
/// # Arguments
/// * `rf_json` - raw UTF-8 JSON string of the `response_format` field
///
/// # Returns
/// `Ok(None)` when `rf_json` is `"null"` or `{"type": "text"}`, or
/// `Ok(Some(prompt_hint))` when `json_object` or `json_schema` is active.
///
/// # Errors
/// Returns `Err(String)` when `rf_json` is invalid JSON or fails [`parse`].
pub fn instruction_str(rf_json: &str) -> Result<Option<String>, String> {
    let val: Value = serde_json::from_str(rf_json)
        .map_err(|e| format!("response_format: invalid JSON: {e}"))?;
    if val.is_null() {
        return Ok(None);
    }
    match parse(Some(&val))? {
        Some(_) => Ok(Some(instruction(&val))),
        None => Ok(None),
    }
}
