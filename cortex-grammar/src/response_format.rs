//! OpenAI-compatible `response_format`, shared across `cortex-server`,
//! `cortex-local`, and `ternary-rs` (`bitnet-serve`) so every engine enforces
//! identical JSON Schema semantics and error messages.

use std::sync::Arc;

use serde_json::Value;

use super::schema::{compile, json_object, Node};

/// Standard OpenAI-compatible HTTP `400` error `type` for `response_format`
/// validation failures.
pub const ERROR_TYPE: &str = "invalid_response_format";

/// Parses `response_format`. `Ok(None)` = plain text (absent or
/// `{"type": "text"}`); `{"type": "json_object"}` = any JSON object;
/// `{"type": "json_schema", "json_schema": {"schema": {...}}}` = that schema.
///
/// # Errors
/// A message naming the problem (unknown type, missing schema, or a schema
/// keyword that cannot be enforced). Callers return it as a `400` client error
/// with `error.type = ERROR_TYPE` (`"invalid_response_format"`).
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

/// The instruction added to the system turn under structured output. The
/// constraint guarantees the syntax; this tells the model what to write.
pub fn instruction(rf: &Value) -> String {
    match rf.get("json_schema").and_then(|j| j.get("schema")) {
        Some(schema) => format!(
            "Respond with a single JSON value and nothing else. It must match this JSON Schema:\n{}",
            serde_json::to_string(schema).unwrap_or_default()
        ),
        None => "Respond with a single JSON object and nothing else.".to_string(),
    }
}

/// `&str` entry point for [`parse`] so engines with their own zero-dep JSON
/// request parser (e.g. `ternary-rs`) do not need `serde_json` in their own
/// `Cargo.toml`.
pub fn parse_str(rf_json: Option<&str>) -> Result<Option<Arc<Node>>, String> {
    let Some(raw) = rf_json else { return Ok(None) };
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| format!("response_format: invalid JSON: {e}"))?;
    parse(Some(&val))
}

/// `&str` entry point for [`instruction`] (returns `Ok(None)` when `rf_json`
/// is `None`, `"null"`, or `{"type": "text"}`, and `Ok(Some(prompt_hint))`
/// when `json_object` or `json_schema` is active).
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
