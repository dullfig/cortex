//! JSON schema (supported subset) -> [`Node`] tree.
//!
//! A schema is untrusted input (it arrives in a request body): every
//! unsupported keyword is an error naming it, never silently ignored, and
//! nesting depth is bounded.

use std::sync::Arc;

use serde_json::Value;

/// Maximum nesting depth of a schema (objects / arrays / anyOf).
pub const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum number of `enum` / `const` alternatives at one node.
pub const MAX_ENUM: usize = 1024;

/// Why a schema was rejected. `Display` names the keyword or problem, so a
/// server can return it in a 400.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaError {
    #[error("unsupported JSON-schema keyword `{0}`")]
    UnsupportedKeyword(String),
    #[error("unsupported JSON-schema type `{0}`")]
    UnsupportedType(String),
    #[error("invalid schema at `{at}`: {reason}")]
    Invalid { at: String, reason: &'static str },
    #[error("schema nests deeper than {MAX_SCHEMA_DEPTH} levels")]
    TooDeep,
}

/// One node of a compiled schema.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Any JSON value (`{}` or `type: object` with no properties, values).
    Any,
    /// An object with known properties, emitted in schema order. Optional
    /// properties may be skipped; extra properties are not allowed.
    Object { props: Vec<Prop> },
    /// An object with free-form keys whose values match `values`.
    FreeObject { values: Arc<Node> },
    Array { items: Arc<Node>, min: usize, max: Option<usize> },
    String { max_len: Option<usize> },
    Number { integer: bool },
    Boolean,
    Null,
    /// One of these exact JSON values, compared as their compact
    /// serialization (from `enum` / `const`).
    Literals(Vec<Arc<[u8]>>),
    /// The value matches at least one alternative.
    AnyOf(Vec<Arc<Node>>),
}

/// A property of a schema object.
#[derive(Debug, Clone, PartialEq)]
pub struct Prop {
    /// The key as it appears in JSON, quotes excluded but escaped, followed
    /// by the closing quote: what must follow the opening `"`.
    pub key_tail: Arc<[u8]>,
    pub node: Arc<Node>,
    pub required: bool,
}

/// Annotation keywords that do not constrain the output: accepted, ignored.
const ANNOTATIONS: &[&str] = &[
    "title", "description", "$schema", "$id", "$comment", "default", "examples", "deprecated",
    "readOnly", "writeOnly",
];

/// Compiles a JSON schema into a [`Node`].
///
/// # Arguments
/// * `schema` - the schema, as parsed JSON
///
/// # Errors
/// [`SchemaError`] naming the unsupported keyword or invalid part. A
/// schema cortex cannot enforce is rejected, not loosened.
pub fn compile(schema: &Value) -> Result<Node, SchemaError> {
    compile_at(schema, "#", 0)
}

/// The schema for OpenAI's `{"type": "json_object"}`: any JSON object.
pub fn json_object() -> Node {
    Node::FreeObject { values: Arc::new(Node::Any) }
}

fn invalid(at: &str, reason: &'static str) -> SchemaError {
    SchemaError::Invalid { at: at.to_string(), reason }
}

fn compile_at(schema: &Value, at: &str, depth: usize) -> Result<Node, SchemaError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaError::TooDeep);
    }
    let obj = match schema {
        Value::Bool(true) => return Ok(Node::Any),
        Value::Object(o) => o,
        _ => return Err(invalid(at, "a schema must be an object")),
    };

    const KNOWN: &[&str] = &[
        "type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
        "maxLength", "enum", "const", "anyOf", "strict", "name",
    ];
    for key in obj.keys() {
        if !KNOWN.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
            return Err(SchemaError::UnsupportedKeyword(key.clone()));
        }
    }

    // enum / const fix the value outright.
    if let Some(c) = obj.get("const") {
        return Ok(Node::Literals(vec![literal(c)]));
    }
    if let Some(e) = obj.get("enum") {
        let items = e.as_array().ok_or_else(|| invalid(at, "`enum` must be an array"))?;
        if items.is_empty() || items.len() > MAX_ENUM {
            return Err(invalid(at, "`enum` must have 1..=1024 values"));
        }
        return Ok(Node::Literals(items.iter().map(literal).collect()));
    }
    if let Some(alts) = obj.get("anyOf") {
        let alts = alts.as_array().ok_or_else(|| invalid(at, "`anyOf` must be an array"))?;
        if alts.is_empty() {
            return Err(invalid(at, "`anyOf` must not be empty"));
        }
        let nodes = alts
            .iter()
            .enumerate()
            .map(|(i, a)| compile_at(a, &format!("{at}/anyOf/{i}"), depth + 1).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Node::AnyOf(nodes));
    }

    match obj.get("type") {
        None => {
            if obj.contains_key("properties") {
                compile_object(obj, at, depth)
            } else {
                Ok(Node::Any)
            }
        }
        Some(Value::String(t)) => compile_type(t, obj, at, depth),
        Some(Value::Array(ts)) => {
            // ["string", "null"] etc.
            let nodes = ts
                .iter()
                .map(|t| {
                    let t = t.as_str().ok_or_else(|| invalid(at, "`type` entries must be strings"))?;
                    compile_type(t, obj, at, depth).map(Arc::new)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if nodes.is_empty() {
                return Err(invalid(at, "`type` must not be empty"));
            }
            Ok(if nodes.len() == 1 { (*nodes[0]).clone() } else { Node::AnyOf(nodes) })
        }
        Some(_) => Err(invalid(at, "`type` must be a string or an array of strings")),
    }
}

fn compile_type(t: &str, obj: &serde_json::Map<String, Value>, at: &str, depth: usize) -> Result<Node, SchemaError> {
    match t {
        "object" => compile_object(obj, at, depth),
        "array" => {
            let items = match obj.get("items") {
                Some(s) => Arc::new(compile_at(s, &format!("{at}/items"), depth + 1)?),
                None => Arc::new(Node::Any),
            };
            let min = usize_kw(obj, "minItems", at)?.unwrap_or(0);
            let max = usize_kw(obj, "maxItems", at)?;
            if max.is_some_and(|m| m < min) {
                return Err(invalid(at, "`maxItems` is below `minItems`"));
            }
            Ok(Node::Array { items, min, max })
        }
        "string" => Ok(Node::String { max_len: usize_kw(obj, "maxLength", at)? }),
        "number" => Ok(Node::Number { integer: false }),
        "integer" => Ok(Node::Number { integer: true }),
        "boolean" => Ok(Node::Boolean),
        "null" => Ok(Node::Null),
        other => Err(SchemaError::UnsupportedType(other.to_string())),
    }
}

fn compile_object(obj: &serde_json::Map<String, Value>, at: &str, depth: usize) -> Result<Node, SchemaError> {
    let required: Vec<&str> = match obj.get("required") {
        None => Vec::new(),
        Some(Value::Array(r)) => r
            .iter()
            .map(|v| v.as_str().ok_or_else(|| invalid(at, "`required` entries must be strings")))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(invalid(at, "`required` must be an array")),
    };
    let additional = obj.get("additionalProperties");
    match obj.get("properties") {
        None => {
            // Free-form object: `additionalProperties` (a schema) types the values.
            let values = match additional {
                None | Some(Value::Bool(true)) => Arc::new(Node::Any),
                Some(Value::Bool(false)) => return Ok(Node::Object { props: Vec::new() }),
                Some(s) => Arc::new(compile_at(s, &format!("{at}/additionalProperties"), depth + 1)?),
            };
            if !required.is_empty() {
                return Err(invalid(at, "`required` needs `properties`"));
            }
            Ok(Node::FreeObject { values })
        }
        Some(Value::Object(props)) => {
            match additional {
                None | Some(Value::Bool(false)) => {}
                Some(_) => {
                    return Err(SchemaError::UnsupportedKeyword(
                        "additionalProperties (with properties; only false is supported)".into(),
                    ))
                }
            }
            for r in &required {
                if !props.contains_key(*r) {
                    return Err(invalid(at, "`required` names a property that is not in `properties`"));
                }
            }
            let mut out = Vec::with_capacity(props.len());
            for (name, sub) in props {
                let node = Arc::new(compile_at(sub, &format!("{at}/properties/{name}"), depth + 1)?);
                let mut key_tail = serde_json::to_string(name).expect("a string serializes").into_bytes();
                key_tail.remove(0); // drop the opening quote; keep the closing one
                out.push(Prop { key_tail: key_tail.into(), node, required: required.contains(&name.as_str()) });
            }
            Ok(Node::Object { props: out })
        }
        Some(_) => Err(invalid(at, "`properties` must be an object")),
    }
}

fn usize_kw(obj: &serde_json::Map<String, Value>, kw: &'static str, at: &str) -> Result<Option<usize>, SchemaError> {
    match obj.get(kw) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| invalid(at, "count keywords must be non-negative integers")),
    }
}

/// Compact JSON serialization of a literal value (for enum / const).
fn literal(v: &Value) -> Arc<[u8]> {
    serde_json::to_vec(v).expect("a JSON value serializes").into()
}
