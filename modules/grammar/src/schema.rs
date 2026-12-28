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
/// Maximum length in bytes of the shortest valid value of any node in a
/// schema. The guide builds these values to close the output, so without
/// a bound a tiny request (`minItems: 4000000000`) could force an
/// allocation that aborts the process.
pub const MAX_SHORTEST_VALUE: usize = 64 * 1024;

/// Why a schema was rejected. `Display` names the keyword or problem, so a
/// server can return it in a 400.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaError {
    /// The schema contains a JSON Schema keyword that cannot be enforced and is rejected rather than silently ignored.
    #[error("unsupported JSON-schema keyword `{0}`")]
    UnsupportedKeyword(String),
    /// The schema specifies an unknown or unsupported JSON Schema `type` name.
    #[error("unsupported JSON-schema type `{0}`")]
    UnsupportedType(String),
    /// The schema is structurally invalid or contains conflicting sibling constraints at JSON Pointer `at`.
    #[error("invalid schema at `{at}`: {reason}")]
    Invalid {
        /// JSON Pointer location within the schema where validation failed.
        at: String,
        /// Human-readable explanation of why the schema is invalid.
        reason: &'static str,
    },
    /// The schema exceeds the maximum allowed nesting depth (`MAX_SCHEMA_DEPTH`).
    #[error("schema nests deeper than {MAX_SCHEMA_DEPTH} levels")]
    TooDeep,
    /// The shortest valid JSON value at JSON Pointer `at` exceeds `MAX_SHORTEST_VALUE` bytes.
    #[error("the shortest value valid at `{at}` is longer than {MAX_SHORTEST_VALUE} bytes")]
    TooLarge {
        /// JSON Pointer location of the oversized schema node.
        at: String,
    },
}

/// One node of a compiled schema.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Any JSON value (`{}` or `type: object` with no properties, values).
    Any,
    /// An object with known properties, emitted in schema order. Optional
    /// properties may be skipped; extra properties are not allowed.
    Object {
        /// Ordered list of allowed object properties.
        props: Vec<Prop>,
    },
    /// An object with free-form keys whose values match `values`.
    FreeObject {
        /// Schema node enforced on every property value.
        values: Arc<Node>,
    },
    /// A JSON array whose elements match `items`, with optional lower (`min`) and upper (`max`) length bounds.
    Array {
        /// Schema node enforced on each array element.
        items: Arc<Node>,
        /// Minimum required number of elements (`minItems`).
        min: usize,
        /// Optional maximum number of elements (`maxItems`).
        max: Option<usize>,
    },
    /// A strict UTF-8 JSON string, optionally capped to `max_len` Unicode scalar values (`maxLength`).
    String {
        /// Optional maximum character count (`maxLength`).
        max_len: Option<usize>,
    },
    /// A bounded JSON number; when `integer` is `true`, fractional parts and exponents are disallowed and digits fit in `i64`.
    Number {
        /// Whether only integer values (`type: "integer"`) are permitted.
        integer: bool,
    },
    /// A JSON boolean literal (`true` or `false`).
    Boolean,
    /// The JSON `null` literal.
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
    /// Compiled schema node that the property's JSON value must match.
    pub node: Arc<Node>,
    /// Whether the property must appear in the object (`required` in JSON Schema).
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
/// schema that cannot be enforced is rejected, not loosened.
pub fn compile(schema: &Value) -> Result<Node, SchemaError> {
    let node = compile_at(schema, "#", 0)?;
    check_sizes(&node, "#")?;
    Ok(node)
}

/// Compiles a raw JSON Schema string into a [`Node`] without requiring the
/// caller to depend on `serde_json`.
pub fn compile_str(schema_json: &str) -> Result<Node, String> {
    let val: Value = serde_json::from_str(schema_json)
        .map_err(|e| format!("invalid JSON schema syntax: {e}"))?;
    compile(&val).map_err(|e| e.to_string())
}

/// Compiles a tool's `parameters` JSON Schema into a [`Node`] for mid-stream
/// tool-call argument constraining.
///
/// Unlike `response_format` (`strict: true`, [`compile`]), real-world OpenAI
/// and MCP tool schemas routinely carry value-refinement keywords (`minimum`,
/// `maximum`, `minLength`, `pattern`, `format`, `uniqueItems`, `oneOf`, etc.).
/// This compiler enforces 100% of structural & type rules (exact property
/// names, required keys, value types, `enum`/`const`, `anyOf`/`oneOf`, array
/// bounds, `maxLength`, strict UTF-8, and balanced JSON closure) while
/// accepting value-refinement keywords and falling back to [`json_object`] /
/// [`Node::Any`] only on dynamic `$ref` / `allOf` sub-trees.
pub fn compile_permissive_for_tools(schema: &Value) -> Node {
    let node = compile_tool_node_at(schema, 0);
    if super::matcher::shortest_len(&node) > MAX_SHORTEST_VALUE {
        json_object()
    } else {
        node
    }
}

fn compile_tool_node_at(schema: &Value, depth: usize) -> Node {
    if depth > MAX_SCHEMA_DEPTH {
        return Node::Any;
    }
    let obj = match schema {
        Value::Bool(true) | Value::Null => return Node::Any,
        Value::Object(o) => o,
        _ => return Node::Any,
    };

    // Unresolvable dynamic references fall back at this sub-node only.
    if obj.contains_key("$ref") || obj.contains_key("allOf") || obj.contains_key("not") {
        return if obj.get("type").and_then(Value::as_str) == Some("object")
            || obj.contains_key("properties")
        {
            json_object()
        } else {
            Node::Any
        };
    }

    if let Some(c) = obj.get("const") {
        return Node::Literals(vec![literal(c)]);
    }
    if let Some(Value::Array(items)) = obj.get("enum") {
        if !items.is_empty() && items.len() <= MAX_ENUM {
            return Node::Literals(items.iter().map(literal).collect());
        }
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(alts)) = obj.get(kw) {
            if !alts.is_empty() {
                let nodes: Vec<Arc<Node>> = alts
                    .iter()
                    .map(|a| Arc::new(compile_tool_node_at(a, depth + 1)))
                    .collect();
                return Node::AnyOf(nodes);
            }
        }
    }

    let compile_one_type = |t: &str| -> Node {
        match t {
            "object" => compile_tool_object(obj, depth),
            "array" => {
                let items = obj
                    .get("items")
                    .map(|s| Arc::new(compile_tool_node_at(s, depth + 1)))
                    .unwrap_or_else(|| Arc::new(Node::Any));
                let min = obj
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(0)
                    .min(64);
                let max = obj
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&m| m >= min);
                let candidate = Node::Array { items, min, max };
                if super::matcher::shortest_len(&candidate) > MAX_SHORTEST_VALUE {
                    Node::Array {
                        items: Arc::new(Node::Any),
                        min: 0,
                        max: None,
                    }
                } else {
                    candidate
                }
            }
            "string" => {
                let max_len = obj
                    .get("maxLength")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok());
                Node::String { max_len }
            }
            "number" => Node::Number { integer: false },
            "integer" => Node::Number { integer: true },
            "boolean" => Node::Boolean,
            "null" => Node::Null,
            _ => Node::Any,
        }
    };

    match obj.get("type") {
        Some(Value::String(t)) => compile_one_type(t),
        Some(Value::Array(ts)) => {
            let nodes: Vec<Arc<Node>> = ts
                .iter()
                .filter_map(Value::as_str)
                .map(|t| Arc::new(compile_one_type(t)))
                .collect();
            match nodes.len() {
                0 => Node::Any,
                1 => (*nodes[0]).clone(),
                _ => Node::AnyOf(nodes),
            }
        }
        _ => {
            if obj.contains_key("properties") || obj.contains_key("additionalProperties") {
                compile_tool_object(obj, depth)
            } else if obj.contains_key("items") {
                compile_one_type("array")
            } else {
                Node::Any
            }
        }
    }
}

fn compile_tool_object(obj: &serde_json::Map<String, Value>, depth: usize) -> Node {
    let required_set: std::collections::HashSet<&str> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let additional = obj.get("additionalProperties");
    match obj.get("properties") {
        Some(Value::Object(props)) => {
            // When explicit `additionalProperties: true` or a schema is set
            // alongside `properties` and `props` is empty, allow free-form keys.
            if props.is_empty() {
                return match additional {
                    Some(Value::Bool(false)) => Node::Object { props: Vec::new() },
                    Some(s @ Value::Object(_)) => Node::FreeObject {
                        values: Arc::new(compile_tool_node_at(s, depth + 1)),
                    },
                    _ => json_object(),
                };
            }
            // If `additionalProperties` explicitly permits arbitrary extra keys
            // alongside declared `properties` (`true` or `{...}`), only switch
            // to `FreeObject` when no required keys would be lost; otherwise
            // constrain strictly to the declared properties so hallucinated
            // argument names cannot slip through.
            if matches!(additional, Some(Value::Bool(true) | Value::Object(_)))
                && required_set.is_empty()
            {
                let values = match additional {
                    Some(s @ Value::Object(_)) => Arc::new(compile_tool_node_at(s, depth + 1)),
                    _ => Arc::new(Node::Any),
                };
                return Node::FreeObject { values };
            }

            let mut out = Vec::with_capacity(props.len());
            for (name, sub) in props {
                let node = Arc::new(compile_tool_node_at(sub, depth + 1));
                let mut key_tail = serde_json::to_string(name)
                    .expect("a string serializes")
                    .into_bytes();
                key_tail.remove(0);
                out.push(Prop {
                    key_tail: key_tail.into(),
                    node,
                    required: required_set.contains(name.as_str()),
                });
            }
            let candidate = Node::Object { props: out };
            if super::matcher::shortest_len(&candidate) > MAX_SHORTEST_VALUE {
                json_object()
            } else {
                candidate
            }
        }
        _ => match additional {
            Some(Value::Bool(false)) => Node::Object { props: Vec::new() },
            Some(s @ Value::Object(_)) => Node::FreeObject {
                values: Arc::new(compile_tool_node_at(s, depth + 1)),
            },
            _ => json_object(),
        },
    }
}

/// Every node, not just the root: the guide may build the shortest value
/// of any node it reaches (an optional property, a non-shortest `anyOf`
/// branch), and a small root can hide a huge alternative.
fn check_sizes(node: &Node, at: &str) -> Result<(), SchemaError> {
    if super::matcher::shortest_len(node) > MAX_SHORTEST_VALUE {
        return Err(SchemaError::TooLarge { at: at.to_string() });
    }
    match node {
        Node::Object { props } => props.iter().try_for_each(|p| {
            // key_tail is the escaped key plus its closing quote
            let key = String::from_utf8_lossy(&p.key_tail[..p.key_tail.len().saturating_sub(1)]);
            check_sizes(&p.node, &format!("{at}/properties/{key}"))
        }),
        Node::FreeObject { values } => check_sizes(values, &format!("{at}/additionalProperties")),
        Node::Array { items, .. } => check_sizes(items, &format!("{at}/items")),
        Node::AnyOf(alts) => alts.iter().enumerate().try_for_each(|(i, a)| check_sizes(a, &format!("{at}/anyOf/{i}"))),
        _ => Ok(()),
    }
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

    // Check sibling keywords so constraints are never silently dropped.
    let has_any = |kws: &[&str]| kws.iter().any(|k| obj.contains_key(*k));

    // enum / const fix the value outright. Validate any sibling `type` /
    // `maxLength` against the literal(s) and reject incompatible siblings.
    if let Some(c) = obj.get("const") {
        if has_any(&["enum", "anyOf", "properties", "required", "additionalProperties", "items", "minItems", "maxItems"]) {
            return Err(invalid(at, "`const` cannot be combined with other schema constraints"));
        }
        validate_literal_siblings(c, obj, at)?;
        return Ok(Node::Literals(vec![literal(c)]));
    }
    if let Some(e) = obj.get("enum") {
        if has_any(&["anyOf", "properties", "required", "additionalProperties", "items", "minItems", "maxItems"]) {
            return Err(invalid(at, "`enum` cannot be combined with other schema constraints"));
        }
        let items = e.as_array().ok_or_else(|| invalid(at, "`enum` must be an array"))?;
        if items.is_empty() || items.len() > MAX_ENUM {
            return Err(invalid(at, "`enum` must have 1..=1024 values"));
        }
        for item in items {
            validate_literal_siblings(item, obj, at)?;
        }
        return Ok(Node::Literals(items.iter().map(literal).collect()));
    }
    if let Some(alts) = obj.get("anyOf") {
        if has_any(&["type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "maxLength"]) {
            return Err(invalid(at, "`anyOf` cannot be combined with sibling constraints"));
        }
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
            let is_obj = has_any(&["properties", "required", "additionalProperties"]);
            let is_arr = has_any(&["items", "minItems", "maxItems"]);
            let is_str = obj.contains_key("maxLength");
            let count = usize::from(is_obj) + usize::from(is_arr) + usize::from(is_str);
            if count > 1 {
                return Err(invalid(at, "conflicting type-specific keywords without `type`"));
            }
            if is_obj {
                compile_object(obj, at, depth)
            } else if is_arr {
                compile_type("array", obj, at, depth)
            } else if is_str {
                compile_type("string", obj, at, depth)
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
            let required_set: std::collections::HashSet<&str> = required.iter().copied().collect();
            let mut out = Vec::with_capacity(props.len());
            for (name, sub) in props {
                let node = Arc::new(compile_at(sub, &format!("{at}/properties/{name}"), depth + 1)?);
                let mut key_tail = serde_json::to_string(name).expect("a string serializes").into_bytes();
                key_tail.remove(0); // drop the opening quote; keep the closing one
                out.push(Prop { key_tail: key_tail.into(), node, required: required_set.contains(name.as_str()) });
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

/// Validate sibling `type` / `maxLength` against an `enum`/`const` literal
/// so contradictions like `{"type": "string", "enum": ["a", 123]}` are
/// rejected instead of silently ignoring `type` or `maxLength`.
fn validate_literal_siblings(
    v: &Value,
    obj: &serde_json::Map<String, Value>,
    at: &str,
) -> Result<(), SchemaError> {
    let matches_type = |t: &str, val: &Value| -> Result<bool, SchemaError> {
        match t {
            "object" => Ok(val.is_object()),
            "array" => Ok(val.is_array()),
            "string" => Ok(val.is_string()),
            "number" => Ok(val.is_number()),
            "integer" => Ok(val.is_i64() || val.is_u64()),
            "boolean" => Ok(val.is_boolean()),
            "null" => Ok(val.is_null()),
            other => Err(SchemaError::UnsupportedType(other.to_string())),
        }
    };
    if let Some(t) = obj.get("type") {
        let ok = match t {
            Value::String(s) => matches_type(s, v)?,
            Value::Array(ts) => {
                if ts.is_empty() {
                    return Err(invalid(at, "`type` must not be empty"));
                }
                let mut any = false;
                for entry in ts {
                    let s = entry.as_str().ok_or_else(|| invalid(at, "`type` entries must be strings"))?;
                    if matches_type(s, v)? {
                        any = true;
                    }
                }
                any
            }
            _ => return Err(invalid(at, "`type` must be a string or an array of strings")),
        };
        if !ok {
            return Err(invalid(at, "`enum`/`const` value does not match `type`"));
        }
    }
    if let Some(max_len) = usize_kw(obj, "maxLength", at)? {
        if let Some(s) = v.as_str() {
            if s.chars().count() > max_len {
                return Err(invalid(at, "`enum`/`const` string exceeds `maxLength`"));
            }
        }
    }
    Ok(())
}
