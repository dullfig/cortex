use std::sync::Arc;

use serde_json::json;

use super::*;

fn matcher(schema: serde_json::Value) -> Matcher {
    Matcher::new(Arc::new(compile(&schema).expect("schema compiles")))
}

/// Complete and valid.
fn accepts(schema: serde_json::Value, doc: &str) -> bool {
    matcher(schema).feed(doc.as_bytes()).is_some_and(|m| m.is_complete())
}

/// Every prefix must stay alive (no dead ends on a valid document), and
/// the incomplete prefixes must not claim to be complete.
fn assert_valid_and_live(schema: serde_json::Value, doc: &str) {
    let m = matcher(schema);
    let bytes = doc.as_bytes();
    for i in 0..bytes.len() {
        assert!(m.feed(&bytes[..i]).is_some(), "prefix {:?} of {doc:?} rejected", String::from_utf8_lossy(&bytes[..i]));
    }
    assert!(m.feed(bytes).is_some_and(|m| m.is_complete()), "{doc:?} not accepted as complete");
}

fn traveler_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "properties": {
            "po_number": {"type": "string", "maxLength": 20},
            "part": {"type": "string"},
            "quantity": {"type": "integer"},
            "material": {"type": "string", "enum": ["6061-T6", "7075-T6", "304SS"]},
            "rush": {"type": "boolean"},
            "notes": {"type": ["string", "null"]},
            "operations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "seq": {"type": "integer"},
                        "op": {"type": "string"},
                        "minutes": {"type": "number"}
                    },
                    "required": ["seq", "op"]
                }
            }
        },
        "required": ["po_number", "part", "quantity", "material", "operations"]
    })
}

#[test]
fn accepts_a_full_traveler_compact_and_pretty() {
    let compact = r#"{"po_number":"4471","part":"1042-B","quantity":50,"material":"6061-T6","rush":false,"notes":null,"operations":[{"seq":10,"op":"Turn bore","minutes":12.5},{"seq":20,"op":"Deburr"}]}"#;
    assert_valid_and_live(traveler_schema(), compact);
    let v: serde_json::Value = serde_json::from_str(compact).unwrap();
    let pretty = serde_json::to_string_pretty(&v).unwrap();
    assert_valid_and_live(traveler_schema(), &pretty);
}

#[test]
fn optional_properties_may_be_skipped_required_may_not() {
    let s = traveler_schema();
    // rush and notes are optional: skipping them is fine.
    assert!(accepts(s.clone(), r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"x"}]}"#));
    // quantity is required.
    assert!(!accepts(s.clone(), r#"{"po_number":"1","part":"p","material":"304SS","operations":[{"seq":1,"op":"x"}]}"#));
    // Cannot close before required properties are written.
    assert!(matcher(s.clone()).feed(br#"{"po_number":"1"}"#).is_none());
    // Extra / unknown properties are rejected.
    assert!(matcher(s.clone()).feed(br#"{"customer":"#).is_none());
    // Order is the schema's.
    assert!(matcher(s).feed(br#"{"part":"#).is_none());
}

#[test]
fn values_must_match_their_types() {
    let s = traveler_schema();
    let pre = r#"{"po_number":"1","part":"p","quantity":"#;
    assert!(matcher(s.clone()).feed(format!("{pre}\"fifty\"").as_bytes()).is_none(), "string where an integer belongs");
    assert!(matcher(s.clone()).feed(format!("{pre}5.5").as_bytes()).is_none(), "fraction in an integer");
    assert!(matcher(s.clone()).feed(format!("{pre}05").as_bytes()).is_none(), "leading zero");
    assert!(matcher(s.clone()).feed(format!("{pre}N/A").as_bytes()).is_none());
    let mat = r#"{"po_number":"1","part":"p","quantity":1,"material":"#;
    assert!(matcher(s.clone()).feed(format!("{mat}\"aluminum\"").as_bytes()).is_none(), "value outside the enum");
    assert!(matcher(s).feed(format!("{mat}\"7075-T6\"").as_bytes()).is_some());
}

#[test]
fn strings_handle_escapes_unicode_and_max_length() {
    let s = json!({"type": "string", "maxLength": 5});
    assert!(accepts(s.clone(), r#""abcde""#));
    assert!(!accepts(s.clone(), r#""abcdef""#));
    assert!(accepts(s.clone(), r#""a\"b\n""#), "escapes count as one character");
    assert!(accepts(s.clone(), r#""été""#));
    assert!(accepts(s.clone(), "\"日本語\""), "multi-byte characters count once");
    assert!(!accepts(json!({"type": "string"}), "\"a\u{1}b\""), "raw control characters");
    assert!(!accepts(json!({"type": "string"}), r#""\x""#), "invalid escape");
    assert!(!accepts(json!({"type": "string"}), r#""\u12g4""#), "bad hex");
}

#[test]
fn numbers_follow_json_grammar() {
    let n = json!({"type": "number"});
    for ok in ["0", "-0", "12", "-3.25", "1e9", "2.5E-3", "0.0"] {
        assert!(accepts(n.clone(), ok), "{ok}");
    }
    for bad in ["01", "1.", ".5", "+1", "1e", "--1", "1.2.3"] {
        assert!(!accepts(n.clone(), bad), "{bad}");
    }
    let i = json!({"type": "integer"});
    assert!(accepts(i.clone(), "-42"));
    assert!(!accepts(i, "4.0"));
}

#[test]
fn enums_of_numbers_with_shared_prefixes() {
    let s = json!({"enum": [1, 12, 123]});
    for ok in ["1", "12", "123"] {
        assert!(accepts(s.clone(), ok), "{ok}");
    }
    assert!(!accepts(s.clone(), "124"));
    // Inside an array the literal must be able to end before ',' / ']'.
    let a = json!({"type": "array", "items": {"enum": [1, 12]}});
    assert_valid_and_live(a.clone(), "[1,12,1]");
    assert!(!accepts(a, "[13]"));
}

#[test]
fn arrays_respect_min_and_max() {
    let s = json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2});
    assert!(!accepts(s.clone(), "[]"));
    assert!(accepts(s.clone(), "[1]"));
    assert!(accepts(s.clone(), "[1, 2]"));
    assert!(matcher(s).feed(b"[1,2,").is_none(), "a third item is impossible");
}

#[test]
fn any_of_and_type_lists() {
    let s = json!({"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]});
    for ok in [r#""x""#, "7", "null"] {
        assert!(accepts(s.clone(), ok), "{ok}");
    }
    assert!(!accepts(s, "true"));
}

#[test]
fn json_object_mode_accepts_any_object_only() {
    let m = Matcher::new(Arc::new(json_object()));
    let doc = br#"{"a": [1, {"b": null}], "c": "d", "e": -1.5e3, "f": true}"#;
    assert!(m.feed(doc).is_some_and(|m| m.is_complete()));
    assert!(m.feed(b"[1]").is_none(), "must be an object");
    assert!(m.feed(b"Here is the JSON").is_none(), "no preamble");
}

#[test]
fn whitespace_runs_are_bounded() {
    let s = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let ok = format!("{{{}\"a\": 1}}", " ".repeat(matcher::MAX_WS_RUN as usize));
    assert!(accepts(s.clone(), &ok));
    let too_much = format!("{{{}", " ".repeat(matcher::MAX_WS_RUN as usize + 1));
    assert!(matcher(s).feed(too_much.as_bytes()).is_none());
}

#[test]
fn numbers_are_bounded_without_dead_ends() {
    let n = json!({"type": "number"});
    let max = matcher::MAX_NUMBER_LEN as usize;
    assert!(accepts(n.clone(), &"9".repeat(max)));
    assert!(!accepts(n.clone(), &"9".repeat(max + 1)));
    // A state that could not be finished within the bound is never entered:
    // after max-2 digits, "e" (needing a digit after it) is still fine...
    let m = matcher(n.clone());
    assert!(m.feed(format!("{}e", "9".repeat(max - 2)).as_bytes()).is_some());
    // ...but after max-1 digits it would be a dead end, so it is refused.
    assert!(m.feed(format!("{}e", "9".repeat(max - 1)).as_bytes()).is_none());
}

#[test]
fn a_finished_document_allows_only_trailing_whitespace() {
    let s = json!({"type": "integer"});
    let m = matcher(s).feed(b"{").is_none();
    assert!(m);
    let obj = json!({"type": "object"});
    let done = matcher(obj).feed(b"{}").unwrap();
    assert!(done.is_complete());
    assert!(done.feed(b"\n").is_some());
    assert!(done.feed(b"x").is_none());
}

#[test]
fn unsupported_or_invalid_schemas_are_named_errors() {
    let err = |s: serde_json::Value| compile(&s).unwrap_err().to_string();
    assert!(err(json!({"type": "string", "pattern": "^a"})).contains("pattern"));
    assert!(err(json!({"$ref": "#/defs/x"})).contains("$ref"));
    assert!(err(json!({"type": "date"})).contains("date"));
    assert!(err(json!({"type": "object", "properties": {"a": {}}, "required": ["b"]})).contains("required"));
    assert!(err(json!({"enum": []})).contains("enum"));
    assert!(err(json!({"type": "array", "minItems": 3, "maxItems": 1})).contains("maxItems"));
    assert!(err(json!(5)).contains("must be an object"));
    // Depth is bounded.
    let mut deep = json!({"type": "integer"});
    for _ in 0..40 {
        deep = json!({"type": "array", "items": deep});
    }
    assert_eq!(compile(&deep).unwrap_err(), SchemaError::TooDeep);
    // Annotations are fine.
    assert!(compile(&json!({"type": "string", "description": "the PO number", "title": "PO"})).is_ok());
}

#[test]
fn every_serialized_value_is_accepted_by_any() {
    // Round-trip a varied set of documents through the generic matcher.
    let docs = [
        json!({"a": 1}),
        json!([1, "two", null, true, false, -3.5, {"x": [[]]}]),
        json!({"unicode": "Grüße 日本", "esc": "line\nbreak \"quoted\" \\ /", "num": 1.0e-7}),
        json!({"empty_obj": {}, "empty_arr": [], "nested": {"deep": {"deeper": [1, [2, [3]]]}}}),
    ];
    for d in docs {
        for text in [serde_json::to_string(&d).unwrap(), serde_json::to_string_pretty(&d).unwrap()] {
            assert_valid_and_live(json!({}), &text);
        }
    }
}

/// Random walks over all 256 byte values: whenever no byte can continue,
/// the document must be complete. A live state with no way forward would
/// trap the model mid-answer.
#[test]
fn random_walks_never_hit_a_dead_end() {
    let schemas = [
        traveler_schema(),
        json!({}),
        json!({"type": "array", "items": {"enum": [1, 12, "a", null]}, "maxItems": 4}),
        json!({"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 2}, {"type": "boolean"}]}),
        json!({"type": "object", "properties": {"x": {"type": "string", "maxLength": 0}, "y": {"type": "integer"}}}),
    ];
    for (si, schema) in schemas.into_iter().enumerate() {
        let mut completed = 0;
        for seed in 1..=40u64 {
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (si as u64);
            let mut m = matcher(schema.clone());
            for _ in 0..600 {
                let allowed: Vec<u8> = (0..=255u8).filter(|&b| m.feed(&[b]).is_some()).collect();
                if allowed.is_empty() {
                    assert!(m.is_complete(), "schema {si} seed {seed}: live state with no way forward");
                    completed += 1;
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Bias toward structure (closing quotes, brackets, commas,
                // short literals) so walks get deep into the schema instead
                // of typing one string forever; never whitespace by choice.
                let structural: Vec<u8> =
                    allowed.iter().copied().filter(|b| b"\"{}[],:0123456789-.etfnrul".contains(b)).collect();
                let other: Vec<u8> = allowed.iter().copied().filter(|b| !b" \n\r\t".contains(b)).collect();
                let pool = if !structural.is_empty() && rng % 4 != 0 {
                    structural
                } else if !other.is_empty() {
                    other
                } else {
                    allowed
                };
                let b = pool[((rng >> 8) % pool.len() as u64) as usize];
                m = m.feed(&[b]).unwrap();
                if m.is_complete() && rng % 3 == 0 {
                    completed += 1;
                    break;
                }
            }
        }
        assert!(completed >= 10, "schema {si}: only {completed}/40 walks reached a complete document");
    }
}
