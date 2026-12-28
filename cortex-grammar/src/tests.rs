use std::sync::Arc;

use serde_json::json;

use super::*;

fn matcher(schema: serde_json::Value) -> Matcher {
    Matcher::new(Arc::new(compile(&schema).expect("schema compiles")))
}

fn accepts(schema: serde_json::Value, doc: &str) -> bool {
    matcher(schema).feed(doc.as_bytes()).is_some_and(|m| m.is_complete())
}

fn assert_valid_and_live(schema: serde_json::Value, doc: &str) {
    let m = matcher(schema);
    let bytes = doc.as_bytes();
    for i in 0..bytes.len() {
        assert!(
            m.feed(&bytes[..i]).is_some(),
            "prefix {:?} of {doc:?} rejected",
            String::from_utf8_lossy(&bytes[..i])
        );
    }
    assert!(
        m.feed(bytes).is_some_and(|m| m.is_complete()),
        "{doc:?} not accepted as complete"
    );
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
    assert!(accepts(s.clone(), r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"x"}]}"#));
    assert!(!accepts(s.clone(), r#"{"po_number":"1","part":"p","material":"304SS","operations":[{"seq":1,"op":"x"}]}"#));
    assert!(matcher(s.clone()).feed(br#"{"po_number":"1"}"#).is_none());
    assert!(matcher(s.clone()).feed(br#"{"customer":"#).is_none());
    assert!(matcher(s).feed(br#"{"part":"#).is_none());
}

#[test]
fn values_must_match_their_types() {
    let s = traveler_schema();
    let pre = r#"{"po_number":"1","part":"p","quantity":"#;
    assert!(matcher(s.clone()).feed(format!("{pre}\"fifty\"").as_bytes()).is_none());
    assert!(matcher(s.clone()).feed(format!("{pre}5.5").as_bytes()).is_none());
    assert!(matcher(s.clone()).feed(format!("{pre}05").as_bytes()).is_none());
    assert!(matcher(s.clone()).feed(format!("{pre}N/A").as_bytes()).is_none());
    let mat = r#"{"po_number":"1","part":"p","quantity":1,"material":"#;
    assert!(matcher(s.clone()).feed(format!("{mat}\"aluminum\"").as_bytes()).is_none());
    assert!(matcher(s).feed(format!("{mat}\"7075-T6\"").as_some_or_bytes()).is_some());
}

trait AsBytesHelper {
    fn as_some_or_bytes(&self) -> &[u8];
}
impl AsBytesHelper for String {
    fn as_some_or_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

#[test]
fn strings_handle_escapes_unicode_and_max_length() {
    let s = json!({"type": "string", "maxLength": 5});
    assert!(accepts(s.clone(), r#""abcde""#));
    assert!(!accepts(s.clone(), r#""abcdef""#));
    assert!(accepts(s.clone(), r#""a\"b\n""#));
    assert!(accepts(s.clone(), r#""été""#));
    assert!(accepts(s, "\"日本語\""));
    assert!(!accepts(json!({"type": "string"}), "\"a\u{1}b\""));
    assert!(!accepts(json!({"type": "string"}), r#""\x""#));
    assert!(!accepts(json!({"type": "string"}), r#""\u12g4""#));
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
    assert!(!accepts(s, "124"));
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
    assert!(matcher(s).feed(b"[1,2,").is_none());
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
    assert!(m.feed(b"[1]").is_none());
    assert!(m.feed(b"Here is the JSON").is_none());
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
    let m = matcher(n.clone());
    assert!(m.feed(format!("{}e", "9".repeat(max - 2)).as_bytes()).is_some());
    assert!(m.feed(format!("{}e", "9".repeat(max - 1)).as_bytes()).is_none());
}

#[test]
fn a_finished_document_allows_only_trailing_whitespace() {
    let s = json!({"type": "integer"});
    assert!(matcher(s).feed(b"{").is_none());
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
    let mut deep = json!({"type": "integer"});
    for _ in 0..40 {
        deep = json!({"type": "array", "items": deep});
    }
    assert_eq!(compile(&deep).unwrap_err(), SchemaError::TooDeep);
    assert!(compile(&json!({"type": "string", "description": "the PO number", "title": "PO"})).is_ok());
}

#[test]
fn every_serialized_value_is_accepted_by_any() {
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

fn completion(schema: serde_json::Value, prefix: &str) -> String {
    let m = matcher(schema).feed(prefix.as_bytes()).expect("valid prefix");
    String::from_utf8(m.shortest_completion().expect("a completion exists")).unwrap()
}

#[test]
fn shortest_completion_examples() {
    let s = traveler_schema();
    assert_eq!(
        completion(s.clone(), ""),
        r#"{"po_number":"","part":"","quantity":0,"material":"304SS","operations":[{"seq":0,"op":""}]}"#
    );
    assert_eq!(
        completion(s.clone(), r#"{"po_number":"44"#),
        r#"","part":"","quantity":0,"material":"304SS","operations":[{"seq":0,"op":""}]}"#
    );
    assert_eq!(
        completion(s, r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","oper"#),
        r#"ations":[{"seq":0,"op":""}]}"#
    );
    assert_eq!(completion(json!({"type": "number"}), "-1.5e"), "0");
    assert_eq!(completion(json!({"type": "string"}), r#""ab\"#), "n\"");
    assert_eq!(completion(json!({"type": "string"}), r#""\u00"#), "00\"");
    assert_eq!(completion(json!({"enum": ["alpha", "be"]}), r#""b"#), "e\"");
    assert_eq!(completion(json!({}), r#"{"a":[1,{"#), "}]}");
}

#[test]
fn every_random_walk_state_has_a_verified_completion() {
    let schemas = [
        traveler_schema(),
        json!({}),
        json!({"type": "array", "items": {"enum": [1, 12, "a", null]}, "minItems": 2, "maxItems": 4}),
        json!({"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 2}, {"type": "boolean"}]}),
        json!({"type": "object", "properties": {"x": {"type": "string", "maxLength": 0}, "y": {"type": "integer"}}, "required": ["y"]}),
    ];
    for (si, schema) in schemas.into_iter().enumerate() {
        for seed in 1..=25u64 {
            let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ (si as u64);
            let mut m = matcher(schema.clone());
            for step in 0..300 {
                let c = m
                    .shortest_completion()
                    .unwrap_or_else(|| panic!("schema {si} seed {seed} step {step}: no completion"));
                assert!(m.feed(&c).is_some_and(|x| x.is_complete()));
                assert_eq!(m.completion_len(), c.len());
                let allowed: Vec<u8> = (0..=255u8).filter(|&b| !b" \n\r\t".contains(&b) && m.feed(&[b]).is_some()).collect();
                if allowed.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let structural: Vec<u8> = allowed.iter().copied().filter(|b| b"\"{}[],:0123456789-.etfnrul\\".contains(b)).collect();
                let pool = if !structural.is_empty() && rng % 4 != 0 { structural } else { allowed };
                m = m.feed(&[pool[((rng >> 8) % pool.len() as u64) as usize]]).unwrap();
            }
        }
    }
}

#[test]
fn strings_are_strict_utf8() {
    let s = json!({"type": "string"});
    assert!(accepts(s.clone(), "\"é日😀\""));
    let m = matcher(s);
    assert!(m.feed(b"\"\xC3\"").is_none());
    assert!(m.feed(b"\"\x80").is_none());
    assert!(m.feed(b"\"\xC0\x80").is_none());
    assert!(m.feed(b"\"\xED\xA0\x80").is_none());
    assert!(m.feed(b"\"\xF4\x90").is_none());
    let c = m.feed(b"\"\xE0").unwrap().shortest_completion().unwrap();
    let mut doc = b"\"\xE0".to_vec();
    doc.extend(c);
    assert!(std::str::from_utf8(&doc).is_ok());
}

#[test]
fn whitespace_allows_one_newline_per_run_and_no_cr() {
    let s = json!({"type": "array", "items": {"type": "integer"}});
    assert!(accepts(s.clone(), "[\n  1,\n  2\n]"));
    assert!(matcher(s.clone()).feed(b"[\n\n").is_none());
    assert!(matcher(s).feed(b"[\r\n").is_none());
}

#[test]
fn integers_fit_in_64_bits() {
    let i = json!({"type": "integer"});
    assert!(accepts(i.clone(), &"9".repeat(18)));
    assert!(accepts(i.clone(), &format!("-{}", "9".repeat(18))));
    assert!(!accepts(i, &"9".repeat(19)));
}

#[test]
fn path_and_pointer_name_the_value_being_written() {
    let s = traveler_schema();
    let at_path = |prefix: &str| matcher(s.clone()).feed(prefix.as_bytes()).unwrap().path();
    assert_eq!(at_path(r#"{"po_number":"44"#), "$.po_number");
    assert_eq!(at_path(r#"{"po_number":"1","part":"p","quantity":5"#), "$.quantity");
    assert_eq!(
        at_path(r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"a"},{"seq":2"#),
        "$.operations[1].seq"
    );
    assert_eq!(at_path("{"), "$");

    let at_ptr = |prefix: &str| matcher(s.clone()).feed(prefix.as_bytes()).unwrap().pointer();
    assert_eq!(at_ptr(r#"{"po_number":"44"#), "/po_number");
    assert_eq!(at_ptr(r#"{"po_number":"1","part":"p","quantity":5"#), "/quantity");
    assert_eq!(
        at_ptr(r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"a"},{"seq":2"#),
        "/operations/1/seq"
    );
    assert_eq!(at_ptr("{"), "");
    let odd = json!({"type": "object", "properties": {"a/b~c": {"type": "integer"}}, "required": ["a/b~c"]});
    assert_eq!(matcher(odd).feed(br#"{"a/b~c":4"#).unwrap().pointer(), "/a~1b~0c");
}

fn synthetic_token_index(eos_ids: &[u32]) -> Arc<TokenIndex> {
    let mut table: Vec<Option<Vec<u8>>> = vec![None, None]; // ids 0 (<|eos|>) and 1 (<|im_end|>)
    for b in 0..=255u8 {
        table.push(Some(vec![b]));
    }
    for extra in [b":0".as_slice(), b":true".as_slice(), b"true".as_slice(), b"{\"a\":".as_slice()] {
        table.push(Some(extra.to_vec()));
    }
    Arc::new(
        TokenIndex::from_vocab(table.len(), eos_ids, |id| table.get(id as usize).cloned().flatten())
            .unwrap(),
    )
}

#[test]
fn lone_surrogates_rejected_and_valid_surrogate_pair_accepted() {
    let root = Arc::new(compile(&json!({"type": "string"})).unwrap());
    let m = Matcher::new(Arc::clone(&root)).feed(br#""\uD800"#).unwrap();
    assert!(m.feed(br#"""#).is_none());
    let ok = m.feed(br#"\uDC00""#).unwrap();
    assert!(ok.is_complete());
    assert!(serde_json::from_str::<serde_json::Value>(r#""\uD800\uDC00""#).is_ok());
    let mid = Matcher::new(Arc::clone(&root)).feed(br#""\uD8"#).unwrap();
    let tail = mid.shortest_completion().unwrap();
    let full = format!(r#""\uD8{}"#, String::from_utf8(tail).unwrap());
    assert!(serde_json::from_str::<serde_json::Value>(&full).is_ok());
    assert!(Matcher::new(root).feed(br#""\uDC00"#).is_none());
}

#[test]
fn schema_never_silently_drops_constraints() {
    assert!(matches!(compile(&json!({"items": {"type": "integer"}, "minItems": 1})), Ok(Node::Array { min: 1, .. })));
    assert!(matches!(compile(&json!({"maxLength": 5})), Ok(Node::String { max_len: Some(5) })));
    assert!(matches!(compile(&json!({"additionalProperties": false})), Ok(Node::Object { .. })));
    assert!(compile(&json!({"type": "string", "enum": ["a", 123]})).is_err());
    assert!(compile(&json!({"type": "string", "enum": ["a", "b"]})).is_ok());
    assert!(compile(&json!({"anyOf": [{"type": "string"}], "maxLength": 3})).is_err());
}

#[test]
fn free_object_with_typed_additional_properties_closes_cleanly() {
    let schema = json!({"type": "object", "additionalProperties": {"type": "string"}});
    let root = Arc::new(compile(&schema).unwrap());
    let m = Matcher::new(root).feed(br#"{"k""#).unwrap();
    let tail = m.shortest_completion().unwrap();
    let full = format!("{{\"k\"{}", String::from_utf8(tail).unwrap());
    let parsed: serde_json::Value = serde_json::from_str(&full).unwrap();
    assert!(parsed["k"].is_string());
}

#[test]
fn is_closed_does_not_truncate_overlapping_anyof() {
    let schema = json!({"anyOf": [{"type": "integer"}, {"const": 1}]});
    let root = Arc::new(compile(&schema).unwrap());
    let m = Matcher::new(root).feed(b"1").unwrap();
    assert!(m.is_complete());
    assert!(!m.is_closed());
    assert!(m.feed(b"2").is_some_and(|m2| m2.is_complete()));
}

#[test]
fn in_memory_guide_scores_one_byte_literals_colon_tokens_ignores_ws_and_accepts_multiple_eos_ids() {
    let index = synthetic_token_index(&[0, 1]);
    let n_vocab = index.vocab_size();
    let rf = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "triple",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "a": {"enum": [1, 2]},
                    "b": {"type": "integer"},
                    "c": {"enum": [10, 12]}
                },
                "required": ["a", "b", "c"]
            }
        }
    });
    let mut guide = Guide::from_response_format(Arc::clone(&index), Some(&rf), 64)
        .unwrap()
        .unwrap();

    let t_open = index.exact_token(b"{\"a\":").unwrap();
    let t_one = index.exact_token(b"1").unwrap();
    let t_two = index.exact_token(b"2").unwrap();
    let t_colon0 = index.exact_token(b":0").unwrap();
    let t_space = index.exact_token(b" ").unwrap();

    let feed_tok = |g: &mut Guide<Matcher>, t: u32, logit_val: f32| {
        let mut logits = vec![0.0f32; n_vocab];
        logits[t as usize] = logit_val;
        let step = g.mask_logits(&mut logits);
        g.accept(t, step).unwrap();
    };
    let feed_bytes = |g: &mut Guide<Matcher>, bytes: &[u8]| {
        for &b in bytes {
            let t = index.exact_token(&[b]).unwrap();
            feed_tok(g, t, 20.0);
        }
    };

    feed_tok(&mut guide, t_open, 20.0);
    let mut logits = vec![0.0f32; n_vocab];
    logits[t_one as usize] = 10.0;
    logits[t_two as usize] = 10.0;
    let step = guide.mask_logits(&mut logits);
    guide.accept(t_one, step).unwrap();

    feed_bytes(&mut guide, br#","b""#);
    feed_tok(&mut guide, t_colon0, 15.0);

    feed_bytes(&mut guide, br#","c":"#);
    feed_tok(&mut guide, t_space, 0.0);
    feed_tok(&mut guide, t_one, 20.0);
    let mut logits = vec![0.0f32; n_vocab];
    logits[t_one as usize] = 10.0;
    logits[t_two as usize] = 10.0;
    let step = guide.mask_logits(&mut logits);
    guide.accept(t_two, step).unwrap();
    feed_bytes(&mut guide, b"}");

    // Once closed, BOTH registered EOS token IDs (0 and 1) remain unmasked,
    // and accepting secondary EOS id `1` finishes cleanly!
    let mut end_logits = vec![5.0f32; n_vocab];
    let end_step = guide.mask_logits(&mut end_logits);
    assert_eq!(end_step, Step::End);
    assert!(end_logits[0].is_finite() && end_logits[1].is_finite());
    assert!(!end_logits[2].is_finite());
    assert!(guide.accept(1, end_step).unwrap());

    let vc = guide.value_confidence();
    assert!((vc["/a"] - 0.5).abs() < 0.05);
    assert!(vc["/b"] > 0.9);
    assert!((vc["/c"] - 0.5).abs() < 0.05);
}

#[test]
fn huge_min_items_is_rejected_not_allocated() {
    let huge = json!({"type": "array", "items": {"type": "integer"}, "minItems": 4_000_000_000u64});
    assert!(matches!(compile(&huge), Err(SchemaError::TooLarge { .. })));
    let nested = json!({"type": "array", "minItems": 1000,
        "items": {"type": "array", "minItems": 1000, "items": {"type": "integer"}}});
    assert!(matches!(compile(&nested), Err(SchemaError::TooLarge { .. })));
    let hidden_any_of = json!({"anyOf": [{"type": "null"}, huge]});
    assert!(matches!(compile(&hidden_any_of), Err(SchemaError::TooLarge { at }) if at == "#/anyOf/1"));
    let hidden_type_list = json!({"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 4_000_000_000u64});
    assert!(matches!(compile(&hidden_type_list), Err(SchemaError::TooLarge { .. })));
    let hidden_optional = json!({"type": "object", "properties": {"big": huge}});
    assert!(matches!(compile(&hidden_optional), Err(SchemaError::TooLarge { at }) if at == "#/properties/big"));
    let ok = json!({"type": "array", "items": {"type": "integer"}, "minItems": 1000});
    assert!(compile(&ok).is_ok());
}

#[test]
fn shortest_len_matches_shortest_value() {
    let schemas = [
        traveler_schema(),
        json!({"type": "array", "items": {"type": "boolean"}, "minItems": 3}),
        json!({"type": "array", "items": {"type": "array", "items": {"enum": ["ab", 7]}, "minItems": 2}, "minItems": 2}),
        json!({"type": "object", "properties": {"a": {"type": "null"}, "b\"q": {"type": "string"}}, "required": ["a", "b\"q"]}),
        json!({"anyOf": [{"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}, {"type": "boolean"}]}),
        json!({"type": "object", "additionalProperties": {"type": "integer"}}),
        json!({"type": "array", "minItems": 0}),
    ];
    for s in &schemas {
        let node = compile(s).unwrap();
        assert_eq!(matcher::shortest_len(&node), matcher::shortest_value(&node).len(), "schema {s}");
    }
}

#[test]
fn str_entry_points_and_from_vocab_bytes_work_without_caller_serde_json() {
    // Mirrors ternary-rs's `decode_token_bytes(id, false) -> Vec<u8>` (empty Vec for EOS/control).
    let index = Arc::new(
        TokenIndex::from_vocab_bytes(258, &[0, 1], |id| {
            if id < 2 {
                Vec::new()
            } else {
                vec![(id - 2) as u8]
            }
        })
        .unwrap(),
    );

    let rf_raw = r#"{"type":"json_schema","json_schema":{"name":"ans","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}"#;
    let hint = response_format::instruction_str(rf_raw).unwrap().unwrap();
    assert!(hint.contains(r#""ok""#));
    assert!(response_format::instruction_str(r#"{"type":"text"}"#).unwrap().is_none());
    assert!(Guide::from_response_format_str(Arc::clone(&index), Some("null"), 32)
        .unwrap()
        .is_none());

    let mut guide = Guide::from_response_format_str(Arc::clone(&index), Some(rf_raw), 32)
        .unwrap()
        .unwrap();
    for &b in br#"{"ok":true}"# {
        let t = index.exact_token(&[b]).unwrap();
        let mut logits = vec![0.0f32; index.vocab_size()];
        logits[t as usize] = 10.0;
        let step = guide.mask_logits(&mut logits);
        assert!(!guide.accept(t, step).unwrap());
    }
    let mut end_logits = vec![0.0f32; index.vocab_size()];
    let end_step = guide.mask_logits(&mut end_logits);
    assert_eq!(end_step, Step::End);
    assert!(guide.accept(1, end_step).unwrap());

    let inner = guide.structured_fields_json_str(LOW_CONFIDENCE_THRESHOLD);
    assert!(inner.contains(r#""forced_tokens":0"#));
    assert!(inner.contains(r#""/ok""#));

    // Also verify direct raw schema `&str` entry point (`from_json_schema_str`).
    let g2 = Guide::from_json_schema_str(index, r#"{"type":"integer"}"#, 8).unwrap();
    assert!(!g2.is_complete());
}

#[test]
fn mid_stream_tool_grammar_constrains_arguments_and_parallel_calls() {
    use crate::tools::{
        format_assistant_tool_calls, format_tool_result, is_in_critical_section,
        parse_tool_calls, stream_safe_prose_prefix, system_instruction_from_str,
        to_openai_stream_delta_json, to_openai_tool_calls_json, ToolChoice,
        ToolGrammarSession, ToolStepOutcome,
    };

    // Build a realistic vocabulary with all 256 byte tokens plus multi-byte
    // tokens including a straddling `b"<tool_call>\n{"` token and distractor
    // hallucination tokens (`"rm_rf"`, `"filepath"`, `"\"not_an_int\""`).
    let mut table: Vec<Vec<u8>> = vec![Vec::new(), Vec::new(), Vec::new()]; // 0, 1 = EOS/EOT; 2 = Control `[TOOL_CALLS]`
    for b in 0..=255u8 {
        table.push(vec![b]);
    }
    for extra in [
        b"<tool_call>".as_slice(),
        b"</tool_call>".as_slice(),
        b"<tool_call>\n{".as_slice(),
        b"\"rm_rf\"".as_slice(),
        b"\"filepath\"".as_slice(),
        b"\"not_an_int\"".as_slice(),
        b"\"read_file\"".as_slice(),
        b"\"get_time\"".as_slice(),
    ] {
        table.push(extra.to_vec());
    }
    let index = Arc::new(
        TokenIndex::from_vocab_bytes(table.len(), &[0, 1], |id| table[id as usize].clone())
            .unwrap(),
    );

    // Real-world MCP-style tool schemas containing `minimum`, `maximum`,
    // `minLength`, `format`, `$schema` (must compile cleanly without 400s!).
    let tools_json = r#"[
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "minLength": 1, "format": "path" },
                        "line": { "type": "integer", "minimum": 1, "maximum": 100000 }
                    },
                    "required": ["path", "line"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get current UTC time"
            }
        }
    ]"#;

    let sys_prompt = system_instruction_from_str(tools_json, None).unwrap();
    assert!(sys_prompt.contains("<tool_call>"));
    assert!(sys_prompt.contains("read_file"));

    let mut session = ToolGrammarSession::from_json_strs(
        Arc::clone(&index),
        Some(tools_json),
        Some("\"auto\""),
        128,
    )
    .unwrap()
    .unwrap();
    assert!(!session.is_constraining(), "auto starts in watching mode");

    // 1. Free prose tokens run unconstrained; `stream_safe_prose_prefix` holds
    // back `<tool_call>` from leaking to SSE prose deltas.
    let mut decoded = String::from("Let me check both for you.\n");
    assert!(!session.observe_decoded_text(&decoded, 100));
    assert!(!session.is_constraining());
    assert_eq!(stream_safe_prose_prefix(&decoded), "Let me check both for you.\n");
    assert_eq!(
        stream_safe_prose_prefix("Let me check both for you.\n<tool"),
        "Let me check both for you."
    );

    // 2. Straddling multi-byte token `<tool_call>\n{` triggers constraining AND
    // replays `\n{` into the union schema Matcher!
    decoded.push_str("<tool_call>\n{");
    assert!(is_in_critical_section(&decoded, Some(session.tools())));
    assert!(session.observe_decoded_text(&decoded, 90));
    assert!(session.is_constraining());

    // Helper: feed desired valid bytes while giving hostile distractor tokens
    // (`"rm_rf"`, `"filepath"`, `"not_an_int"`) massive logit 100.0 to prove
    // the grammar masks all hallucinated tool names, fake keys, and bad types!
    let t_rm_rf = index.exact_token(b"\"rm_rf\"").unwrap() as usize;
    let t_read_file = index.exact_token(b"\"read_file\"").unwrap() as usize;
    let t_filepath = index.exact_token(b"\"filepath\"").unwrap() as usize;
    let t_bad_int = index.exact_token(b"\"not_an_int\"").unwrap() as usize;

    // Include literal `<tool_call>` INSIDE the `path` JSON string argument to
    // verify `scanned_up_to` never re-triggers on string contents after close!
    let target_call_1 = br#""name":"read_file","arguments":{"path":"a<tool_call>.rs","line":42}}"#;
    for &b in target_call_1 {
        assert!(session.is_constraining());
        let tok = index.exact_token(&[b]).unwrap();
        let mut logits = vec![0.0f32; index.vocab_size()];
        logits[t_rm_rf] = 100.0;
        logits[t_filepath] = 100.0;
        logits[t_bad_int] = 100.0;
        logits[tok as usize] = 10.0;
        let step = session.mask_logits(&mut logits).unwrap();
        if decoded.ends_with("\"name\":") {
            assert!(!logits[t_rm_rf].is_finite(), "undeclared tool name must be masked");
            assert!(logits[t_read_file].is_finite(), "declared tool name must be allowed");
        }
        if decoded.ends_with("\"arguments\":{") {
            assert!(!logits[t_filepath].is_finite(), "undeclared arg key must be masked");
        }
        if decoded.ends_with("\"line\":") {
            assert!(!logits[t_bad_int].is_finite(), "string token must be masked for integer arg");
        }
        assert!(logits[tok as usize].is_finite(), "valid byte {:?} was masked", b as char);
        let outcome = session.accept_token(tok, step).unwrap();
        assert_eq!(outcome, ToolStepOutcome::Continue);
        decoded.push(b as char);
    }

    // Immediately after closing `}`, session returns to watching mode!
    assert!(!session.is_constraining());
    assert_eq!(session.completed_calls(), 1);
    decoded.push_str("\n</tool_call>");
    assert!(!session.observe_decoded_text(&decoded, 40), "must not re-trigger on inner string");
    assert!(!is_in_critical_section(&decoded, Some(session.tools())));

    // 3. Second parallel `<tool_call>` in the same turn ALSO triggers constraining!
    decoded.push_str("\n<tool_call>");
    assert!(session.observe_decoded_text(&decoded, 32));
    assert!(session.is_constraining());
    for &b in br#"{"name":"get_time","arguments":{}}"# {
        let tok = index.exact_token(&[b]).unwrap();
        let mut logits = vec![0.0f32; index.vocab_size()];
        logits[tok as usize] = 10.0;
        let step = session.mask_logits(&mut logits).unwrap();
        session.accept_token(tok, step).unwrap();
        decoded.push(b as char);
    }
    assert!(!session.is_constraining());
    assert_eq!(session.completed_calls(), 2);
    decoded.push_str("</tool_call>");

    // 4. Parse & serialize both calls + clean leading prose!
    let (prose, calls) = parse_tool_calls(&decoded, Some(session.tools())).unwrap();
    assert_eq!(prose, "Let me check both for you.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(calls[0].arguments, r#"{"path":"a<tool_call>.rs","line":42}"#);
    assert_eq!(calls[1].name, "get_time");
    assert_eq!(calls[1].arguments, "{}");

    let openai_arr = to_openai_tool_calls_json(&calls);
    assert!(openai_arr.contains(r#""type":"function""#));
    let delta_arr = to_openai_stream_delta_json(&calls);
    assert!(delta_arr.contains(r#""index":1"#));

    // Message history helpers round-trip cleanly.
    let hist = format_assistant_tool_calls(Some(&prose), &[(&calls[0].name, &calls[0].arguments)]);
    assert!(hist.contains("<tool_call>") && hist.contains("</tool_call>"));
    assert_eq!(format_tool_result(Some("ok"), Some("call_0")), "ok\n[tool_call_id: call_0]");

    // 5. `ToolChoice::Function("get_time")` constrains from token 0 and returns StopTurn on EOS!
    let mut forced_sess = ToolGrammarSession::new(
        Arc::clone(&index),
        session.tools(),
        ToolChoice::Function("get_time".into()),
        32,
    )
    .unwrap()
    .unwrap();
    assert!(forced_sess.is_constraining());
    for &b in br#"{"name":"get_time","arguments":{}}"# {
        let tok = index.exact_token(&[b]).unwrap();
        let mut logits = vec![0.0f32; index.vocab_size()];
        logits[tok as usize] = 10.0;
        let step = forced_sess.mask_logits(&mut logits).unwrap();
        assert_eq!(forced_sess.accept_token(tok, step).unwrap(), ToolStepOutcome::Continue);
    }
    let mut end_logits = vec![0.0f32; index.vocab_size()];
    let end_step = forced_sess.mask_logits(&mut end_logits).unwrap();
    assert_eq!(end_step, Step::End);
    assert_eq!(forced_sess.accept_token(0, end_step).unwrap(), ToolStepOutcome::StopTurn);

    // 6. Control-token trigger (`[TOOL_CALLS]` / `<|tool_call|>` omitted from
    // `decoded_text`) activates constraining immediately via `observe_step`!
    let mut ctrl_sess = ToolGrammarSession::new(
        Arc::clone(&index),
        session.tools(),
        ToolChoice::Auto,
        32,
    )
    .unwrap()
    .unwrap();
    assert!(!ctrl_sess.is_constraining());
    assert!(ctrl_sess.observe_step(2, Some("[TOOL_CALLS]"), "Checking now.", 30));
    assert!(ctrl_sess.is_constraining());
}

#[test]
fn falcon3_pure_utf8_vocab_and_array_tool_call_payload() {
    use crate::tools::{
        is_in_critical_section, parse_tool_calls, stream_safe_prose_prefix, ToolGrammarSession,
    };

    // 1. Simulate Falcon3-7B-Instruct's pure-UTF-8 BPE vocabulary (`c-098`):
    // omits illegal UTF-8 bytes (`0xC0`, `0xC1`, `0xF5..=0xFF`) and raw ASCII
    // control bytes (`0x12`, `0x17`, `0x1E`), while keeping all legal RFC 8259
    // JSON + RFC 3629 UTF-8 bytes (`\t`, `\n`, `\r`, `0x20..=0xBF`, `0xC2..=0xF4`).
    let omitted = |b: u8| matches!(b, 0x12 | 0x17 | 0x1E | 0xC0 | 0xC1 | 0xF5..=0xFF);
    let mut table: Vec<Vec<u8>> = vec![Vec::new()]; // 0 = EOS
    for b in 0..=255u8 {
        if !omitted(b) {
            table.push(vec![b]);
        }
    }
    let index = Arc::new(
        TokenIndex::from_vocab_bytes(table.len(), &[0], |id| table[id as usize].clone())
            .expect("Falcon-3 pure-UTF-8 BPE byte set must pass TokenIndex"),
    );

    // Omitting a required legal UTF-8 lead byte (`0xC3`) still fails with MissingByteToken!
    let missing_legal = TokenIndex::from_vocab_bytes(table.len(), &[0], |id| {
        let v = &table[id as usize];
        if v.as_slice() == [0xC3] {
            Vec::new()
        } else {
            v.clone()
        }
    });
    assert!(matches!(
        missing_legal,
        Err(GuideError::MissingByteToken(0xC3))
    ));

    // 2. Simulate Falcon-3's native `<tool_call>[{...}, {...}]</tool_call>` array
    // payload (`c-099`), verifying `ToolGrammarSession` constrains both elements
    // inside `[...]`, closes cleanly on `]`, and parses with clean leading prose!
    let tools_json = r#"[
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "line": { "type": "integer" }
                    },
                    "required": ["path", "line"]
                }
            }
        },
        {
            "type": "function",
            "function": { "name": "get_time" }
        }
    ]"#;

    let mut session = ToolGrammarSession::from_json_strs(
        Arc::clone(&index),
        Some(tools_json),
        None,
        128,
    )
    .unwrap()
    .unwrap();

    let mut decoded = String::from("See [1] first.\n<tool_call>");
    assert_eq!(stream_safe_prose_prefix("See [1] first.\n[{"), "See [1] first.");
    assert!(session.observe_decoded_text(&decoded, 100));
    assert!(session.is_constraining());

    let array_payload = br#"[{"name":"read_file","arguments":{"path":"src/lib.rs","line":7}},{"name":"get_time","arguments":{}}]"#;
    for (i, &b) in array_payload.iter().enumerate() {
        assert!(session.is_constraining(), "must stay constraining at byte {i}");
        let tok = index.exact_token(&[b]).unwrap();
        let mut logits = vec![0.0f32; index.vocab_size()];
        logits[tok as usize] = 10.0;
        let step = session.mask_logits(&mut logits).unwrap();
        assert!(logits[tok as usize].is_finite(), "array byte {:?} was masked", b as char);
        session.accept_token(tok, step).unwrap();
        decoded.push(b as char);
        if decoded.ends_with("},") {
            assert!(is_in_critical_section(&decoded, Some(session.tools())));
        }
    }
    // Immediately after closing `]`, session returns to watching mode!
    assert!(!session.is_constraining());
    assert_eq!(session.completed_calls(), 1);
    decoded.push_str("</tool_call>");
    assert!(!is_in_critical_section(&decoded, Some(session.tools())));

    let (prose, calls) = parse_tool_calls(&decoded, Some(session.tools())).unwrap();
    assert_eq!(prose, "See [1] first.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(calls[0].arguments, r#"{"path":"src/lib.rs","line":7}"#);
    assert_eq!(calls[1].name, "get_time");
    assert_eq!(calls[1].arguments, "{}");
}
