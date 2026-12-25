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
    // Mid-key: finish the key (skipping optional rush/notes is allowed).
    assert_eq!(completion(s.clone(), r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","oper"#),
        r#"ations":[{"seq":0,"op":""}]}"#);
    assert_eq!(completion(json!({"type": "number"}), "-1.5e"), "0");
    assert_eq!(completion(json!({"type": "string"}), r#""ab\"#), "n\"");
    assert_eq!(completion(json!({"type": "string"}), r#""\u00"#), "00\"");
    assert_eq!(completion(json!({"enum": ["alpha", "be"]}), r#""b"#), "e\"");
    assert_eq!(completion(json!({}), r#"{"a":[1,{"#), "}]}");
}

/// Every reachable state must have a completion that really completes it.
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
                let c = m.shortest_completion().unwrap_or_else(|| panic!("schema {si} seed {seed} step {step}: no completion"));
                assert!(m.feed(&c).is_some_and(|x| x.is_complete()), "schema {si} seed {seed}: completion does not complete");
                assert_eq!(m.completion_len(), c.len(), "schema {si} seed {seed}: fast length disagrees");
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

mod guide_with_real_vocab {
    use super::*;

    fn tokenizer(file: &str) -> Option<crate::tokenizer::Tokenizer> {
        let path = format!("{}/../models/{file}", env!("CARGO_MANIFEST_DIR"));
        let gguf = crate::gguf::GgufFile::open(&path).ok()?;
        crate::tokenizer::Tokenizer::from_gguf(&gguf).ok()
    }

    /// A "model" with random (or adversarial) preferences, driven through
    /// the guide. Returns the generated bytes and the mean mask time.
    fn generate(
        index: &Arc<TokenIndex>,
        schema: serde_json::Value,
        max_tokens: usize,
        mut prefer: impl FnMut(&mut [f32], u64),
    ) -> (Vec<u8>, std::time::Duration, usize) {
        let root = Arc::new(compile(&schema).unwrap());
        let mut guide = Guide::json(Arc::clone(index), root, max_tokens).unwrap();
        let mut out = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let mut mask_time = std::time::Duration::ZERO;
        let mut steps = 0;
        for _ in 0..max_tokens {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut logits = vec![0f32; index.n_vocab_for_tests()];
            prefer(&mut logits, rng);
            let t0 = std::time::Instant::now();
            let step = guide.mask_logits(&mut logits);
            mask_time += t0.elapsed();
            steps += 1;
            let tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            assert!(logits[tok as usize].is_finite(), "every token masked");
            if guide.accept(tok, step).unwrap() {
                break;
            }
            out.extend_from_slice(index.token_bytes(tok).unwrap());
        }
        (out, mask_time / steps.max(1) as u32, guide.forced_tokens())
    }

    fn check(index: &Arc<TokenIndex>, label: &str) {
        let schema = traveler_schema();
        // 1. Random preferences: the model "wants" arbitrary tokens.
        for seed in 0..5u64 {
            let (out, mean, _) = generate(index, schema.clone(), 400, |l, r| {
                let mut s = r ^ seed;
                for x in l.iter_mut() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *x = (s % 1000) as f32 / 100.0;
                }
            });
            let text = String::from_utf8(out).expect("valid UTF-8");
            let v: serde_json::Value = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("{label} seed {seed}: not JSON ({e}): {text}"));
            assert!(matcher(schema.clone()).feed(text.as_bytes()).is_some_and(|m| m.is_complete()), "{label}: schema");
            assert!(v["quantity"].is_i64(), "{label}: quantity must be an integer: {text}");
            eprintln!("{label} seed {seed}: {} bytes, mean mask {mean:?}", text.len());
        }
        // 2. A model that only wants to chat ("Here is the JSON...").
        let here = index.first_token_for_tests(b"Here");
        let (out, _, _) = generate(index, schema.clone(), 400, |l, _| {
            if let Some(t) = here {
                l[t as usize] = 100.0;
            }
        });
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with('{'), "{label}: no preamble: {text}");
        serde_json::from_str::<serde_json::Value>(&text).unwrap();
        // 3. A tight budget: output must still be complete JSON.
        let needed = Matcher::new(Arc::new(compile(&schema).unwrap())).shortest_completion().unwrap().len();
        let (out, _, forced) = generate(index, schema.clone(), needed + 5, |l, r| {
            let mut s = r;
            for x in l.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *x = (s % 1000) as f32 / 100.0;
            }
        });
        let text = String::from_utf8(out).unwrap();
        assert!(matcher(schema).feed(text.as_bytes()).is_some_and(|m| m.is_complete()), "{label}: tight budget: {text}");
        assert!(forced > 0, "{label}: the tight budget must have forced the close");
        eprintln!("{label} tight budget ({} tokens): {forced} forced: {text}", needed + 5);
    }

    #[test]
    fn llama3_vocabulary() {
        let Some(tok) = tokenizer("Llama-3.2-3B-Instruct-Q4_K_M.gguf") else { return };
        let t0 = std::time::Instant::now();
        let index = Arc::new(TokenIndex::new(&tok).expect("Llama 3 has all 256 byte tokens"));
        eprintln!("llama3 index built in {:?}", t0.elapsed());
        check(&index, "llama3");
    }

    #[test]
    fn qwen2_vocabulary() {
        let Some(tok) = tokenizer("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") else { return };
        let index = Arc::new(TokenIndex::new(&tok).expect("Qwen 2 has all 256 byte tokens"));
        check(&index, "qwen2");
    }
}

#[test]
fn strings_are_strict_utf8() {
    let s = json!({"type": "string"});
    assert!(accepts(s.clone(), "\"é日😀\""));
    let m = matcher(s.clone());
    assert!(m.feed(b"\"\xC3\"").is_none(), "a lead byte must be followed by its continuation");
    assert!(m.feed(b"\"\x80").is_none(), "a lone continuation byte");
    assert!(m.feed(b"\"\xC0\x80").is_none(), "overlong encoding");
    assert!(m.feed(b"\"\xED\xA0\x80").is_none(), "UTF-16 surrogate");
    assert!(m.feed(b"\"\xF4\x90").is_none(), "above U+10FFFF");
    // Mid-character, the completion finishes the character validly.
    let c = m.feed(b"\"\xE0").unwrap().shortest_completion().unwrap();
    let mut doc = b"\"\xE0".to_vec();
    doc.extend(c);
    assert!(std::str::from_utf8(&doc).is_ok());
}

#[test]
fn whitespace_allows_one_newline_per_run_and_no_cr() {
    let s = json!({"type": "array", "items": {"type": "integer"}});
    assert!(accepts(s.clone(), "[\n  1,\n  2\n]"));
    assert!(matcher(s.clone()).feed(b"[\n\n").is_none(), "blank lines are padding");
    assert!(matcher(s).feed(b"[\r\n").is_none(), "no carriage returns");
}

#[test]
fn integers_fit_in_64_bits() {
    let i = json!({"type": "integer"});
    assert!(accepts(i.clone(), &"9".repeat(18)));
    assert!(accepts(i.clone(), &format!("-{}", "9".repeat(18))));
    assert!(!accepts(i, &"9".repeat(19)));
}

#[test]
fn path_names_the_value_being_written() {
    let s = traveler_schema();
    let at = |prefix: &str| matcher(s.clone()).feed(prefix.as_bytes()).unwrap().path();
    assert_eq!(at(r#"{"po_number":"44"#), "$.po_number");
    assert_eq!(at(r#"{"po_number":"1","part":"p","quantity":5"#), "$.quantity");
    assert_eq!(
        at(r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"a"},{"seq":2"#),
        "$.operations[1].seq"
    );
    assert_eq!(at("{"), "$");
}

#[test]
fn pointer_names_the_value_being_written() {
    let s = traveler_schema();
    let at = |prefix: &str| matcher(s.clone()).feed(prefix.as_bytes()).unwrap().pointer();
    assert_eq!(at(r#"{"po_number":"44"#), "/po_number");
    assert_eq!(at(r#"{"po_number":"1","part":"p","quantity":5"#), "/quantity");
    assert_eq!(
        at(r#"{"po_number":"1","part":"p","quantity":1,"material":"304SS","operations":[{"seq":1,"op":"a"},{"seq":2"#),
        "/operations/1/seq"
    );
    assert_eq!(at("{"), "");
    // RFC 6901 escapes in property names.
    let odd = json!({"type": "object", "properties": {"a/b~c": {"type": "integer"}}, "required": ["a/b~c"]});
    assert_eq!(matcher(odd).feed(br#"{"a/b~c":4"#).unwrap().pointer(), "/a~1b~0c");
}

/// Per-value confidence: every leaf value gets the lowest probability the
/// model gave to a token written in it, including values the schema
/// allowed (where `low_confidence` stays silent).
fn per_value_confidence_with(tok: &crate::tokenizer::Tokenizer) {
    let index = Arc::new(TokenIndex::new(tok).unwrap());
    let schema = json!({"type": "object",
        "properties": {"quantity": {"type": "integer"},
                       "status": {"type": "string", "enum": ["to_follow", "stated"]}},
        "required": ["quantity", "status"]});
    let mut guide = Guide::json(Arc::clone(&index), Arc::new(compile(&schema).unwrap()), 400).unwrap();
    let n = index.n_vocab_for_tests();
    // Feed `bytes` as structure: the guide's own choice, model indifferent.
    let walk = |guide: &mut Guide<Matcher>, bytes: &[u8]| {
        let mut fed = 0;
        while fed < bytes.len() {
            let (t, k) = index.first_prefix_token_for_tests(&bytes[fed..]);
            let mut logits = vec![0f32; n];
            logits[t as usize] = 40.0;
            let step = guide.mask_logits(&mut logits);
            guide.accept(t, step).unwrap();
            fed += k;
        }
    };
    walk(&mut guide, br#"{"quantity":"#);
    // The model is torn between "0" and "7": both allowed, so nothing is
    // flagged as forced, but the value written is uncertain.
    let zero = index.first_token_for_tests(b"0").unwrap();
    let seven = index.first_token_for_tests(b"7").unwrap();
    let mut logits = vec![-30f32; n];
    logits[zero as usize] = 0.0;
    logits[seven as usize] = 0.0;
    let step = guide.mask_logits(&mut logits);
    // Write "7" (after a leading "0", JSON allows no further digits).
    guide.accept(seven, step).unwrap();
    // The comma ending the number is structure: it must not lower the score.
    let comma = index.first_token_for_tests(b",").unwrap();
    // Even odds between the comma and three more (allowed) digits: if the
    // comma were scored, the value would drop to 0.25.
    let mut logits = vec![-30f32; n];
    for b in [&b","[..], b"5", b"3", b"8"] {
        logits[index.first_token_for_tests(b).unwrap() as usize] = 0.0;
    }
    let step = guide.mask_logits(&mut logits);
    guide.accept(comma, step).unwrap();
    walk(&mut guide, br#""status":"#);
    // The model confidently chooses the way-out enum value.
    let q = index.first_token_for_tests(b"\"").unwrap();
    let mut logits = vec![0f32; n];
    logits[q as usize] = 40.0;
    let step = guide.mask_logits(&mut logits);
    guide.accept(q, step).unwrap();
    walk(&mut guide, b"to_follow\"}");

    let conf = guide.value_confidence();
    let quantity = conf["/quantity"];
    assert!((quantity - 0.5).abs() < 0.01, "torn between two digits: {conf:?}");
    assert!(conf["/status"] > 0.9, "a confident enum choice scores high: {conf:?}");
    assert_eq!(conf.len(), 2, "one entry per leaf value: {conf:?}");
    assert!(guide.low_confidence(0.5).is_empty(), "nothing was forced: {:?}", guide.low_confidence(0.5));
    let report = guide.report(0.5);
    let s = &report["structured"];
    assert_eq!(s["confidence_method"], "min_token_prob");
    assert!((s["overall_confidence"].as_f64().unwrap() - quantity as f64).abs() < 1e-6);
    assert!(s["confidence"]["/status"].is_number());
}

#[test]
fn per_value_confidence_scores_every_value() {
    let mut ran = false;
    for file in ["Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"] {
        let path = format!("{}/../models/{file}", env!("CARGO_MANIFEST_DIR"));
        let Ok(gguf) = crate::gguf::GgufFile::open(&path) else { continue };
        per_value_confidence_with(&crate::tokenizer::Tokenizer::from_gguf(&gguf).unwrap());
        ran = true;
    }
    if !ran {
        eprintln!("per_value_confidence_scores_every_value: no model vocabulary under models/; skipped");
    }
}

#[test]
fn a_model_fighting_the_schema_is_flagged() {
    let path = format!("{}/../models/Llama-3.2-3B-Instruct-Q4_K_M.gguf", env!("CARGO_MANIFEST_DIR"));
    let Ok(gguf) = crate::gguf::GgufFile::open(&path) else { return };
    let tok = crate::tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
    let index = Arc::new(TokenIndex::new(&tok).unwrap());
    // A quantity the PO does not give: the model wants to write "unknown"
    // (here: the token "Here") where the schema demands an integer.
    let schema = json!({"type": "object", "properties": {"quantity": {"type": "integer"}}, "required": ["quantity"]});
    let here = tok.encode("Here", false)[0] as usize;
    let mut guide = Guide::json(Arc::clone(&index), Arc::new(compile(&schema).unwrap()), 400).unwrap();
    let prefix = br#"{"quantity":"#;
    let mut fed = 0;
    while fed < prefix.len() {
        // Walk to the value with the shortest-prefix tokens (structure: not recorded).
        let (t, n) = index.first_prefix_token_for_tests(&prefix[fed..]);
        let mut logits = vec![0f32; tok.vocab_size()];
        logits[t as usize] = 30.0;
        let step = guide.mask_logits(&mut logits);
        guide.accept(t, step).unwrap();
        fed += n;
    }
    assert!(guide.low_confidence(0.5).is_empty(), "structure is never flagged");
    let mut logits = vec![0f32; tok.vocab_size()];
    logits[here] = 30.0;
    let step = guide.mask_logits(&mut logits);
    let t = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    guide.accept(t, step).unwrap();
    let low = guide.low_confidence(0.5);
    assert_eq!(low.len(), 1, "{low:?}");
    assert_eq!(low[0].path, "$.quantity");
    assert!(low[0].allowed_mass < 0.01, "{low:?}");
    // A model whose preference is allowed is not flagged.
    let mut g2 = Guide::json(index, Arc::new(compile(&json!({"type": "integer"})).unwrap()), 400).unwrap();
    let seven = tok.encode("7", false)[0] as usize;
    let mut logits = vec![0f32; tok.vocab_size()];
    logits[seven] = 30.0;
    g2.mask_logits(&mut logits);
    assert!(g2.low_confidence(0.5).is_empty());
}

#[test]
fn ending_normally_forces_nothing() {
    let path = format!("{}/../models/Llama-3.2-3B-Instruct-Q4_K_M.gguf", env!("CARGO_MANIFEST_DIR"));
    let Ok(gguf) = crate::gguf::GgufFile::open(&path) else { return };
    let tok = crate::tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
    let index = Arc::new(TokenIndex::new(&tok).unwrap());
    let mut g = Guide::json(Arc::clone(&index), Arc::new(compile(&json!({"type": "integer"})).unwrap()), 50).unwrap();
    // Write "7" then end: a normal finish, nothing forced by the budget.
    for t in [tok.encode("7", false)[0], tok.eos_token_id()] {
        let mut logits = vec![0f32; tok.vocab_size()];
        logits[t as usize] = 50.0;
        let step = g.mask_logits(&mut logits);
        g.accept(t, step).unwrap();
    }
    assert!(g.is_complete());
    assert_eq!(g.forced_tokens(), 0);
}

/// Self-contained in-memory GPT-2 tokenizer covering all 256 single bytes
/// plus a handful of multi-byte JSON tokens (`":0"`, `"true"`, `": "`), so
/// `Guide` / `TokenIndex` tests always run even with no GGUF on disk.
fn in_memory_json_tokenizer() -> crate::tokenizer::Tokenizer {
    use crate::tokenizer::{TokenType, Tokenizer};
    fn gpt2_byte_to_char(b: u8) -> char {
        let mut bs: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut cs: Vec<u32> = bs.iter().map(|&x| x as u32).collect();
        let mut n = 0u32;
        for byte in 0..=255u8 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + n);
                n += 1;
            }
        }
        let idx = bs.iter().position(|&x| x == b).unwrap();
        char::from_u32(cs[idx]).unwrap()
    }
    let encode_piece = |s: &[u8]| -> String { s.iter().map(|&b| gpt2_byte_to_char(b)).collect() };

    let mut vocab = vec!["<|eos|>".to_string()];
    let mut types = vec![TokenType::Control];
    for b in 0..=255u8 {
        vocab.push(gpt2_byte_to_char(b).to_string());
        types.push(TokenType::Normal);
    }
    for extra in [b":0".as_slice(), b":true".as_slice(), b"true".as_slice(), b"{\"a\":".as_slice()] {
        vocab.push(encode_piece(extra));
        types.push(TokenType::Normal);
    }
    Tokenizer::from_parts_gpt2(vocab, types, 0, 0, &[]).unwrap()
}

#[test]
fn lone_surrogates_rejected_and_valid_surrogate_pair_accepted() {
    let root = Arc::new(compile(&json!({"type": "string"})).unwrap());
    // Lone high surrogate: cannot close immediately with `"`.
    let m = Matcher::new(Arc::clone(&root)).feed(br#""\uD800"#).unwrap();
    assert!(m.feed(br#"""#).is_none(), "lone high surrogate must not close");
    // Valid surrogate pair closes and parses under serde_json.
    let ok = m.feed(br#"\uDC00""#).unwrap();
    assert!(ok.is_complete());
    assert!(serde_json::from_str::<serde_json::Value>(r#""\uD800\uDC00""#).is_ok());
    // Shortest completion from inside `\uD8` produces valid JSON.
    let mid = Matcher::new(Arc::clone(&root)).feed(br#""\uD8"#).unwrap();
    let tail = mid.shortest_completion().expect("valid completion from high surrogate");
    let full = format!(r#""\uD8{}"#, String::from_utf8(tail).unwrap());
    assert!(serde_json::from_str::<serde_json::Value>(&full).is_ok(), "invalid completion: {full}");
    // Lone low surrogate is rejected immediately.
    assert!(Matcher::new(root).feed(br#""\uDC00"#).is_none());
}

#[test]
fn schema_never_silently_drops_constraints() {
    // Omitted `type` with array/string/object keywords compiles properly instead of Node::Any.
    assert!(matches!(compile(&json!({"items": {"type": "integer"}, "minItems": 1})), Ok(Node::Array { min: 1, .. })));
    assert!(matches!(compile(&json!({"maxLength": 5})), Ok(Node::String { max_len: Some(5) })));
    assert!(matches!(compile(&json!({"additionalProperties": false})), Ok(Node::Object { .. })));
    // Contradictory type + enum is rejected.
    assert!(compile(&json!({"type": "string", "enum": ["a", 123]})).is_err());
    // Valid type + enum is accepted.
    assert!(compile(&json!({"type": "string", "enum": ["a", "b"]})).is_ok());
    // Sibling constraints next to anyOf are rejected.
    assert!(compile(&json!({"anyOf": [{"type": "string"}], "maxLength": 3})).is_err());
}

#[test]
fn free_object_with_typed_additional_properties_closes_cleanly() {
    let schema = json!({"type": "object", "additionalProperties": {"type": "string"}});
    let root = Arc::new(compile(&schema).unwrap());
    let m = Matcher::new(root).feed(br#"{"k""#).unwrap();
    let tail = m.shortest_completion().expect("FreeObject with string values must have a completion");
    let full = format!("{{\"k\"{}", String::from_utf8(tail).unwrap());
    let parsed: serde_json::Value = serde_json::from_str(&full).expect("valid JSON");
    assert!(parsed["k"].is_string(), "expected string value, got {parsed}");
}

#[test]
fn is_closed_does_not_truncate_overlapping_anyof() {
    let schema = json!({"anyOf": [{"type": "integer"}, {"const": 1}]});
    let root = Arc::new(compile(&schema).unwrap());
    let m = Matcher::new(root).feed(b"1").unwrap();
    assert!(m.is_complete(), "1 is a complete value");
    assert!(!m.is_closed(), "integer branch can still continue to 10/12");
    assert!(m.feed(b"2").is_some_and(|m2| m2.is_complete()));
}

#[test]
fn in_memory_guide_scores_one_byte_literals_colon_tokens_and_ignores_ws() {
    let tok = in_memory_json_tokenizer();
    let index = Arc::new(TokenIndex::new(&tok).unwrap());
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"enum": [1, 2]},
            "b": {"type": "integer"},
            "c": {"enum": [10, 12]}
        },
        "required": ["a", "b", "c"]
    });
    let mut guide = Guide::json(Arc::clone(&index), Arc::new(compile(&schema).unwrap()), 64).unwrap();
    // Feed: `{"a":` then `1` (1-byte literal!), `,"b"` then `:0` (multi-byte colon+value!),
    // `,"c":` then ` ` (pure whitespace with low prob — must NOT contaminate `/c`), then `1` then `2` (final literal byte!).
    let t_open = index.first_token_for_tests(b"{\"a\":").unwrap();
    let t_one = index.first_token_for_tests(b"1").unwrap();
    let t_two = index.first_token_for_tests(b"2").unwrap();
    let t_colon0 = index.first_token_for_tests(b":0").unwrap();
    let t_space = index.first_token_for_tests(b" ").unwrap();

    let feed_tok = |g: &mut Guide<Matcher>, t: u32, logit_val: f32| {
        let mut logits = vec![0.0f32; tok.vocab_size()];
        logits[t as usize] = logit_val;
        let step = g.mask_logits(&mut logits);
        g.accept(t, step).unwrap();
    };
    let feed_bytes = |g: &mut Guide<Matcher>, bytes: &[u8]| {
        for &b in bytes {
            let t = index.first_token_for_tests(&[b]).unwrap();
            feed_tok(g, t, 20.0);
        }
    };

    feed_tok(&mut guide, t_open, 20.0);
    // 1-byte literal `1` with modest logit (prob ~ 0.5 vs `2` at same logit)
    let mut logits = vec![0.0f32; tok.vocab_size()];
    logits[t_one as usize] = 10.0;
    logits[t_two as usize] = 10.0;
    let step = guide.mask_logits(&mut logits);
    guide.accept(t_one, step).unwrap();

    feed_bytes(&mut guide, br#","b""#);
    // Multi-byte `:0` token crosses colon straight into value `/b`
    feed_tok(&mut guide, t_colon0, 15.0);

    feed_bytes(&mut guide, br#","c":"#);
    // Space after `:` with low probability must NOT contaminate `/c`
    feed_tok(&mut guide, t_space, 0.0);
    // First byte `1` confident, second (final) byte `2` 50/50 uncertain!
    feed_tok(&mut guide, t_one, 20.0);
    let mut logits = vec![0.0f32; tok.vocab_size()];
    logits[t_one as usize] = 10.0;
    logits[t_two as usize] = 10.0;
    let step = guide.mask_logits(&mut logits);
    guide.accept(t_two, step).unwrap();
    feed_bytes(&mut guide, b"}");

    let vc = guide.value_confidence();
    assert!(vc.contains_key("/a"), "1-byte literal `/a` must be scored: {vc:?}");
    assert!((vc["/a"] - 0.5).abs() < 0.05, "/a should be ~0.5, got {}", vc["/a"]);
    assert!(vc.contains_key("/b"), "multi-byte `:0` token `/b` must be scored: {vc:?}");
    assert!(vc["/b"] > 0.9, "/b should be confident, got {}", vc["/b"]);
    assert!(vc.contains_key("/c"), "split literal `/c` must be scored: {vc:?}");
    assert!((vc["/c"] - 0.5).abs() < 0.05, "final byte `2` (50/50) must be scored, not masked by ws: {}", vc["/c"]);
}

// Audit 2026-12-25 (auditor-claude, HIGH): a ~200-byte schema made the
// guide build a multi-gigabyte shortest value and abort the process.
#[test]
fn huge_min_items_is_rejected_not_allocated() {
    let huge = json!({"type": "array", "items": {"type": "integer"}, "minItems": 4_000_000_000u64});
    assert!(matches!(compile(&huge), Err(SchemaError::TooLarge { .. })));

    // Nested minItems multiply: 1000 x 1000 x "0," is ~2 MB.
    let nested = json!({"type": "array", "minItems": 1000,
        "items": {"type": "array", "minItems": 1000, "items": {"type": "integer"}}});
    assert!(matches!(compile(&nested), Err(SchemaError::TooLarge { .. })));

    // A small root must not hide a huge branch the guide can still reach.
    let hidden_any_of = json!({"anyOf": [{"type": "null"}, huge]});
    assert!(matches!(compile(&hidden_any_of), Err(SchemaError::TooLarge { at }) if at == "#/anyOf/1"));
    let hidden_type_list = json!({"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 4_000_000_000u64});
    assert!(matches!(compile(&hidden_type_list), Err(SchemaError::TooLarge { .. })));
    let hidden_optional = json!({"type": "object", "properties": {"big": huge}});
    assert!(matches!(compile(&hidden_optional), Err(SchemaError::TooLarge { at }) if at == "#/properties/big"));

    // Reasonable sizes still compile.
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
