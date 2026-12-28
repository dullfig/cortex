//! Structured output: re-exported from the standalone pure-Rust
//! [`cortex_grammar`] crate so `cortex`, `cortex-cloud`, `cortex-local`, and
//! sibling engines (`ternary-rs`) share one JSON Schema constrained-decoding
//! implementation.

pub use cortex_grammar::*;

impl cortex_grammar::Vocab for crate::tokenizer::Tokenizer {
    fn vocab_size(&self) -> usize {
        Self::vocab_size(self)
    }

    fn eos_token_id(&self) -> u32 {
        Self::eos_token_id(self)
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        Self::token_bytes(self, id)
    }
}

#[cfg(test)]
mod real_vocab_tests {
    use std::sync::Arc;
    use serde_json::json;
    use super::*;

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

    fn tokenizer(file: &str) -> Option<crate::tokenizer::Tokenizer> {
        let path = format!("{}/../models/{file}", env!("CARGO_MANIFEST_DIR"));
        let gguf = crate::gguf::GgufFile::open(&path).ok()?;
        crate::tokenizer::Tokenizer::from_gguf(&gguf).ok()
    }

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
            let mut logits = vec![0f32; index.vocab_size()];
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
        for seed in 0..5u64 {
            let (out, _mean, _) = generate(index, schema.clone(), 400, |l, r| {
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
            assert!(
                Matcher::new(Arc::new(compile(&schema).unwrap()))
                    .feed(text.as_bytes())
                    .is_some_and(|m| m.is_complete()),
                "{label}: schema"
            );
            assert!(v["quantity"].is_i64(), "{label}: quantity must be an integer: {text}");
        }
        let here = index.exact_token(b"Here");
        let (out, _, _) = generate(index, schema.clone(), 400, |l, _| {
            if let Some(t) = here {
                l[t as usize] = 100.0;
            }
        });
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with('{'), "{label}: no preamble: {text}");
        serde_json::from_str::<serde_json::Value>(&text).unwrap();

        let needed = Matcher::new(Arc::new(compile(&schema).unwrap()))
            .shortest_completion()
            .unwrap()
            .len();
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
        assert!(
            Matcher::new(Arc::new(compile(&schema).unwrap()))
                .feed(text.as_bytes())
                .is_some_and(|m| m.is_complete()),
            "{label}: tight budget: {text}"
        );
        assert!(forced > 0, "{label}: the tight budget must have forced the close");
    }

    #[test]
    fn qwen2_real_gguf_vocabulary_integration() {
        let Some(tok) = tokenizer("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") else { return };
        let index = Arc::new(TokenIndex::new(&tok).expect("Qwen 2 has all 256 byte tokens"));
        check(&index, "qwen2");
    }

    #[test]
    fn per_value_confidence_with_real_gguf_vocabulary() {
        let Some(tok) = tokenizer("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") else { return };
        let index = Arc::new(TokenIndex::new(&tok).unwrap());
        let schema = json!({
            "type": "object",
            "properties": {
                "quantity": {"type": "integer"},
                "status": {"type": "string", "enum": ["to_follow", "stated"]}
            },
            "required": ["quantity", "status"]
        });
        let mut guide = Guide::json(Arc::clone(&index), Arc::new(compile(&schema).unwrap()), 400).unwrap();
        let n = index.vocab_size();
        let walk = |guide: &mut Guide<Matcher>, bytes: &[u8]| {
            let mut fed = 0;
            while fed < bytes.len() {
                let (t, k) = index.longest_prefix_token(&bytes[fed..]).unwrap();
                let mut logits = vec![0f32; n];
                logits[t as usize] = 40.0;
                let step = guide.mask_logits(&mut logits);
                guide.accept(t, step).unwrap();
                fed += k;
            }
        };
        walk(&mut guide, br#"{"quantity":"#);
        let zero = index.exact_token(b"0").unwrap();
        let seven = index.exact_token(b"7").unwrap();
        let mut logits = vec![-30f32; n];
        logits[zero as usize] = 0.0;
        logits[seven as usize] = 0.0;
        let step = guide.mask_logits(&mut logits);
        guide.accept(seven, step).unwrap();

        let comma = index.exact_token(b",").unwrap();
        let mut logits = vec![-30f32; n];
        for b in [&b","[..], b"5", b"3", b"8"] {
            logits[index.exact_token(b).unwrap() as usize] = 0.0;
        }
        let step = guide.mask_logits(&mut logits);
        guide.accept(comma, step).unwrap();
        walk(&mut guide, br#""status":"#);
        let q = index.exact_token(b"\"").unwrap();
        let mut logits = vec![0f32; n];
        logits[q as usize] = 40.0;
        let step = guide.mask_logits(&mut logits);
        guide.accept(q, step).unwrap();
        walk(&mut guide, b"to_follow\"}");

        let conf = guide.value_confidence();
        assert!((conf["/quantity"] - 0.5).abs() < 0.01);
        assert!(conf["/status"] > 0.9);
        assert!(guide.low_confidence(0.5).is_empty());
    }
}
