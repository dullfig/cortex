//! Reference check: print cortex's top-k next-token probabilities for an
//! exact token sequence, as JSON, to compare against llama.cpp's
//! `n_probs` output on the same token ids.
//!
//! Usage:
//!   cortex-topk <model.gguf> (--tokens 1,2,3 | --text "...") [--k 10]
//!               [--path cached|full|cpu] [--all-positions]
//!
//! `--path` picks the forward: `cached` (default; what cortex-server runs:
//! prefill into a GPU KV cache), `full` (one GPU forward, no cache) or
//! `cpu` (the CPU reference forward). `--text` encodes with BOS when the
//! model asks for it and parses special tokens. Output, one JSON object
//! per line: `{"pos": i, "top": [[token_id, prob, logit, "piece"], ...]}`
//! for the last position, or every position with `--all-positions`.

#[cfg(feature = "gpu")]
fn main() {
    use cortex::layers::gpu_engine::GpuEngine;
    use cortex::layers::gpu_kv_cache::GpuKvCache;

    let usage = "usage: cortex-topk <model.gguf> (--tokens 1,2,3 | --text \"...\") \
                 [--k 10] [--path cached|full|cpu] [--all-positions]";
    let mut args = std::env::args().skip(1);
    let path = args.next().expect(usage);
    let (mut tokens_arg, mut text_arg) = (None, None);
    let (mut k, mut fwd, mut all) = (10usize, "cached".to_string(), false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tokens" => tokens_arg = Some(args.next().expect(usage)),
            "--text" => text_arg = Some(args.next().expect(usage)),
            "--k" => k = args.next().and_then(|s| s.parse().ok()).expect(usage),
            "--path" => fwd = args.next().expect(usage),
            "--all-positions" => all = true,
            other => panic!("unknown argument {other}\n{usage}"),
        }
    }

    let loaded = cortex::load_model(&path).expect("load_model failed");
    let tokenizer = loaded.tokenizer;
    let tokens: Vec<u32> = match (tokens_arg, text_arg) {
        (Some(t), None) => t
            .split(',')
            .map(|s| s.trim().parse().expect("--tokens: comma-separated ids"))
            .collect(),
        (None, Some(t)) => tokenizer.encode(&t, tokenizer.add_bos_default()),
        _ => panic!("give exactly one of --tokens / --text\n{usage}"),
    };
    assert!(!tokens.is_empty(), "empty token sequence");
    let vocab = loaded.model.vocab_size();
    let n_layers = loaded.model.n_layers();
    let attn0 = loaded.model.blocks()[0].attention();
    let (n_kv_heads, head_dim) = (attn0.n_kv_heads(), attn0.head_dim());

    let gpu = loaded.gpu.clone().expect("cortex-topk needs the loader's GPU device");
    let max_seq = (tokens.len() + 16).max(256);
    let engine = GpuEngine::with_max_seq(loaded.model, gpu.clone(), max_seq);

    let logits: Vec<f32> = match fwd.as_str() {
        "cached" => {
            let mut cache = GpuKvCache::new(gpu, n_layers, n_kv_heads, head_dim, max_seq);
            engine.forward_full_gpu_with_cache(&tokens, &mut cache)
        }
        "full" => engine.forward_full_gpu(&tokens, 0),
        "cpu" => engine.cpu().forward(&tokens, 0),
        other => panic!("--path {other}: expected cached|full|cpu"),
    };
    assert_eq!(logits.len(), tokens.len() * vocab, "logits shape");

    let first = if all { 0 } else { tokens.len() - 1 };
    for pos in first..tokens.len() {
        let row = &logits[pos * vocab..(pos + 1) * vocab];
        // Softmax in f64 for stable probabilities.
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
        let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]));
        let top: Vec<String> = idx[..k.min(vocab)]
            .iter()
            .map(|&i| {
                let p = (row[i] as f64 - max).exp() / sum;
                let piece = tokenizer.decode(&[i as u32]);
                format!(
                    "[{i}, {p:.6}, {:.4}, {}]",
                    row[i],
                    serde_json_escape(&piece)
                )
            })
            .collect();
        println!("{{\"pos\": {pos}, \"token\": {}, \"top\": [{}]}}", tokens[pos], top.join(", "));
    }
}

/// Minimal JSON string escaping (avoids a serde_json dependency here).
#[cfg(feature = "gpu")]
fn serde_json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("cortex-topk requires the `gpu` feature");
}
