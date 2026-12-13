"""Side-by-side next-token check: cortex vs llama.cpp on the SAME token ids.

Usage (llama.cpp's llama-server must already be running on the model):
    llama-server -m models/X.gguf --port 8092 -c 2048
    python -I pinky/e2e/llamacpp_reference.py models/X.gguf [--llama-url http://localhost:8092] [--k 10]

For each prompt:
  1. tokenization: llama.cpp /tokenize vs cortex `cortex-topk --text` ids
     (a mismatch is reported; the logit check then uses llama.cpp's ids);
  2. next-token distribution on llama.cpp's ids: llama-server /completion
     (n_predict 1, n_probs k) vs `cortex-topk --tokens ... --k k`.

Pass bar per prompt: same top-1 token, top-k overlap >= k-2, and the top-1
probabilities within 0.05 absolute. Exit code 1 if any prompt fails.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import urllib.request

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "A purchase order is a document that",
    "Q: What is 17 times 23?\nA:",
    "The quick brown fox jumps over the",
    "In 1492, Columbus",
    "Inventory count discrepancies are usually caused by",
    "Translate to French: 'Good morning' ->",
]


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def llama_tokenize(base, text):
    return post(base + "/tokenize", {"content": text, "add_special": True})["tokens"]


def llama_top(base, tokens, k):
    """Top-k next-token probabilities from llama-server, version-tolerant."""
    r = post(base + "/completion", {
        "prompt": tokens, "n_predict": 1, "n_probs": k, "temperature": 0,
        "post_sampling_probs": False, "cache_prompt": False,
    })
    step = r["completion_probabilities"][0]
    out = []
    if "top_logprobs" in step:  # newer llama-server
        for e in step["top_logprobs"]:
            out.append((e["id"], math.exp(e["logprob"]), e.get("token", "")))
    else:  # older: "probs": [{"tok_str", "prob"}], ids not always present
        for e in step["probs"]:
            out.append((e.get("id"), e["prob"], e.get("tok_str", "")))
    return out


def cortex_run(exe, model, args):
    p = subprocess.run([exe, model, *args], capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--llama-url", default="http://localhost:8092")
    ap.add_argument("--cortex-topk", default="target/release/cortex-topk.exe")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--path", default="cached", help="cortex forward: cached|full|cpu")
    a = ap.parse_args()
    a.cortex_topk = os.path.abspath(a.cortex_topk)

    failures = 0
    for text in PROMPTS:
        ref_ids = llama_tokenize(a.llama_url, text)
        # cortex's own tokenization of the same text (BOS per the model):
        # --all-positions prints one line per position, each with its id.
        ids_line = subprocess.run(
            [a.cortex_topk, a.model, "--text", text, "--k", "1", "--all-positions"],
            capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()
        cortex_ids = [json.loads(l)["token"] for l in ids_line]
        tok_ok = cortex_ids == ref_ids

        ref = llama_top(a.llama_url, ref_ids, a.k)
        got = cortex_run(a.cortex_topk, a.model,
                         ["--tokens", ",".join(map(str, ref_ids)), "--k", str(a.k), "--path", a.path])
        got_top = [(t[0], t[1], t[3]) for t in got["top"]]

        ref_set = {t[0] for t in ref if t[0] is not None}
        overlap = len(ref_set & {t[0] for t in got_top})
        top1_same = ref[0][0] == got_top[0][0] if ref[0][0] is not None else ref[0][2] == got_top[0][2]
        dp = abs(ref[0][1] - got_top[0][1])
        ok = tok_ok and top1_same and overlap >= a.k - 2 and dp <= 0.05
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {text[:40]!r}")
        print(f"   tokens {'match' if tok_ok else 'DIFFER'}"
              + ("" if tok_ok else f": llama.cpp {ref_ids} cortex {cortex_ids}"))
        print(f"   top1 llama.cpp {ref[0][2]!r} {ref[0][1]:.4f} | cortex {got_top[0][2]!r} {got_top[0][1]:.4f}"
              f" | top-{a.k} overlap {overlap}")
    print(f"\n{len(PROMPTS) - failures}/{len(PROMPTS)} prompts pass")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
