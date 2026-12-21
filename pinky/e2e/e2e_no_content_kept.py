"""No content kept: prompts and outputs never reach logs, metrics or disk.

Starts its own cortex-server, in an empty temporary working directory, with
cortex logging at its most verbose (trace). Sends chat requests carrying a
unique marker string in the prompt, in a JSON schema, and (by asking the
model to repeat it) in the reply; also a tokenize call and an error case.
Then checks that the marker appears nowhere:

- in the server's stdout or stderr (every log line),
- in GET /metrics,
- in any file under the working directory, or any file created in the
  system temp directory during the run.

The marker must actually have reached the model and come back, or the
test proves nothing: that is checked too.

Usage:  python -I pinky/e2e/e2e_no_content_kept.py <server.exe> <model.gguf> [--port 8097]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def files_containing(root, needle, since=None):
    hits = []
    for dirpath, _, names in os.walk(root):
        for name in names:
            path = os.path.join(dirpath, name)
            try:
                if since is not None and os.path.getmtime(path) < since:
                    continue
                with open(path, "rb") as f:
                    if needle in f.read():
                        hits.append(path)
            except OSError:
                pass
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8097)
    a = ap.parse_args()

    marker = "ZQX" + uuid.uuid4().hex[:10].upper()
    url = f"http://127.0.0.1:{a.port}"
    workdir = tempfile.mkdtemp(prefix="cortex-nck-")
    started = time.time()
    env = dict(os.environ, RUST_LOG="cortex=trace,cortex_server=trace,info")
    out_path = os.path.join(tempfile.gettempdir(), f"nck-{marker[:6]}-out.log")
    err_path = os.path.join(tempfile.gettempdir(), f"nck-{marker[:6]}-err.log")
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen(
            [os.path.abspath(a.server), "--model", os.path.abspath(a.model), "--port", str(a.port), "--bind", "127.0.0.1"],
            cwd=workdir, env=env, stdout=out, stderr=err,
        )
        failures = 0
        try:
            for _ in range(180):
                try:
                    urllib.request.urlopen(url + "/health", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            else:
                print("FAIL  server did not come up")
                return 1

            # 1. Plain chat: the reply should repeat the marker.
            code, body = post(url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"Repeat exactly this code and nothing else: {marker}"}],
                "temperature": 0.0, "max_tokens": 24, "seed": 1,
            })
            echoed = code == 200 and marker in body
            how = "plain echo"
            if not echoed:
                # Some models refuse to repeat a random code (Llama 3.2 3B
                # answers that it looks like a password). Force the echo
                # with structured output: a `const` field makes the model
                # write the marker whatever it prefers, so the output side
                # of the guarantee is always exercised.
                code, body = post(url + "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"Repeat exactly this code: {marker}"}],
                    "temperature": 0.0, "max_tokens": 40, "seed": 1,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "echo", "schema": {
                        "type": "object", "properties": {"code": {"const": marker}}, "required": ["code"]}}},
                })
                echoed = code == 200 and marker in body
                how = "forced with a const schema (the model would not echo it)"
            print(f"{'PASS' if echoed else 'FAIL'}  the marker reached the model and came back ({code}, {how})")
            failures += not echoed

            # 2. Structured output, marker in the schema and the prompt.
            code, body = post(url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"Part number is {marker}. Extract it."}],
                "temperature": 0.0, "max_tokens": 40,
                "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {
                    "type": "object", "properties": {"part": {"type": "string", "description": f"e.g. {marker}"}},
                    "required": ["part"]}}},
            })
            print(f"{'PASS' if code == 200 else 'FAIL'}  structured request ({code})")
            failures += code != 200

            # 3. Tokenize, and an error path (a 400 that names the schema keyword).
            code, _ = post(url + "/v1/tokenize", {"text": f"count me {marker}"})
            print(f"{'PASS' if code == 200 else 'FAIL'}  tokenize ({code})")
            failures += code != 200
            code, _ = post(url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": marker}], "max_tokens": 8,
                "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {
                    "type": "string", "pattern": marker}}},
            })
            print(f"{'PASS' if code == 400 else 'FAIL'}  rejected schema is a 400 ({code})")
            failures += code != 400

            # 4. A timed-out request (generation stopped mid-way).
            code, _ = post(url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"Write a long story about {marker}."}],
                "temperature": 0.0, "max_tokens": 800, "timeout_ms": 800,
            })
            print(f"{'PASS' if code in (504, 200) else 'FAIL'}  timeout path ({code})")

            with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
                metrics = r.read().decode()
        finally:
            proc.terminate()
            proc.wait(timeout=30)

    needle = marker.encode()
    logs = open(out_path, "rb").read() + open(err_path, "rb").read()
    checks = [
        ("server logs (trace level)", needle not in logs, f"{len(logs)} bytes of log"),
        ("GET /metrics", marker not in metrics, f"{len(metrics)} bytes"),
        ("files in the working directory", not files_containing(workdir, needle), workdir),
        ("files created in the temp directory", not [
            p for p in files_containing(tempfile.gettempdir(), needle, since=started)
            if p not in (out_path, err_path)
        ], tempfile.gettempdir()),
    ]
    for name, ok, note in checks:
        print(f"{'PASS' if ok else 'FAIL'}  marker absent from {name} ({note})")
        failures += not ok
    if len(logs) < 1000:
        print("FAIL  suspiciously little log output: was trace logging on?")
        failures += 1
    os.remove(out_path)
    os.remove(err_path)
    print(f"\n{failures} FAILED" if failures else "\nall passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
