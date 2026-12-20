"""End-to-end check of structured output (response_format) on a running cortex-server.

Usage:  python -I pinky/e2e/e2e_structured.py [--url http://localhost:8095]

Every constrained reply must parse as JSON and satisfy the schema (checked
here with a small validator for the subset the test schemas use). Error
cases must be 400s naming the problem.
"""
import argparse
import json
import time
import urllib.error
import urllib.request

PO_TEXT = """PURCHASE ORDER 4471   Date: 2026-12-02
Vendor: Danu Machine Works
Ship to: Acme Fluid Systems, 200 Industrial Way, Fresno CA
Item 1: Part 1042-B Rev C  Bore housing  Qty 50  Unit $38.40
  Material 6061-T6 aluminum. Anodize type II black per MIL-A-8625.
  Bore dia 2.000 +/-.002. Deburr all edges.
Required ship date: March 3, 2027. Expedite.
"""

TRAVELER_SCHEMA = {
    "type": "object",
    "properties": {
        "po_number": {"type": "string", "maxLength": 20},
        "part_number": {"type": "string"},
        "revision": {"type": ["string", "null"]},
        "quantity": {"type": "integer"},
        "material": {"type": "string", "enum": ["6061-T6", "7075-T6", "304SS", "other"]},
        "finish": {"type": ["string", "null"]},
        "rush": {"type": "boolean"},
        "operations": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "seq": {"type": "integer"},
                    "operation": {"type": "string"},
                    "notes": {"type": ["string", "null"]},
                },
                "required": ["seq", "operation"],
            },
        },
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["po_number", "part_number", "quantity", "material", "rush", "operations"],
}


def validate(v, s, path="$"):
    """Minimal validator for the subset used here; returns a list of errors."""
    errs = []
    if "enum" in s:
        return [] if v in s["enum"] else [f"{path}: {v!r} not in enum"]
    types = s.get("type")
    types = types if isinstance(types, list) else [types] if types else []
    def is_type(t):
        return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
                "integer": isinstance(v, int) and not isinstance(v, bool), "number": isinstance(v, (int, float)) and not isinstance(v, bool),
                "boolean": isinstance(v, bool), "null": v is None}[t]
    if types and not any(is_type(t) for t in types):
        return [f"{path}: {v!r} is not {types}"]
    if isinstance(v, dict):
        props = s.get("properties", {})
        for r in s.get("required", []):
            if r not in v:
                errs.append(f"{path}: missing {r}")
        for k, x in v.items():
            if props and k not in props:
                errs.append(f"{path}: unexpected {k}")
            elif k in props:
                errs += validate(x, props[k], f"{path}.{k}")
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 10**9):
            errs.append(f"{path}: {len(v)} items")
        for i, x in enumerate(v):
            errs += validate(x, s.get("items", {}), f"{path}[{i}]")
    if isinstance(v, str) and "maxLength" in s and len(v) > s["maxLength"]:
        errs.append(f"{path}: longer than {s['maxLength']}")
    return errs


def post(url, body, stream=False):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            if not stream:
                j = json.load(r)
                return 200, j["choices"][0]["message"]["content"], j["choices"][0]["finish_reason"], time.time() - t0
            text, finish = "", None
            for line in r:
                line = line.decode().strip()
                if line.startswith("data:") and "[DONE]" not in line:
                    j = json.loads(line[5:])
                    if "error" in j:
                        return 500, j["error"]["message"], None, time.time() - t0
                    c = j["choices"][0]
                    text += c["delta"].get("content") or ""
                    finish = c.get("finish_reason") or finish
            return 200, text, finish, time.time() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body).get("error", {}).get("message", body)
        except ValueError:
            pass
        return e.code, body, None, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8095")
    a = ap.parse_args()
    msgs = [{"role": "system", "content": "You draft shop travelers for a CNC machine shop from purchase orders."},
            {"role": "user", "content": "Draft the traveler for this PO:\n\n" + PO_TEXT}]
    rf = {"type": "json_schema", "json_schema": {"name": "traveler", "strict": True, "schema": TRAVELER_SCHEMA}}
    failures = 0

    for temp in (0.0, 0.7):
        for stream in (False, True):
            code, text, finish, dt = post(a.url, {"messages": msgs, "temperature": temp, "max_tokens": 600,
                                                   "stream": stream, "response_format": rf}, stream)
            label = f"traveler temp={temp} stream={stream}"
            try:
                v = json.loads(text)
                errs = validate(v, TRAVELER_SCHEMA)
            except Exception as e:
                v, errs = None, [f"not JSON: {e}"]
            ok = code == 200 and not errs
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {label}  ({dt:.1f}s, finish={finish})")
            if errs:
                print("      ", errs[:3])
            print("      ", text[:400].replace("\n", " "))

    # json_object mode
    code, text, finish, dt = post(a.url, {"messages": [{"role": "user", "content": "List three CNC machine types with one strength each."}],
                                          "temperature": 0.0, "max_tokens": 200, "response_format": {"type": "json_object"}})
    try:
        ok = code == 200 and isinstance(json.loads(text), dict)
    except Exception:
        ok = False
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  json_object  ({dt:.1f}s): {text[:200]!r}")

    # Sampling stays random under the constraint (regression: -inf masks
    # once made every constrained generation greedy).
    outs = set()
    for _ in range(3):
        code, text, _, _ = post(a.url, {"messages": [{"role": "user", "content": "Invent a name and a one-line motto for a machine shop."}],
                                        "temperature": 1.0, "max_tokens": 80, "response_format": {"type": "json_object"}})
        outs.add(text)
    ok = len(outs) >= 2
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  temperature 1.0 varies under the constraint: {len(outs)} distinct of 3")

    # Confidence report: a PO with no quantity, under a schema requiring an
    # integer, must be flagged at $.quantity (non-stream and stream).
    qschema = {"type": "object", "properties": {"po_number": {"type": "string"}, "part": {"type": "string"},
               "quantity": {"type": "integer"}}, "required": ["po_number", "part", "quantity"]}
    qmsgs = [{"role": "user", "content": 'Extract the fields: "PO 5120 for part 77-310, quantity to be confirmed by the buyer next week."'}]
    qrf = {"type": "json_schema", "json_schema": {"name": "po", "schema": qschema}}
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(
        {"messages": qmsgs, "temperature": 0.0, "max_tokens": 80, "response_format": qrf}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.load(r)
    low = body.get("cortex", {}).get("structured", {}).get("low_confidence", [])
    ok = any(l["path"] == "$.quantity" for l in low)
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  missing quantity flagged (non-stream): {low}")
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(
        {"messages": qmsgs, "temperature": 0.0, "max_tokens": 80, "stream": True, "response_format": qrf}).encode(),
        headers={"Content-Type": "application/json"})
    report = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data:") and "[DONE]" not in line:
                j = json.loads(line[5:])
                if "cortex" in j:
                    report = j["cortex"]
    low = (report or {}).get("structured", {}).get("low_confidence", [])
    ok = any(l["path"] == "$.quantity" for l in low)
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  missing quantity flagged (stream): {low}")

    # Tight budget: still complete JSON.
    code, text, finish, dt = post(a.url, {"messages": msgs, "temperature": 0.0, "max_tokens": 120, "response_format": rf})
    try:
        errs = validate(json.loads(text), TRAVELER_SCHEMA)
    except Exception as e:
        errs = [f"not JSON: {e}"]
    ok = code == 200 and not errs
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  tight budget (120 tokens)  finish={finish}: {text[:300]!r} {errs[:2]}")

    # Errors: unsupported keyword, and tools + response_format.
    code, msg, _, _ = post(a.url, {"messages": msgs, "max_tokens": 50, "response_format":
                                   {"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "^PN"}}}})
    ok = code == 400 and "pattern" in msg
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  unsupported keyword -> {code}: {msg}")
    code, msg, _, _ = post(a.url, {"messages": msgs, "max_tokens": 50, "response_format": {"type": "json_object"},
                                   "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]})
    ok = code == 400
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  tools + response_format -> {code}: {msg}")

    print(f"\n{'ALL PASS' if not failures else f'{failures} FAILED'}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
