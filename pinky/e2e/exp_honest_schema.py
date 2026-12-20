"""Experiment: forced values vs honest schemas vs evidence follow-ups.

A PO whose quantity is NOT stated, extracted three ways:
  A. quantity is a required integer        -> expect a forced number, flagged
  B. quantity nullable + a problems list   -> expect null + a stated problem
  C. focused follow-up with evidence       -> value + exact quote, quote
     checked by code against the PO text
  D. the same follow-up on a PO that DOES state the quantity -> evidence
     must be found and the value right.

Usage: python -I pinky/e2e/exp_honest_schema.py [--url http://localhost:8095]
"""
import argparse
import json
import urllib.request

PO_MISSING = "PO 5120 for part 77-310 in 304 stainless, quantity to be confirmed by the buyer next week. Ship by Feb 10."
PO_PRESENT = "PO 5121: part 88-102, 6061-T6 aluminum, 50 pcs, anodize clear. Ship by Feb 14."


def ask(url, content, schema):
    body = {"messages": [{"role": "system", "content": "You extract data from purchase orders exactly as written. Never guess."},
                         {"role": "user", "content": content}],
            "temperature": 0.0, "max_tokens": 200,
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.load(r)
    text = j["choices"][0]["message"]["content"]
    flags = j.get("cortex", {}).get("structured", {}).get("low_confidence", [])
    return json.loads(text), [(f["path"], round(f["allowed_mass"], 3)) for f in flags]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8095")
    a = ap.parse_args()

    strict = {"type": "object", "properties": {
        "po_number": {"type": "string"}, "part": {"type": "string"}, "quantity": {"type": "integer"}},
        "required": ["po_number", "part", "quantity"]}
    honest = {"type": "object", "properties": {
        "po_number": {"type": "string"}, "part": {"type": "string"},
        "quantity": {"type": ["integer", "null"]},
        "problems": {"type": "array", "items": {"type": "string"}}},
        "required": ["po_number", "part", "quantity", "problems"]}
    followup = {"type": "object", "properties": {
        "evidence": {"type": ["string", "null"]},
        "value": {"type": ["integer", "null"]}},
        "required": ["evidence", "value"]}
    fq = ("What is the order quantity in this purchase order? First quote, word for word, the exact text that "
          "states the quantity (null if no text states it), then give the quantity as a number (null if not stated).\n\nPO: ")

    v, f = ask(a.url, "Extract the fields from this PO:\n" + PO_MISSING, strict)
    print(f"A strict   : {json.dumps(v)}\n             flags: {f}")
    v, f = ask(a.url, "Extract the fields from this PO:\n" + PO_MISSING, honest)
    print(f"B honest   : {json.dumps(v)}\n             flags: {f}")
    for label, po in (("C follow-up (missing)", PO_MISSING), ("D follow-up (present)", PO_PRESENT)):
        v, f = ask(a.url, fq + po, followup)
        ev = v.get("evidence")
        grounded = bool(ev) and ev.strip().lower() in po.lower()
        verdict = ("value grounded in the PO" if grounded and v.get("value") is not None
                   else "no evidence: route to a person" if v.get("value") is None or not grounded
                   else "?")
        print(f"{label}: {json.dumps(v)}\n             quote found in PO: {grounded} -> {verdict}; flags: {f}")


if __name__ == "__main__":
    main()
