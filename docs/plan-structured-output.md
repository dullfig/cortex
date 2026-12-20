# Plan: structured output (JSON-schema constrained generation)

**Status:** APPROVED by the operator 2026-12-19 (all three phases, one PR each).
**Feature:** Structured output (JSON-schema constrained generation). Pin: `betty-outputs-json`.

## Why

MyERP's Betty writes JSON that code turns into records and Typst forms.
An unconstrained model sometimes adds a preamble, drops a bracket, invents a
field or writes "N/A" where a number belongs. Structured output makes that
impossible: at every step cortex allows only the tokens that keep the output
a valid prefix of JSON matching the caller's schema. The model still picks
the content; it just cannot leave the schema.

## API (OpenAI-compatible)

`POST /v1/chat/completions` gains `response_format`:
- `{"type": "json_object"}`: any valid JSON object.
- `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": true}}`.

Same field in `cortex-local`'s `ChatRequest`. A schema keyword cortex does not
support is a **400 naming the keyword**, never silently ignored.

**Supported subset (v1):**
- `type`: object / array / string / number / integer / boolean / null.
- Objects: `properties`, `required`, `additionalProperties: false`
  (properties emitted in schema order).
- Arrays: `items`, `minItems`, `maxItems`.
- Strings: `enum`, `maxLength`.
- Numbers: integer vs number.
- `enum` / `const` on any type, `anyOf` of simple types, nested to any depth.

That covers travelers, PO entry and form descriptions. `pattern` (regex),
`$ref` and `format` come later.

## Design

1. **Schema -> grammar** (`cortex/src/structured/`): compile the schema into a
   character-level pushdown automaton (a JSON parser that knows the schema:
   which key comes next, which values a field allows, when it may close).
   Pure Rust, no model needed; heavily unit-tested.
2. **Token masking:**
   - At load, decode every vocabulary token to its bytes and build a trie of
     them (128k tokens for Llama 3).
   - Each step, walk the trie with the automaton from its current state:
     subtrees the automaton rejects are pruned, so the cost is far below
     128k x token length.
   - Disallowed tokens get logit -inf, then the normal sampler runs
     (temperature 0 = greedy, so output is repeatable).
   - End-of-sequence is allowed only when the JSON is complete.
3. **Engine integration:**
   - Constrained requests use the logits path (scores read back, masked on
     the CPU, sampled).
   - The GPU greedy path (4-byte argmax) cannot mask, so constrained
     requests skip it in v1. Uploading the mask to the GPU argmax is a
     later speed step that fits with "sampling on the GPU".
   - Streaming works unchanged: deltas are valid JSON prefixes.
4. **Prompting:** the schema is also summarized into the system turn, so the
   model knows the field meanings. Constraining handles syntax; the prompt
   handles intent.

## Validation

- **Automaton:** accepts valid documents and rejects invalid ones for every
  supported keyword; a generated corpus of schema + valid/invalid JSON pairs.
- **Masking:** with the real Llama 3 and Qwen tokenizers, every token the
  mask allows keeps the automaton alive, and every completion it permits
  is reachable (no dead ends, e.g. a number that cannot be closed).
- **End to end, Llama-3.2-3B and Llama-3.1-8B:** 100% of outputs parse and
  validate against their schema on a test set (shop traveler, PO entry,
  form description, enum classification), at temperature 0 and 0.7.
  Compared with the same prompts unconstrained, to show what it prevents.
- **Speed:** tokens/s constrained vs unconstrained; mask cost per token
  measured and kept small against the forward pass.
- Workspace tests pass; malformed or unsupported schemas are 400s, never
  panics (a schema is untrusted input like a model file).

## Phases (one PR each)

1. **Grammar:** schema subset -> automaton, with unit tests (no engine change).
2. **Masking + API:**
   - vocabulary trie, the mask in the sampler;
   - `response_format` in cortex-cloud and cortex-local;
   - 400s for unsupported keywords.
3. **End-to-end validation** on the 3B and 8B with the test schemas, speed
   measured; `api-spec.md` documented; the chat page gets an optional
   "JSON schema" box for trying it.

## Not in scope (v1)

- Regex `pattern`, `$ref`, `format` validation (dates etc.: v2).
- Mask on the GPU / constrained greedy on the GPU (a later speed step).
- Tool-call constraining (the same machinery applies later).

## Progress

- **Phase 1 (PR #11):** schema -> byte-level matcher. Done.
- **Phase 2 (PR #12):** token guide + `response_format` in cortex-server.
  Found by tests and fixed: strict UTF-8, whitespace padding, budget jumps,
  i64-sized integers, and the sampler treating the `-inf` mask as corruption
  (temperature was silently ignored).
- **Phase 3 (this PR):**
  - **Confidence report:** per value path, the share of the model's
    probability on allowed tokens; values under 0.5 are reported in
    `cortex.structured.low_confidence`. Structure (keys, brackets) is
    never scored; budget-forced tokens are counted separately.
  - `response_format` in cortex-local (shared parsing in
    `cortex::structured::response_format`;
    `TransformerModel::generate_with` takes a token picker).
  - Chat page: a "Reply format" panel; structured replies are shown
    formatted, with flags.
  - `api-spec.md` "Structured output" section.
  - Verified in a browser on Llama-3.2-3B. A PO with no quantity under a
    schema requiring an integer returns `"quantity": 0` with
    `check $.quantity (2%)`. A complete PO returns correct values and no flags.
