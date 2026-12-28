# grammar API (v1.0.2)

## Overview
Engine-agnostic pure-Rust constrained decoding for OpenAI `response_format` (`json_schema` and `json_object`) and mid-stream OpenAI `tools` / `tool_choice` calls, shared across Cortex (`cortex-server`, `cortex-local`) and Ternary-rs (`bitnet-serve`) with zero GPU, GGUF, tokenizer, or HTTP framework dependencies (`serde_json` with `preserve_order` and `thiserror` only; `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`). Import as `cortex-grammar` (workspace member at `modules/grammar`, or via `git = "https://github.com/dullfig/cortex", branch = "main"`). For `response_format`, engines follow a three-step integration seam: build an `Arc<TokenIndex>` once at model load, compile a `Guide` per request, and mask logits, accept sampled tokens, and attach confidence reports with `LOW_CONFIDENCE_THRESHOLD` (`0.5`) in the decode loop. For mid-stream `tools` constraining, engines build a `ToolGrammarSession` (activating on `<tool_call>`, `<|tool_call|>`, `[TOOL_CALLS]`, or `{"tool_call"` under `ToolChoice::Auto`, or from token 0 under `ToolChoice::Required` / `ToolChoice::Function`) and use `tools` helpers for extraction, SSE holdback, preemption safety, and OpenAI wire serialization.

## Getting started
```rust
use std::sync::Arc;
use cortex_grammar::{Guide, LOW_CONFIDENCE_THRESHOLD, TokenIndex};

let index = Arc::new(TokenIndex::from_vocab(
    257,
    &[256],
    |id| (id < 256).then(|| vec![id as u8]),
)?);

let mut guide = Guide::from_json_schema_str(
    Arc::clone(&index),
    r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
    64,
)?;

let mut logits = vec![0.0_f32; index.vocab_size()];
let step = guide.mask_logits(&mut logits);
let _done = guide.accept(b'{' as u32, step)?;
let _report = guide.report_json_str(LOW_CONFIDENCE_THRESHOLD);
```

## Reference

### `response_format`
**Signature:** `pub mod response_format;`
**Purpose:** OpenAI-compatible `response_format` parsing and system-prompt helpers. Exposes `response_format::ERROR_TYPE` (`"invalid_response_format"`), `response_format::parse`, `response_format::parse_str`, `response_format::instruction`, and `response_format::instruction_str`.
**Parameters:** Callers pass either a parsed `serde_json::Value` (`parse`, `instruction`) or a raw JSON `&str` (`parse_str`, `instruction_str`) for zero-`serde_json` integrations.
**Returns:** Compiled `Option<Arc<Node>>` schema roots (`None` for plain text) and system-prompt instruction strings.
**Errors:** Parsing helpers return `Err(String)` naming the invalid field or unsupported JSON Schema keyword, intended for HTTP `400` responses with `error.type = response_format::ERROR_TYPE`.
**Example:**
```rust
use cortex_grammar::response_format;

let err_type = response_format::ERROR_TYPE;
let root = response_format::parse_str(r#"{"type":"json_object"}"#)?;
```

### `tools`
**Signature:** `pub mod tools;`
**Purpose:** Shared OpenAI `tools` / `tool_choice` prompt formatting, union schema compilation, mid-stream `<tool_call>` grammar constraining, streaming prose holdback, critical-section detection, and OpenAI JSON/SSE serialization. Exposes constants `tools::ERROR_TYPE`, `tools::TOOL_CALL_OPEN_TAG`, and `tools::TOOL_CALL_CLOSE_TAG`; core types `ToolDef`, `ToolChoice`, `ParsedToolCall`, `ToolStepOutcome`, and `ToolGrammarSession`; and helpers `tools::parse_tools_value`, `tools::parse_tools_json_str`, `tools::system_instruction`, `tools::system_instruction_with_choice`, `tools::system_instruction_from_str`, `tools::format_assistant_tool_calls`, `tools::format_tool_result`, `tools::compile_tool_call_union`, `tools::stream_safe_prose_prefix`, `tools::normalize_arguments`, `tools::extract_json_object`, `tools::parse_tool_calls`, `tools::to_openai_tool_calls_json`, `tools::to_openai_stream_delta_json`, and `tools::is_in_critical_section`.
**Parameters:** See each helper's signature; both `serde_json::Value` and zero-`serde_json` `&str` entry points are provided.
**Returns:** Validated tool definitions, prompt blocks, compiled union `Node`s, active `ToolGrammarSession`s, extracted `ParsedToolCall` lists, or OpenAI-formatted JSON strings.
**Errors:** Validation and parsing helpers return `Err(String)` suitable for HTTP `400` responses with `error.type = tools::ERROR_TYPE` (`"invalid_tools"`).
**Example:**
```rust
use cortex_grammar::tools;

let err_type = tools::ERROR_TYPE;
let open_tag = tools::TOOL_CALL_OPEN_TAG;
```

### `LOW_CONFIDENCE_THRESHOLD`
**Signature:** `pub const LOW_CONFIDENCE_THRESHOLD: f32 = 0.5;`
**Purpose:** Default `allowed_mass` threshold (`0.5`) below which a constrained leaf value is flagged in `low_confidence` as having been forced by the schema. Pass to `Guide::report`, `Guide::report_json_str`, `Guide::structured_fields_json_str`, or `Guide::low_confidence`.
**Parameters:** none
**Returns:** `0.5_f32`
**Errors:** none
**Example:**
```rust
use cortex_grammar::{Guide, LOW_CONFIDENCE_THRESHOLD, Matcher};

let report = guide.report_json_str(LOW_CONFIDENCE_THRESHOLD);
```

### `VALUE_CONFIDENCE_METHOD`
**Signature:** `pub const VALUE_CONFIDENCE_METHOD: &str = "min_token_prob";`
**Purpose:** Name of the per-value confidence method, reported with the scores so callers can calibrate thresholds per method.
**Parameters:** none
**Returns:** `"min_token_prob"`
**Errors:** none
**Example:**
```rust
use cortex_grammar::VALUE_CONFIDENCE_METHOD;

assert_eq!(VALUE_CONFIDENCE_METHOD, "min_token_prob");
```

### `Vocab`
**Signature:** `pub trait Vocab`
**Purpose:** Minimal engine-agnostic vocabulary view used to build a `TokenIndex` once at model load. Engines that prefer not to implement a trait can call `TokenIndex::from_vocab` directly with a closure `|token_id| -> Option<Vec<u8>>`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::{GuideError, TokenIndex, Vocab};

fn build_index<V: Vocab>(vocab: &V) -> Result<TokenIndex, GuideError> {
    TokenIndex::new(vocab)
}
```

### `TokenIndex`
**Signature:** `pub struct TokenIndex`
**Purpose:** Per-model index of token bytes for guided generation.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::TokenIndex;

let index = TokenIndex::from_vocab(257, &[256], |id| (id < 256).then(|| vec![id as u8]))?;
```

### `TokenIndex.new`
**Signature:** `pub fn new<V: Vocab + ?Sized>(vocab: &V) -> Result<Self, GuideError>`
**Purpose:** Builds the index from any `Vocab` implementation.
**Parameters:** `vocab` — a reference to a `Vocab` implementation.
**Returns:** `Result<Self, GuideError>` containing the built `TokenIndex`.
**Errors:** `GuideError::MissingEosToken` if no in-range EOS token is supplied; `GuideError::MissingByteToken` when some legal RFC 8259 JSON / RFC 3629 UTF-8 byte (`\t`, `\n`, `\r`, `0x20..=0xBF`, `0xC2..=0xF4`) has no single-byte token.
**Example:**
```rust
use cortex_grammar::{GuideError, TokenIndex, Vocab};

fn load<V: Vocab>(vocab: &V) -> Result<TokenIndex, GuideError> {
    TokenIndex::new(vocab)
}
```

### `TokenIndex.from_vocab_bytes`
**Signature:** `pub fn from_vocab_bytes<B: AsRef<[u8]>>( n_vocab: usize, eos_token_ids: &[u32], mut token_bytes_fn: impl FnMut(u32) -> B, ) -> Result<Self, GuideError>`
**Purpose:** Convenience constructor for tokenizers whose lookup already returns raw bytes (with an empty `Vec` / `&[u8]` for BOS/EOS/control tokens, such as `ternary-rs`'s `decode_token_bytes(id, false) -> Vec<u8>`).
**Parameters:** `n_vocab`, `eos_token_ids`, and `token_bytes_fn` returning raw bytes (empty for BOS/EOS/control tokens).
**Returns:** `Result<Self, GuideError>` containing the built `TokenIndex`.
**Errors:** `GuideError` on invalid EOS or missing single-byte tokens.
**Example:**
```rust
use cortex_grammar::TokenIndex;

let index = TokenIndex::from_vocab_bytes(257, &[256], |id| {
    if id < 256 { vec![id as u8] } else { Vec::new() }
})?;
```

### `TokenIndex.from_vocab`
**Signature:** `pub fn from_vocab<B: AsRef<[u8]>>( n_vocab: usize, eos_token_ids: &[u32], mut token_bytes_fn: impl FnMut(u32) -> Option<B>, ) -> Result<Self, GuideError>`
**Purpose:** Engine-agnostic constructor from `n_vocab`, `eos_token_ids`, and a `token_id -> Option<bytes>` lookup closure (no trait required). Any token listed in `eos_token_ids` is automatically treated as a non-text control token even if `token_bytes` returns `Some(...)` for it.
**Parameters:** `n_vocab`, `eos_token_ids`, and `token_bytes_fn` (a `token_id -> Option<bytes>` lookup closure).
**Returns:** `Result<Self, GuideError>` containing the built `TokenIndex`.
**Errors:** `GuideError` on invalid EOS or missing single-byte tokens.
**Example:**
```rust
use cortex_grammar::TokenIndex;

let index = TokenIndex::from_vocab(257, &[256], |id| (id < 256).then(|| vec![id as u8]))?;
```

### `TokenIndex.vocab_size`
**Signature:** `pub fn vocab_size(&self) -> usize`
**Purpose:** Number of token IDs indexed (`0..vocab_size()`).
**Parameters:** none
**Returns:** `usize` — the number of indexed token IDs.
**Errors:** none
**Example:**
```rust
let n = index.vocab_size();
```

### `TokenIndex.token_bytes`
**Signature:** `pub fn token_bytes(&self, id: u32) -> Option<&[u8]>`
**Purpose:** Bytes a token writes (`None` for control / EOS tokens).
**Parameters:** `id` — token ID to inspect.
**Returns:** `Option<&[u8]>` — the token's bytes, or `None` for control / EOS tokens.
**Errors:** none
**Example:**
```rust
let bytes = index.token_bytes(b'{' as u32);
```

### `TokenIndex.eos`
**Signature:** `pub fn eos(&self) -> u32`
**Purpose:** Primary end-of-sequence token id.
**Parameters:** none
**Returns:** `u32` — the primary end-of-sequence token ID.
**Errors:** none
**Example:**
```rust
let eos_id = index.eos();
```

### `TokenIndex.eos_token_ids`
**Signature:** `pub fn eos_token_ids(&self) -> &[u32]`
**Purpose:** All end-of-sequence / end-of-turn token ids registered on this index.
**Parameters:** none
**Returns:** `&[u32]` — all registered EOS / EOT token IDs.
**Errors:** none
**Example:**
```rust
let eos_ids = index.eos_token_ids();
```

### `TokenIndex.is_eos`
**Signature:** `pub fn is_eos(&self, id: u32) -> bool`
**Purpose:** Whether `id` is one of the registered EOS / EOT tokens.
**Parameters:** `id` — token ID to check.
**Returns:** `bool` — `true` if `id` is one of the registered EOS / EOT tokens.
**Errors:** none
**Example:**
```rust
let is_stop = index.is_eos(index.eos());
```

### `TokenIndex.longest_prefix_token`
**Signature:** `pub fn longest_prefix_token(&self, bytes: &[u8]) -> Option<(u32, usize)>`
**Purpose:** Longest single text token whose bytes are a prefix of `bytes`, with its byte length.
**Parameters:** `bytes` — byte slice to match against.
**Returns:** `Option<(u32, usize)>` — the matching token ID and its byte length, if any.
**Errors:** none
**Example:**
```rust
let hit = index.longest_prefix_token(b"{\"a\":1}");
```

### `TokenIndex.exact_token`
**Signature:** `pub fn exact_token(&self, bytes: &[u8]) -> Option<u32>`
**Purpose:** First text token whose raw bytes equal `bytes` exactly, if any.
**Parameters:** `bytes` — raw bytes to match.
**Returns:** `Option<u32>` — the first matching text token ID, if any.
**Errors:** none
**Example:**
```rust
let brace = index.exact_token(b"{");
```

### `Constraint`
**Signature:** `pub trait Constraint: Clone + Send`
**Purpose:** A constraint on generated output: the interface between the token mask and whatever defines valid output (JSON schema today; a choice list, regex or grammar later).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::{Constraint, Guide};

fn mask_next<C: Constraint>(guide: &mut Guide<C>, logits: &mut [f32]) {
    let _step = guide.mask_logits(logits);
}
```

### `Guide`
**Signature:** `pub struct Guide<C: Constraint>`
**Purpose:** One generation's guide: masks logits, advances on the chosen token.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Guide, Matcher, json_object};

let guide: Guide<Matcher> = Guide::json(Arc::clone(&index), Arc::new(json_object()), 64)?;
```

### `Guide.json`
**Signature:** `pub fn json(index: Arc<TokenIndex>, root: Arc<Node>, max_tokens: usize) -> Result<Self, GuideError>`
**Purpose:** A guide for JSON matching `root`, with `max_tokens` to spend.
**Parameters:** `index` — shared `TokenIndex`; `root` — compiled schema `Node`; `max_tokens` — token budget to spend.
**Returns:** `Result<Self, GuideError>` containing the `Guide`.
**Errors:** `GuideError::BudgetTooSmall` when even the shortest valid output cannot fit (the check is conservative: one token per byte).
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Guide, json_object};

let guide = Guide::json(Arc::clone(&index), Arc::new(json_object()), 64)?;
```

### `Guide.from_response_format`
**Signature:** `pub fn from_response_format( index: Arc<TokenIndex>, rf: Option<&serde_json::Value>, max_tokens: usize, ) -> Result<Option<Self>, String>`
**Purpose:** One-step request compiler: parses an OpenAI `response_format` JSON value and builds a `Guide<Matcher>` for `max_tokens` (or returns `Ok(None)` when `response_format` is `None` or `{"type": "text"}`).
**Parameters:** `index` — shared `TokenIndex`; `rf` — optional OpenAI `response_format` JSON value; `max_tokens` — token budget.
**Returns:** `Result<Option<Self>, String>` — `Ok(Some(guide))`, or `Ok(None)` when `response_format` is `None` or `{"type": "text"}`.
**Errors:** Returns the human-readable `invalid_response_format` message string when `response_format` is invalid, uses an unsupported JSON Schema keyword, or `max_tokens` is too small for the schema's shortest value.
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Guide;

let guide = Guide::from_response_format(Arc::clone(&index), None, 64)?;
```

### `Guide.from_response_format_str`
**Signature:** `pub fn from_response_format_str( index: Arc<TokenIndex>, rf_json: Option<&str>, max_tokens: usize, ) -> Result<Option<Self>, String>`
**Purpose:** Zero-`serde_json` `&str` variant of `Self::from_response_format`: accepts the raw JSON text of the `response_format` field (or `None` / `"null"`).
**Parameters:** `index` — shared `TokenIndex`; `rf_json` — optional raw JSON text of the `response_format` field (or `None` / `"null"`); `max_tokens` — token budget.
**Returns:** `Result<Option<Self>, String>` — `Ok(Some(guide))` or `Ok(None)`.
**Errors:** Returns `Err(String)` on invalid `response_format`, unsupported JSON Schema keyword, or insufficient `max_tokens`.
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Guide;

let guide = Guide::from_response_format_str(
    Arc::clone(&index),
    Some(r#"{"type":"json_object"}"#),
    64,
)?;
```

### `Guide.from_json_schema_str`
**Signature:** `pub fn from_json_schema_str( index: Arc<TokenIndex>, schema_json: &str, max_tokens: usize, ) -> Result<Self, String>`
**Purpose:** Zero-`serde_json` `&str` entry point compiling a raw JSON Schema string directly into a `Guide<Matcher>`.
**Parameters:** `index` — shared `TokenIndex`; `schema_json` — raw JSON Schema string; `max_tokens` — token budget.
**Returns:** `Result<Self, String>` containing the compiled `Guide<Matcher>`.
**Errors:** Returns `Err(String)` if compiling the schema or building the guide fails.
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Guide;

let guide = Guide::from_json_schema_str(Arc::clone(&index), r#"{"type":"boolean"}"#, 16)?;
```

### `Guide.from_matcher_clamped`
**Signature:** `pub fn from_matcher_clamped( index: Arc<TokenIndex>, root: &Node, state: Matcher, remaining_tokens: usize, ) -> Self`
**Purpose:** Construct a `Guide<Matcher>` from an already-partially-fed `Matcher` (used when a mid-stream `<tool_call>` trigger fires on a multi-byte token that already emitted trailing bytes such as `>\n{`). Never fails on a tight `remaining_tokens` budget: if `remaining_tokens` is at or below `state.shortest_completion().len()`, the guide immediately enters `Step::Forced` shortest-completion closure.
**Parameters:** `index` — shared `TokenIndex`; `root` — schema root `Node`; `state` — partially-fed `Matcher`; `remaining_tokens` — remaining token budget.
**Returns:** `Self` (`Guide<Matcher>`).
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Guide, Matcher, json_object};

let root = Arc::new(json_object());
let state = Matcher::new(Arc::clone(&root));
let guide = Guide::from_matcher_clamped(Arc::clone(&index), &root, state, 32);
```

### `Guide.token_index`
**Signature:** `pub fn token_index(&self) -> &Arc<TokenIndex>`
**Purpose:** Reference to the underlying `TokenIndex`.
**Parameters:** none
**Returns:** `&Arc<TokenIndex>`.
**Errors:** none
**Example:**
```rust
let vocab_len = guide.token_index().vocab_size();
```

### `Guide.mask_logits`
**Signature:** `pub fn mask_logits(&mut self, logits: &mut [f32]) -> Step`
**Purpose:** Masks `logits` in place: disallowed tokens become `-inf`.
**Parameters:** `logits` — mutable slice of token logits to mask in place.
**Returns:** `Step` describing what the guide did to this step's logits.
**Errors:** none
**Example:**
```rust
let step = guide.mask_logits(&mut logits);
```

### `Guide.report`
**Signature:** `pub fn report(&self, threshold: f32) -> serde_json::Value`
**Purpose:** The report returned to callers (`cortex.structured` in responses): `low_confidence` paths below `threshold`, lowest first, each with the share of the model's probability that was allowed, plus `forced_tokens`, per-pointer leaf `confidence`, `confidence_method`, and `overall_confidence`.
**Parameters:** `threshold` — probability share threshold below which paths appear in `low_confidence`.
**Returns:** `serde_json::Value` containing the report.
**Errors:** none
**Example:**
```rust
use cortex_grammar::LOW_CONFIDENCE_THRESHOLD;

let report = guide.report(LOW_CONFIDENCE_THRESHOLD);
```

### `Guide.report_json_str`
**Signature:** `pub fn report_json_str(&self, threshold: f32) -> String`
**Purpose:** Compact JSON string of `Self::report` (`{"structured":{...}}`) for callers that build HTTP responses without depending on `serde_json`.
**Parameters:** `threshold` — probability share threshold for `low_confidence`.
**Returns:** `String` — compact JSON string `{"structured":{...}}`.
**Errors:** none
**Example:**
```rust
use cortex_grammar::LOW_CONFIDENCE_THRESHOLD;

let json = guide.report_json_str(LOW_CONFIDENCE_THRESHOLD);
```

### `Guide.structured_fields_json_str`
**Signature:** `pub fn structured_fields_json_str(&self, threshold: f32) -> String`
**Purpose:** Compact JSON string of the inner `"structured"` object (`{"low_confidence":[...],"forced_tokens":...,"confidence":{...},"confidence_method":"min_token_prob","overall_confidence":...}`) so zero-dep JSON response writers can splice `"structured": <inner>` directly.
**Parameters:** `threshold` — probability share threshold for `low_confidence`.
**Returns:** `String` — compact JSON string of the inner `"structured"` object.
**Errors:** none
**Example:**
```rust
use cortex_grammar::LOW_CONFIDENCE_THRESHOLD;

let inner = guide.structured_fields_json_str(LOW_CONFIDENCE_THRESHOLD);
```

### `Guide.value_confidence`
**Signature:** `pub fn value_confidence(&self) -> &std::collections::BTreeMap<String, f32>`
**Purpose:** Per leaf value, keyed by JSON Pointer: the lowest probability the model gave to a token written in that value.
**Parameters:** none
**Returns:** `&std::collections::BTreeMap<String, f32>` keyed by JSON Pointer.
**Errors:** none
**Example:**
```rust
let scores = guide.value_confidence();
```

### `Guide.low_confidence`
**Signature:** `pub fn low_confidence(&self, threshold: f32) -> Vec<LowConfidence>`
**Purpose:** Paths where the model put less than `threshold` of its probability on what the schema allowed, lowest first: values to review.
**Parameters:** `threshold` — probability share cutoff.
**Returns:** `Vec<LowConfidence>`, ordered lowest first.
**Errors:** none
**Example:**
```rust
use cortex_grammar::LOW_CONFIDENCE_THRESHOLD;

let flagged = guide.low_confidence(LOW_CONFIDENCE_THRESHOLD);
```

### `Guide.accept`
**Signature:** `pub fn accept(&mut self, token: u32, step: Step) -> Result<bool, &'static str>`
**Purpose:** Advances on the token that was generated. Returns `Ok(true)` when generation should stop (an allowed EOS token was chosen with the document complete). A token the mask did not allow is reported as `Err` rather than corrupting the state.
**Parameters:** `token` — generated token ID; `step` — `Step` returned by `mask_logits`.
**Returns:** `Result<bool, &'static str>` — `Ok(true)` when generation should stop, `Ok(false)` otherwise.
**Errors:** Returns `Err(&'static str)` when given a token the mask did not allow.
**Example:**
```rust
let step = guide.mask_logits(&mut logits);
let done = guide.accept(b'{' as u32, step)?;
```

### `Guide.is_complete`
**Signature:** `pub fn is_complete(&self) -> bool`
**Purpose:** The output so far is complete.
**Parameters:** none
**Returns:** `bool` — whether the output so far is complete.
**Errors:** none
**Example:**
```rust
let complete = guide.is_complete();
```

### `Guide.is_closed`
**Signature:** `pub fn is_closed(&self) -> bool`
**Purpose:** The output is closed (`}` / `]` / literal finished; nothing but trailing whitespace or EOS may follow).
**Parameters:** none
**Returns:** `bool` — whether the output is closed.
**Errors:** none
**Example:**
```rust
let closed = guide.is_closed();
```

### `Guide.forced_tokens`
**Signature:** `pub fn forced_tokens(&self) -> usize`
**Purpose:** Tokens that were forced onto the shortest completion.
**Parameters:** none
**Returns:** `usize` — count of forced tokens.
**Errors:** none
**Example:**
```rust
let forced = guide.forced_tokens();
```

### `GuideError`
**Signature:** `pub enum GuideError`
**Purpose:** Why a model cannot be guided.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::GuideError;

fn describe(err: &GuideError) -> String {
    err.to_string()
}
```

### `GuideError.MissingByteToken`
**Signature:** `MissingByteToken(u8)`
**Purpose:** A legal RFC 8259 JSON / RFC 3629 UTF-8 byte has no single-byte token in the vocabulary, so constrained decoding could stall.
**Parameters:** `0: u8` — the missing byte.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::GuideError;

let err = GuideError::MissingByteToken(b'{');
```

### `GuideError.MissingEosToken`
**Signature:** `MissingEosToken { n_vocab: usize, }`
**Purpose:** No in-range end-of-sequence token ID (`< vocab_size`) was supplied when building `TokenIndex`.
**Parameters:** `n_vocab` — vocabulary size.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::GuideError;

let err = GuideError::MissingEosToken { n_vocab: 256 };
```

### `GuideError.BudgetTooSmall`
**Signature:** `BudgetTooSmall { max_tokens: usize, needed: usize, }`
**Purpose:** `max_tokens` is smaller than the byte length of the shortest valid JSON output for the schema.
**Parameters:** `max_tokens` — supplied token budget; `needed` — shortest valid JSON output byte length.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::GuideError;

let err = GuideError::BudgetTooSmall { max_tokens: 1, needed: 2 };
```

### `Step`
**Signature:** `pub enum Step`
**Purpose:** What the guide did to one step's logits.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Step;

match guide.mask_logits(&mut logits) {
    Step::Free | Step::Forced | Step::End => {}
}
```

### `Step.Free`
**Signature:** `Free`
**Purpose:** Masked to the valid tokens; the model chooses among them.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Step;

let step = Step::Free;
```

### `Step.Forced`
**Signature:** `Forced`
**Purpose:** Closing within the budget: exactly one token was left allowed.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Step;

let step = Step::Forced;
```

### `Step.End`
**Signature:** `End`
**Purpose:** The output is complete: only end-of-sequence was allowed.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Step;

let step = Step::End;
```

### `LowConfidence`
**Signature:** `pub struct LowConfidence`
**Purpose:** A path where the constraint overrode the model.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::LowConfidence;

let item = LowConfidence { path: "$.quantity".to_string(), allowed_mass: 0.2 };
```

### `LowConfidence.path`
**Signature:** `pub path: String`
**Purpose:** JSON path of the value (`$.quantity`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let path: &str = &item.path;
```

### `LowConfidence.allowed_mass`
**Signature:** `pub allowed_mass: f32`
**Purpose:** Lowest share of the model's probability on allowed tokens there.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let mass: f32 = item.allowed_mass;
```

### `Matcher`
**Signature:** `pub struct Matcher`
**Purpose:** Matcher state for one generation. Cheap to clone.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Matcher, json_object};

let matcher = Matcher::new(Arc::new(json_object()));
```

### `Matcher.new`
**Signature:** `pub fn new(root: Arc<Node>) -> Self`
**Purpose:** A matcher at the start of a document for `root` (no leading whitespace before the root JSON value).
**Parameters:** `root` — compiled schema `Node`.
**Returns:** `Self` (`Matcher`).
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Matcher, json_object};

let matcher = Matcher::new(Arc::new(json_object()));
```

### `Matcher.new_allowing_leading_ws`
**Signature:** `pub fn new_allowing_leading_ws(root: Arc<Node>) -> Self`
**Purpose:** A matcher for `root` that permits bounded leading whitespace (up to one newline and spaces, `MAX_WS_RUN`) before the root JSON value — used for mid-stream `<tool_call>\n{...}</tool_call>` payloads and SentencePiece `▁{` tokens.
**Parameters:** `root` — compiled schema `Node`.
**Returns:** `Self` (`Matcher`).
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Matcher, json_object};

let matcher = Matcher::new_allowing_leading_ws(Arc::new(json_object()));
```

### `Matcher.feed`
**Signature:** `pub fn feed(&self, bytes: &[u8]) -> Option<Matcher>`
**Purpose:** The state after `bytes`, or `None` if they cannot continue a valid document. `self` is unchanged.
**Parameters:** `bytes` — next bytes to feed.
**Returns:** `Option<Matcher>` — the advanced state, or `None` if `bytes` cannot continue a valid document.
**Errors:** none
**Example:**
```rust
let next = matcher.feed(b"{}");
```

### `Matcher.is_complete`
**Signature:** `pub fn is_complete(&self) -> bool`
**Purpose:** Whether the bytes so far form a complete document (generation may stop here).
**Parameters:** none
**Returns:** `bool` — whether the document is complete.
**Errors:** none
**Example:**
```rust
let complete = matcher.is_complete();
```

### `Matcher.shortest_completion`
**Signature:** `pub fn shortest_completion(&self) -> Option<Vec<u8>>`
**Purpose:** The shortest bytes that complete the document from here, or `None` if the state is already dead.
**Parameters:** none
**Returns:** `Option<Vec<u8>>` — shortest completion bytes, or `None` if dead.
**Errors:** none
**Example:**
```rust
let tail = matcher.shortest_completion();
```

### `Matcher.plain_string_room`
**Signature:** `pub fn plain_string_room(&self) -> Option<usize>`
**Purpose:** When every alternative is inside a string with no escape pending, plain text (no `"`, `\`, or control bytes) keeps it there.
**Parameters:** none
**Returns:** `Option<usize>` — remaining plain string room when every alternative is inside a string with no escape pending.
**Errors:** none
**Example:**
```rust
let room = matcher.plain_string_room();
```

### `Matcher.advance_plain`
**Signature:** `pub fn advance_plain(&self, chars: usize) -> Matcher`
**Purpose:** Advance by plain string text of `chars` characters without re-checking each byte.
**Parameters:** `chars` — number of plain string characters to advance.
**Returns:** `Matcher` — the advanced matcher state.
**Errors:** none
**Example:**
```rust
if matcher.plain_string_room().is_some_and(|room| room >= 3) {
    let _next = matcher.advance_plain(3);
}
```

### `Matcher.is_closed`
**Signature:** `pub fn is_closed(&self) -> bool`
**Purpose:** The document is finished and nothing but trailing whitespace may follow.
**Parameters:** none
**Returns:** `bool` — whether the document is closed.
**Errors:** none
**Example:**
```rust
let closed = matcher.is_closed();
```

### `Matcher.completion_len`
**Signature:** `pub fn completion_len(&self) -> usize`
**Purpose:** Length of `Matcher::shortest_completion` without re-verifying it.
**Parameters:** none
**Returns:** `usize` — length of the shortest completion.
**Errors:** none
**Example:**
```rust
let len = matcher.completion_len();
```

### `Matcher.path`
**Signature:** `pub fn path(&self) -> String`
**Purpose:** Where the output currently is, as a JSON path (`$.operations[2].seq`).
**Parameters:** none
**Returns:** `String` — current JSON path.
**Errors:** none
**Example:**
```rust
let path = matcher.path();
```

### `Matcher.pointer`
**Signature:** `pub fn pointer(&self) -> String`
**Purpose:** Where the output currently is, as an RFC 6901 JSON Pointer (`/operations/2/seq`).
**Parameters:** none
**Returns:** `String` — current RFC 6901 JSON Pointer.
**Errors:** none
**Example:**
```rust
let ptr = matcher.pointer();
```

### `Matcher.writing_value`
**Signature:** `pub fn writing_value(&self) -> bool`
**Purpose:** Whether the output is inside a value (string, number, literal, or about to start one), as opposed to choosing structure.
**Parameters:** none
**Returns:** `bool`.
**Errors:** none
**Example:**
```rust
let in_val = matcher.writing_value();
```

### `Matcher.before_colon`
**Signature:** `pub fn before_colon(&self) -> bool`
**Purpose:** True when the matcher is right after an object key (expecting `:`).
**Parameters:** none
**Returns:** `bool`.
**Errors:** none
**Example:**
```rust
let needs_colon = matcher.before_colon();
```

### `Matcher.waiting_for_value_start`
**Signature:** `pub fn waiting_for_value_start(&self) -> bool`
**Purpose:** True when about to start a value (optional whitespace before the first value byte is formatting, not content).
**Parameters:** none
**Returns:** `bool`.
**Errors:** none
**Example:**
```rust
let waiting = matcher.waiting_for_value_start();
```

### `Matcher.in_leaf_continuation`
**Signature:** `pub fn in_leaf_continuation(&self) -> bool`
**Purpose:** True when every alternative is inside an active string or number frame.
**Parameters:** none
**Returns:** `bool`.
**Errors:** none
**Example:**
```rust
let in_leaf = matcher.in_leaf_continuation();
```

### `Node`
**Signature:** `pub enum Node`
**Purpose:** One node of a compiled schema.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::{Node, compile_str};

let node: Node = compile_str(r#"{"type":"boolean"}"#)?;
```

### `Node.Any`
**Signature:** `Any`
**Purpose:** Any JSON value (`{}` or `type: object` with no properties, values).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::Any;
```

### `Node.Object`
**Signature:** `Object { props: Vec<Prop>, }`
**Purpose:** An object with known properties, emitted in schema order. Optional properties may be skipped; extra properties are not allowed.
**Parameters:** `props` — known `Prop` entries in schema order.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::Object { props: Vec::new() };
```

### `Node.FreeObject`
**Signature:** `FreeObject { values: Arc<Node>, }`
**Purpose:** An object with free-form keys whose values match `values`.
**Parameters:** `values` — compiled `Node` that every property value must match.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Node;

let node = Node::FreeObject { values: Arc::new(Node::Any) };
```

### `Node.Array`
**Signature:** `Array { items: Arc<Node>, min: usize, max: Option<usize>, }`
**Purpose:** A JSON array whose elements match `items`, with optional lower (`min`) and upper (`max`) length bounds.
**Parameters:** `items` — element schema `Node`; `min` — lower length bound; `max` — optional upper length bound.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Node;

let node = Node::Array { items: Arc::new(Node::Boolean), min: 0, max: Some(4) };
```

### `Node.String`
**Signature:** `String { max_len: Option<usize>, }`
**Purpose:** A strict UTF-8 JSON string, optionally capped to `max_len` Unicode scalar values (`maxLength`).
**Parameters:** `max_len` — optional cap in Unicode scalar values (`maxLength`).
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::String { max_len: Some(64) };
```

### `Node.Number`
**Signature:** `Number { integer: bool, }`
**Purpose:** A bounded JSON number; when `integer` is `true`, fractional parts and exponents are disallowed and digits fit in `i64`.
**Parameters:** `integer` — when `true`, disallows fractional parts and exponents and requires digits fitting in `i64`.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::Number { integer: true };
```

### `Node.Boolean`
**Signature:** `Boolean`
**Purpose:** A JSON boolean literal (`true` or `false`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::Boolean;
```

### `Node.Null`
**Signature:** `Null`
**Purpose:** The JSON `null` literal.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::Node;

let node = Node::Null;
```

### `Node.Literals`
**Signature:** `Literals(Vec<Arc<[u8]>>)`
**Purpose:** One of these exact JSON values, compared as their compact serialization (from `enum` / `const`).
**Parameters:** `0: Vec<Arc<[u8]>>` — exact JSON values in compact serialization.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Node;

let node = Node::Literals(vec![Arc::from(*b"\"ok\"")]);
```

### `Node.AnyOf`
**Signature:** `AnyOf(Vec<Arc<Node>>)`
**Purpose:** The value matches at least one alternative.
**Parameters:** `0: Vec<Arc<Node>>` — alternative schema nodes.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::Node;

let node = Node::AnyOf(vec![Arc::new(Node::Null), Arc::new(Node::Boolean)]);
```

### `Prop`
**Signature:** `pub struct Prop`
**Purpose:** A property of a schema object.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{Node, Prop};

let prop = Prop {
    key_tail: Arc::from(*b"ok\""),
    node: Arc::new(Node::Boolean),
    required: true,
};
```

### `Prop.key_tail`
**Signature:** `pub key_tail: Arc<[u8]>`
**Purpose:** The key as it appears in JSON, quotes excluded but escaped, followed by the closing quote: what must follow the opening `"`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tail: &[u8] = &prop.key_tail;
```

### `Prop.node`
**Signature:** `pub node: Arc<Node>`
**Purpose:** Compiled schema node that the property's JSON value must match.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let value_node = &prop.node;
```

### `Prop.required`
**Signature:** `pub required: bool`
**Purpose:** Whether the property must appear in the object (`required` in JSON Schema).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let is_req: bool = prop.required;
```

### `SchemaError`
**Signature:** `pub enum SchemaError`
**Purpose:** Why a schema was rejected. `Display` names the keyword or problem, so a server can return it in a 400.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

fn message(err: &SchemaError) -> String {
    err.to_string()
}
```

### `SchemaError.UnsupportedKeyword`
**Signature:** `UnsupportedKeyword(String)`
**Purpose:** The schema contains a JSON Schema keyword that cannot be enforced and is rejected rather than silently ignored.
**Parameters:** `0: String` — the unsupported keyword.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

let err = SchemaError::UnsupportedKeyword("pattern".to_string());
```

### `SchemaError.UnsupportedType`
**Signature:** `UnsupportedType(String)`
**Purpose:** The schema specifies an unknown or unsupported JSON Schema `type` name.
**Parameters:** `0: String` — the unsupported type name.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

let err = SchemaError::UnsupportedType("date".to_string());
```

### `SchemaError.Invalid`
**Signature:** `Invalid { at: String, reason: &'static str, }`
**Purpose:** The schema is structurally invalid or contains conflicting sibling constraints at JSON Pointer `at`.
**Parameters:** `at` — JSON Pointer location; `reason` — description of the problem.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

let err = SchemaError::Invalid { at: "/properties".to_string(), reason: "expected object" };
```

### `SchemaError.TooDeep`
**Signature:** `TooDeep`
**Purpose:** The schema exceeds the maximum allowed nesting depth (`MAX_SCHEMA_DEPTH`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

let err = SchemaError::TooDeep;
```

### `SchemaError.TooLarge`
**Signature:** `TooLarge { at: String, }`
**Purpose:** The shortest valid JSON value at JSON Pointer `at` exceeds `MAX_SHORTEST_VALUE` bytes.
**Parameters:** `at` — JSON Pointer location.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::SchemaError;

let err = SchemaError::TooLarge { at: "".to_string() };
```

### `compile`
**Signature:** `pub fn compile(schema: &Value) -> Result<Node, SchemaError>`
**Purpose:** Compiles a JSON schema into a `Node`.
**Parameters:** `schema` — the schema, as parsed JSON.
**Returns:** `Result<Node, SchemaError>` containing the compiled `Node`.
**Errors:** `SchemaError` naming the unsupported keyword or invalid part. A schema that cannot be enforced is rejected, not loosened.
**Example:**
```rust
use cortex_grammar::{Node, SchemaError, compile};

fn compile_value(schema: &serde_json::Value) -> Result<Node, SchemaError> {
    compile(schema)
}
```

### `compile_str`
**Signature:** `pub fn compile_str(schema_json: &str) -> Result<Node, String>`
**Purpose:** Compiles a raw JSON Schema string into a `Node` without requiring the caller to depend on `serde_json`.
**Parameters:** `schema_json` — raw JSON Schema string.
**Returns:** `Result<Node, String>` containing the compiled `Node`.
**Errors:** Returns `Err(String)` when parsing or compiling fails.
**Example:**
```rust
use cortex_grammar::compile_str;

let node = compile_str(r#"{"type":"string"}"#)?;
```

### `compile_permissive_for_tools`
**Signature:** `pub fn compile_permissive_for_tools(schema: &Value) -> Node`
**Purpose:** Compiles a tool's `parameters` JSON Schema into a `Node` for mid-stream tool-call argument constraining. Unlike `response_format` (`strict: true`, `compile`), real-world OpenAI and MCP tool schemas routinely carry value-refinement keywords (`minimum`, `maximum`, `minLength`, `pattern`, `format`, `uniqueItems`, `oneOf`, etc.). This compiler enforces 100% of structural & type rules (exact property names, required keys, value types, `enum`/`const`, `anyOf`/`oneOf`, array bounds, `maxLength`, strict UTF-8, and balanced JSON closure) while accepting value-refinement keywords and falling back to `json_object` / `Node::Any` only on dynamic `$ref` / `allOf` sub-trees.
**Parameters:** `schema` — parsed JSON Schema value for a tool's `parameters`.
**Returns:** `Node` — the compiled schema node.
**Errors:** none
**Example:**
```rust
use cortex_grammar::{Node, compile_permissive_for_tools};

fn compile_tool_params(schema: &serde_json::Value) -> Node {
    compile_permissive_for_tools(schema)
}
```

### `json_object`
**Signature:** `pub fn json_object() -> Node`
**Purpose:** The schema for OpenAI's `{"type": "json_object"}`: any JSON object.
**Parameters:** none
**Returns:** `Node` matching any JSON object.
**Errors:** none
**Example:**
```rust
use cortex_grammar::json_object;

let root = json_object();
```

### `ToolDef`
**Signature:** `pub struct ToolDef`
**Purpose:** Engine-agnostic definition of one callable function tool.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolDef;

let tool = ToolDef::from_parameters_str("get_time", "Get current time", None)?;
```

### `ToolDef.name`
**Signature:** `pub name: String`
**Purpose:** Non-empty callable function name exposed to the model and matched during tool-call constraining.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let name: &str = &tool.name;
```

### `ToolDef.description`
**Signature:** `pub description: String`
**Purpose:** Plain-text description explaining to the model when and how to call the tool.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let desc: &str = &tool.description;
```

### `ToolDef.parameters`
**Signature:** `pub parameters: Value`
**Purpose:** JSON Schema object describing the tool's `arguments` payload.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let params = &tool.parameters;
```

### `ToolDef.new`
**Signature:** `pub fn new( name: impl Into<String>, description: impl Into<String>, parameters: Value, ) -> Result<Self, String>`
**Purpose:** Build and validate a `ToolDef`. `Value::Null` is normalized to `{"type": "object", "properties": {}}`.
**Parameters:** `name` — function name; `description` — tool description; `parameters` — JSON Schema `Value` (`Value::Null` is normalized to `{"type": "object", "properties": {}}`).
**Returns:** `Result<Self, String>` containing the validated `ToolDef`.
**Errors:** Returns `Err(String)` if validation fails.
**Example:**
```rust
use cortex_grammar::ToolDef;

let tool = ToolDef::new("ping", "Ping service", serde_json::Value::Null)?;
```

### `ToolDef.from_parameters_str`
**Signature:** `pub fn from_parameters_str( name: impl Into<String>, description: impl Into<String>, parameters_json: Option<&str>, ) -> Result<Self, String>`
**Purpose:** Zero-`serde_json` constructor parsing `parameters_json` from `&str`.
**Parameters:** `name` — function name; `description` — tool description; `parameters_json` — optional JSON string for `parameters`.
**Returns:** `Result<Self, String>` containing the validated `ToolDef`.
**Errors:** Returns `Err(String)` if parsing or validation fails.
**Example:**
```rust
use cortex_grammar::ToolDef;

let tool = ToolDef::from_parameters_str(
    "echo",
    "Echo text",
    Some(r#"{"type":"object","properties":{"text":{"type":"string"}}}"#),
)?;
```

### `ToolChoice`
**Signature:** `pub enum ToolChoice`
**Purpose:** OpenAI `tool_choice` policy.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolChoice;

let choice = ToolChoice::Auto;
```

### `ToolChoice.Auto`
**Signature:** `Auto`
**Purpose:** `"auto"` (default when `tools` is non-empty): prose or tool call(s).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolChoice;

let choice = ToolChoice::Auto;
```

### `ToolChoice.None`
**Signature:** `None`
**Purpose:** `"none"`: do not expose or constrain tool calls on this turn.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolChoice;

let choice = ToolChoice::None;
```

### `ToolChoice.Required`
**Signature:** `Required`
**Purpose:** `"required"`: force a valid tool call from token 0.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolChoice;

let choice = ToolChoice::Required;
```

### `ToolChoice.Function`
**Signature:** `Function(String)`
**Purpose:** `{"type": "function", "function": {"name": "<name>"}}`: force a call to `<name>`.
**Parameters:** `0: String` — `<name>` of the function to call.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolChoice;

let choice = ToolChoice::Function("get_time".to_string());
```

### `ToolChoice.from_value`
**Signature:** `pub fn from_value(val: Option<&Value>, tools: &[ToolDef]) -> Result<Self, String>`
**Purpose:** Parse and validate `tool_choice` against `tools`.
**Parameters:** `val` — optional JSON value for `tool_choice`; `tools` — declared `ToolDef` slice.
**Returns:** `Result<Self, String>` containing the validated `ToolChoice`.
**Errors:** Returns `Err(String)` if `tool_choice` is invalid.
**Example:**
```rust
use cortex_grammar::{ToolChoice, ToolDef};

let tools = vec![ToolDef::from_parameters_str("ping", "Ping", None)?];
let choice = ToolChoice::from_value(None, &tools)?;
```

### `ToolChoice.from_json_str`
**Signature:** `pub fn from_json_str(raw: Option<&str>, tools: &[ToolDef]) -> Result<Self, String>`
**Purpose:** Zero-`serde_json` `&str` parser for `tool_choice`.
**Parameters:** `raw` — optional raw JSON string for `tool_choice`; `tools` — declared `ToolDef` slice.
**Returns:** `Result<Self, String>` containing the validated `ToolChoice`.
**Errors:** Returns `Err(String)` if parsing or validation fails.
**Example:**
```rust
use cortex_grammar::{ToolChoice, ToolDef};

let tools = vec![ToolDef::from_parameters_str("ping", "Ping", None)?];
let choice = ToolChoice::from_json_str(Some(r#""required""#), &tools)?;
```

### `ParsedToolCall`
**Signature:** `pub struct ParsedToolCall`
**Purpose:** One parsed, normalized tool call ready for OpenAI JSON / SSE serialization.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ParsedToolCall;

let call = ParsedToolCall {
    id: "call_0".to_string(),
    name: "ping".to_string(),
    arguments: "{}".to_string(),
};
```

### `ParsedToolCall.id`
**Signature:** `pub id: String`
**Purpose:** Sequential call identifier (such as `"call_0"`) returned to clients and replayed as `tool_call_id`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let id: &str = &call.id;
```

### `ParsedToolCall.name`
**Signature:** `pub name: String`
**Purpose:** Name of the invoked tool function.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let name: &str = &call.name;
```

### `ParsedToolCall.arguments`
**Signature:** `pub arguments: String`
**Purpose:** Guaranteed compact JSON object string (`"{...}"`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let args: &str = &call.arguments;
```

### `ToolStepOutcome`
**Signature:** `pub enum ToolStepOutcome`
**Purpose:** Outcome after `ToolGrammarSession::accept_token` processes a constrained token.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolStepOutcome;

match outcome {
    ToolStepOutcome::Continue => {}
    ToolStepOutcome::StopTurn => {}
}
```

### `ToolStepOutcome.Continue`
**Signature:** `Continue`
**Purpose:** Keep generating (either still inside the active JSON object or returned to watching mode after closing `<tool_call>{...}`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolStepOutcome;

let outcome = ToolStepOutcome::Continue;
```

### `ToolStepOutcome.StopTurn`
**Signature:** `StopTurn`
**Purpose:** An allowed EOS token completed a forced (`Required` / `Function`) tool call; the engine should terminate generation now (`finish_reason = "tool_calls"`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use cortex_grammar::ToolStepOutcome;

let outcome = ToolStepOutcome::StopTurn;
```

### `ToolGrammarSession`
**Signature:** `pub struct ToolGrammarSession`
**Purpose:** Per-request state machine combining unconstrained prose speed with 100% schema-guaranteed tool-call JSON once `<tool_call>` (or `tool_choice: "required"`) fires.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{ToolChoice, ToolDef, ToolGrammarSession};

let tools = vec![ToolDef::from_parameters_str("ping", "Ping", None)?];
let session = ToolGrammarSession::new(Arc::clone(&index), &tools, ToolChoice::Auto, 128)?;
```

### `ToolGrammarSession.new`
**Signature:** `pub fn new( index: Arc<TokenIndex>, tools: &[ToolDef], choice: ToolChoice, initial_budget: usize, ) -> Result<Option<Self>, String>`
**Purpose:** Build a per-request tool grammar session. Returns `Ok(None)` when `tools.is_empty()` or `choice == ToolChoice::None`.
**Parameters:** `index` — shared `TokenIndex`; `tools` — declared tool definitions; `choice` — `ToolChoice` policy; `initial_budget` — initial token budget.
**Returns:** `Result<Option<Self>, String>` — `Ok(Some(session))`, or `Ok(None)` when `tools.is_empty()` or `choice == ToolChoice::None`.
**Errors:** Returns `Err(String)` if building the session fails.
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::{ToolChoice, ToolDef, ToolGrammarSession};

let tools = vec![ToolDef::from_parameters_str("ping", "Ping", None)?];
let session = ToolGrammarSession::new(Arc::clone(&index), &tools, ToolChoice::Required, 128)?;
```

### `ToolGrammarSession.from_json_strs`
**Signature:** `pub fn from_json_strs( index: Arc<TokenIndex>, tools_array_json: Option<&str>, tool_choice_json: Option<&str>, initial_budget: usize, ) -> Result<Option<Self>, String>`
**Purpose:** Zero-`serde_json` constructor from raw `tools` and `tool_choice` JSON strings.
**Parameters:** `index` — shared `TokenIndex`; `tools_array_json` — optional raw `tools` JSON string; `tool_choice_json` — optional raw `tool_choice` JSON string; `initial_budget` — initial token budget.
**Returns:** `Result<Option<Self>, String>` — `Ok(Some(session))` or `Ok(None)`.
**Errors:** Returns `Err(String)` if parsing, validation, or session construction fails.
**Example:**
```rust
use std::sync::Arc;
use cortex_grammar::ToolGrammarSession;

let session = ToolGrammarSession::from_json_strs(Arc::clone(&index), None, None, 128)?;
```

### `ToolGrammarSession.tools`
**Signature:** `pub fn tools(&self) -> &[ToolDef]`
**Purpose:** Declared tools on this session.
**Parameters:** none
**Returns:** `&[ToolDef]`.
**Errors:** none
**Example:**
```rust
let defs = session.tools();
```

### `ToolGrammarSession.choice`
**Signature:** `pub fn choice(&self) -> &ToolChoice`
**Purpose:** Active `ToolChoice` policy.
**Parameters:** none
**Returns:** `&ToolChoice`.
**Errors:** none
**Example:**
```rust
let policy = session.choice();
```

### `ToolGrammarSession.is_constraining`
**Signature:** `pub fn is_constraining(&self) -> bool`
**Purpose:** Whether the next token MUST be masked through `Self::mask_logits`. When `false`, the engine can run its fast unconstrained decode path.
**Parameters:** none
**Returns:** `bool`.
**Errors:** none
**Example:**
```rust
let active = session.is_constraining();
```

### `ToolGrammarSession.completed_calls`
**Signature:** `pub fn completed_calls(&self) -> usize`
**Purpose:** Number of schema-constrained tool-call JSON objects completed so far.
**Parameters:** none
**Returns:** `usize`.
**Errors:** none
**Example:**
```rust
let count = session.completed_calls();
```

### `ToolGrammarSession.forced_tokens`
**Signature:** `pub fn forced_tokens(&self) -> usize`
**Purpose:** Total tokens forced by budget-aware shortest closure across tool calls.
**Parameters:** none
**Returns:** `usize`.
**Errors:** none
**Example:**
```rust
let forced = session.forced_tokens();
```

### `ToolGrammarSession.observe_step`
**Signature:** `pub fn observe_step( &mut self, token_id: u32, raw_token_piece: Option<&str>, decoded_text: &str, remaining_budget: usize, ) -> bool`
**Purpose:** Observe a newly sampled token in watching mode (`!self.is_constraining()`), handling both dedicated control/special tool-opener tokens omitted from `decoded_text` (such as Qwen `<tool_call>`, Falcon-3 `<|tool_call|>`, or Mistral/Tekken `[TOOL_CALLS]`) and text-decoded `<tool_call>` / `{"tool_call"` sequences straddling 1..N normal BPE tokens.
**Parameters:** `token_id` — newly sampled token ID; `raw_token_piece` — optional raw token piece; `decoded_text` — decoded text so far; `remaining_budget` — remaining token budget.
**Returns:** `bool` — `true` if grammar constraining just activated on this step.
**Errors:** none
**Example:**
```rust
let activated = session.observe_step(b'>' as u32, Some(">"), "<tool_call>", 100);
```

### `ToolGrammarSession.observe_decoded_text`
**Signature:** `pub fn observe_decoded_text(&mut self, decoded_text: &str, remaining_budget: usize) -> bool`
**Purpose:** Inspect `decoded_text` while in watching mode (`!self.is_constraining()`). If `<tool_call>` / `<|tool_call|>` (or legacy `{"tool_call"`) just appeared at or after `self.scanned_up_to`, replays any trailing bytes from the triggering token into a fresh `Matcher` and activates grammar constraining for the subsequent tokens.
**Parameters:** `decoded_text` — decoded text so far; `remaining_budget` — remaining token budget.
**Returns:** `bool` — `true` if constraining just activated on this step.
**Errors:** none
**Example:**
```rust
let activated = session.observe_decoded_text("<tool_call>\n", 100);
```

### `ToolGrammarSession.mask_logits`
**Signature:** `pub fn mask_logits(&mut self, logits: &mut [f32]) -> Option<Step>`
**Purpose:** Mask `logits` in place when constraining is active.
**Parameters:** `logits` — mutable slice of token logits.
**Returns:** `Option<Step>` — `Some(Step)` when constraining is active, or `None`.
**Errors:** none
**Example:**
```rust
let step = session.mask_logits(&mut logits);
```

### `ToolGrammarSession.accept_token`
**Signature:** `pub fn accept_token( &mut self, token: u32, step: Step, ) -> Result<ToolStepOutcome, &'static str>`
**Purpose:** Advance the active tool-call guide on `token` after `mask_logits`.
**Parameters:** `token` — sampled token ID; `step` — `Step` returned by `mask_logits`.
**Returns:** `Result<ToolStepOutcome, &'static str>`.
**Errors:** Returns `Err(&'static str)` if the token cannot be accepted.
**Example:**
```rust
if let Some(step) = session.mask_logits(&mut logits) {
    let _outcome = session.accept_token(b'{' as u32, step)?;
}
```

## Changes since the last version
v1.0.2 (docs only)
- Added: none
- Changed: none
- Removed: none

## Not part of the API
Everything outside this crate's public wrapper surface stays internal to the project and is not part of the API. Callers should depend only on the public items exported by the wrapper (`cortex-grammar`) and must not reach past it into internal implementation details.
