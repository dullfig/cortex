//! Engine-agnostic pure-Rust constrained decoding for OpenAI `response_format`
//! (`json_schema` and `json_object`) and mid-stream OpenAI `tools` /
//! `tool_choice` calls.
//!
//! Shared across **Cortex** (`cortex-server`, `cortex-local`) and **Ternary-rs**
//! (`bitnet-serve`) with zero GPU, GGUF, tokenizer, or HTTP framework
//! dependencies (`serde_json` with `preserve_order` + `thiserror` only;
//! `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`).
//!
//! Import as `cortex-grammar` (workspace member at `modules/grammar`, or via
//! `git = "https://github.com/dullfig/cortex", branch = "main"`).
//!
//! ## Three-step engine integration seam (`response_format`)
//!
//! 1. **Vocabulary index (once at model load):**
//!    Build an `Arc<TokenIndex>` via [`TokenIndex::from_vocab`],
//!    [`TokenIndex::from_vocab_bytes`], or [`TokenIndex::new`] via [`Vocab`].
//! 2. **Per-request compile:**
//!    Call [`response_format::parse`] / [`response_format::parse_str`] (and
//!    [`response_format::instruction`] / [`response_format::instruction_str`]
//!    to enrich the system prompt) followed by [`Guide::json`], or use the
//!    one-step [`Guide::from_response_format`],
//!    [`Guide::from_response_format_str`], or [`Guide::from_json_schema_str`]
//!    helpers.
//! 3. **In-loop decode & final report:**
//!    Before sampling each token, call [`Guide::mask_logits`]; sample normally
//!    with the engine's own sampler; then call [`Guide::accept`] (which scores
//!    unmasked token probability and returns `Ok(true)` when an EOS token
//!    completes the document). Attach [`Guide::report`] (or
//!    [`Guide::report_json_str`] / [`Guide::structured_fields_json_str`]) with
//!    [`LOW_CONFIDENCE_THRESHOLD`] (`0.5`) to the response metadata.
//!
//! ## Mid-stream tool-call constraining (`tools`)
//!
//! Build a [`ToolGrammarSession`] via [`ToolGrammarSession::new`] or
//! [`ToolGrammarSession::from_json_strs`]. Under [`ToolChoice::Auto`], engines
//! decode prose unconstrained and call [`ToolGrammarSession::observe_step`]
//! (or [`ToolGrammarSession::observe_decoded_text`]) until `<tool_call>`,
//! `<|tool_call|>`, `[TOOL_CALLS]`, or `{"tool_call"` activates masking. Under
//! [`ToolChoice::Required`] or [`ToolChoice::Function`], masking starts at
//! token 0. Use [`tools::parse_tool_calls`],
//! [`tools::stream_safe_prose_prefix`], [`tools::is_in_critical_section`], and
//! [`tools::to_openai_tool_calls_json`] / [`tools::to_openai_stream_delta_json`]
//! for extraction, SSE holdback, preemption safety, and wire serialization.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod guide;
mod matcher;
mod schema;

/// OpenAI-compatible `response_format` parsing and system-prompt helpers.
///
/// Exposes [`response_format::ERROR_TYPE`] (`"invalid_response_format"`),
/// [`response_format::parse`], [`response_format::parse_str`],
/// [`response_format::instruction`], and [`response_format::instruction_str`].
///
/// # Arguments
/// Callers pass either a parsed `serde_json::Value` (`parse`, `instruction`)
/// or a raw JSON `&str` (`parse_str`, `instruction_str`) for zero-`serde_json`
/// integrations.
///
/// # Returns
/// Compiled `Option<Arc<Node>>` schema roots (`None` for plain text) and
/// system-prompt instruction strings.
///
/// # Errors
/// Parsing helpers return `Err(String)` naming the invalid field or unsupported
/// JSON Schema keyword, intended for HTTP `400` responses with
/// `error.type = response_format::ERROR_TYPE`.
pub mod response_format;

/// Shared OpenAI `tools` / `tool_choice` prompt formatting, union schema
/// compilation, mid-stream `<tool_call>` grammar constraining, streaming prose
/// holdback, critical-section detection, and OpenAI JSON/SSE serialization.
///
/// Exposes constants [`tools::ERROR_TYPE`], [`tools::TOOL_CALL_OPEN_TAG`], and
/// [`tools::TOOL_CALL_CLOSE_TAG`]; core types [`ToolDef`], [`ToolChoice`],
/// [`ParsedToolCall`], [`ToolStepOutcome`], and [`ToolGrammarSession`]; and
/// helpers [`tools::parse_tools_value`], [`tools::parse_tools_json_str`],
/// [`tools::system_instruction`], [`tools::system_instruction_with_choice`],
/// [`tools::system_instruction_from_str`],
/// [`tools::format_assistant_tool_calls`], [`tools::format_tool_result`],
/// [`tools::compile_tool_call_union`], [`tools::stream_safe_prose_prefix`],
/// [`tools::normalize_arguments`], [`tools::extract_json_object`],
/// [`tools::parse_tool_calls`], [`tools::to_openai_tool_calls_json`],
/// [`tools::to_openai_stream_delta_json`], and
/// [`tools::is_in_critical_section`].
///
/// # Arguments
/// See each helper's signature; both `serde_json::Value` and zero-`serde_json`
/// `&str` entry points are provided.
///
/// # Returns
/// Validated tool definitions, prompt blocks, compiled union [`Node`]s,
/// active [`ToolGrammarSession`]s, extracted [`ParsedToolCall`] lists, or
/// OpenAI-formatted JSON strings.
///
/// # Errors
/// Validation and parsing helpers return `Err(String)` suitable for HTTP `400`
/// responses with `error.type = tools::ERROR_TYPE` (`"invalid_tools"`).
pub mod tools;

/// Default `allowed_mass` threshold (`0.5`) below which a constrained leaf
/// value is flagged in `low_confidence` as having been forced by the schema.
///
/// # Arguments
/// Not applicable (constant). Pass to [`Guide::report`],
/// [`Guide::report_json_str`], [`Guide::structured_fields_json_str`], or
/// [`Guide::low_confidence`].
///
/// # Returns
/// `0.5_f32`.
///
/// # Errors
/// None of its own.
pub const LOW_CONFIDENCE_THRESHOLD: f32 = 0.5;

/// Name of the per-value confidence scoring method (`"min_token_prob"`),
/// attached to [`Guide::report`] so callers can calibrate thresholds per
/// method.
///
/// # Arguments
/// Not applicable (constant).
///
/// # Returns
/// `"min_token_prob"`.
///
/// # Errors
/// None of its own.
pub use guide::VALUE_CONFIDENCE_METHOD;

/// Minimal engine-agnostic vocabulary trait used to build a [`TokenIndex`]
/// once at model load.
///
/// # Arguments
/// Implementors provide `vocab_size(&self) -> usize`,
/// `eos_token_id(&self) -> u32`, optional `eos_token_ids(&self) -> Vec<u32>`,
/// and `token_bytes(&self, id: u32) -> Option<Vec<u8>>` (`None` or empty for
/// control/special tokens).
///
/// # Returns
/// Vocabulary metadata consumed by [`TokenIndex::new`].
///
/// # Errors
/// None of its own; invalid vocabularies are reported as [`GuideError`] when
/// building a [`TokenIndex`].
pub use guide::Vocab;

/// Per-model byte-trie and plain-text fast-path index over a tokenizer's
/// vocabulary for guided decoding.
///
/// # Arguments
/// Built once per loaded model via [`TokenIndex::new`],
/// [`TokenIndex::from_vocab`], or [`TokenIndex::from_vocab_bytes`] from the
/// vocabulary size, one or more EOS/EOT token IDs, and per-token raw bytes.
///
/// # Returns
/// A reusable `TokenIndex` (typically wrapped in `Arc<TokenIndex>`) providing
/// `vocab_size`, `token_bytes`, `eos`, `eos_token_ids`, `is_eos`,
/// `longest_prefix_token`, and `exact_token`.
///
/// # Errors
/// Constructors return [`GuideError::MissingEosToken`] if no in-range EOS ID
/// is provided, or [`GuideError::MissingByteToken`] if any legal RFC 8259
/// JSON / RFC 3629 UTF-8 byte (`\t`, `\n`, `\r`, `0x20..=0xBF`,
/// `0xC2..=0xF4`) lacks a single-byte token.
pub use guide::TokenIndex;

/// Pluggable output-constraint trait separating [`Guide`] logit masking from
/// the grammar or schema state machine.
///
/// # Arguments
/// Implementors provide `advance(&self, bytes: &[u8]) -> Option<Self>`,
/// `is_complete`, `is_closed`, `shortest_completion`, `completion_len`,
/// `path`, `pointer`, `writing_value`, `plain_text_room`, and optional
/// lookahead hints (`before_colon`, `waiting_for_value_start`,
/// `in_leaf_continuation`). Implemented for [`Matcher`].
///
/// # Returns
/// State transitions, completion checks, and JSON paths/pointers consumed by
/// [`Guide`].
///
/// # Errors
/// Invalid byte transitions return `None` from `advance`.
pub use guide::Constraint;

/// Per-request guided-decoding state machine that masks logits, enforces
/// budget-aware shortest closure, and tracks per-value token-probability
/// confidence.
///
/// # Arguments
/// Construct with [`Guide::json`], [`Guide::from_response_format`],
/// [`Guide::from_response_format_str`], [`Guide::from_json_schema_str`], or
/// [`Guide::from_matcher_clamped`]. During decode, call
/// [`Guide::mask_logits`] with mutable logits, sample normally, and pass the
/// sampled token ID and [`Step`] to [`Guide::accept`].
///
/// # Returns
/// Per-step [`Step`] decisions, `Ok(true)` from `accept` when an allowed EOS
/// finishes the document, and structured confidence metadata via `report`,
/// `report_json_str`, `structured_fields_json_str`, `value_confidence`,
/// `low_confidence`, `is_complete`, `is_closed`, `forced_tokens`, and
/// `token_index`.
///
/// # Errors
/// `Guide::json` returns [`GuideError::BudgetTooSmall`] when `max_tokens`
/// cannot fit the shortest valid output; `from_response_format*` /
/// `from_json_schema_str` return `Err(String)`; `Guide::accept` returns
/// `Err(&'static str)` if a disallowed, control, or premature EOS token is
/// passed.
pub use guide::Guide;

/// Structured error returned when a vocabulary or token budget cannot be
/// guided.
///
/// # Arguments
/// Variants: `MissingByteToken(u8)`, `MissingEosToken { n_vocab }`, and
/// `BudgetTooSmall { max_tokens, needed }`.
///
/// # Returns
/// Implements `std::error::Error`, `Display`, `Debug`, `Clone`, and
/// `PartialEq`/`Eq`.
///
/// # Errors
/// Represents failure modes of [`TokenIndex`] construction and [`Guide::json`].
pub use guide::GuideError;

/// What [`Guide::mask_logits`] did to one decoding step's logits.
///
/// # Arguments
/// Variants: `Free` (model chooses among valid tokens), `Forced` (budget
/// closure forced a single token onto the shortest completion), and `End`
/// (document is closed; only registered EOS token(s) remain allowed).
///
/// # Returns
/// Returned by [`Guide::mask_logits`] and [`ToolGrammarSession::mask_logits`],
/// and passed back into [`Guide::accept`] or
/// [`ToolGrammarSession::accept_token`].
///
/// # Errors
/// None of its own.
pub use guide::Step;

/// A JSON path where the schema constraint overrode the model's preference.
///
/// # Arguments
/// Public fields: `path` (JSON path such as `"$.quantity"`) and
/// `allowed_mass` (lowest share in `0.0..=1.0` of the model's probability mass
/// that fell on schema-allowed tokens at that path).
///
/// # Returns
/// Returned in ascending `allowed_mass` order by [`Guide::low_confidence`].
///
/// # Errors
/// None of its own.
pub use guide::LowConfidence;

/// Byte-level JSON Schema prefix matcher with dead-end-free shortest
/// completion and bounded whitespace/number lengths.
///
/// # Arguments
/// Construct with [`Matcher::new`] (no leading whitespace) or
/// [`Matcher::new_allowing_leading_ws`] (for mid-stream `<tool_call>` payloads
/// and SentencePiece leading spaces), passing an `Arc<Node>`. Advance
/// immutably via `feed(&[u8])`.
///
/// # Returns
/// Immutable updated `Option<Matcher>` states plus completion and location
/// queries (`is_complete`, `is_closed`, `shortest_completion`,
/// `completion_len`, `plain_string_room`, `advance_plain`, `path`, `pointer`,
/// `writing_value`, `before_colon`, `waiting_for_value_start`,
/// `in_leaf_continuation`).
///
/// # Errors
/// `feed` returns `None` when bytes cannot continue a valid JSON document;
/// `shortest_completion` returns `None` only on a dead state.
pub use matcher::Matcher;

/// Compiled JSON Schema AST node consumed by [`Matcher`], [`Guide`], and
/// [`response_format`].
///
/// # Arguments
/// Variants: `Any`, `Object { props: Vec<Prop> }`, `FreeObject { values }`,
/// `Array { items, min, max }`, `String { max_len }`, `Number { integer }`,
/// `Boolean`, `Null`, `Literals(Vec<Arc<[u8]>>)`, and `AnyOf(Vec<Arc<Node>>)`.
///
/// # Returns
/// Produced by [`compile`], [`compile_str`], [`compile_permissive_for_tools`],
/// [`json_object`], [`response_format::parse`], [`response_format::parse_str`],
/// and [`tools::compile_tool_call_union`].
///
/// # Errors
/// None of its own.
pub use schema::Node;

/// A single compiled property entry inside [`Node::Object`].
///
/// # Arguments
/// Public fields: `key_tail` (escaped JSON key bytes plus closing `"`, without
/// the opening `"`), `node` (`Arc<Node>` for the property's value), and
/// `required` (`bool`).
///
/// # Returns
/// Exposed so callers inspecting or matching on [`Node::Object`] can name the
/// property element type.
///
/// # Errors
/// None of its own.
pub use schema::Prop;

/// Structured error returned by [`compile`] when a JSON Schema cannot be
/// enforced.
///
/// # Arguments
/// Variants: `UnsupportedKeyword(String)`, `UnsupportedType(String)`,
/// `Invalid { at, reason }`, `TooDeep` (exceeding 32 levels), and
/// `TooLarge { at }` (shortest valid value exceeding 64 KiB).
///
/// # Returns
/// Implements `std::error::Error` and `Display` with client-ready HTTP `400`
/// descriptions naming the exact keyword or path.
///
/// # Errors
/// Represents schema validation failures; unsupported keywords are always
/// rejected rather than silently loosened.
pub use schema::SchemaError;

/// Strictly compiles a parsed JSON Schema value into a [`Node`].
///
/// # Arguments
/// * `schema` - the JSON Schema as a parsed `serde_json::Value`
///
/// # Returns
/// `Ok(Node)` ready for [`Matcher::new`] or [`Guide::json`].
///
/// # Errors
/// Returns [`SchemaError`] naming any unsupported keyword, invalid sibling
/// constraint, unsupported type, excessive nesting depth, or oversized
/// shortest value.
pub use schema::compile;

/// Strictly compiles a raw JSON Schema string into a [`Node`] without
/// requiring callers to depend on `serde_json`.
///
/// # Arguments
/// * `schema_json` - raw UTF-8 JSON Schema text
///
/// # Returns
/// `Ok(Node)` matching [`compile`].
///
/// # Errors
/// Returns `Err(String)` on invalid JSON syntax or any [`SchemaError`].
pub use schema::compile_str;

/// Structurally compiles a tool's `parameters` JSON Schema into a [`Node`] for
/// mid-stream tool-call argument constraining.
///
/// # Arguments
/// * `schema` - a tool's `parameters` JSON Schema as a `serde_json::Value`
///
/// # Returns
/// A [`Node`] enforcing exact property names, required keys, value types,
/// `enum`/`const`, `anyOf`/`oneOf`, array bounds, `maxLength`, strict UTF-8,
/// and balanced JSON closure while accepting OpenAI/MCP value-refinement
/// keywords (`minimum`, `maximum`, `minLength`, `pattern`, `format`, etc.)
/// and falling back to [`json_object`] / [`Node::Any`] only on dynamic
/// `$ref`/`allOf`/`not` sub-trees or oversized bounds.
///
/// # Errors
/// Infallible; unsupported dynamic sub-trees fall back safely instead of
/// failing tool registration.
pub use schema::compile_permissive_for_tools;

/// Builds the [`Node`] schema for OpenAI's `{"type": "json_object"}` mode
/// matching any valid JSON object.
///
/// # Arguments
/// None.
///
/// # Returns
/// `Node::FreeObject { values: Arc::new(Node::Any) }`.
///
/// # Errors
/// None.
pub use schema::json_object;

/// Engine-agnostic definition of one callable OpenAI function tool.
///
/// # Arguments
/// Public fields: `name` (`String`), `description` (`String`), and `parameters`
/// (`serde_json::Value`, normalized to a JSON Schema object). Construct via
/// [`ToolDef::new`] or zero-`serde_json` [`ToolDef::from_parameters_str`].
///
/// # Returns
/// A validated `ToolDef` accepted by [`ToolChoice`], [`ToolGrammarSession`],
/// and [`tools`] formatting/extraction helpers.
///
/// # Errors
/// Constructors return `Err(String)` when `name` is blank, `parameters_json`
/// is invalid JSON, or `parameters` is neither `null` nor a JSON object.
pub use tools::ToolDef;

/// OpenAI `tool_choice` policy controlling whether and which tool calls are
/// constrained.
///
/// # Arguments
/// Variants: `Auto` (default: unconstrained prose with mid-stream grammar
/// activation), `None` (tools disabled), `Required` (force a valid tool call
/// from token 0), and `Function(String)` (force a call to the named tool from
/// token 0). Parse with [`ToolChoice::from_value`] or
/// [`ToolChoice::from_json_str`].
///
/// # Returns
/// A validated `ToolChoice` policy.
///
/// # Errors
/// Parsers return `Err(String)` on unknown values, `Required` with empty
/// `tools`, or `Function` naming an undeclared tool.
pub use tools::ToolChoice;

/// One parsed, normalized tool call ready for OpenAI non-streaming or SSE
/// serialization.
///
/// # Arguments
/// Public fields: `id` (e.g. `"call_0"`), `name` (tool function name), and
/// `arguments` (guaranteed compact JSON object string `"{...}"`).
///
/// # Returns
/// Produced by [`tools::parse_tool_calls`] and consumed by
/// [`tools::to_openai_tool_calls_json`] and
/// [`tools::to_openai_stream_delta_json`].
///
/// # Errors
/// None of its own.
pub use tools::ParsedToolCall;

/// Outcome returned by [`ToolGrammarSession::accept_token`] after advancing an
/// active tool-call guide.
///
/// # Arguments
/// Variants: `Continue` (keep generating, either inside the JSON payload or
/// back in watching mode after closing) and `StopTurn` (an allowed EOS token
/// finished a `Required` or `Function` tool call; terminate with
/// `finish_reason = "tool_calls"`).
///
/// # Returns
/// Returned inside `Result<ToolStepOutcome, &'static str>` from
/// [`ToolGrammarSession::accept_token`].
///
/// # Errors
/// None of its own.
pub use tools::ToolStepOutcome;

/// Per-request state machine combining unconstrained prose speed with
/// schema-guaranteed tool-call JSON constraining.
///
/// # Arguments
/// Construct via [`ToolGrammarSession::new`] or zero-`serde_json`
/// [`ToolGrammarSession::from_json_strs`]. While `!is_constraining()`, feed
/// sampled tokens to `observe_step` (or `observe_decoded_text`); while
/// `is_constraining()`, call `mask_logits` before sampling and `accept_token`
/// afterward.
///
/// # Returns
/// `Ok(None)` when tools are empty or `ToolChoice::None`; otherwise an active
/// session exposing `tools`, `choice`, `is_constraining`, `completed_calls`,
/// `forced_tokens`, `observe_step`, `observe_decoded_text`, `mask_logits`, and
/// `accept_token`.
///
/// # Errors
/// Constructors return `Err(String)` on invalid `tools`/`tool_choice` JSON;
/// `accept_token` returns `Err(&'static str)` if a disallowed token is passed.
pub use tools::ToolGrammarSession;

#[cfg(test)]
mod tests;
