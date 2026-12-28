//! Engine-agnostic pure-Rust constrained decoding for JSON Schema (`json_schema`)
//! and JSON object (`json_object`) `response_format` requests.
//!
//! Shared across **Cortex** and **Ternary-rs** (`bitnet-serve`) with zero GPU,
//! GGUF, tokenizer, or HTTP framework dependencies (`serde_json` + `thiserror`
//! only; `#![forbid(unsafe_code)]`).
//!
//! ## Three-step engine integration seam
//!
//! 1. **Vocabulary index (once at model load):**
//!    Build an `Arc<TokenIndex>` via [`TokenIndex::from_vocab`] (passing
//!    `vocab_size`, `&eos_token_ids`, and `|id| token_bytes(id)`) or by
//!    implementing [`Vocab`] and calling [`TokenIndex::new`].
//! 2. **Per-request compile:**
//!    Call [`response_format::parse`] (and [`response_format::instruction`] to
//!    enrich the system prompt) followed by [`Guide::json`], or use the
//!    one-step [`Guide::from_response_format`] helper.
//! 3. **In-loop decode & final report:**
//!    Before sampling each token, call [`Guide::mask_logits`]; sample normally
//!    with the engine's own sampler; then call [`Guide::accept`] (which scores
//!    unmasked token probability and returns `Ok(true)` when an EOS token
//!    completes the document). Attach [`Guide::report`]
//!    (`LOW_CONFIDENCE_THRESHOLD = 0.5`) to the response metadata.
#![forbid(unsafe_code)]

pub mod guide;
pub mod matcher;
pub mod response_format;
pub mod schema;
pub mod tools;

/// Default `allowed_mass` threshold below which a constrained leaf value is
/// flagged in `low_confidence` as having been forced by the schema.
pub const LOW_CONFIDENCE_THRESHOLD: f32 = 0.5;

pub use guide::{
    Constraint, Guide, GuideError, LowConfidence, Step, TokenIndex, Vocab,
    VALUE_CONFIDENCE_METHOD,
};
pub use matcher::Matcher;
pub use schema::{
    compile, compile_permissive_for_tools, compile_str, json_object, Node, Prop, SchemaError,
};
pub use tools::{
    ParsedToolCall, ToolChoice, ToolDef, ToolGrammarSession, ToolStepOutcome,
};

#[cfg(test)]
mod tests;
