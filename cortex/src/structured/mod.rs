//! Structured output: constrain generation to JSON that matches a schema.
//!
//! Step 1 of `docs/plan-structured-output.md`: a JSON schema (supported
//! subset) compiles to a [`Node`] tree ([`schema::compile`]), and a
//! [`Matcher`] tracks whether the bytes generated so far are still a valid
//! prefix of a matching document. Step 2 uses the matcher to mask tokens
//! before sampling.
//!
//! Object properties are emitted in schema order; optional properties may
//! be skipped, extra properties are never allowed.

pub mod guide;
pub mod matcher;
pub mod response_format;
pub mod schema;

pub use guide::{Constraint, Guide, GuideError, LowConfidence, Step, TokenIndex};
pub use matcher::Matcher;
pub use schema::{compile, json_object, Node, SchemaError};

#[cfg(test)]
mod tests;
