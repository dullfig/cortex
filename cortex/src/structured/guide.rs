//! Token-level guidance: which tokens may come next under a [`Constraint`].
//!
//! [`TokenIndex`] is built once per model from the tokenizer: every token's
//! raw bytes in a trie, plus the list of "plain" tokens (no `"`, `\` or
//! control bytes), which inside a JSON string are always allowed and need
//! no per-byte check. [`Guide`] holds one generation's state: it masks
//! logits before sampling and advances on the chosen token.
//!
//! Guarantees (see the plan's "blocked mid-output" analysis):
//! - no dead ends: the constraint never enters a state it cannot finish,
//!   and every byte has a single-byte token (checked at index build), so
//!   some token always continues;
//! - budget-aware close: when the tokens left reach the length of the
//!   shortest completion, only tokens on that completion are allowed, so
//!   output is complete JSON even when `max_tokens` is tight;
//! - end only when complete: EOS is masked until the document is complete,
//!   and once it is closed nothing but EOS is allowed.

use std::sync::Arc;

use super::matcher::Matcher;
use super::schema::Node;
use crate::tokenizer::Tokenizer;

/// A constraint on generated output: the interface between the token mask
/// and whatever defines valid output (JSON schema today; a choice list,
/// regex or grammar later).
pub trait Constraint: Clone + Send {
    /// State after `bytes`, or `None` if they cannot continue valid output.
    fn advance(&self, bytes: &[u8]) -> Option<Self>;
    /// Output so far is complete (generation may stop).
    fn is_complete(&self) -> bool;
    /// Output is complete and nothing but trailing whitespace may follow.
    fn is_closed(&self) -> bool;
    /// Shortest bytes that complete the output from here.
    fn shortest_completion(&self) -> Option<Vec<u8>>;
    /// Length of the shortest completion (may skip re-verification).
    fn completion_len(&self) -> usize;
    /// Where the output is, as a JSON path (for confidence reports).
    fn path(&self) -> String;
    /// The same location as an RFC 6901 JSON Pointer (`/quantity`).
    fn pointer(&self) -> String;
    /// Inside a value (vs choosing structure); see `Matcher::writing_value`.
    fn writing_value(&self) -> bool;
    /// Right after an object key expecting `:` (a multi-byte token like
    /// `:0` can cross straight into a leaf value).
    fn before_colon(&self) -> bool { false }
    /// At the start of a value where pure whitespace is formatting only.
    fn waiting_for_value_start(&self) -> bool { false }
    /// Inside an active string or number where non-structural bytes cannot
    /// jump completion length by more than `NON_STRUCTURAL_GROWTH`.
    fn in_leaf_continuation(&self) -> bool { false }
    /// `Some(room)` when any plain text (no `"`, `\`, control bytes) of up
    /// to `room` characters is valid here and keeps the state "in text".
    fn plain_text_room(&self) -> Option<usize>;
}

impl Constraint for Matcher {
    fn advance(&self, bytes: &[u8]) -> Option<Self> {
        self.feed(bytes)
    }
    fn is_complete(&self) -> bool {
        Matcher::is_complete(self)
    }
    fn is_closed(&self) -> bool {
        Matcher::is_closed(self)
    }
    fn shortest_completion(&self) -> Option<Vec<u8>> {
        Matcher::shortest_completion(self)
    }
    fn completion_len(&self) -> usize {
        Matcher::completion_len(self)
    }
    fn plain_text_room(&self) -> Option<usize> {
        self.plain_string_room()
    }
    fn path(&self) -> String {
        Matcher::path(self)
    }
    fn pointer(&self) -> String {
        Matcher::pointer(self)
    }
    fn writing_value(&self) -> bool {
        Matcher::writing_value(self)
    }
    fn before_colon(&self) -> bool {
        Matcher::before_colon(self)
    }
    fn waiting_for_value_start(&self) -> bool {
        Matcher::waiting_for_value_start(self)
    }
    fn in_leaf_continuation(&self) -> bool {
        Matcher::in_leaf_continuation(self)
    }
}

/// Most a token without structural bytes can add to the shortest
/// completion: a pending UTF-8 character (3 continuation bytes) or escape
/// (4 hex digits), or a number needing one more digit.
const NON_STRUCTURAL_GROWTH: usize = 4;

/// Why a model cannot be guided.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GuideError {
    #[error("the vocabulary has no single-byte token for byte 0x{0:02X}; constrained output could stall")]
    MissingByteToken(u8),
    #[error("max_tokens ({max_tokens}) is too small for this schema: the shortest valid output needs {needed} bytes")]
    BudgetTooSmall { max_tokens: usize, needed: usize },
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

struct Trie {
    nodes: Vec<TrieNode>,
}

impl Trie {
    fn new() -> Self {
        Self { nodes: vec![TrieNode::default()] }
    }

    fn insert(&mut self, bytes: &[u8], id: u32) {
        let mut n = 0usize;
        for &b in bytes {
            n = match self.nodes[n].children.iter().find(|(c, _)| *c == b) {
                Some(&(_, child)) => child as usize,
                None => {
                    let child = self.nodes.len();
                    self.nodes.push(TrieNode::default());
                    self.nodes[n].children.push((b, child as u32));
                    child
                }
            };
        }
        self.nodes[n].tokens.push(id);
    }

    /// Mark every token whose bytes keep `state` valid.
    fn walk<C: Constraint>(&self, n: usize, state: &C, allowed: &mut [bool]) {
        for &(b, child) in &self.nodes[n].children {
            if let Some(next) = state.advance(&[b]) {
                let child = child as usize;
                for &t in &self.nodes[child].tokens {
                    allowed[t as usize] = true;
                }
                self.walk(child, &next, allowed);
            }
        }
    }

    /// The longest token that is a prefix of `bytes`.
    fn longest_prefix_token(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        let mut n = 0usize;
        let mut best = None;
        for (i, &b) in bytes.iter().enumerate() {
            match self.nodes[n].children.iter().find(|(c, _)| *c == b) {
                Some(&(_, child)) => n = child as usize,
                None => break,
            }
            if let Some(&t) = self.nodes[n].tokens.first() {
                best = Some((t, i + 1));
            }
        }
        best
    }
}

/// Per-model index of token bytes for guided generation.
pub struct TokenIndex {
    n_vocab: usize,
    eos: u32,
    /// All text tokens.
    all: Trie,
    /// Tokens that are not plain text (contain `"`, `\` or control bytes).
    special: Trie,
    /// Plain text tokens with their character counts.
    plain: Vec<(u32, u32)>,
    /// Per token: is it plain text (see `is_plain`).
    is_plain: Vec<bool>,
    /// Per token: contains a structural byte (`{}[]":,` or backslash),
    /// i.e. may open values and grow the work left by more than a few bytes.
    structural: Vec<bool>,
    /// Longest token, in bytes.
    max_token_len: usize,
    /// Raw bytes of every text token (`None` for control tokens).
    bytes: Vec<Option<Arc<[u8]>>>,
}

/// Plain text: self-contained valid UTF-8 with no quote, backslash or
/// control byte. Inside a JSON string (no escape or partial character
/// pending) such a token is always valid and leaves the state "in text".
/// Tokens holding part of a multi-byte character are not plain: the
/// matcher checks them byte by byte.
fn is_plain(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && std::str::from_utf8(bytes).is_ok()
        && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

fn char_count(bytes: &[u8]) -> u32 {
    bytes.iter().filter(|&&b| b & 0xC0 != 0x80).count() as u32
}

impl TokenIndex {
    /// Builds the index for a tokenizer.
    ///
    /// # Errors
    /// [`GuideError::MissingByteToken`] when some byte has no single-byte
    /// token: guided output could then stall, so it is refused up front.
    pub fn new(tokenizer: &Tokenizer) -> Result<Self, GuideError> {
        let n_vocab = tokenizer.vocab_size();
        let mut all = Trie::new();
        let mut special = Trie::new();
        let mut plain = Vec::new();
        let mut bytes = Vec::with_capacity(n_vocab);
        let mut single = [false; 256];
        let mut is_plain_v = vec![false; n_vocab];
        let mut structural = vec![false; n_vocab];
        let mut max_token_len = 1;
        for id in 0..n_vocab as u32 {
            let b = tokenizer.token_bytes(id).filter(|b| !b.is_empty());
            if let Some(b) = &b {
                all.insert(b, id);
                if b.len() == 1 {
                    single[b[0] as usize] = true;
                }
                max_token_len = max_token_len.max(b.len());
                structural[id as usize] = b.iter().any(|c| b"{}[]\":,\\".contains(c));
                if is_plain(b) {
                    is_plain_v[id as usize] = true;
                    plain.push((id, char_count(b)));
                } else {
                    special.insert(b, id);
                }
            }
            bytes.push(b.map(Arc::from));
        }
        if let Some(missing) = (0..=255u8).find(|&b| !single[b as usize]) {
            return Err(GuideError::MissingByteToken(missing));
        }
        Ok(Self {
            n_vocab,
            eos: tokenizer.eos_token_id(),
            all,
            special,
            plain,
            is_plain: is_plain_v,
            structural,
            max_token_len,
            bytes,
        })
    }

    /// Bytes a token writes (`None` for control tokens).
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).and_then(|b| b.as_deref())
    }

    /// End-of-sequence token id.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    #[cfg(test)]
    pub(crate) fn n_vocab_for_tests(&self) -> usize {
        self.n_vocab
    }

    #[cfg(test)]
    pub(crate) fn first_prefix_token_for_tests(&self, bytes: &[u8]) -> (u32, usize) {
        self.all.longest_prefix_token(bytes).expect("every byte has a token")
    }

    #[cfg(test)]
    pub(crate) fn first_token_for_tests(&self, bytes: &[u8]) -> Option<u32> {
        self.all.longest_prefix_token(bytes).filter(|&(_, n)| n == bytes.len()).map(|(t, _)| t)
    }

    /// Allowed-token mask for `state` (EOS excluded; the guide adds it).
    fn mask<C: Constraint>(&self, state: &C) -> Vec<bool> {
        let mut allowed = vec![false; self.n_vocab];
        match state.plain_text_room() {
            Some(room) => {
                for &(id, chars) in &self.plain {
                    if chars as usize <= room {
                        allowed[id as usize] = true;
                    }
                }
                self.special.walk(0, state, &mut allowed);
            }
            None => self.all.walk(0, state, &mut allowed),
        }
        allowed
    }
}

/// One generation's guide: masks logits, advances on the chosen token.
pub struct Guide<C: Constraint> {
    index: Arc<TokenIndex>,
    state: C,
    remaining: usize,
    /// How much one token can grow the shortest completion (bounded from
    /// the schema). Within this distance of the budget, every candidate is
    /// checked so the output can still be finished.
    endgame: usize,
    /// Tokens forced onto the shortest completion so far.
    forced: usize,
    /// Per JSON path: the lowest share of the model's own probability that
    /// fell on allowed tokens. Low = the model wanted to write something
    /// the schema forbids (e.g. "unknown" where a number belongs), so the
    /// value there was forced: a field to review.
    confidence: std::collections::BTreeMap<String, f32>,
    /// Per JSON Pointer of a leaf value: the lowest probability the model
    /// itself gave (full vocabulary, temperature 1) to a token actually
    /// written in that value: method [`VALUE_CONFIDENCE_METHOD`]. Low = the
    /// model was unsure of what was written, whether because the schema
    /// forced it or because it was torn between allowed choices.
    values: std::collections::BTreeMap<String, f32>,
    /// The step being decided while writing a value: where, and the
    /// model's raw distribution, so `accept` can score the chosen token.
    pending: Option<PendingValue>,
}

/// Name of the per-value confidence method, reported with the scores so
/// callers can calibrate thresholds per method.
pub const VALUE_CONFIDENCE_METHOD: &str = "min_token_prob";

/// The model's raw distribution at one step inside (or crossing into) a value.
struct PendingValue {
    pointer: String,
    /// True if captured right before `:` (`ObjPh::AfterKey`): only score
    /// the token if it actually writes value bytes after `:`.
    from_colon: bool,
    /// Unmasked logits, as the model produced them.
    logits: Vec<f32>,
    max: f32,
    /// Sum of `exp(logit - max)` over every finite logit.
    sum: f64,
}

impl PendingValue {
    fn capture(pointer: String, from_colon: bool, logits: &[f32]) -> Option<Self> {
        let max = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return None;
        }
        let sum: f64 = logits.iter().filter(|l| l.is_finite()).map(|&l| ((l - max) as f64).exp()).sum();
        (sum > 0.0).then(|| Self { pointer, from_colon, logits: logits.to_vec(), max, sum })
    }

    /// The model's probability of `token` at this step (0 if unknown).
    fn prob(&self, token: u32) -> f32 {
        match self.logits.get(token as usize) {
            Some(&l) if l.is_finite() => (((l - self.max) as f64).exp() / self.sum) as f32,
            _ => 0.0,
        }
    }
}

/// A path where the constraint overrode the model.
#[derive(Debug, Clone, PartialEq)]
pub struct LowConfidence {
    /// JSON path of the value (`$.quantity`).
    pub path: String,
    /// Lowest share of the model's probability on allowed tokens there.
    pub allowed_mass: f32,
}

/// What the guide did to one step's logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Masked to the valid tokens; the model chooses among them.
    Free,
    /// Closing within the budget: exactly one token was left allowed.
    Forced,
    /// The output is complete: only end-of-sequence was allowed.
    End,
}

impl Guide<Matcher> {
    /// A guide for JSON matching `root`, with `max_tokens` to spend.
    ///
    /// # Errors
    /// [`GuideError::BudgetTooSmall`] when even the shortest valid output
    /// cannot fit (the check is conservative: one token per byte).
    pub fn json(index: Arc<TokenIndex>, root: Arc<Node>, max_tokens: usize) -> Result<Self, GuideError> {
        // One token adds at most its own bytes plus the shortest form of
        // whatever value it opens; the largest such value bounds the jump.
        let endgame = super::matcher::max_shortest_value(&root) + index.max_token_len + 2;
        let state = Matcher::new(root);
        let needed = state.shortest_completion().map_or(0, |c| c.len());
        if max_tokens < needed {
            return Err(GuideError::BudgetTooSmall { max_tokens, needed });
        }
        Ok(Self {
            index,
            state,
            remaining: max_tokens,
            endgame,
            forced: 0,
            confidence: Default::default(),
            values: Default::default(),
            pending: None,
        })
    }
}

impl<C: Constraint> Guide<C> {
    /// Masks `logits` in place: disallowed tokens become `-inf`.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> Step {
        let eos = self.index.eos as usize;
        self.pending = None;
        // Inside a value (or right before `:`, where a multi-byte token like
        // `:0` or `:true` writes the value): keep the model's unmasked
        // distribution so `accept` can score the chosen token.
        if !self.state.is_closed() && (self.state.writing_value() || self.state.before_colon()) {
            self.pending = PendingValue::capture(
                self.state.pointer(),
                !self.state.writing_value() && self.state.before_colon(),
                logits,
            );
        }
        // Closed: only end of sequence.
        if self.state.is_closed() {
            for (i, l) in logits.iter_mut().enumerate() {
                if i != eos {
                    *l = f32::NEG_INFINITY;
                }
            }
            return Step::End;
        }
        // Budget: when the tokens left equal the shortest completion's
        // length, follow that completion token by token.
        let need = self.state.shortest_completion().unwrap_or_default();
        if !need.is_empty() && self.remaining <= need.len() {
            if let Some((t, _)) = self.index.all.longest_prefix_token(&need) {
                for (i, l) in logits.iter_mut().enumerate() {
                    if i != t as usize {
                        *l = f32::NEG_INFINITY;
                    }
                }
                return Step::Forced;
            }
        }
        let mut allowed = self.index.mask(&self.state);
        // Endgame: near the end of the budget, a token may not leave more
        // to write than the tokens that will be left after it. (A token
        // can grow the work: opening a list item needs that item's required
        // fields.) Plain text inside a string never changes the work left.
        if self.remaining <= need.len() + self.endgame {
            let left_after = self.remaining.saturating_sub(1);
            let in_text = self.state.plain_text_room().is_some();
            let in_leaf = self.state.in_leaf_continuation();
            for (id, ok) in allowed.iter_mut().enumerate() {
                if !*ok {
                    continue;
                }
                *ok = if in_text && self.index.is_plain[id] {
                    // Plain text inside a string: the work left is unchanged.
                    need.len() <= left_after
                } else if in_leaf && !self.index.structural[id] && need.len() + NON_STRUCTURAL_GROWTH <= left_after {
                    // Inside an active string or number, non-structural bytes
                    // cannot open a key or enum literal; grows work by <= 4.
                    true
                } else {
                    let bytes = self.index.token_bytes(id as u32).unwrap_or_default();
                    self.state.advance(bytes).is_some_and(|n| n.completion_len() <= left_after)
                };
            }
        }
        if self.state.is_complete() && eos < allowed.len() {
            allowed[eos] = true;
        }
        if self.state.writing_value() {
            self.record_confidence(logits, &allowed);
        }
        for (l, ok) in logits.iter_mut().zip(allowed.iter()) {
            if !ok {
                *l = f32::NEG_INFINITY;
            }
        }
        // Tokens beyond the vocabulary the index knows (padding rows).
        for l in logits.iter_mut().skip(allowed.len()) {
            *l = f32::NEG_INFINITY;
        }
        Step::Free
    }

    /// Share of the model's probability (softmax at temperature 1 over the
    /// unmasked logits) on the allowed tokens, kept per JSON path.
    /// Reuses `self.pending`'s precomputed `(max, sum)` when available so we
    /// only sum over the allowed tokens instead of re-exponentiating all 152K.
    fn record_confidence(&mut self, logits: &[f32], allowed: &[bool]) {
        let (max, all) = match self.pending.as_ref() {
            Some(p) if !p.from_colon => (p.max, p.sum),
            _ => {
                let max = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
                if !max.is_finite() {
                    return;
                }
                let all: f64 = logits.iter().filter(|l| l.is_finite()).map(|&l| ((l - max) as f64).exp()).sum();
                (max, all)
            }
        };
        if all <= 0.0 {
            return;
        }
        let ok: f64 = logits
            .iter()
            .zip(allowed.iter())
            .filter(|&(&l, &a)| a && l.is_finite())
            .map(|(&l, _)| ((l - max) as f64).exp())
            .sum();
        let mass = (ok / all) as f32;
        let e = self.confidence.entry(self.state.path()).or_insert(1.0);
        *e = e.min(mass);
    }

    /// The report returned to callers (`cortex.structured` in responses):
    /// `low_confidence` paths below `threshold`, lowest first, each with
    /// the share of the model's probability that was allowed, and how many
    /// tokens the budget-aware close forced.
    pub fn report(&self, threshold: f32) -> serde_json::Value {
        let low: Vec<serde_json::Value> = self
            .low_confidence(threshold)
            .into_iter()
            .map(|l| serde_json::json!({ "path": l.path, "allowed_mass": l.allowed_mass }))
            .collect();
        let values: serde_json::Map<String, serde_json::Value> =
            self.values.iter().map(|(p, &c)| (p.clone(), serde_json::json!(c))).collect();
        let overall = self.values.values().copied().reduce(f32::min);
        serde_json::json!({ "structured": {
            "low_confidence": low,
            "forced_tokens": self.forced,
            "confidence": values,
            "confidence_method": VALUE_CONFIDENCE_METHOD,
            "overall_confidence": overall,
        } })
    }

    /// Per leaf value, keyed by JSON Pointer: the lowest probability the
    /// model gave to a token written in that value (method
    /// [`VALUE_CONFIDENCE_METHOD`]). Every value written is present.
    pub fn value_confidence(&self) -> &std::collections::BTreeMap<String, f32> {
        &self.values
    }

    /// Paths where the model put less than `threshold` of its probability
    /// on what the schema allowed, lowest first: values to review.
    pub fn low_confidence(&self, threshold: f32) -> Vec<LowConfidence> {
        let mut v: Vec<LowConfidence> = self
            .confidence
            .iter()
            .filter(|(_, &m)| m < threshold)
            .map(|(p, &m)| LowConfidence { path: p.clone(), allowed_mass: m })
            .collect();
        v.sort_by(|a, b| a.allowed_mass.total_cmp(&b.allowed_mass));
        v
    }

    /// Advances on the token that was generated.
    ///
    /// Returns `true` when generation should stop (EOS chosen with the
    /// document complete). A token the mask did not allow is a caller bug
    /// and is reported as `Err` rather than corrupting the state.
    pub fn accept(&mut self, token: u32, step: Step) -> Result<bool, &'static str> {
        if step == Step::Forced {
            self.forced += 1;
        }
        self.remaining = self.remaining.saturating_sub(1);
        if let Some(p) = self.pending.take() {
            // Decide whether this token actually wrote content into the value:
            // - From `before_colon` (`:`): only if non-whitespace bytes follow `:`.
            // - From `writing_value()`:
            //   - Skip pure leading whitespace before a value starts (`: 50`).
            //   - Skip tokens starting with closing/separator structure (`,`, `}`, `]`,
            //     e.g. `,` ending a number `50`).
            //   - Score everything else — including 1-byte literals (`1`) and
            //     the final byte of a literal (`2` in `12`, `e` in `true`) even
            //     though advancing past that byte pops the Lit frame.
            let is_ws_byte = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n');
            let in_value = self.index.token_bytes(token).is_some_and(|bytes| {
                if p.from_colon {
                    // Find `:` and check whether a value byte (not `{`/`[`/ws) follows.
                    bytes
                        .iter()
                        .position(|&b| b == b':')
                        .and_then(|colon| bytes[colon + 1..].iter().find(|&&b| !is_ws_byte(b)))
                        .is_some_and(|&b| !matches!(b, b'{' | b'[' | b',' | b'}' | b']'))
                } else if self.state.waiting_for_value_start() {
                    bytes
                        .iter()
                        .find(|&&b| !is_ws_byte(b))
                        .is_some_and(|&b| !matches!(b, b'{' | b'[' | b',' | b'}' | b']'))
                } else {
                    bytes
                        .first()
                        .is_some_and(|&b| !matches!(b, b',' | b'}' | b']' | b':'))
                }
            });
            if in_value {
                let prob = p.prob(token);
                let e = self.values.entry(p.pointer).or_insert(1.0);
                *e = e.min(prob);
            }
        }
        if token == self.index.eos {
            return if self.state.is_complete() { Ok(true) } else { Err("EOS before the output was complete") };
        }
        let bytes = self.index.token_bytes(token).ok_or("a control token inside constrained output")?;
        self.state = self.state.advance(bytes).ok_or("a token outside the constraint")?;
        Ok(false)
    }

    /// The output so far is complete.
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    /// Tokens that were forced onto the shortest completion.
    pub fn forced_tokens(&self) -> usize {
        self.forced
    }
}
