//! Byte-level matcher: is this output still a valid prefix of a JSON
//! document matching the schema?
//!
//! The state is a set of alternative stacks (alternatives come from
//! `anyOf` and from literals / numbers that may end or continue). Each
//! stack holds the open frames: the object, array, string, number or
//! literal being written. [`Matcher::feed`] returns the state after some
//! bytes, or `None` once they cannot be part of a valid document, so a
//! caller can test a candidate token without disturbing the current state.
//!
//! Every live state can still be completed (no dead ends). Runs of
//! whitespace and the length of numbers are bounded, so a model cannot
//! loop forever on padding.

use std::sync::Arc;

use super::schema::{Node, Prop};

/// Longest run of whitespace allowed between tokens (pretty-printing fits).
pub const MAX_WS_RUN: u16 = 32;
/// Longest number, in characters.
pub const MAX_NUMBER_LEN: u16 = 32;
/// Most digits in an integer (18 always fits an i64).
pub const MAX_INTEGER_DIGITS: u16 = 18;
/// Upper bound on alternative stacks kept at once.
pub const MAX_ALTERNATIVES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Esc {
    None,
    Backslash,
    /// Remaining hex digits (4..=1), accumulated value so far, and whether
    /// we are completing the low surrogate (`\uDC00..=\uDFFF`) of a pair.
    Hex { rem: u8, val: u16, need_low: bool },
    /// High surrogate (`\uD800..=\uDBFF`) finished; must be followed by `\uDC00..=\uDFFF`.
    SurrogateSlash,
    /// Saw `\` after a high surrogate; `u` must follow.
    SurrogateU,
}

fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

/// Strict UTF-8 inside strings (RFC 3629): continuation bytes still
/// needed, and the allowed range of the next one (overlongs, surrogates and
/// code points above U+10FFFF are rejected, as Rust's `str::from_utf8` does).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Utf8 {
    need: u8,
    lo: u8,
    hi: u8,
}

impl Utf8 {
    const NONE: Utf8 = Utf8 { need: 0, lo: 0x80, hi: 0xBF };

    /// The state after a lead byte >= 0x80, or `None` if it cannot start a
    /// character.
    fn lead(b: u8) -> Option<Utf8> {
        let (need, lo, hi) = match b {
            0xC2..=0xDF => (1, 0x80, 0xBF),
            0xE0 => (2, 0xA0, 0xBF),
            0xE1..=0xEC | 0xEE..=0xEF => (2, 0x80, 0xBF),
            0xED => (2, 0x80, 0x9F),
            0xF0 => (3, 0x90, 0xBF),
            0xF1..=0xF3 => (3, 0x80, 0xBF),
            0xF4 => (3, 0x80, 0x8F),
            _ => return None,
        };
        Some(Utf8 { need, lo, hi })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum NumSt {
    Start,
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    EDigits,
}

impl NumSt {
    fn is_final(self) -> bool {
        matches!(self, NumSt::Zero | NumSt::Int | NumSt::Frac | NumSt::EDigits)
    }

    fn next(self, b: u8, integer: bool) -> Option<NumSt> {
        use NumSt::*;
        let digit = b.is_ascii_digit();
        match (self, b) {
            (Start, b'-') => Some(Minus),
            (Start | Minus, b'0') => Some(Zero),
            (Start | Minus, _) if digit => Some(Int),
            (Int, _) if digit => Some(Int),
            (Zero | Int, b'.') if !integer => Some(Dot),
            (Dot | Frac, _) if digit => Some(Frac),
            (Zero | Int | Frac, b'e' | b'E') if !integer => Some(E),
            (E, b'+' | b'-') => Some(ESign),
            (E | ESign | EDigits, _) if digit => Some(EDigits),
            _ => None,
        }
    }

    /// Characters still needed, at least, to reach a final state.
    fn to_final(self) -> u16 {
        use NumSt::*;
        match self {
            Zero | Int | Frac | EDigits => 0,
            Start | Minus | Dot | E => 1,
            ESign => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ObjPh {
    Start,
    AfterComma,
    /// Matching a known key: candidate property indices, bytes matched.
    Key { cands: Vec<usize>, pos: usize },
    /// A free-form key is being written (a `Str` frame is on top).
    KeyStr,
    AfterKey,
    /// The value is being written (its frame is on top).
    Value,
    AfterValue,
}

#[derive(Debug, Clone, PartialEq)]
enum ObjKind {
    /// `node` is a `Node::Object`; `next` = first property still allowed;
    /// `chosen` = the property whose value comes next.
    Schema { node: Arc<Node>, next: usize, chosen: usize },
    Free { values: Arc<Node> },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ArrPh {
    Start,
    AfterComma,
    Item,
    AfterItem,
}

#[derive(Debug, Clone, PartialEq)]
enum Frame {
    /// A value is expected next.
    Value(Arc<Node>),
    Str { max: Option<usize>, count: usize, esc: Esc, utf8: Utf8 },
    Lit { cands: Vec<Arc<[u8]>>, pos: usize },
    /// `len` counts characters; `neg` = a leading minus (not a digit).
    Num { integer: bool, st: NumSt, len: u16, neg: bool },
    Obj { kind: ObjKind, ph: ObjPh },
    Arr { items: Arc<Node>, min: usize, max: Option<usize>, count: usize, ph: ArrPh },
}

#[derive(Debug, Clone, PartialEq)]
struct Stack {
    frames: Vec<Frame>,
    ws: u16,
}

/// Matcher state for one generation. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Matcher {
    alts: Vec<Stack>,
}

impl Matcher {
    /// A matcher at the start of a document for `root`.
    pub fn new(root: Arc<Node>) -> Self {
        Self { alts: vec![Stack { frames: vec![Frame::Value(root)], ws: 0 }] }
    }

    /// The state after `bytes`, or `None` if they cannot continue a valid
    /// document. `self` is unchanged.
    pub fn feed(&self, bytes: &[u8]) -> Option<Matcher> {
        let mut alts = self.alts.clone();
        for &b in bytes {
            let mut next = Vec::new();
            for s in alts {
                step(s, b, &mut next);
            }
            if next.is_empty() {
                return None;
            }
            dedup(&mut next);
            next.truncate(MAX_ALTERNATIVES);
            alts = next;
        }
        Some(Matcher { alts })
    }

    /// Whether the bytes so far form a complete document (generation may
    /// stop here).
    pub fn is_complete(&self) -> bool {
        self.alts.iter().any(|s| match s.frames.as_slice() {
            [] => true,
            [Frame::Num { st, .. }] => st.is_final(),
            [Frame::Lit { cands, pos }] => cands.iter().any(|c| c.len() == *pos),
            _ => false,
        })
    }
}

fn dedup(v: &mut Vec<Stack>) {
    let mut i = 0;
    while i < v.len() {
        if v[..i].contains(&v[i]) {
            v.remove(i);
        } else {
            i += 1;
        }
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

/// Consume whitespace at a position that allows it.
/// Bit of `Stack::ws` set once the current whitespace run has a newline.
const WS_NEWLINE: u16 = 0x8000;

/// Consume whitespace at a position that allows it. A run holds at most
/// one newline (pretty-printing needs one; blank lines are padding) and no
/// carriage return, and at most MAX_WS_RUN characters.
fn take_ws(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    if b == 0x0D {
        return;
    }
    if b == 0x0A {
        if s.ws & WS_NEWLINE != 0 {
            return;
        }
        s.ws |= WS_NEWLINE;
    }
    if s.ws & !WS_NEWLINE < MAX_WS_RUN {
        s.ws += 1;
        out.push(s);
    }
}

fn step(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    let ws = is_ws(b);
    let Some(top) = s.frames.last().cloned() else {
        // Document complete: only trailing whitespace.
        if ws {
            take_ws(s, b, out);
        }
        return;
    };
    match top {
        Frame::Value(node) => {
            if ws {
                // No whitespace before the document itself starts.
                if s.frames.len() == 1 {
                    return;
                }
                return take_ws(s, b, out);
            }
            s.frames.pop();
            s.ws = 0;
            start_value(s, &node, b, out);
        }
        Frame::Str { .. } => str_feed(s, b, out),
        Frame::Lit { .. } => lit_feed(s, b, out),
        Frame::Num { .. } => num_feed(s, b, out),
        Frame::Obj { kind, ph } => obj_feed(s, kind, ph, b, out),
        Frame::Arr { items, min, max, count, ph } => arr_feed(s, items, min, max, count, ph, b, out),
    }
}

fn start_value(mut s: Stack, node: &Arc<Node>, b: u8, out: &mut Vec<Stack>) {
    match &**node {
        Node::Any => match b {
            b'{' => {
                s.frames.push(Frame::Obj { kind: ObjKind::Free { values: Arc::new(Node::Any) }, ph: ObjPh::Start });
                out.push(s);
            }
            b'[' => {
                s.frames.push(Frame::Arr { items: Arc::new(Node::Any), min: 0, max: None, count: 0, ph: ArrPh::Start });
                out.push(s);
            }
            b'"' => {
                s.frames.push(Frame::Str { max: None, count: 0, esc: Esc::None, utf8: Utf8::NONE });
                out.push(s);
            }
            b'-' | b'0'..=b'9' => num_start(s, false, b, out),
            b't' | b'f' | b'n' => lit_start(s, vec![lit(b"true"), lit(b"false"), lit(b"null")], b, out),
            _ => {}
        },
        Node::Object { .. } => {
            if b == b'{' {
                s.frames.push(Frame::Obj {
                    kind: ObjKind::Schema { node: Arc::clone(node), next: 0, chosen: 0 },
                    ph: ObjPh::Start,
                });
                out.push(s);
            }
        }
        Node::FreeObject { values } => {
            if b == b'{' {
                s.frames.push(Frame::Obj { kind: ObjKind::Free { values: Arc::clone(values) }, ph: ObjPh::Start });
                out.push(s);
            }
        }
        Node::Array { items, min, max } => {
            if b == b'[' {
                s.frames.push(Frame::Arr { items: Arc::clone(items), min: *min, max: *max, count: 0, ph: ArrPh::Start });
                out.push(s);
            }
        }
        Node::String { max_len } => {
            if b == b'"' {
                s.frames.push(Frame::Str { max: *max_len, count: 0, esc: Esc::None, utf8: Utf8::NONE });
                out.push(s);
            }
        }
        Node::Number { integer } => num_start(s, *integer, b, out),
        Node::Boolean => lit_start(s, vec![lit(b"true"), lit(b"false")], b, out),
        Node::Null => lit_start(s, vec![lit(b"null")], b, out),
        Node::Literals(c) => lit_start(s, c.clone(), b, out),
        Node::AnyOf(alts) => {
            for a in alts {
                start_value(s.clone(), a, b, out);
            }
        }
    }
}

fn lit(b: &[u8]) -> Arc<[u8]> {
    b.into()
}

/// The top frame is finished: pop it and advance its parent.
fn child_done(mut s: Stack) -> Stack {
    s.frames.pop();
    match s.frames.last_mut() {
        Some(Frame::Obj { ph, .. }) => {
            *ph = match ph {
                ObjPh::KeyStr => ObjPh::AfterKey,
                _ => ObjPh::AfterValue,
            };
        }
        Some(Frame::Arr { count, ph, .. }) => {
            *count += 1;
            *ph = ArrPh::AfterItem;
        }
        _ => {}
    }
    s
}

fn top_mut(s: &mut Stack) -> &mut Frame {
    s.frames.last_mut().expect("caller checked the top frame")
}

fn str_feed(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    s.ws = 0;
    let Frame::Str { max, count, esc, utf8 } = top_mut(&mut s) else { unreachable!() };
    let room = |count: usize| max.is_none_or(|m| count < m);
    // Inside a multi-byte character: only its continuation bytes.
    if utf8.need > 0 {
        if b < utf8.lo || b > utf8.hi {
            return;
        }
        *utf8 = if utf8.need == 1 { Utf8::NONE } else { Utf8 { need: utf8.need - 1, lo: 0x80, hi: 0xBF } };
        return out.push(s);
    }
    match *esc {
        Esc::None => match b {
            b'"' => return out.push(child_done(s)),
            b'\\' => {
                if !room(*count) {
                    return;
                }
                *count += 1;
                *esc = Esc::Backslash;
            }
            0x00..=0x1F => return,
            0x20..=0x7F => {
                if !room(*count) {
                    return;
                }
                *count += 1;
            }
            _ => {
                // A multi-byte character counts once, at its lead byte.
                let Some(u) = Utf8::lead(b) else { return };
                if !room(*count) {
                    return;
                }
                *count += 1;
                *utf8 = u;
            }
        },
        Esc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => *esc = Esc::None,
            b'u' => *esc = Esc::Hex { rem: 4, val: 0, need_low: false },
            _ => return,
        },
        Esc::Hex { rem, val, need_low } => {
            let Some(d) = hex_nibble(b) else { return };
            let next_val = (val << 4) | d;
            if need_low {
                // Low surrogate must be in 0xDC00..=0xDFFF; prune early so no dead end exists.
                if rem == 4 && d != 0xD {
                    return;
                }
                if rem == 3 && !(0xC..=0xF).contains(&d) {
                    return;
                }
            } else if rem == 3 && (0xDC..=0xDF).contains(&(next_val & 0xFF)) {
                // Lone low surrogate `\uDC00..=\uDFFF` is invalid JSON for strict parsers.
                return;
            }
            if rem == 1 {
                if need_low {
                    *esc = Esc::None;
                } else if (0xD800..=0xDBFF).contains(&next_val) {
                    // High surrogate: require a matching low surrogate next.
                    *esc = Esc::SurrogateSlash;
                } else if (0xDC00..=0xDFFF).contains(&next_val) {
                    return;
                } else {
                    *esc = Esc::None;
                }
            } else {
                *esc = Esc::Hex { rem: rem - 1, val: next_val, need_low };
            }
        }
        Esc::SurrogateSlash => {
            if b != b'\\' {
                return;
            }
            *esc = Esc::SurrogateU;
        }
        Esc::SurrogateU => {
            if b != b'u' {
                return;
            }
            *esc = Esc::Hex { rem: 4, val: 0, need_low: true };
        }
    }
    out.push(s);
}

fn lit_start(mut s: Stack, cands: Vec<Arc<[u8]>>, b: u8, out: &mut Vec<Stack>) {
    s.frames.push(Frame::Lit { cands, pos: 0 });
    lit_feed(s, b, out);
}

fn lit_feed(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    let Some(Frame::Lit { cands, pos }) = s.frames.last().cloned() else { unreachable!() };
    // A literal that is already complete may end here: the byte then
    // belongs to the parent (e.g. enum [1, 12] after "1").
    if cands.iter().any(|c| c.len() == pos) {
        step(child_done(s.clone()), b, out);
    }
    let next: Vec<Arc<[u8]>> = cands.into_iter().filter(|c| c.len() > pos && c[pos] == b).collect();
    if next.is_empty() {
        return;
    }
    s.ws = 0;
    let pos = pos + 1;
    if next.iter().all(|c| c.len() == pos) {
        out.push(child_done(s));
    } else {
        *top_mut(&mut s) = Frame::Lit { cands: next, pos };
        out.push(s);
    }
}

fn num_start(mut s: Stack, integer: bool, b: u8, out: &mut Vec<Stack>) {
    s.frames.push(Frame::Num { integer, st: NumSt::Start, len: 0, neg: false });
    num_feed(s, b, out);
}

fn num_feed(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    let Some(Frame::Num { integer, st, len, neg }) = s.frames.last().cloned() else { unreachable!() };
    if st.is_final() {
        // The number may end; the byte goes to the parent.
        step(child_done(s.clone()), b, out);
    }
    if let Some(n) = st.next(b, integer) {
        // Never enter a state that cannot be finished within the bound.
        // Integers must fit in 64 bits: at most 18 digits (plus a sign), so
        // ERP columns and JSON parsers never see an overflow.
        let sign = u16::from(neg || (st == NumSt::Start && b == b'-'));
        let limit = if integer { MAX_INTEGER_DIGITS + sign } else { MAX_NUMBER_LEN };
        if len + 1 + n.to_final() <= limit {
            s.ws = 0;
            let neg = neg || (st == NumSt::Start && b == b'-');
            *top_mut(&mut s) = Frame::Num { integer, st: n, len: len + 1, neg };
            out.push(s);
        }
    }
}

fn schema_props(node: &Node) -> &[Prop] {
    match node {
        Node::Object { props } => props,
        _ => unreachable!("ObjKind::Schema holds a Node::Object"),
    }
}

/// Property indices that may come next: from `next` up to and including
/// the first required one (a required property cannot be skipped).
fn next_keys(props: &[Prop], next: usize) -> Vec<usize> {
    let mut v = Vec::new();
    for (i, p) in props.iter().enumerate().skip(next) {
        v.push(i);
        if p.required {
            break;
        }
    }
    v
}

fn obj_feed(mut s: Stack, kind: ObjKind, ph: ObjPh, b: u8, out: &mut Vec<Stack>) {
    let ws = is_ws(b);
    let can_close = match &kind {
        ObjKind::Schema { node, next, .. } => !schema_props(node)[*next..].iter().any(|p| p.required),
        ObjKind::Free { .. } => true,
    };
    let has_next_key = match &kind {
        ObjKind::Schema { node, next, .. } => *next < schema_props(node).len(),
        ObjKind::Free { .. } => true,
    };
    let set = |s: &mut Stack, kind: ObjKind, ph: ObjPh| {
        s.ws = 0;
        *top_mut(s) = Frame::Obj { kind, ph };
    };
    match ph {
        ObjPh::Start | ObjPh::AfterComma | ObjPh::AfterValue | ObjPh::AfterKey if ws => take_ws(s, b, out),
        ObjPh::Start | ObjPh::AfterComma => {
            if b == b'}' && ph == ObjPh::Start && can_close {
                s.ws = 0;
                out.push(child_done(s));
            } else if b == b'"' && has_next_key {
                match &kind {
                    ObjKind::Schema { node, next, .. } => {
                        let cands = next_keys(schema_props(node), *next);
                        set(&mut s, kind, ObjPh::Key { cands, pos: 0 });
                        out.push(s);
                    }
                    ObjKind::Free { .. } => {
                        set(&mut s, kind, ObjPh::KeyStr);
                        s.frames.push(Frame::Str { max: None, count: 0, esc: Esc::None, utf8: Utf8::NONE });
                        out.push(s);
                    }
                }
            }
        }
        ObjPh::Key { cands, pos } => {
            let ObjKind::Schema { node, next, .. } = &kind else { unreachable!() };
            let props = schema_props(node);
            let cands: Vec<usize> =
                cands.into_iter().filter(|&i| props[i].key_tail.get(pos) == Some(&b)).collect();
            if cands.is_empty() {
                return;
            }
            let done = cands.iter().copied().find(|&i| props[i].key_tail.len() == pos + 1);
            let (node, next) = (Arc::clone(node), *next);
            match done {
                // The key tail ends with the closing quote, so a finished
                // candidate is the only one left.
                Some(i) => set(&mut s, ObjKind::Schema { node, next: i + 1, chosen: i }, ObjPh::AfterKey),
                None => set(&mut s, ObjKind::Schema { node, next, chosen: 0 }, ObjPh::Key { cands, pos: pos + 1 }),
            }
            out.push(s);
        }
        ObjPh::AfterKey => {
            if b == b':' {
                let child = match &kind {
                    ObjKind::Schema { node, chosen, .. } => Arc::clone(&schema_props(node)[*chosen].node),
                    ObjKind::Free { values } => Arc::clone(values),
                };
                set(&mut s, kind, ObjPh::Value);
                s.frames.push(Frame::Value(child));
                out.push(s);
            }
        }
        ObjPh::AfterValue => {
            if b == b',' && has_next_key {
                set(&mut s, kind, ObjPh::AfterComma);
                out.push(s);
            } else if b == b'}' && can_close {
                s.ws = 0;
                out.push(child_done(s));
            }
        }
        ObjPh::KeyStr | ObjPh::Value => unreachable!("a child frame is on top in this phase"),
    }
}

#[allow(clippy::too_many_arguments)]
fn arr_feed(
    mut s: Stack,
    items: Arc<Node>,
    min: usize,
    max: Option<usize>,
    count: usize,
    ph: ArrPh,
    b: u8,
    out: &mut Vec<Stack>,
) {
    let ws = is_ws(b);
    let room = max.is_none_or(|m| count < m);
    match ph {
        ArrPh::Start | ArrPh::AfterComma | ArrPh::AfterItem if ws => take_ws(s, b, out),
        ArrPh::Start | ArrPh::AfterComma => {
            if b == b']' && ph == ArrPh::Start && min == 0 {
                s.ws = 0;
                out.push(child_done(s));
            } else if b != b']' && room {
                *top_mut(&mut s) = Frame::Arr { items: Arc::clone(&items), min, max, count, ph: ArrPh::Item };
                s.frames.push(Frame::Value(items));
                step(s, b, out);
            }
        }
        ArrPh::AfterItem => {
            if b == b',' && room {
                s.ws = 0;
                *top_mut(&mut s) = Frame::Arr { items, min, max, count, ph: ArrPh::AfterComma };
                out.push(s);
            } else if b == b']' && count >= min {
                s.ws = 0;
                out.push(child_done(s));
            }
        }
        ArrPh::Item => unreachable!("an item frame is on top in this phase"),
    }
}

// ---------------------------------------------------------------------------
// Shortest completion (budget-aware closing)
// ---------------------------------------------------------------------------

/// The shortest bytes that form a complete value for `node`.
pub fn shortest_value(node: &Node) -> Vec<u8> {
    match node {
        Node::Any | Node::Number { .. } => b"0".to_vec(),
        Node::Object { props } => {
            let mut v = b"{".to_vec();
            let mut first = true;
            for p in props.iter().filter(|p| p.required) {
                if !first {
                    v.push(b',');
                }
                first = false;
                push_prop(&mut v, p);
            }
            v.push(b'}');
            v
        }
        Node::FreeObject { .. } => b"{}".to_vec(),
        Node::Array { items, min, .. } => {
            let item = shortest_value(items);
            let mut v = b"[".to_vec();
            for i in 0..*min {
                if i > 0 {
                    v.push(b',');
                }
                v.extend_from_slice(&item);
            }
            v.push(b']');
            v
        }
        Node::String { .. } => b"\"\"".to_vec(),
        Node::Boolean => b"true".to_vec(),
        Node::Null => b"null".to_vec(),
        Node::Literals(c) => c.iter().min_by_key(|c| c.len()).map(|c| c.to_vec()).unwrap_or_default(),
        Node::AnyOf(alts) => alts.iter().map(|a| shortest_value(a)).min_by_key(Vec::len).unwrap_or_default(),
    }
}

/// `shortest_value(node).len()`, computed without building the bytes
/// (saturating). The schema compiler bounds every node with this, so a
/// request cannot make `shortest_value` allocate an unbounded buffer
/// (e.g. `minItems: 4000000000`, or nested `minItems` multiplying).
pub fn shortest_len(node: &Node) -> usize {
    match node {
        Node::Any | Node::Number { .. } => 1,
        Node::Object { props } => {
            let (n, sum) = props
                .iter()
                .filter(|p| p.required)
                // `"` + key_tail + `:` + value
                .fold((0usize, 0usize), |(n, s), p| {
                    (n + 1, s.saturating_add(p.key_tail.len() + 2).saturating_add(shortest_len(&p.node)))
                });
            // `{` + `}` + commas between properties
            sum.saturating_add(2).saturating_add(n.saturating_sub(1))
        }
        Node::FreeObject { .. } => 2,
        Node::Array { items, min, .. } => {
            let item = shortest_len(items);
            // `[` + `]` + min items + commas between them
            item.saturating_mul(*min).saturating_add(min.saturating_sub(1)).saturating_add(2)
        }
        Node::String { .. } => 2,
        Node::Boolean => 4,
        Node::Null => 4,
        Node::Literals(c) => c.iter().map(|c| c.len()).min().unwrap_or(0),
        Node::AnyOf(alts) => alts.iter().map(|a| shortest_len(a)).min().unwrap_or(0),
    }
}

/// `"key":value` with the shortest value.
fn push_prop(v: &mut Vec<u8>, p: &Prop) {
    v.push(b'"');
    v.extend_from_slice(&p.key_tail);
    v.push(b':');
    v.extend_from_slice(&shortest_value(&p.node));
}

/// `,"k":v` for every required property from `from`, then `}`.
fn close_schema_obj(props: &[Prop], from: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for p in props[from.min(props.len())..].iter().filter(|p| p.required) {
        v.push(b',');
        push_prop(&mut v, p);
    }
    v.push(b'}');
    v
}

/// Bytes that close one frame, assuming any child above it is closed.
fn close_frame(f: &Frame) -> Vec<u8> {
    match f {
        Frame::Value(node) => shortest_value(node),
        Frame::Str { utf8, .. } if utf8.need > 0 => {
            // Finish the character with the smallest valid continuation.
            let mut v = vec![utf8.lo];
            v.extend(std::iter::repeat_n(0x80u8, utf8.need as usize - 1));
            v.push(b'"');
            v
        }
        Frame::Str { esc, .. } => match *esc {
            Esc::None => b"\"".to_vec(),
            Esc::Backslash => b"n\"".to_vec(),
            Esc::Hex { rem, val, need_low } => {
                let mut v = Vec::new();
                if need_low {
                    // Complete `\uDC00` from remaining hex digits.
                    let suffix = b"DC00";
                    v.extend_from_slice(&suffix[4 - rem as usize..]);
                    v.push(b'"');
                } else {
                    // Finish with zeros; if already committed to a high surrogate
                    // (`\uD8..`..`\uDB..`), append `\uDC00` to form a valid pair.
                    let finished = val.checked_shl(4 * rem as u32).unwrap_or(0);
                    v.extend(std::iter::repeat_n(b'0', rem as usize));
                    if (0xD800..=0xDBFF).contains(&finished) {
                        v.extend_from_slice(b"\\uDC00");
                    }
                    v.push(b'"');
                }
                v
            }
            Esc::SurrogateSlash => b"\\uDC00\"".to_vec(),
            Esc::SurrogateU => b"uDC00\"".to_vec(),
        },
        Frame::Lit { cands, pos } => {
            if cands.iter().any(|c| c.len() == *pos) {
                Vec::new()
            } else {
                cands.iter().filter(|c| c.len() > *pos).min_by_key(|c| c.len()).map(|c| c[*pos..].to_vec()).unwrap_or_default()
            }
        }
        Frame::Num { st, .. } => if st.is_final() { Vec::new() } else { b"0".to_vec() },
        Frame::Obj { kind, ph } => match kind {
            ObjKind::Free { values } => match ph {
                ObjPh::Start | ObjPh::AfterValue | ObjPh::Value => b"}".to_vec(),
                ObjPh::AfterComma => {
                    let mut v = b"\"\":".to_vec();
                    v.extend_from_slice(&shortest_value(values));
                    v.push(b'}');
                    v
                }
                ObjPh::AfterKey | ObjPh::KeyStr => {
                    let mut v = b":".to_vec();
                    v.extend_from_slice(&shortest_value(values));
                    v.push(b'}');
                    v
                }
                ObjPh::Key { .. } => unreachable!("free objects match keys with a Str frame"),
            },
            ObjKind::Schema { node, next, chosen } => {
                let props = schema_props(node);
                match ph {
                    ObjPh::Start => {
                        let mut v = close_schema_obj(props, *next);
                        if v.first() == Some(&b',') {
                            v.remove(0);
                        }
                        v
                    }
                    ObjPh::AfterValue | ObjPh::Value => close_schema_obj(props, *next),
                    ObjPh::AfterComma => {
                        // A key must follow: the first required one if any
                        // remain (optional ones before it may be skipped),
                        // else the next optional one.
                        let i = props[*next..].iter().position(|p| p.required).map(|o| next + o).unwrap_or(*next);
                        let mut v = Vec::new();
                        push_prop(&mut v, &props[i]);
                        v.extend(close_schema_obj(props, i + 1));
                        v
                    }
                    ObjPh::Key { cands, pos } => {
                        let i = cands.iter().copied().find(|&i| props[i].required).unwrap_or(cands[0]);
                        let mut v = props[i].key_tail[*pos..].to_vec();
                        v.push(b':');
                        v.extend(shortest_value(&props[i].node));
                        v.extend(close_schema_obj(props, i + 1));
                        v
                    }
                    ObjPh::AfterKey => {
                        let mut v = b":".to_vec();
                        v.extend(shortest_value(&props[*chosen].node));
                        v.extend(close_schema_obj(props, *next));
                        v
                    }
                    ObjPh::KeyStr => unreachable!("schema objects match keys in ObjPh::Key"),
                }
            }
        },
        Frame::Arr { items, min, count, ph, .. } => {
            let item = shortest_value(items);
            let more = |have: usize| -> Vec<u8> {
                let mut v = Vec::new();
                for _ in have..*min {
                    v.push(b',');
                    v.extend_from_slice(&item);
                }
                v.push(b']');
                v
            };
            match ph {
                ArrPh::Start => {
                    if *min == 0 {
                        b"]".to_vec()
                    } else {
                        let mut v = item.clone();
                        v.extend(more(1));
                        v
                    }
                }
                ArrPh::AfterComma => {
                    let mut v = item.clone();
                    v.extend(more(count + 1));
                    v
                }
                ArrPh::AfterItem => more(*count),
                ArrPh::Item => more(count + 1),
            }
        }
    }
}

impl Matcher {
    /// The shortest bytes that complete the document from here, or `None`
    /// if the state is already dead (cannot happen for a state returned by
    /// [`Matcher::feed`]). Used to close the output when the token budget
    /// is about to run out.
    pub fn shortest_completion(&self) -> Option<Vec<u8>> {
        let mut best: Option<Vec<u8>> = None;
        for s in &self.alts {
            let mut tail = Vec::new();
            for f in s.frames.iter().rev() {
                tail.extend(close_frame(f));
            }
            // Verify: a completion that does not complete is never returned.
            let ok = Matcher { alts: vec![s.clone()] }.feed(&tail).is_some_and(|m| m.is_complete());
            if ok && best.as_ref().is_none_or(|b| tail.len() < b.len()) {
                best = Some(tail);
            }
        }
        best
    }

    /// When every alternative is inside a string with no escape pending,
    /// plain text (no `"`, `\`, or control bytes) keeps it there. Returns
    /// how many more characters every alternative still accepts
    /// (`usize::MAX` if unbounded); `None` otherwise. Lets the token mask
    /// skip walking the tens of thousands of plain-text tokens one by one.
    pub fn plain_string_room(&self) -> Option<usize> {
        let mut room = usize::MAX;
        for s in &self.alts {
            match s.frames.last() {
                Some(Frame::Str { max, count, esc: Esc::None, utf8 }) if utf8.need == 0 => {
                    room = room.min(max.map_or(usize::MAX, |m| m.saturating_sub(*count)));
                }
                _ => return None,
            }
        }
        Some(room)
    }

    /// Advance by plain string text of `chars` characters without
    /// re-checking each byte. Only valid when [`Matcher::plain_string_room`]
    /// returned at least `chars`.
    pub fn advance_plain(&self, chars: usize) -> Matcher {
        let mut m = self.clone();
        for s in &mut m.alts {
            s.ws = 0;
            if let Some(Frame::Str { count, .. }) = s.frames.last_mut() {
                *count += chars;
            }
        }
        m
    }
}

impl Matcher {
    /// The document is finished and nothing but trailing whitespace may
    /// follow (unlike a top-level number or an `anyOf` where another branch
    /// can still grow).
    pub fn is_closed(&self) -> bool {
        !self.alts.is_empty() && self.alts.iter().all(|s| s.frames.is_empty())
    }
}

/// Conservative upper bound on how much one opened token can add to the
/// shortest completion (sums along nesting chains so multi-byte tokens
/// opening nested containers cannot bypass the endgame check).
pub fn max_shortest_value(node: &Node) -> usize {
    let own = shortest_len(node);
    let child = match node {
        Node::Object { props } => {
            props.iter().map(|p| max_shortest_value(&p.node).saturating_add(p.key_tail.len() + 3)).max().unwrap_or(0)
        }
        Node::FreeObject { values } => max_shortest_value(values).saturating_add(4),
        Node::Array { items, .. } => max_shortest_value(items).saturating_add(1),
        Node::AnyOf(alts) => alts.iter().map(|a| max_shortest_value(a)).max().unwrap_or(0),
        _ => 0,
    };
    own.saturating_add(child)
}

impl Matcher {
    /// Length of [`Matcher::shortest_completion`] without re-verifying it:
    /// cheap enough to evaluate for many candidate tokens per step. The
    /// verified version is the one used to actually close the output (and
    /// the tests check every reachable state's completion verifies).
    pub fn completion_len(&self) -> usize {
        self.alts
            .iter()
            .map(|s| s.frames.iter().map(|f| close_frame(f).len()).sum::<usize>())
            .min()
            .unwrap_or(0)
    }
}

impl Matcher {
    /// Where the output currently is, as a JSON path (`$.operations[2].seq`):
    /// the property or item whose value is being written. Free-form keys
    /// show as `*`. Uses the first alternative (they share the structure).
    pub fn path(&self) -> String {
        let mut p = String::from("$");
        let Some(s) = self.alts.first() else { return p };
        for f in &s.frames {
            match f {
                Frame::Obj { kind: ObjKind::Schema { node, chosen, .. }, ph } => {
                    if matches!(ph, ObjPh::AfterKey | ObjPh::Value | ObjPh::AfterValue) {
                        let tail = &schema_props(node)[*chosen].key_tail;
                        p.push('.');
                        p.push_str(&String::from_utf8_lossy(&tail[..tail.len() - 1]));
                    }
                }
                Frame::Obj { kind: ObjKind::Free { .. }, ph } => {
                    if matches!(ph, ObjPh::AfterKey | ObjPh::Value | ObjPh::AfterValue) {
                        p.push_str(".*");
                    }
                }
                Frame::Arr { count, ph, .. } => {
                    if matches!(ph, ArrPh::Item) {
                        p.push_str(&format!("[{count}]"));
                    }
                }
                _ => {}
            }
        }
        p
    }

    /// Where the output currently is, as an RFC 6901 JSON Pointer
    /// (`/operations/2/seq`): the same location as [`Matcher::path`], in
    /// the form callers can resolve against the parsed output. `~` and `/`
    /// in property names are escaped as `~0` and `~1`. A free-form
    /// object's key is not tracked and shows as the segment `*`. The
    /// document root is the empty pointer.
    pub fn pointer(&self) -> String {
        let mut p = String::new();
        let Some(s) = self.alts.first() else { return p };
        for f in &s.frames {
            match f {
                Frame::Obj { kind: ObjKind::Schema { node, chosen, .. }, ph } => {
                    if matches!(ph, ObjPh::AfterKey | ObjPh::Value | ObjPh::AfterValue) {
                        let tail = &schema_props(node)[*chosen].key_tail;
                        let key = String::from_utf8_lossy(&tail[..tail.len() - 1]);
                        p.push('/');
                        p.push_str(&key.replace('~', "~0").replace('/', "~1"));
                    }
                }
                Frame::Obj { kind: ObjKind::Free { .. }, ph } => {
                    if matches!(ph, ObjPh::AfterKey | ObjPh::Value | ObjPh::AfterValue) {
                        p.push_str("/*");
                    }
                }
                Frame::Arr { count, ph, .. } => {
                    if matches!(ph, ArrPh::Item) {
                        p.push_str(&format!("/{count}"));
                    }
                }
                _ => {}
            }
        }
        p
    }
}

impl Matcher {
    /// Whether the output is inside a value (string, number, literal, or
    /// about to start one), as opposed to choosing structure: the next key,
    /// a comma, closing an object or array. Confidence is only meaningful
    /// for values: there the model's preference is about the content.
    pub fn writing_value(&self) -> bool {
        let Some(s) = self.alts.first() else { return false };
        let n = s.frames.len();
        match s.frames.last() {
            // Opening an object or array is structure, not content (the
            // model may "want" a code fence or preamble there instead).
            Some(Frame::Value(node)) => {
                !matches!(**node, Node::Object { .. } | Node::FreeObject { .. } | Node::Array { .. })
            }
            Some(Frame::Num { .. } | Frame::Lit { .. }) => true,
            // A string is a value unless it is a free-form object's key.
            Some(Frame::Str { .. }) => !matches!(n.checked_sub(2).and_then(|i| s.frames.get(i)), Some(Frame::Obj { ph: ObjPh::KeyStr, .. })),
            _ => false,
        }
    }

    /// True when the matcher is right after an object key (expecting `:`),
    /// where a single multi-byte token like `:0` or `:true` can emit both
    /// the colon and the value.
    pub fn before_colon(&self) -> bool {
        let Some(s) = self.alts.first() else { return false };
        match s.frames.last() {
            Some(Frame::Obj { kind, ph: ObjPh::AfterKey }) => match kind {
                ObjKind::Schema { node, chosen, .. } => {
                    !matches!(*schema_props(node)[*chosen].node, Node::Object { .. } | Node::FreeObject { .. } | Node::Array { .. })
                }
                ObjKind::Free { values } => {
                    !matches!(**values, Node::Object { .. } | Node::FreeObject { .. } | Node::Array { .. })
                }
            },
            _ => false,
        }
    }

    /// True when about to start a value (optional whitespace before the
    /// first value byte is formatting, not content).
    pub fn waiting_for_value_start(&self) -> bool {
        self.alts.first().is_some_and(|s| matches!(s.frames.last(), Some(Frame::Value(_))))
    }

    /// True when every alternative is inside an active string or number
    /// frame (the only states where non-structural bytes cannot open a new
    /// key or long enum literal).
    pub fn in_leaf_continuation(&self) -> bool {
        !self.alts.is_empty()
            && self.alts.iter().all(|s| matches!(s.frames.last(), Some(Frame::Str { .. } | Frame::Num { .. })))
    }
}
