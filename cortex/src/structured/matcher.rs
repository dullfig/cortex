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
/// Upper bound on alternative stacks kept at once.
pub const MAX_ALTERNATIVES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Esc {
    None,
    Backslash,
    Hex(u8),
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
    Str { max: Option<usize>, count: usize, esc: Esc },
    Lit { cands: Vec<Arc<[u8]>>, pos: usize },
    Num { integer: bool, st: NumSt, len: u16 },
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
fn take_ws(mut s: Stack, out: &mut Vec<Stack>) {
    if s.ws < MAX_WS_RUN {
        s.ws += 1;
        out.push(s);
    }
}

fn step(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    let ws = is_ws(b);
    let Some(top) = s.frames.last().cloned() else {
        // Document complete: only trailing whitespace.
        if ws {
            take_ws(s, out);
        }
        return;
    };
    match top {
        Frame::Value(node) => {
            if ws {
                return take_ws(s, out);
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
                s.frames.push(Frame::Str { max: None, count: 0, esc: Esc::None });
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
                s.frames.push(Frame::Str { max: *max_len, count: 0, esc: Esc::None });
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
    let Frame::Str { max, count, esc } = top_mut(&mut s) else { unreachable!() };
    let room = |count: usize| max.is_none_or(|m| count < m);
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
            _ => {
                // Count characters, not bytes: UTF-8 continuation bytes are free.
                if b & 0xC0 != 0x80 {
                    if !room(*count) {
                        return;
                    }
                    *count += 1;
                }
            }
        },
        Esc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => *esc = Esc::None,
            b'u' => *esc = Esc::Hex(4),
            _ => return,
        },
        Esc::Hex(n) => {
            if !b.is_ascii_hexdigit() {
                return;
            }
            *esc = if n == 1 { Esc::None } else { Esc::Hex(n - 1) };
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
    s.frames.push(Frame::Num { integer, st: NumSt::Start, len: 0 });
    num_feed(s, b, out);
}

fn num_feed(mut s: Stack, b: u8, out: &mut Vec<Stack>) {
    let Some(Frame::Num { integer, st, len }) = s.frames.last().cloned() else { unreachable!() };
    if st.is_final() {
        // The number may end; the byte goes to the parent.
        step(child_done(s.clone()), b, out);
    }
    if let Some(n) = st.next(b, integer) {
        // Never enter a state that cannot be finished within the bound.
        if len + 1 + n.to_final() <= MAX_NUMBER_LEN {
            s.ws = 0;
            *top_mut(&mut s) = Frame::Num { integer, st: n, len: len + 1 };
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
        ObjPh::Start | ObjPh::AfterComma | ObjPh::AfterValue | ObjPh::AfterKey if ws => take_ws(s, out),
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
                        s.frames.push(Frame::Str { max: None, count: 0, esc: Esc::None });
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
        ArrPh::Start | ArrPh::AfterComma | ArrPh::AfterItem if ws => take_ws(s, out),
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
