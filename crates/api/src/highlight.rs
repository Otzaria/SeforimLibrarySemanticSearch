//! Which clause of a result's line is nearest the query, as a span the host marks. The clause
//! rules are ported from otzaria_search_engine `rust/src/semantic_highlight.rs` (7.6.2).

use crate::error::{Error, Result};
use lru::LruCache;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// A line of this many words or fewer is shown whole already: nothing to point at.
const SHORT_LINE_WORDS: usize = 12;
/// A part shorter than this is merged with its neighbour.
const MIN_CLAUSE_WORDS: usize = 4;
/// A part longer than this is cut into overlapping windows.
const MAX_CLAUSE_WORDS: usize = 20;
const WINDOW_WORDS: usize = 14;
const WINDOW_STEP: usize = 10;
/// How far past a clause's edge a word of the query still joins its span.
const EDGE_WORDS: usize = 3;
/// Clauses embedded per line, and per call. Three, not six: as accurate on the labelled set,
/// with 30% fewer clauses to embed (docs/HIGHLIGHT_RESEARCH.md).
const MAX_CLAUSES_PER_LINE: usize = 3;
const MAX_CLAUSES_PER_CALL: usize = 48;
const CACHE_ENTRIES: usize = 1024;
/// A clause sharing at least this many of the query's words, and more than any other clause
/// of its line, is marked without the model.
const DECISIVE_WORDS: usize = 2;

/// No span when the best clause's cosine with the query is under this. Calibrated 2026-12-20
/// on 175 labelled Hebrew items (`tests/data/highlight_calibration.jsonl`, Daas-P256 int8):
/// lines with no fitting clause peaked at 0.37 and correctly marked ones bottomed at 0.53;
/// this is the middle of that gap.
pub const HIGHLIGHT_MIN_SCORE: f32 = 0.45;
/// No span when the best clause is not ahead of the runner-up by at least this cosine. Zero,
/// from the same calibration: every positive margin tried only dropped correct marks, as
/// near-ties are mostly two clauses that both answer.
pub const HIGHLIGHT_MIN_MARGIN: f32 = 0.0;

/// Characters a clause ends after.
const ENDS_AFTER: [char; 7] = ['.', ':', ';', '?', '!', '׃', ','];

/// The texts of result lines to point into, and the query they were found by.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightRequest {
    /// The query's words widen a span and choose which clauses to embed.
    pub query: String,
    /// The vector to compare clauses with; `None` embeds `query`, as search did (cached).
    #[serde(skip)]
    pub(crate) query_vector: Option<Vec<f32>>,
    /// The lines as the host shows them.
    pub texts: Vec<String>,
}

impl HighlightRequest {
    /// Highlights of `texts` for `query`.
    pub fn new(query: impl Into<String>, texts: Vec<String>) -> Self {
        Self {
            query: query.into(),
            query_vector: None,
            texts,
        }
    }
}

/// The span of a text to mark, `start..end` in UTF-16 code units (Dart's string indices).
/// It never splits a letter from its marks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Highlight {
    /// The span's first code unit.
    pub start: usize,
    /// The code unit after its last.
    pub end: usize,
    /// The clause's cosine with the query; `None` when the query's words alone chose it.
    pub score: Option<f32>,
}

/// Computed highlights by model, query and text.
pub(crate) struct Cache(Mutex<LruCache<[u8; 32], Option<Highlight>>>);

impl Default for Cache {
    fn default() -> Self {
        Self(Mutex::new(LruCache::new(
            NonZeroUsize::new(CACHE_ENTRIES).expect("non-zero"),
        )))
    }
}

impl Cache {
    fn get(&self, key: &[u8; 32]) -> Option<Option<Highlight>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .copied()
    }

    fn put(&self, key: [u8; 32], highlight: Option<Highlight>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .put(key, highlight);
    }
}

fn cache_key(model: &str, request: &HighlightRequest, text: &str) -> [u8; 32] {
    let mut hash = Sha256::new();
    for part in [model, &request.query, text] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    if let Some(vector) = &request.query_vector {
        for x in vector {
            hash.update(x.to_le_bytes());
        }
    }
    hash.finalize().into()
}

/// What [`crate::Engine::highlights_now`] settles without the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuickHighlights {
    /// One entry per text: what `highlights` returns for it, unless it is in `pending`.
    pub highlights: Vec<Option<Highlight>>,
    /// The texts, by index, whose clause only the model can choose.
    pub pending: Vec<usize>,
}

/// A line as far as the cache, its length and its words take it.
enum Settled {
    Known(Option<Highlight>),
    /// For the model: the line's clauses and how many query words each shares.
    Model {
        key: [u8; 32],
        clauses: Vec<(Range<usize>, Range<usize>)>,
        shared: Vec<usize>,
    },
}

fn settle(
    request: &HighlightRequest,
    model: &str,
    cache: &Cache,
    wanted: &HashSet<String>,
    text: &str,
) -> Settled {
    let key = cache_key(model, request, text);
    if let Some(known) = cache.get(&key) {
        return Settled::Known(known);
    }
    let clauses = clauses_in_parts(text);
    let shared: Vec<usize> = clauses
        .iter()
        .map(|(clause, _)| shared_words(&text[clause.clone()], wanted))
        .collect();
    let known = match decisive(&shared) {
        _ if clauses.is_empty() => None,
        Some(best) => Some(mark(text, clauses[best].clone(), None, wanted)),
        None => {
            return Settled::Model {
                key,
                clauses,
                shared,
            }
        }
    };
    cache.put(key, known);
    Settled::Known(known)
}

fn query_words(request: &HighlightRequest) -> Result<HashSet<String>> {
    if request.query.trim().is_empty() && request.query_vector.is_none() {
        return Err(Error::Invalid(
            "a highlight needs a query or a query vector".into(),
        ));
    }
    Ok(tokens(&request.query).into_iter().collect())
}

/// The lines settled without the model, at once; the rest pending.
pub(crate) fn highlights_now(
    request: &HighlightRequest,
    model: &str,
    cache: &Cache,
) -> Result<QuickHighlights> {
    let wanted = query_words(request)?;
    let mut quick = QuickHighlights {
        highlights: vec![None; request.texts.len()],
        pending: Vec::new(),
    };
    for (index, text) in request.texts.iter().enumerate() {
        match settle(request, model, cache, &wanted, text) {
            Settled::Known(known) => quick.highlights[index] = known,
            Settled::Model { .. } => quick.pending.push(index),
        }
    }
    Ok(quick)
}

/// One entry per text, in order. `query_vector` runs only if a line needs the model, and
/// `embed` at most once, with every clause to embed.
pub(crate) fn highlights(
    request: &HighlightRequest,
    model: &str,
    cache: &Cache,
    query_vector: impl FnOnce() -> Result<Vec<f32>>,
    embed: impl FnOnce(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Option<Highlight>>> {
    struct Line {
        text: usize,
        key: [u8; 32],
        clauses: Vec<(Range<usize>, Range<usize>)>,
        chosen: Vec<usize>,
    }
    let wanted = query_words(request)?;
    let mut out = vec![None; request.texts.len()];
    let mut lines = Vec::new();
    let mut inputs: Vec<&str> = Vec::new();
    for (index, text) in request.texts.iter().enumerate() {
        let (key, clauses, shared) = match settle(request, model, cache, &wanted, text) {
            Settled::Known(known) => {
                out[index] = known;
                continue;
            }
            Settled::Model {
                key,
                clauses,
                shared,
            } => (key, clauses, shared),
        };
        let chosen = preselect(&shared, MAX_CLAUSES_PER_LINE);
        // All of a line's clauses or none: what fewer would answer is remembered as its answer.
        if inputs.len() + chosen.len() > MAX_CLAUSES_PER_CALL {
            continue;
        }
        inputs.extend(chosen.iter().map(|&c| &text[clauses[c].0.clone()]));
        lines.push(Line {
            text: index,
            key,
            clauses,
            chosen,
        });
    }
    if lines.is_empty() {
        return Ok(out);
    }
    let query = match &request.query_vector {
        Some(vector) => vector.clone(),
        None => query_vector()?,
    };
    let vectors = embed(&inputs)?;
    if let Some(vector) = vectors.iter().find(|v| v.len() != query.len()) {
        return Err(Error::Invalid(format!(
            "the query vector has {} dimensions and the model's have {}",
            query.len(),
            vector.len()
        )));
    }
    let mut vectors = vectors.iter();
    for line in lines {
        let text = &request.texts[line.text];
        let scores: Vec<f32> = vectors
            .by_ref()
            .take(line.chosen.len())
            .map(|vector| cosine(&query, vector))
            .collect();
        let highlight = clear_best(&scores).map(|(best, score)| {
            mark(
                text,
                line.clauses[line.chosen[best]].clone(),
                Some(score),
                &wanted,
            )
        });
        cache.put(line.key, highlight);
        out[line.text] = highlight;
    }
    Ok(out)
}

/// The span of `clause`, widened to the query's words around it, in UTF-16 units.
fn mark(
    text: &str,
    (clause, part): (Range<usize>, Range<usize>),
    score: Option<f32>,
    wanted: &HashSet<String>,
) -> Highlight {
    let span = widen_to_query_words(text, clause, part, |word| {
        tokens(word).iter().any(|t| wanted.contains(t))
    });
    let span = whole_clusters(text, span);
    Highlight {
        start: utf16_len(&text[..span.start]),
        end: utf16_len(&text[..span.end]),
        score,
    }
}

/// How many different words of the query `clause` holds, however often it repeats one.
fn shared_words(clause: &str, wanted: &HashSet<String>) -> usize {
    let words: HashSet<String> = tokens(clause).into_iter().collect();
    words.intersection(wanted).count()
}

/// The clause that shares [`DECISIVE_WORDS`] or more of the query's words, `shared[i]` for
/// clause `i`, and more than every other clause does.
fn decisive(shared: &[usize]) -> Option<usize> {
    let best = (0..shared.len()).max_by_key(|&i| (shared[i], std::cmp::Reverse(i)))?;
    let alone = shared
        .iter()
        .enumerate()
        .all(|(i, &n)| i == best || n < shared[best]);
    (shared[best] >= DECISIVE_WORDS && alone).then_some(best)
}

/// The best position and its score, unless it is under [`HIGHLIGHT_MIN_SCORE`] or within
/// [`HIGHLIGHT_MIN_MARGIN`] of the runner-up.
fn clear_best(scores: &[f32]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    let mut second = f32::NEG_INFINITY;
    for (index, &score) in scores.iter().enumerate() {
        match best {
            Some((_, top)) if score <= top => second = second.max(score),
            _ => {
                if let Some((_, top)) = best {
                    second = top;
                }
                best = Some((index, score));
            }
        }
    }
    best.filter(|&(_, top)| top >= HIGHLIGHT_MIN_SCORE && top - second >= HIGHLIGHT_MIN_MARGIN)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        aa += f64::from(*x) * f64::from(*x);
        bb += f64::from(*y) * f64::from(*y);
    }
    let norm = (aa * bb).sqrt();
    if norm > 0.0 {
        (dot / norm) as f32
    } else {
        0.0
    }
}

/// Where window `window` of a line is, `start..end` in UTF-16 code units of `text`: the part
/// of a long line a hit's [`window`](crate::SearchHit::window) was found in, cut as the
/// recipe cuts the line it embeds, for the host to show instead of the whole line. `text` is
/// the line as shown, without tags: points and accents are not counted, as the recipe drops
/// them. `None` for a line that is one window, shown whole, and for a window it does not have.
pub fn window_span(text: &str, window: u8) -> Option<Range<usize>> {
    let chars = seforim_text::window_chars(text, window)?;
    let utf16 = |chars: usize| text.chars().take(chars).map(char::len_utf16).sum();
    Some(utf16(chars.start)..utf16(chars.end))
}

fn utf16_len(text: &str) -> usize {
    text.chars().map(char::len_utf16).sum()
}

/// A Hebrew point or accent, or a general combining mark: never the first char of a span.
fn is_mark(c: char) -> bool {
    matches!(c, '\u{0591}'..='\u{05C7}' | '\u{0300}'..='\u{036F}')
        && !matches!(c, '\u{05BE}' | '\u{05C0}' | '\u{05C3}' | '\u{05C6}')
}

/// `span` grown so that it neither starts nor ends between a letter and its marks.
fn whole_clusters(text: &str, span: Range<usize>) -> Range<usize> {
    let mut start = span.start;
    while start > 0 && text[start..].chars().next().is_some_and(is_mark) {
        start -= text[..start].chars().next_back().map_or(0, char::len_utf8);
    }
    let mut end = span.end;
    while let Some(c) = text[end..].chars().next().filter(|&c| is_mark(c)) {
        end += c.len_utf8();
    }
    start..end
}

/// The words a query and a clause are compared by: letters and digits without points,
/// accents or quote marks, split at anything else (a maqaf joins two words).
fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || is_mark(c) || "'\"׳״".contains(c)))
        .map(|word| {
            word.chars()
                .filter(|&c| c.is_alphanumeric() && !is_mark(c))
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// The byte ranges of `text`'s words within `range`: whitespace-separated runs holding a letter
/// or a digit, so that a lone punctuation mark is not a word.
fn words(text: &str, range: Range<usize>) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = None;
    let slice = &text[range.clone()];
    for (offset, c) in slice.char_indices() {
        let at = range.start + offset;
        match (c.is_whitespace(), start) {
            (true, Some(begin)) => {
                out.push(begin..at);
                start = None;
            }
            (false, None) => start = Some(at),
            _ => {}
        }
    }
    if let Some(begin) = start {
        out.push(begin..range.end);
    }
    out.retain(|word| text[word.clone()].chars().any(char::is_alphanumeric));
    out
}

/// `text` cut at its punctuation: after `. : ; ? ! ׃ ,`, before `(`, after `)` and after a dash.
fn raw_parts(text: &str) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut previous: Option<char> = None;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let next = chars.peek().map(|&(_, c)| c);
        let cut = match c {
            '(' => Some(at),
            ')' | '–' | '—' => Some(at + c.len_utf8()),
            // A hyphen inside a word joins it; only a free-standing one separates.
            '-' if previous.is_none_or(char::is_whitespace)
                || next.is_none_or(char::is_whitespace) =>
            {
                Some(at + c.len_utf8())
            }
            c if ENDS_AFTER.contains(&c) => Some(at + c.len_utf8()),
            _ => None,
        };
        if let Some(cut) = cut {
            if cut > start {
                parts.push(start..cut);
            }
            start = cut;
        }
        previous = Some(c);
    }
    if start < text.len() {
        parts.push(start..text.len());
    }
    parts
}

/// Byte ranges, first word to last, of `text`'s clauses, each with the part it was cut from (a
/// window of a long part is cut by count, not at punctuation); empty for a line of at most
/// twelve words or of a single clause, where there is nothing to point at.
fn clauses_in_parts(text: &str) -> Vec<(Range<usize>, Range<usize>)> {
    if words(text, 0..text.len()).len() <= SHORT_LINE_WORDS {
        return Vec::new();
    }
    let mut merged: Vec<(Range<usize>, usize)> = Vec::new();
    for part in raw_parts(text) {
        let count = words(text, part.clone()).len();
        match merged.last_mut() {
            Some((last, last_count)) if *last_count < MIN_CLAUSE_WORDS => {
                last.end = part.end;
                *last_count += count;
            }
            _ => merged.push((part, count)),
        }
    }
    if merged.len() > 1 && merged.last().is_some_and(|(_, n)| *n < MIN_CLAUSE_WORDS) {
        let (last, _) = merged.pop().expect("checked above");
        merged.last_mut().expect("checked above").0.end = last.end;
    }

    let mut out = Vec::new();
    for (part, _) in merged {
        let part_words = words(text, part);
        if part_words.is_empty() {
            continue;
        }
        let whole = part_words[0].start..part_words[part_words.len() - 1].end;
        if part_words.len() <= MAX_CLAUSE_WORDS {
            out.push((whole.clone(), whole));
            continue;
        }
        let mut first = 0;
        loop {
            let last = (first + WINDOW_WORDS).min(part_words.len()) - 1;
            out.push((part_words[first].start..part_words[last].end, whole.clone()));
            if last + 1 >= part_words.len() {
                break;
            }
            first += WINDOW_STEP;
        }
    }
    if out.len() < 2 {
        return Vec::new();
    }
    out
}

/// `span` widened, inside `part`, through the nearest [`EDGE_WORDS`] words on each side up to
/// the farthest that `is_query_word` accepts: a window cut by count may end just before one.
fn widen_to_query_words(
    text: &str,
    span: Range<usize>,
    part: Range<usize>,
    is_query_word: impl Fn(&str) -> bool,
) -> Range<usize> {
    let after = words(text, span.end..part.end.max(span.end));
    let end = after
        .iter()
        .take(EDGE_WORDS)
        .rposition(|word| is_query_word(&text[word.clone()]))
        .map_or(span.end, |index| after[index].end);
    let before = words(text, part.start.min(span.start)..span.start);
    let start = before
        .iter()
        .rev()
        .take(EDGE_WORDS)
        .rposition(|word| is_query_word(&text[word.clone()]))
        .map_or(span.start, |index| before[before.len() - 1 - index].start);
    start..end
}

/// The indices of at most `cap` clauses worth embedding, in order: the first clause always, and
/// those that share the most of the query's words, `shared[i]` for clause `i`, the earlier on
/// a tie.
fn preselect(shared: &[usize], cap: usize) -> Vec<usize> {
    if cap == 0 || shared.is_empty() {
        return Vec::new();
    }
    let mut rest: Vec<(usize, usize)> = shared.iter().copied().enumerate().skip(1).collect();
    rest.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut chosen: Vec<usize> = std::iter::once(0)
        .chain(rest.into_iter().map(|(index, _)| index))
        .take(cap)
        .collect();
    chosen.sort_unstable();
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn clauses(text: &str) -> Vec<&str> {
        clauses_in_parts(text)
            .into_iter()
            .map(|(clause, _)| &text[clause])
            .collect()
    }

    #[test]
    fn a_window_span_is_the_text_the_recipe_embeds_for_that_window() {
        let words: Vec<String> = (1..=400).map(|n| format!("מילה{n}")).collect();
        let line = format!("  {}", words.join(" "));
        let utf16: Vec<u16> = line.encode_utf16().collect();
        let mut windows = Vec::new();
        seforim_text::for_each_window([line.as_bytes()], [], |w| windows.push((w.window, w.text)))
            .unwrap();
        assert!(windows.len() > 3, "{}", windows.len());
        for (window, text) in &windows {
            let span = window_span(&line, *window).unwrap();
            assert_eq!(
                String::from_utf16(&utf16[span]).unwrap().trim(),
                text,
                "{window}"
            );
        }
        let last = windows.last().unwrap().0;
        assert_eq!(window_span(&line, last + 1), None);
        // Pointed, the same words: the points are not counted.
        let pointed = line.replace('מ', "מְ").replace('ל', "לָ");
        let units: Vec<u16> = pointed.encode_utf16().collect();
        for (window, text) in &windows {
            let span = window_span(&pointed, *window).unwrap();
            let shown = String::from_utf16(&units[span]).unwrap();
            assert_eq!(shown.replace(['\u{05B0}', '\u{05B8}'], "").trim(), text);
        }
        assert_eq!(window_span(&words[..20].join(" "), 0), None, "one window");
    }

    #[test]
    fn a_short_line_has_no_clauses() {
        assert!(clauses("אחת שתים שלש, ארבע חמש שש שבע. שמונה תשע עשר אחת עשרה").is_empty());
        assert!(clauses("").is_empty());
        let words: Vec<String> = (1..=16).map(|n| format!("מילה{n}")).collect();
        assert!(clauses(&words.join(" ")).is_empty(), "one clause");
    }

    #[test]
    fn a_line_is_cut_after_hebrew_punctuation_and_at_parentheses_and_dashes() {
        let text =
            "אמר רבי יוחנן הלכה כרבי מאיר׃ ואמר רבי אלעזר בן עזריה בשמו (כדאיתא בברכות דף ב) \
                    ועוד אמרו חכמים זכרונם לברכה – שכל המקיים מצוה זו כראוי; ומה טעם בדבר?";
        assert_eq!(
            clauses(text),
            [
                "אמר רבי יוחנן הלכה כרבי מאיר׃",
                "ואמר רבי אלעזר בן עזריה בשמו",
                "(כדאיתא בברכות דף ב)",
                "ועוד אמרו חכמים זכרונם לברכה",
                "שכל המקיים מצוה זו כראוי; ומה טעם בדבר?",
            ]
        );
    }

    #[test]
    fn short_parts_merge_forward_and_the_last_backward() {
        let text = "אמר, רבי יוחנן הלכה כרבי מאיר בכל מקום, ואמר רבי אלעזר כן הוא. סוף דבר.";
        assert_eq!(
            clauses(text),
            [
                "אמר, רבי יוחנן הלכה כרבי מאיר בכל מקום,",
                "ואמר רבי אלעזר כן הוא. סוף דבר.",
            ]
        );
    }

    #[test]
    fn a_hyphen_inside_a_word_does_not_cut() {
        let text = "בן-אדם הולך בדרך הישר והטוב, ושומר את כל המצוות - ואין עוד מלבדו כלל ועיקר";
        assert_eq!(
            clauses(text),
            [
                "בן-אדם הולך בדרך הישר והטוב,",
                "ושומר את כל המצוות",
                "ואין עוד מלבדו כלל ועיקר",
            ]
        );
    }

    #[test]
    fn a_long_part_becomes_overlapping_windows_widened_to_query_words() {
        let words: Vec<String> = (1..=27).map(|n| format!("מילה{n}")).collect();
        let text = words.join(" ");
        assert_eq!(
            clauses(&text),
            [
                words[0..14].join(" "),
                words[10..24].join(" "),
                words[20..27].join(" "),
            ]
        );
        let found = clauses_in_parts(&text);
        let (first, part) = found[0].clone();
        let widened = |wanted: &[&str]| {
            let span = widen_to_query_words(&text, first.clone(), part.clone(), |word| {
                wanted.contains(&word)
            });
            text[span].to_string()
        };
        assert_eq!(widened(&["מילה16"]), words[0..16].join(" "));
        assert_eq!(widened(&["מילה15", "מילה17"]), words[0..17].join(" "));
        assert_eq!(widened(&["מילה18"]), words[0..14].join(" "), "too far");
        let (second, _) = found[1].clone();
        let back = widen_to_query_words(&text, second, part, |word| word == "מילה9");
        assert_eq!(&text[back], words[8..24].join(" "));
    }

    #[test]
    fn preselection_keeps_the_first_clause_and_the_best_overlaps_in_order() {
        let shared = [0, 2, 0, 1, 0, 3, 0];
        assert_eq!(preselect(&shared, 3), [0, 1, 5]);
        assert_eq!(preselect(&shared, 6), [0, 1, 2, 3, 4, 5]);
        assert_eq!(preselect(&shared[..2], 3), [0, 1]);
    }

    #[test]
    fn words_alone_decide_only_two_or_more_and_unrivalled() {
        assert_eq!(decisive(&[0, 2, 1]), Some(1));
        assert_eq!(decisive(&[3, 0, 3]), None, "a tie");
        assert_eq!(decisive(&[0, 1, 0]), None, "one word");
        assert_eq!(decisive(&[]), None);
    }

    #[test]
    fn words_compare_without_points_accents_or_quotes() {
        assert_eq!(
            tokens("וְהָאָ֗רֶץ עַל־פְּנֵ֣י ר\"ת (תְה֑וֹם) Abc"),
            ["והארץ", "על", "פני", "רת", "תהום", "abc"]
        );
    }

    #[test]
    fn a_clause_wins_when_nearest_and_over_the_floor() {
        assert_eq!(clear_best(&[0.3, 0.5, 0.4]), Some((1, 0.5)));
        assert_eq!(
            clear_best(&[0.5, 0.6, 0.6]),
            Some((1, 0.6)),
            "a tie: the first"
        );
        assert_eq!(clear_best(&[0.4, -0.2]), None, "under the floor");
        assert_eq!(clear_best(&[]), None);
    }

    /// Niqqud, cantillation, a maqaf, parentheses, a dash, and a letter outside the BMP first,
    /// so UTF-16 units, chars and bytes all differ.
    const POINTED: &str = "𐤀 בְּרֵאשִׁ֖ית בָּרָ֣א אֱלֹקִ֑ים אֵ֥ת הַשָּׁמַ֖יִם וְאֵ֥ת הָאָֽרֶץ׃ \
        וְהָאָ֗רֶץ הָיְתָ֥ה תֹ֙הוּ֙ וָבֹ֔הוּ (וְחֹ֖שֶׁךְ עַל־פְּנֵ֣י תְה֑וֹם) – \
        וְר֣וּחַ אֱלֹקִ֔ים מְרַחֶ֖פֶת עַל־פְּנֵ֥י הַמָּֽיִם׃";
    const SECOND: &str = "וְהָאָ֗רֶץ הָיְתָ֥ה תֹ֙הוּ֙ וָבֹ֔הוּ";

    /// Clauses holding `marker` point along the query; the rest are orthogonal to it.
    fn towards(marker: &str, texts: &[&str]) -> Vec<Vec<f32>> {
        texts
            .iter()
            .map(|t| {
                if t.contains(marker) {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                }
            })
            .collect()
    }

    fn request(query: &str, texts: &[&str]) -> HighlightRequest {
        HighlightRequest {
            query_vector: Some(vec![1.0, 0.0]),
            ..HighlightRequest::new(query, texts.iter().map(|t| t.to_string()).collect())
        }
    }

    #[test]
    fn offsets_are_utf16_and_keep_letters_with_their_marks() {
        assert_eq!(
            clauses(POINTED),
            [
                "𐤀 בְּרֵאשִׁ֖ית בָּרָ֣א אֱלֹקִ֑ים אֵ֥ת הַשָּׁמַ֖יִם וְאֵ֥ת הָאָֽרֶץ׃",
                SECOND,
                "(וְחֹ֖שֶׁךְ עַל־פְּנֵ֣י תְה֑וֹם) – וְר֣וּחַ אֱלֹקִ֔ים מְרַחֶ֖פֶת עַל־פְּנֵ֥י הַמָּֽיִם׃",
            ]
        );
        let found = highlights(
            &request("שמים", &[POINTED]),
            "m",
            &Cache::default(),
            || unreachable!(),
            |texts| Ok(towards("הָיְתָ֥ה", texts)),
        )
        .unwrap();
        let span = found[0].unwrap();
        let units: Vec<u16> = POINTED.encode_utf16().collect();
        assert_eq!(
            String::from_utf16(&units[span.start..span.end]).unwrap(),
            SECOND
        );
        let at = POINTED.find(SECOND).unwrap();
        assert_eq!(span.start, POINTED[..at].encode_utf16().count());
        assert_ne!(span.start, POINTED[..at].chars().count());
        assert_eq!(span.score, Some(1.0));

        let comma = "אבג,\u{05B0}דה";
        let after = comma.find('\u{05B0}').unwrap();
        assert_eq!(
            &comma[whole_clusters(comma, after..comma.len())],
            ",\u{05B0}דה"
        );
        let word = "בְּ";
        assert_eq!(whole_clusters(word, 0.."ב".len()), 0..word.len());
    }

    #[test]
    fn one_batch_for_every_line_and_none_for_what_is_remembered() {
        let words: Vec<String> = (1..=27).map(|n| format!("מילה{n}")).collect();
        let long = words.join(" ");
        let texts = [POINTED, "שורה קצרה", long.as_str()];
        let cache = Cache::default();
        let calls = Cell::new(0);
        let run = |marker: &str| {
            highlights(
                &request("מילה15", &texts),
                "m",
                &cache,
                || unreachable!("the request carries its vector"),
                |inputs| {
                    calls.set(calls.get() + 1);
                    assert_eq!(inputs.len(), 3 + 3, "every clause of both long lines");
                    Ok(towards(marker, inputs))
                },
            )
            .unwrap()
        };
        let found = run("מילה17");
        assert_eq!(calls.get(), 1);
        assert_eq!(
            found[0], None,
            "no clause of the first line points the query's way"
        );
        assert_eq!(found[1], None, "a short line");
        let span = found[2].unwrap();
        let units: Vec<u16> = long.encode_utf16().collect();
        assert_eq!(
            String::from_utf16(&units[span.start..span.end]).unwrap(),
            words[10..24].join(" ")
        );
        assert_eq!(run("unused"), found);
        assert_eq!(calls.get(), 1, "remembered");

        let other_model = highlights(
            &request("מילה15", &texts),
            "another model",
            &cache,
            || unreachable!(),
            |inputs| {
                calls.set(calls.get() + 1);
                Ok(towards("מילה17", inputs))
            },
        );
        assert_eq!((other_model.unwrap(), calls.get()), (found, 2));
    }

    #[test]
    fn words_settle_a_line_at_once_and_leave_the_rest_to_the_model() {
        let words: Vec<String> = (1..=27).map(|n| format!("מילה{n}")).collect();
        let long = words.join(" ");
        let texts = [POINTED, "שורה קצרה", long.as_str()];
        let cache = Cache::default();
        let query = request("מילה15 מילה16", &texts);
        let quick = highlights_now(&query, "m", &cache).unwrap();
        assert_eq!(quick.pending, [0]);
        assert_eq!(quick.highlights[1], None, "a short line");
        let span = quick.highlights[2].expect("two query words in one window only");
        assert_eq!(span.score, None);
        let units: Vec<u16> = long.encode_utf16().collect();
        assert_eq!(
            String::from_utf16(&units[span.start..span.end]).unwrap(),
            words[10..24].join(" ")
        );
        let found = highlights(
            &query,
            "m",
            &cache,
            || unreachable!(),
            |inputs| {
                assert_eq!(inputs.len(), 3, "the pending line's clauses only");
                Ok(towards("הָיְתָ֥ה", inputs))
            },
        )
        .unwrap();
        assert_eq!(found[2], quick.highlights[2]);
        assert_eq!(found[0].unwrap().score, Some(1.0));
        let again = highlights_now(&query, "m", &cache).unwrap();
        assert_eq!((again.highlights, again.pending), (found, vec![]));
    }

    /// One query word said twice is one word: too few to choose a clause without the model.
    #[test]
    fn a_repeated_query_word_does_not_decide_alone() {
        let words: Vec<String> = (1..=27).map(|n| format!("מילה{n}")).collect();
        let text = words.join(" ").replace("מילה4", "מילה3");
        let query = request("מילה3 אחרת", &[text.as_str()]);
        let quick = highlights_now(&query, "m", &Cache::default()).unwrap();
        assert_eq!((quick.highlights, quick.pending), (vec![None], vec![0]));
    }

    /// A line the call's budget cannot hold whole is left for the next call, not answered,
    /// and remembered, by some of its clauses.
    #[test]
    fn a_line_past_the_budget_is_not_judged_by_fewer_clauses() {
        let line = |clauses: usize, tag: &str| -> String {
            (0..clauses)
                .map(|c| (0..7).map(|w| format!("{tag}{c}{w} ")).collect::<String>() + ". ")
                .collect()
        };
        // 14 lines of three clauses and two of two leave room for two clauses.
        let mut texts: Vec<String> = (0..14).map(|n| line(3, &format!("שורה{n}א"))).collect();
        texts.push(line(2, "זוג"));
        texts.push(line(2, "צמד"));
        texts.push(line(3, "אחרון"));
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let cache = Cache::default();
        let run = |texts: &[&str], expected: usize| {
            highlights(
                &request("אין", texts),
                "m",
                &cache,
                || unreachable!(),
                |inputs| {
                    assert_eq!(inputs.len(), expected);
                    Ok(towards("אחרון2", inputs))
                },
            )
            .unwrap()
        };
        assert_eq!(run(&texts, 46)[16], None);
        assert_eq!(run(&texts[16..], 3)[0].unwrap().score, Some(1.0));
    }

    #[test]
    fn a_query_vector_is_embedded_only_when_a_line_needs_it() {
        let cache = Cache::default();
        let embedded = Cell::new(false);
        let short = HighlightRequest::new("שבת", vec!["שורה קצרה".into()]);
        let found = highlights(
            &short,
            "m",
            &cache,
            || {
                embedded.set(true);
                Ok(vec![1.0, 0.0])
            },
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!((found, embedded.get()), (vec![None], false));
        let bad = HighlightRequest {
            query_vector: Some(vec![1.0, 0.0, 0.0]),
            ..HighlightRequest::new("", vec![POINTED.into()])
        };
        let mismatch = highlights(
            &bad,
            "m",
            &cache,
            || unreachable!(),
            |t| Ok(towards("x", t)),
        );
        assert!(matches!(mismatch, Err(Error::Invalid(_))));
        let nothing = HighlightRequest::new(" ", vec![POINTED.into()]);
        assert!(highlights(&nothing, "m", &cache, || unreachable!(), |_| unreachable!()).is_err());
    }

    /// The labelled set the thresholds were calibrated on (docs/HIGHLIGHT_RESEARCH.md §4),
    /// recomputed with the real model; run as `tests/real_model.rs` says, with `--lib`.
    #[test]
    #[ignore = "needs the real model and set; see tests/real_model.rs"]
    fn calibration_on_labelled_hebrew() {
        #[derive(Deserialize)]
        struct Item {
            query: String,
            text: String,
            clauses: usize,
            /// The clauses that answer the query; `None` when none does.
            label: Option<Vec<usize>>,
        }
        let (Ok(vectors), Ok(model)) = (
            std::env::var("SEFORIM_REAL_VECTORS"),
            std::env::var("SEFORIM_REAL_MODEL"),
        ) else {
            eprintln!("skipped: SEFORIM_REAL_VECTORS and SEFORIM_REAL_MODEL are not set");
            return;
        };
        let engine =
            crate::Engine::open_with_model(crate::OpenRequest::new(&vectors), model.as_ref())
                .unwrap();
        let never = crate::CancellationToken::new();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/highlight_calibration.jsonl"
        );
        let first_max = |values: &[f32]| {
            (0..values.len()).fold(0, |best, i| if values[i] > values[best] { i } else { best })
        };
        // The query session serves highlights until theirs loads; both are held to it.
        for loaded in [false, true] {
            let (mut labelled, mut nearest, mut marked, mut overlap, mut first) = (0, 0, 0, 0, 0);
            let (mut unlabelled, mut abstained) = (0, 0);
            for line in std::fs::read_to_string(path).unwrap().lines() {
                let item: Item = serde_json::from_str(line).unwrap();
                let clauses = clauses_in_parts(&item.text);
                assert_eq!(
                    clauses.len(),
                    item.clauses,
                    "clause rules changed: relabel {line}"
                );
                let texts: Vec<&str> = clauses.iter().map(|(c, _)| &item.text[c.clone()]).collect();
                let query = engine
                    .embed(&[&item.query], false, &never)
                    .unwrap()
                    .remove(0);
                let vectors = engine.highlight_vectors(&texts, loaded).unwrap();
                let wanted: HashSet<String> = tokens(&item.query).into_iter().collect();
                let shared: Vec<usize> = texts.iter().map(|t| shared_words(t, &wanted)).collect();
                let chosen = preselect(&shared, MAX_CLAUSES_PER_LINE);
                let scores: Vec<f32> = chosen
                    .iter()
                    .map(|&c| cosine(&query, &vectors[c]))
                    .collect();
                let decision =
                    decisive(&shared).or_else(|| clear_best(&scores).map(|(best, _)| chosen[best]));
                if loaded {
                    let found = engine
                        .highlights(
                            &HighlightRequest::new(&item.query, vec![item.text.clone()]),
                            &never,
                        )
                        .unwrap();
                    assert_eq!(found[0].is_some(), decision.is_some(), "{line}");
                }
                let shared: Vec<f32> = shared.iter().map(|&n| n as f32).collect();
                match item.label {
                    Some(answers) => {
                        labelled += 1;
                        nearest += usize::from(answers.contains(&chosen[first_max(&scores)]));
                        marked += usize::from(decision.is_some_and(|c| answers.contains(&c)));
                        overlap += usize::from(answers.contains(&first_max(&shared)));
                        first += usize::from(answers.contains(&0));
                    }
                    None => {
                        unlabelled += 1;
                        abstained += usize::from(decision.is_none());
                    }
                }
            }
            let share = |n: usize, of: usize| n as f64 / of as f64;
            println!(
                "{} {labelled} labelled: nearest {:.3}, marked {:.3}, most shared words {:.3}, \
                 first clause {:.3}; {unlabelled} with no answer: abstained {:.3}; joint {:.3}",
                if loaded {
                    "highlight session:"
                } else {
                    "query session:"
                },
                share(nearest, labelled),
                share(marked, labelled),
                share(overlap, labelled),
                share(first, labelled),
                share(abstained, unlabelled),
                share(marked + abstained, labelled + unlabelled)
            );
            assert!(nearest > overlap && overlap > first);
            assert!(share(marked, labelled) >= share(nearest, labelled) - 0.02);
            assert!(share(abstained, unlabelled) >= 0.9);
        }
    }
}
