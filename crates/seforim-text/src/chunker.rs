//! The Daas recipe's windows (chunking version 3, embedding text version 3, normalization
//! version 4): what the published vectors were embedded from. The window geometry and the
//! three helpers below are ported verbatim from otzaria-semantic-search
//! `src/semantic/chunker.rs` (05693cf); `windows` is that file's `windows_of` / `anchored_text`
//! / `build_context_text`, specialised to this one recipe (no other versions, prefixes or notes).

use crate::daas_clean::clean;
use crate::normalize::is_attached_mark;

const MIN_EMBEDDABLE: usize = 5;
const MIN_MEANINGFUL: usize = 20;
const CONTEXT_LINES: usize = 2;
const CAP: usize = 512;
const WINDOW: usize = 512;
const OVERLAP: usize = 128;
const MAX_WINDOWS: usize = 255;

/// One line as the recipe sees it: its normalized text and its section.
pub struct Line<'a> {
    pub text: &'a str,
    pub section: u32,
}

/// The windows `lines[i]` embeds as: `(window ordinal, exact text given to the model)`.
/// Ordinals can skip: a later window that cleans to nothing, or repeats an earlier one, is
/// dropped and keeps its number unused, as in the published plans.
pub fn windows(lines: &[Line<'_>], i: usize) -> Vec<(u8, String)> {
    let Some(first) = anchored_text(lines, i) else {
        return Vec::new();
    };
    let text = lines[i].text.trim();
    let n = text.chars().count();
    let mut out = vec![(0u8, first)];
    if n < MIN_MEANINGFUL || n <= CAP {
        return out;
    }
    let chars: Vec<char> = text.chars().collect();
    for (ordinal, (start, end)) in complete_window_spans(&chars, CAP, WINDOW, OVERLAP, MAX_WINDOWS)
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let piece: String = chars[start..end].iter().collect();
        let normalized = clean(&piece);
        if normalized.trim().is_empty() || out.iter().any(|(_, t)| *t == normalized) {
            continue;
        }
        out.push((ordinal as u8, normalized));
    }
    out
}

/// Where window `window` of a line is, in characters of `text`: the span [`windows`] cuts it
/// from, counted past the points and accents normalization drops, so `text` may be the line
/// as shown. `None` for a line that is one window, and for a window it does not have.
pub fn window_chars(text: &str, window: u8) -> Option<std::ops::Range<usize>> {
    let kept: Vec<(usize, char)> = text
        .chars()
        .enumerate()
        .filter(|&(_, c)| !is_attached_mark(c))
        .collect();
    let first = kept.iter().position(|(_, c)| !c.is_whitespace())?;
    let last = kept.iter().rposition(|(_, c)| !c.is_whitespace())?;
    let kept = &kept[first..=last];
    let chars: Vec<char> = kept.iter().map(|&(_, c)| c).collect();
    if chars.len() < MIN_MEANINGFUL || chars.len() <= CAP {
        return None;
    }
    let (start, end) = *complete_window_spans(&chars, CAP, WINDOW, OVERLAP, MAX_WINDOWS)
        .get(usize::from(window))?;
    let end = kept
        .get(end)
        .map_or_else(|| text.trim_end().chars().count(), |&(at, _)| at);
    Some(kept[start].0..end)
}

/// A line too short to stand alone: its first window takes its neighbours' context.
pub(crate) fn borrows_context(text: &str) -> bool {
    let n = text.trim().chars().count();
    (MIN_EMBEDDABLE..MIN_MEANINGFUL).contains(&n)
}

fn anchored_text(lines: &[Line<'_>], i: usize) -> Option<String> {
    let text = lines[i].text;
    let char_count = text.trim().chars().count();
    if char_count < MIN_EMBEDDABLE {
        return None;
    }
    let embedding_text = if char_count < MIN_MEANINGFUL {
        context_text(lines, i)
    } else {
        text.to_owned()
    };
    let chars: Vec<char> = embedding_text.trim().chars().collect();
    let truncated: String = chars[..word_prefix_end(&chars, CAP)].iter().collect();
    let normalized = clean(&truncated);
    if normalized.trim().is_empty() {
        return None;
    }
    Some(normalized)
}

fn context_text(lines: &[Line<'_>], index: usize) -> String {
    let section = lines[index].section;
    let mut start = index;
    for _ in 0..CONTEXT_LINES {
        if start == 0 || lines[start - 1].section != section {
            break;
        }
        start -= 1;
    }
    let mut end = index;
    for _ in 0..CONTEXT_LINES {
        if end + 1 >= lines.len() || lines[end + 1].section != section {
            break;
        }
        end += 1;
    }
    let context: Vec<&str> = lines[start..=end].iter().map(|l| l.text).collect();
    balanced_context_text(&context, index - start, CAP)
}

fn balanced_context_text(lines: &[&str], anchor: usize, cap: usize) -> String {
    let center = lines[anchor].trim();
    let center_len = center.chars().count();
    if center_len >= cap {
        let chars: Vec<char> = center.chars().collect();
        return chars[..word_prefix_end(&chars, cap)].iter().collect();
    }
    let before: Vec<char> = lines[..anchor].join(" ").trim().chars().collect();
    let after: Vec<char> = lines[anchor + 1..].join(" ").trim().chars().collect();
    let remaining = cap - center_len;
    let preceding = |budget: usize| -> String {
        if budget <= 1 || before.is_empty() {
            return String::new();
        }
        let mut start = before.len().saturating_sub(budget - 1);
        if start > 0 && !before[start - 1].is_whitespace() {
            if let Some(space) = (start..before.len()).find(|&i| before[i].is_whitespace()) {
                start = space + 1;
            }
        }
        before[start..]
            .iter()
            .collect::<String>()
            .trim()
            .to_string()
    };
    let following = |budget: usize| -> String {
        if budget <= 1 || after.is_empty() {
            return String::new();
        }
        after[..word_prefix_end(&after, budget - 1)]
            .iter()
            .collect::<String>()
            .trim()
            .to_string()
    };
    let cost = |text: &str| text.chars().count() + usize::from(!text.is_empty());
    let mut left = preceding(remaining / 2);
    let mut right = following(remaining - cost(&left));
    left = preceding(remaining - cost(&right));
    right = following(remaining - cost(&left));
    [left.as_str(), center, right.as_str()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// End a prefix at whitespace when a word fits. An individual word longer than
/// the cap must still be split to guarantee progress and bound every model input.
fn word_prefix_end(chars: &[char], cap: usize) -> usize {
    if chars.len() <= cap {
        return chars.len();
    }
    if cap == 0 {
        return 0;
    }
    if chars[cap].is_whitespace() || chars[cap - 1].is_whitespace() {
        return cap;
    }
    (1..cap)
        .rev()
        .find(|&at| chars[at].is_whitespace())
        .unwrap_or(cap)
}

/// Version 3's sequential, gap-free windows. Their configured bound is checked
/// by `validate_book_coverage` before an authoritative build is accepted.
fn complete_window_spans(
    chars: &[char],
    first: usize,
    length: usize,
    overlap: usize,
    max_windows: usize,
) -> Vec<(usize, usize)> {
    let initial = complete_spans_with_overlap(chars, first, length, overlap, max_windows);
    if initial.last().is_some_and(|(_, end)| *end >= chars.len()) || max_windows <= 1 {
        return initial;
    }
    let first_end = word_prefix_end(chars, first);
    let capacity = first_end.saturating_add(length.saturating_mul(max_windows - 1));
    if chars.len() > capacity {
        return initial;
    }
    // Spend overlap only when the whole line still fits. The first attempt preserves
    // the measured overlap; very long lines reduce it instead of dropping their tail.
    let reduced = overlap.min((capacity - chars.len()) / (max_windows - 1));
    let adapted = complete_spans_with_overlap(chars, first, length, reduced, max_windows);
    if adapted.last().is_some_and(|(_, end)| *end >= chars.len()) {
        return adapted;
    }
    // Word-boundary snapping can consume the remaining slack. Keep a boundary when
    // possible, but spend the available cap when necessary to fit the remaining text.
    let mut out = vec![(0, first_end)];
    while let Some(&(_, start)) = out.last() {
        if start >= chars.len() || out.len() >= max_windows {
            break;
        }
        let remaining = max_windows - out.len();
        let minimum_end = chars
            .len()
            .saturating_sub(length.saturating_mul(remaining - 1));
        let natural_end = start + word_prefix_end(&chars[start..], length);
        let end = if natural_end >= minimum_end && natural_end > start {
            natural_end
        } else {
            start.saturating_add(length).min(chars.len())
        };
        out.push((start, end));
    }
    out
}

fn complete_spans_with_overlap(
    chars: &[char],
    first: usize,
    length: usize,
    overlap: usize,
    max_windows: usize,
) -> Vec<(usize, usize)> {
    let mut out = vec![(0, word_prefix_end(chars, first))];
    while let Some(&(previous_start, previous_end)) = out.last() {
        if previous_end >= chars.len() || out.len() >= max_windows {
            break;
        }
        let mut start = previous_end.saturating_sub(overlap).max(previous_start + 1);
        if start > 0 && !chars[start - 1].is_whitespace() {
            if let Some(space) = (start..previous_end).find(|&at| chars[at].is_whitespace()) {
                start = space + 1;
            }
        }
        // A very long word following a short prefix must move beyond the previous
        // endpoint even when its nearest whitespace lies in the overlap itself.
        let mut end = start + word_prefix_end(&chars[start..], length);
        if end <= previous_end {
            start = previous_end;
            end = start + word_prefix_end(&chars[start..], length);
        }
        if end <= previous_end {
            break;
        }
        out.push((start, end));
    }
    out
}
