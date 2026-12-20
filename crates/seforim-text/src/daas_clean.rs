//! Ported verbatim from otzaria-semantic-search `src/semantic/daas_clean.rs` (05693cf):
//! normalization version 4, the cleaning the Daas model was trained with.

use unicode_normalization::UnicodeNormalization;

pub(super) fn clean(text: &str) -> String {
    let mut no_tags = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        no_tags.push_str(&rest[..i]);
        // `+` in <[^>]+> means <> itself is NOT a match. A following '<' is
        // allowed in the class, so <<x> and <><x> follow Python's greedy search.
        match rest[i + 1..].find('>') {
            Some(j) if j > 0 => {
                no_tags.push(' ');
                rest = &rest[i + j + 2..];
            }
            None => {
                // No later '<' can begin a match either: each would need a
                // closing '>' in this same suffix. Copy it once instead of
                // searching it again for every unmatched '<' (quadratic).
                no_tags.push_str(&rest[i..]);
                rest = "";
                break;
            }
            _ => {
                no_tags.push('<');
                rest = &rest[i + 1..];
            }
        }
    }
    no_tags.push_str(rest);
    let mut out = String::with_capacity(no_tags.len());
    let mut whitespace = false;
    for c in no_tags.nfkc() {
        if ('\u{0591}'..='\u{05c7}').contains(&c) {
            continue;
        }
        if c.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&c) {
            whitespace = !out.is_empty();
            continue;
        }
        if whitespace {
            out.push(' ');
            whitespace = false;
        }
        out.push(match c {
            '״' => '"',
            '׳' => '\'',
            _ => c,
        });
    }
    out
}
