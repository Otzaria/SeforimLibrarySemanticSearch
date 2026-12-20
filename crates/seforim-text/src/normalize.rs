//! Ported verbatim from otzaria_search_engine `rust/src/hebrew_query.rs` (7.6.2): the subset
//! `normalize_text_for_indexing` reaches (line text version 4). Nothing else of the lexical engine.

/// ניקוד וטעמים *הצמודים לאות* — U+0591–U+05C7 ללא המפרידים שבטווח:
/// מקף (U+05BE), פסק (U+05C0), סוף-פסוק (U+05C3) ונו"ן הפוכה (U+05C6).
/// המפרידים הם פיסוק גלוי לעין ולכן נשמרים בטקסט התצוגה ושוברים טוקנים.
#[inline]
pub(crate) fn is_attached_mark(c: char) -> bool {
    matches!(c, '\u{0591}'..='\u{05C7}')
        && !matches!(c, '\u{05BE}' | '\u{05C0}' | '\u{05C3}' | '\u{05C6}')
}

/// Combining marks כלליים (U+0300–U+036F) — בקורפוס: נקודה עילית (U+0307)
/// וחברותיה בתעתיק ערבית-יהודית (`כלת̇ום`, `מצ̇ארע`). מטופלים כמו סימן צמוד
/// עברי: ממשיכי-מילה שמוסרים מטרם השדה הרגיל ונשמרים בשדה המנוקד. בכוונה
/// *לא* קטגוריית `Mark` המלאה של Unicode — היא כוללת את הטווח העברי שכבר
/// מטופל עם החרגות-מפרידים, וכתבים אחרים עם דקויות משלהם.
#[inline]
pub(crate) fn is_general_combining_mark(c: char) -> bool {
    matches!(c, '\u{0300}'..='\u{036F}')
}

/// כל סימן ממשיך-מילה: סימן עברי צמוד, combining mark כללי, או varika
/// (U+FB1E — Presentation Form צמוד שמקופל ל-`""`; בלי ההכללה כאן הוא היה
/// שובר מילה בקלט לא-מנורמל למרות שהקיפול פשוט בולע אותו).
#[inline]
pub(crate) fn is_word_mark(c: char) -> bool {
    is_attached_mark(c) || is_general_combining_mark(c) || c == '\u{FB1E}'
}

/// תווים בלתי-נראים (bidi controls, zero-width, BOM) — הסט שמסלול ה-PDF
/// מוחק מאז ומתמיד ([`normalize_pdf_text_for_indexing`]). בטוקנייזר הם
/// שקופים (נבלעים, לא שוברים) וב-`sanitize_query` נמחקים — עקבי עם
/// התנהגות ה-PDF שמדביקה אותם.
#[inline]
pub(crate) fn is_invisible_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{FEFF}'
    )
}

/// Combining grapheme joiner: invisible, and dropped from vocalized terms and queries.
pub(crate) const CGJ: char = '\u{034F}';

/// הפירוק הקנוני (NFKD) של Hebrew Presentation Forms — U+FB1D–U+FB4F.
/// גופנים רבים חסרים את הגליפים האלה (יִ הוצגה כ"?") ומילון הטרמים לעולם
/// אינו מכיל אותם, ולכן גם התצוגה וגם הטוקנים מפרקים אותם לאות + סימן.
/// מחזיר `None` לתו רגיל. U+FB29 (סימן פלוס חלופי) נשאר כמות שהוא.
pub(crate) fn fold_presentation_form(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{FB1D}' => "\u{05D9}\u{05B4}",
        '\u{FB1E}' => "", // varika — סימן צמוד ללא פירוק, מושמט
        '\u{FB1F}' => "\u{05F2}\u{05B7}",
        '\u{FB20}' => "\u{05E2}",
        '\u{FB21}' => "\u{05D0}",
        '\u{FB22}' => "\u{05D3}",
        '\u{FB23}' => "\u{05D4}",
        '\u{FB24}' => "\u{05DB}",
        '\u{FB25}' => "\u{05DC}",
        '\u{FB26}' => "\u{05DD}",
        '\u{FB27}' => "\u{05E8}",
        '\u{FB28}' => "\u{05EA}",
        '\u{FB2A}' => "\u{05E9}\u{05C1}",
        '\u{FB2B}' => "\u{05E9}\u{05C2}",
        '\u{FB2C}' => "\u{05E9}\u{05BC}\u{05C1}",
        '\u{FB2D}' => "\u{05E9}\u{05BC}\u{05C2}",
        '\u{FB2E}' => "\u{05D0}\u{05B7}",
        '\u{FB2F}' => "\u{05D0}\u{05B8}",
        '\u{FB30}' => "\u{05D0}\u{05BC}",
        '\u{FB31}' => "\u{05D1}\u{05BC}",
        '\u{FB32}' => "\u{05D2}\u{05BC}",
        '\u{FB33}' => "\u{05D3}\u{05BC}",
        '\u{FB34}' => "\u{05D4}\u{05BC}",
        '\u{FB35}' => "\u{05D5}\u{05BC}",
        '\u{FB36}' => "\u{05D6}\u{05BC}",
        '\u{FB38}' => "\u{05D8}\u{05BC}",
        '\u{FB39}' => "\u{05D9}\u{05BC}",
        '\u{FB3A}' => "\u{05DA}\u{05BC}",
        '\u{FB3B}' => "\u{05DB}\u{05BC}",
        '\u{FB3C}' => "\u{05DC}\u{05BC}",
        '\u{FB3E}' => "\u{05DE}\u{05BC}",
        '\u{FB40}' => "\u{05E0}\u{05BC}",
        '\u{FB41}' => "\u{05E1}\u{05BC}",
        '\u{FB43}' => "\u{05E3}\u{05BC}",
        '\u{FB44}' => "\u{05E4}\u{05BC}",
        '\u{FB46}' => "\u{05E6}\u{05BC}",
        '\u{FB47}' => "\u{05E7}\u{05BC}",
        '\u{FB48}' => "\u{05E8}\u{05BC}",
        '\u{FB49}' => "\u{05E9}\u{05BC}",
        '\u{FB4A}' => "\u{05EA}\u{05BC}",
        '\u{FB4B}' => "\u{05D5}\u{05B9}",
        '\u{FB4C}' => "\u{05D1}\u{05BF}",
        '\u{FB4D}' => "\u{05DB}\u{05BF}",
        '\u{FB4E}' => "\u{05E4}\u{05BF}",
        '\u{FB4F}' => "\u{05D0}\u{05DC}",
        _ => return None,
    })
}

/// שמות תגי HTML שהדפדפן מציג כהפרדה ויזואלית — מעבר שורה או גבול בלוק.
/// באינדוקס הם הופכים לרווח, אחרת `המורים<br>כי` נטמע כטוקן אחד: מילים
/// מוצגות דבוקות בתוצאות, וחיפוש של כל אחת מהן מחטיא (Otzaria/otzaria#949).
/// תגי inline (`<b>`, `<span>`…) נשארים מחיקה נטו — `מי<b>לה` היא מילה אחת.
pub(crate) const BREAKING_TAG_NAMES: &[&str] = &[
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "caption",
    "center",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
];

/// sup/sub: their content is read as its own word, so their tags separate words
/// ([`tag_breaks_word`]) — otherwise `תורה<sup>30</sup>` would index as `תורה30`.
pub(crate) const SCRIPT_TAG_NAMES: &[&str] = &["sub", "sup"];

/// The tag's name and whether it closes, for a body (the text between `<` and `>`) of
/// an optional `/` and an ASCII alphanumeric name of at most 10 characters.
fn tag_name(body: &str) -> Option<(bool, &str)> {
    let (closing, name) = match body.strip_prefix('/') {
        Some(name) => (true, name),
        None => (false, body),
    };
    let len = name.bytes().take_while(u8::is_ascii_alphanumeric).count();
    (1..=10).contains(&len).then(|| (closing, &name[..len]))
}

fn is_listed(names: &[&str], name: &str) -> bool {
    names.iter().any(|listed| listed.eq_ignore_ascii_case(name))
}

fn is_hebrew_letter(c: char) -> bool {
    matches!(c, '\u{05D0}'..='\u{05EA}')
}

/// A Hebrew letter, or a presentation form that folds to one letter and its marks.
fn is_script_letter(c: char) -> bool {
    match fold_presentation_form(c) {
        Some(folded) => {
            let mut folded = folded.chars();
            folded.next().is_some_and(is_hebrew_letter) && folded.all(is_attached_mark)
        }
        None => is_hebrew_letter(c),
    }
}

/// Whether the tag `source[lt..=gt]` separates words: block tags and sup/sub do, except
/// a sup/sub around one letter inside a word (a hanging letter, `מְ<sup>נַ</sup>שֶּׁה`).
pub(crate) fn tag_breaks_word(source: &str, lt: usize, gt: usize) -> bool {
    let Some((closing, name)) = tag_name(&source[lt + 1..gt]) else {
        return false;
    };
    if is_listed(BREAKING_TAG_NAMES, name) {
        return true;
    }
    if !is_listed(SCRIPT_TAG_NAMES, name) {
        return false;
    }
    let open = if closing {
        script_open_before(source, lt)
    } else {
        Some((lt, gt))
    };
    !open.is_some_and(|(lt, gt)| is_word_internal_script(source, lt, gt))
}

/// The tag that ends right before the lone letter (and its marks) preceding `lt`.
fn script_open_before(source: &str, lt: usize) -> Option<(usize, usize)> {
    let mut before = trim_script_context_end(&source[..lt]).chars();
    before.next_back().filter(|&c| is_script_letter(c))?;
    let gt = trim_script_formatting_end(before.as_str())
        .len()
        .checked_sub(1)?;
    if source.as_bytes()[gt] != b'>' {
        return None;
    }
    let lt = source[..gt].rfind('<')?;
    (!source[lt + 1..gt].contains('>')).then_some((lt, gt))
}

fn is_inline_tag(body: &str) -> bool {
    !tag_name(body).is_some_and(|(_, name)| {
        is_listed(BREAKING_TAG_NAMES, name) || is_listed(SCRIPT_TAG_NAMES, name)
    })
}

/// Zero-width characters which neither text field keeps in a term. They must not
/// change the classification of a neighbouring tag before the tokenizer drops them.
fn is_script_invisible(c: char) -> bool {
    is_invisible_char(c) || c == CGJ || c == '\u{FB1E}'
}

/// Walk the original source without allocating or changing its UTF-16 offsets.
/// Formatting and invisible characters can alternate, so trim them together.
fn trim_script_formatting_start(mut source: &str) -> &str {
    loop {
        source = source.trim_start_matches(is_script_invisible);
        let Some(body) = source.strip_prefix('<') else {
            break;
        };
        let Some(gt) = body.find('>') else { break };
        if !is_inline_tag(&body[..gt]) {
            break;
        }
        source = &body[gt + 1..];
    }
    source
}

fn trim_script_formatting_end(mut source: &str) -> &str {
    loop {
        source = source.trim_end_matches(is_script_invisible);
        let Some(body) = source.strip_suffix('>') else {
            break;
        };
        let Some(lt) = body.rfind('<') else { break };
        if body[lt + 1..].contains('>') || !is_inline_tag(&body[lt + 1..]) {
            break;
        }
        source = &body[..lt];
    }
    source
}

fn trim_script_context_end(mut source: &str) -> &str {
    loop {
        let trimmed = trim_script_formatting_end(source).trim_end_matches(is_word_mark);
        if trimmed.len() == source.len() {
            return source;
        }
        source = trimmed;
    }
}

fn trim_script_context_start(mut source: &str) -> &str {
    loop {
        let trimmed = trim_script_formatting_start(source).trim_start_matches(is_word_mark);
        if trimmed.len() == source.len() {
            return source;
        }
        source = trimmed;
    }
}

/// The word `footnote-marker` in a tag's attributes, as inline_notes.rs finds the marker.
fn marks_footnote(attributes: &str) -> bool {
    let lower = attributes.to_ascii_lowercase();
    let word = |b: Option<&u8>| b.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
    lower.match_indices("footnote-marker").any(|(i, found)| {
        !word(lower.as_bytes()[..i].last()) && !word(lower.as_bytes().get(i + found.len()))
    })
}

/// Whether the open tag `source[lt..=gt]` wraps one letter (with marks) between letters.
pub(crate) fn is_word_internal_script(source: &str, lt: usize, gt: usize) -> bool {
    let Some((false, name)) = tag_name(&source[lt + 1..gt]) else {
        return false;
    };
    if marks_footnote(&source[lt + 1..gt]) {
        return false;
    }
    if !trim_script_context_end(&source[..lt])
        .chars()
        .next_back()
        .is_some_and(is_script_letter)
    {
        return false;
    }
    let mut content = trim_script_formatting_start(&source[gt + 1..]).chars();
    if !content.next().is_some_and(is_script_letter) {
        return false;
    }
    let rest = trim_script_context_start(content.as_str());
    let Some(close) = rest.strip_prefix('<') else {
        return false;
    };
    let Some(close_gt) = close.find('>') else {
        return false;
    };
    matches!(tag_name(&close[..close_gt]), Some((true, closing)) if closing.eq_ignore_ascii_case(name))
        && trim_script_context_start(&close[close_gt + 1..])
            .chars()
            .next()
            .is_some_and(is_script_letter)
}

/// The whitespace entities [`strip_html_for_indexing`] turns into a space.
const SPACE_ENTITIES: [&[u8]; 4] = [b"&nbsp;", b"&thinsp;", b"&ensp;", b"&emsp;"];

fn space_entity_len(at: &[u8]) -> Option<usize> {
    SPACE_ENTITIES
        .iter()
        .find(|entity| at.starts_with(entity))
        .map(|entity| entity.len())
}

/// Feeds `f` [`strip_html_for_indexing`]'s output piece by piece, without building it.
fn for_each_html_stripped_piece(text: &str, mut f: impl FnMut(&str)) {
    for_each_html_stripped_piece_at(text, |_, piece| f(piece));
}

/// The same stream, with the original byte range each piece came from. Display-only
/// annotations use these ranges; tokenization still consumes the unchanged pieces.
pub(crate) fn for_each_html_stripped_piece_at(
    text: &str,
    mut f: impl FnMut(std::ops::Range<usize>, &str),
) {
    if !text.contains(['<', '&']) {
        f(0..text.len(), text);
        return;
    }
    let bytes = text.as_bytes();
    let mut copied = 0;
    let mut i = 0;
    // A failed suffix search stays failed at every later position. Remember it
    // so unterminated markup does not rescan a potentially 16 MiB source row
    // for every '<' or '&'. Keep emitting each piece with its original range.
    let mut tag_end_possible = true;
    let mut entity_end_possible = true;
    while i < bytes.len() {
        let (replacement, next) = match bytes[i] {
            b'<' => match tag_end_possible.then(|| text[i + 1..].find('>')).flatten() {
                Some(close) => {
                    let breaking = tag_breaks_word(text, i, i + 1 + close);
                    (if breaking { " " } else { "" }, i + close + 2)
                }
                None => {
                    tag_end_possible = false;
                    ("<", i + 1)
                }
            },
            b'&' => match space_entity_len(&bytes[i..]) {
                Some(len) => (" ", i + len),
                None => {
                    // A space entity inside the span is one character, and its `;` is gone.
                    let mut j = i + 1;
                    let mut semi = None;
                    while entity_end_possible && j < bytes.len() {
                        match bytes[j] {
                            b';' => {
                                semi = Some(j);
                                break;
                            }
                            b'&' => j += space_entity_len(&bytes[j..]).unwrap_or(1),
                            _ => j += 1,
                        }
                    }
                    if semi.is_none() {
                        entity_end_possible = false;
                    }
                    match semi {
                        Some(semi) if semi > i + 1 => ("", semi + 1),
                        _ => ("&", i + 1),
                    }
                }
            },
            _ => {
                i += 1;
                continue;
            }
        };
        if copied < i {
            f(copied..i, &text[copied..i]);
        }
        if !replacement.is_empty() {
            f(i..next, replacement);
        }
        i = next;
        copied = next;
    }
    if copied < bytes.len() {
        f(copied..bytes.len(), &text[copied..]);
    }
}

/// Whitespace runs collapsed to one space, none leading or trailing.
struct Collapsed {
    out: String,
    pending_space: bool,
}

impl Collapsed {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            out: String::with_capacity(capacity),
            pending_space: false,
        }
    }
    #[inline]
    fn push(&mut self, c: char) {
        if c.is_whitespace() {
            if !self.out.is_empty() {
                self.pending_space = true;
            }
        } else {
            if self.pending_space {
                self.out.push(' ');
                self.pending_space = false;
            }
            self.out.push(c);
        }
    }
    /// [`Self::push`] of each char of `run`, a run [`plain_run_len`] vouched for.
    #[inline]
    fn push_plain(&mut self, run: &str) {
        if self.pending_space {
            self.out.push(' ');
            self.pending_space = false;
        }
        self.out.push_str(run);
    }
}

/// Bytes at the start of `bytes` that every normalization copies unchanged: printable
/// ASCII and the Hebrew block from U+05C8 on (letters, geresh, gershayim) — no whitespace,
/// attached mark, presentation form or invisible among them.
#[inline]
fn plain_run_len(bytes: &[u8]) -> usize {
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            0x21..=0x7E => i += 1,
            0xD7 if matches!(bytes.get(i + 1), Some(0x88..=0xBF)) => i += 2,
            _ => break,
        }
    }
    i
}

/// Calls `run` with the runs [`plain_run_len`] finds in `piece`, and `other` with every
/// other char.
#[inline]
fn for_each_run(piece: &str, mut run: impl FnMut(&str), mut other: impl FnMut(char)) {
    let bytes = piece.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let len = plain_run_len(&bytes[i..]);
        if len > 0 {
            run(&piece[i..i + len]);
            i += len;
            continue;
        }
        let c = piece[i..].chars().next().expect("on a char boundary");
        other(c);
        i += c.len_utf8();
    }
}

/// Feeds `f` `c` with its presentation form decomposed.
#[inline]
fn for_each_folded(c: char, mut f: impl FnMut(char)) {
    match fold_presentation_form(c) {
        Some(folded) => folded.chars().for_each(f),
        None => f(c),
    }
}

/// HTML strip → fold presentation forms → strip attached marks (`strip_marks`) → collapse
/// whitespace, in one pass. `drop` filters characters before folding (the PDF path drops
/// invisibles).
fn normalize_one_pass(input: &str, strip_marks: bool, drop: impl Fn(char) -> bool) -> String {
    let out = std::cell::RefCell::new(Collapsed::with_capacity(input.len()));
    for_each_html_stripped_piece(input, |piece| {
        for_each_run(
            piece,
            |run| out.borrow_mut().push_plain(run),
            |c| {
                if drop(c) {
                    return;
                }
                for_each_folded(c, |c| {
                    if !(strip_marks && is_attached_mark(c)) {
                        out.borrow_mut().push(c);
                    }
                });
            },
        );
    });
    out.into_inner().out
}

/// Full ingestion normalisation for text-book lines: strip HTML, decompose
/// presentation forms, strip attached nikud/cantillation, collapse whitespace.
/// Punctuation is intentionally preserved — it is shown in search results.
pub fn normalize_text_for_indexing(input: &str) -> String {
    normalize_one_pass(input, true, |_| false)
}
