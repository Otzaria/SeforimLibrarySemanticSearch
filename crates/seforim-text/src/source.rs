//! A book's lines exactly as the app's indexing path reads them (line text version 4), from
//! the rows and notes the host decoded out of `seforim.db`: `line_note` bodies put back in
//! their lines, `data:` payloads removed, rows joined with `\n`, then split on `\n`. Ported
//! from otzaria_search_engine `rust/src/line_source.rs` (7.6.2): `read_book_for_indexing_buffered`,
//! `next_book_note`, `prepare_row` and `strip_data_uris_for_index`; reading and decoding stay
//! with the host.

use crate::inline_notes::{rehydrate_row, BookNote, BookNotes};
use std::borrow::Cow;

const MIN_DATA_URI_PAYLOAD: usize = 64;
const BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

#[derive(Debug)]
pub struct Error(pub String);

/// One `line_note` row of the book, as the host decoded it.
pub struct Note {
    /// `line.lineIndex` of the note's line.
    pub line_index: i64,
    /// `line_note.charPos`, `None` when it is NULL.
    pub char_pos: Option<i64>,
    /// `line_note.hasMarker`.
    pub has_marker: bool,
    /// `line_note.body`, zstd-decoded when stored as a frame.
    pub body: Vec<u8>,
}

/// The lines of one book as the recipe needs them: each line of the book's `\n`-split text,
/// mapped through the caller's function (the normalization), whether its raw text opens a
/// heading, and the row it came from. Only the mapped text is kept.
pub(crate) struct BookLines {
    pub lines: Vec<String>,
    pub heading: Vec<bool>,
    /// For each line, the 0-based position of its row in `(lineIndex, id)` order.
    pub row_of_line: Vec<u32>,
    /// FNV-1a of the book's joined text, as the old index's `textHash` (never 0).
    pub text_hash: u64,
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The text's FNV-1a whole, and without its first [`BOM`]-length bytes: plugin
/// `indexing_buffers.rs` `TextBuffer` in fingerprint mode.
struct TextHash {
    whole: u64,
    past_bom: u64,
    len: usize,
}

impl TextHash {
    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.whole = (self.whole ^ u64::from(b)).wrapping_mul(FNV_PRIME);
            if self.len >= BOM.len() {
                self.past_bom = (self.past_bom ^ u64::from(b)).wrapping_mul(FNV_PRIME);
            }
            self.len += 1;
        }
    }
}

/// The book's lines, read row by row, or `None` when it has no rows or its text is empty
/// (the app then indexes nothing for it).
pub(crate) fn book_lines<R: AsRef<[u8]>>(
    rows: impl IntoIterator<Item = R>,
    notes: impl IntoIterator<Item = Note>,
    map: impl Fn(&str) -> String,
) -> Result<Option<BookLines>, Error> {
    let mut book_notes: Vec<(i64, BookNote)> = Vec::new();
    for Note {
        line_index,
        char_pos,
        has_marker,
        body,
    } in notes
    {
        if book_notes
            .last()
            .is_some_and(|(last, _)| *last > line_index)
        {
            return Err(Error(format!(
                "notes out of lineIndex order at line {line_index}"
            )));
        }
        let body = String::from_utf8(body)
            .map_err(|_| Error(format!("line {line_index}: note is not UTF-8")))?;
        book_notes.push((
            line_index,
            BookNote {
                char_pos: char_pos.unwrap_or(-1),
                has_marker,
                body,
            },
        ));
    }
    let has_notes = !book_notes.is_empty();
    let mut notes = book_notes.into_iter().peekable();

    let mut out = BookLines {
        lines: Vec::new(),
        heading: Vec::new(),
        row_of_line: Vec::new(),
        text_hash: 0,
    };
    let mut hash = TextHash {
        whole: FNV_OFFSET,
        past_bom: FNV_OFFSET,
        len: 0,
    };
    // The first line is mapped last: a BOM at the start of the book is dropped only when
    // some later row turns out to hold `data:` (the app then decodes the book as one string).
    let mut first_line: Option<String> = None;
    let mut first_row_bom = false;
    let mut has_data_uri = false;
    let mut text_line = 0i64;
    let mut row_index = 0usize;
    for row in rows {
        let mut bytes: Cow<'_, [u8]> = Cow::Borrowed(row.as_ref());
        if has_notes {
            let raw = String::from_utf8_lossy(&bytes).into_owned();
            let row_text = if row_index == 0 {
                raw.strip_prefix('\u{FEFF}').unwrap_or(&raw)
            } else {
                &raw
            };
            let next_line = text_line + 1 + row_text.matches('\n').count() as i64;
            let mut row_notes = BookNotes::new();
            while notes.peek().is_some_and(|(line, _)| *line < next_line) {
                let (line, note) = notes.next().expect("peeked");
                if line >= text_line {
                    row_notes.entry(line).or_default().push(note);
                }
            }
            let rehydrated = rehydrate_row(row_text, text_line, &row_notes);
            text_line = next_line;
            let replaced = match rehydrated {
                Some(r) => Some(r.into_bytes()),
                None if row_text.len() != raw.len() => Some(row_text.as_bytes().to_vec()),
                None => None,
            };
            if let Some(r) = replaced {
                bytes = Cow::Owned(r);
            }
        }
        if contains_data_scheme(&bytes) {
            has_data_uri = true;
        }
        first_row_bom |= row_index == 0 && bytes.starts_with(BOM);
        let prepared = prepare_row(&bytes);
        if row_index > 0 {
            hash.feed(b"\n");
        }
        hash.feed(prepared.as_bytes());
        for line in prepared.split('\n') {
            if first_line.is_none() && out.lines.is_empty() {
                first_line = Some(line.to_owned());
                out.lines.push(String::new());
            } else {
                out.lines.push(map(line));
            }
            out.heading.push(line.starts_with("<h"));
            out.row_of_line.push(row_index as u32);
        }
        row_index += 1;
    }
    if row_index == 0 {
        return Ok(None);
    }
    let mut first = first_line.expect("a row gives a line");
    let skip_bom = first_row_bom && has_data_uri;
    if skip_bom {
        first.drain(..BOM.len());
    }
    out.text_hash = if skip_bom { hash.past_bom } else { hash.whole }.max(1);
    if out.lines.len() == 1 && first.is_empty() {
        return Ok(None);
    }
    out.heading[0] = first.starts_with("<h");
    out.lines[0] = map(&first);
    Ok(Some(out))
}

/// The row as the indexing path hands it to the line splitter: UTF-8 decoded lossily and
/// embedded `data:` URIs removed.
fn prepare_row(bytes: &[u8]) -> String {
    strip_data_uris_for_index(&String::from_utf8_lossy(bytes))
}

fn contains_data_scheme(bytes: &[u8]) -> bool {
    bytes.windows(5).any(|w| w == b"data:")
}

fn is_data_uri_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'+' | b'/' | b';' | b',' | b'=' | b'.' | b'-')
}

/// Every `data:` followed by at least [`MIN_DATA_URI_PAYLOAD`] payload characters is removed
/// with its payload (the app's `IndexingRepository.stripDataUrisForIndex`).
fn strip_data_uris_for_index(text: &str) -> String {
    const SCHEME: &str = "data:";
    let bytes = text.as_bytes();
    let Some(mut match_start) = text.find(SCHEME) else {
        return text.to_string();
    };
    let mut out = String::new();
    let mut copied_up_to = 0;
    loop {
        let mut end = match_start + SCHEME.len();
        while end < bytes.len() && is_data_uri_byte(bytes[end]) {
            end += 1;
        }
        if end - match_start - SCHEME.len() >= MIN_DATA_URI_PAYLOAD {
            out.push_str(&text[copied_up_to..match_start]);
            copied_up_to = end;
        }
        match text[end..].find(SCHEME) {
            Some(next) => match_start = end + next,
            None => break,
        }
    }
    if copied_up_to == 0 {
        return text.to_string();
    }
    out.push_str(&text[copied_up_to..]);
    out
}
