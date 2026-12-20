//! A book's lines exactly as the app's indexing path reads them from `seforim.db` (line text
//! version 4): rows in `(lineIndex, id)` order, decoded with the database's zstd dictionaries,
//! `line_note` bodies put back in their lines, `data:` payloads removed, joined with `\n`, then
//! split on `\n`. Ported from otzaria_search_engine `rust/src/line_source.rs` (7.6.2):
//! `read_book_for_indexing_buffered`, `next_book_note`, `row_bytes`, `decode_frame`,
//! `prepare_row` and `strip_data_uris_for_index`, without the caches, scans and globals.

use crate::inline_notes::{rehydrate_row, BookNote, BookNotes};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use std::borrow::Cow;
use std::collections::HashMap;

const MIN_DATA_URI_PAYLOAD: usize = 64;
const BOM: &[u8] = &[0xEF, 0xBB, 0xBF];
/// A row larger than this is refused, as the old reader refuses it.
const MAX_LINE_BYTES: u64 = 256 << 20;

#[derive(Debug)]
pub struct Error(pub String);

impl<E: std::fmt::Display> From<E> for Error {
    fn from(e: E) -> Self {
        Error(e.to_string())
    }
}

/// The lines of one book as the recipe needs them: each line of the book's `\n`-split text,
/// mapped through the caller's function (the normalization), whether its raw text opens a
/// heading, and the row it came from. Only the mapped text is kept.
pub struct BookLines {
    pub lines: Vec<String>,
    pub heading: Vec<bool>,
    /// For each line, the 0-based position of its row in `(lineIndex, id)` order.
    pub row_of_line: Vec<u32>,
}

pub struct Library {
    conn: Connection,
    dicts: HashMap<u32, zstd::zstd_safe::DDict<'static>>,
    dctx: zstd::zstd_safe::DCtx<'static>,
    split: bool,
    notes: bool,
}

impl Library {
    pub fn open(path: &str) -> Result<Self, Error> {
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
        let has = |name: &str| -> Result<bool, Error> {
            Ok(conn
                .query_row("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1", [name], |_| Ok(()))
                .optional()?
                .is_some())
        };
        let split = has("line_content")?;
        let notes = has("line_note")?
            && conn.query_row(
                "SELECT count(*) FROM pragma_table_info('line_note') \
                 WHERE name IN ('lineId', 'noteIndex', 'charPos', 'hasMarker', 'body')",
                [],
                |r| r.get::<_, i64>(0),
            )? == 5;
        let mut dicts = HashMap::new();
        if has("zstd_dict")? {
            let mut stmt = conn.prepare("SELECT dict FROM zstd_dict")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let bytes: Vec<u8> = row.get(0)?;
                let id = zstd::zstd_safe::get_dict_id_from_dict(&bytes).map_or(0, |id| id.get());
                let ddict = zstd::zstd_safe::DDict::try_create(&bytes).ok_or_else(|| Error("ZSTD_createDDict failed".into()))?;
                dicts.insert(id, ddict);
            }
        }
        let dctx = zstd::zstd_safe::DCtx::try_create().ok_or_else(|| Error("ZSTD_createDCtx failed".into()))?;
        Ok(Self { conn, dicts, dctx, split, notes })
    }

    /// The book's ids in catalogue order.
    pub fn book_ids(&self) -> Result<Vec<i64>, Error> {
        let mut stmt = self.conn.prepare("SELECT id FROM book ORDER BY id")?;
        let ids = stmt.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?;
        Ok(ids)
    }

    /// The book's lines, read row by row, or `None` when it has no rows or its text is empty
    /// (the app then indexes nothing for it).
    pub fn book_lines(&mut self, book_id: i64, map: impl Fn(&str) -> String) -> Result<Option<BookLines>, Error> {
        // Notes first, in (lineIndex, noteIndex) order; small enough to hold per book.
        let mut notes: Vec<(i64, BookNote)> = Vec::new();
        if self.notes {
            let mut stmt = self.conn.prepare_cached(
                "SELECT l.lineIndex, n.noteIndex, n.charPos, n.hasMarker, n.body \
                 FROM line l JOIN line_note n ON n.lineId = l.id \
                 WHERE l.bookId = ?1 ORDER BY l.lineIndex, n.noteIndex",
            )?;
            let mut raw: Vec<(i64, i64, i64, bool, Option<(bool, Vec<u8>)>)> = Vec::new();
            let mut q = stmt.query([book_id])?;
            while let Some(row) = q.next()? {
                let (ValueRef::Integer(line_index), ValueRef::Integer(note_index)) = (row.get_ref(0)?, row.get_ref(1)?) else {
                    continue;
                };
                let body = match row.get_ref(4)? {
                    ValueRef::Null => continue,
                    ValueRef::Text(b) => Some((false, b.to_vec())),
                    ValueRef::Blob(b) => Some((true, b.to_vec())),
                    _ => return Err(Error("a note body that is neither TEXT nor BLOB".into())),
                };
                let char_pos = match row.get_ref(2)? {
                    ValueRef::Integer(c) => c,
                    _ => -1,
                };
                let has_marker = match row.get_ref(3)? {
                    ValueRef::Integer(0) => false,
                    ValueRef::Integer(1) => true,
                    other => return Err(Error(format!("book {book_id} note {note_index} hasMarker {other:?}"))),
                };
                raw.push((line_index, note_index, char_pos, has_marker, body));
            }
            drop(q);
            drop(stmt);
            for (line_index, _, char_pos, has_marker, body) in raw {
                let (frame, bytes) = body.expect("non-null");
                let bytes = if frame { decode(&self.dicts, &mut self.dctx, &bytes)? } else { bytes };
                let body = String::from_utf8(bytes).map_err(|_| Error(format!("book {book_id} line {line_index}: note is not UTF-8")))?;
                notes.push((line_index, BookNote { char_pos, has_marker, body }));
            }
        }
        let has_notes = !notes.is_empty();
        let mut notes = notes.into_iter().peekable();

        let sql = if self.split {
            "SELECT lc.content FROM line l LEFT JOIN line_content lc ON lc.id = l.id \
             WHERE l.bookId = ?1 ORDER BY l.lineIndex, l.id"
        } else {
            "SELECT content FROM line WHERE bookId = ?1 ORDER BY lineIndex, id"
        };
        let Self { conn, dicts, dctx, .. } = self;
        let mut stmt = conn.prepare_cached(sql)?;
        let mut q = stmt.query([book_id])?;
        let mut out = BookLines { lines: Vec::new(), heading: Vec::new(), row_of_line: Vec::new() };
        // The first line is mapped last: a BOM at the start of the book is dropped only when
        // some later row turns out to hold `data:` (the app then decodes the book as one string).
        let mut first_line: Option<String> = None;
        let mut first_row_bom = false;
        let mut has_data_uri = false;
        let mut text_line = 0i64;
        let mut row_index = 0usize;
        while let Some(row) = q.next()? {
            let stored = row.get_ref(0)?;
            let mut bytes: Cow<'_, [u8]> = match stored {
                ValueRef::Blob(frame) => Cow::Owned(decode(dicts, dctx, frame)?),
                ValueRef::Text(b) => Cow::Borrowed(b),
                ValueRef::Null => Cow::Borrowed(&[]),
                _ => return Err(Error("a row that is neither TEXT nor BLOB".into())),
            };
            if has_notes {
                let raw = String::from_utf8_lossy(&bytes).into_owned();
                let row_text = if row_index == 0 { raw.strip_prefix('\u{FEFF}').unwrap_or(&raw) } else { &raw };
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
        if first_row_bom && has_data_uri {
            first.drain(..BOM.len());
        }
        if out.lines.len() == 1 && first.is_empty() {
            return Ok(None);
        }
        out.heading[0] = first.starts_with("<h");
        out.lines[0] = map(&first);
        Ok(Some(out))
    }
}

fn decode(
    dicts: &HashMap<u32, zstd::zstd_safe::DDict<'static>>,
    dctx: &mut zstd::zstd_safe::DCtx<'static>,
    frame: &[u8],
) -> Result<Vec<u8>, Error> {
    let size = match zstd::zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) if size <= MAX_LINE_BYTES => size as usize,
        other => return Err(Error(format!("invalid zstd frame (content size {other:?})"))),
    };
    // SAFETY: reads at most `frame.len()` bytes of a valid slice.
    let dict_id = unsafe { zstd::zstd_safe::zstd_sys::ZSTD_getDictID_fromFrame(frame.as_ptr().cast(), frame.len()) };
    let ddict = dicts.get(&dict_id).ok_or_else(|| Error(format!("missing zstd dictionary {dict_id}")))?;
    let mut out: Vec<u8> = Vec::with_capacity(size);
    dctx.decompress_using_ddict(&mut out, frame, ddict)
        .map_err(|code| Error(format!("zstd decode failed: {}", zstd::zstd_safe::get_error_name(code))))?;
    Ok(out)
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
