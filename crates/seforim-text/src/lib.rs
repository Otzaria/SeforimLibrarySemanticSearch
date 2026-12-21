//! The exact text every window of the library was embedded from, and its key, computed from
//! the rows and notes the host reads out of `seforim.db`: today's recipe, byte for byte (line
//! text version 4 of the Otzaria index; Daas chunking: version 3 windows, text version 3,
//! normalization version 4). The crate never opens `seforim.db`.
//!
//! Nothing here links the lexical engine. The four modules below are the subset of its line
//! text and of the old chunker that the key computation reaches, ported verbatim.

mod chunker;
mod daas_clean;
mod inline_notes;
mod normalize;
mod source;

pub use chunker::{window_chars, Line};
pub use source::{Error, Note};

/// One embedded window of a book.
pub struct Window {
    /// The line's position in the book's `\n`-split text (the old index's ordinal).
    pub ordinal: u32,
    /// The 0-based row (in `(lineIndex, id)` order) the line came from.
    pub row: u32,
    pub window: u8,
    /// A first window that takes its neighbours' context (the plan's `short` record).
    pub short: bool,
    /// The exact string given to the model.
    pub text: String,
}

/// What the old index recorded of a book that has text.
pub struct Book {
    /// Its lines: the old index's documents.
    pub lines: u32,
    /// The old index's `textHash`: FNV-1a of the book's joined text, never 0.
    pub text_hash: u64,
}

/// Calls `f` with every window of one book, in line and window order (nothing for a book
/// with no text). The host passes the book's rows, `line` (or `line_content`) `content` in
/// `(lineIndex, id)` order, zstd-decoded, NULL as empty; and its `line_note` rows (NULL
/// bodies left out) in `(lineIndex, noteIndex)` order. Rows are consumed one at a time and
/// each window's text is handed over and dropped, so a book costs its lines, not its windows.
pub fn for_each_window<R: AsRef<[u8]>>(
    rows: impl IntoIterator<Item = R>,
    notes: impl IntoIterator<Item = Note>,
    f: impl FnMut(Window),
) -> Result<(), Error> {
    book_windows(rows, notes, f).map(|_| ())
}

/// [`for_each_window`], returning the [`Book`], or `None` for a book with no text (which
/// the old index did not hold).
pub fn book_windows<R: AsRef<[u8]>>(
    rows: impl IntoIterator<Item = R>,
    notes: impl IntoIterator<Item = Note>,
    mut f: impl FnMut(Window),
) -> Result<Option<Book>, Error> {
    let Some(book) = source::book_lines(rows, notes, normalize::normalize_text_for_indexing)?
    else {
        return Ok(None);
    };
    let mut section = 0u32;
    let sections: Vec<u32> = book
        .heading
        .iter()
        .map(|&h| {
            section += u32::from(h);
            section
        })
        .collect();
    let plain = book.lines;
    let lines: Vec<Line<'_>> = plain
        .iter()
        .zip(&sections)
        .map(|(t, &s)| Line {
            text: t,
            section: s,
        })
        .collect();
    for i in 0..lines.len() {
        let short = chunker::borrows_context(lines[i].text);
        for (window, text) in chunker::windows(&lines, i) {
            f(Window {
                ordinal: i as u32,
                row: book.row_of_line[i],
                window,
                short: short && window == 0,
                text,
            });
        }
    }
    Ok(Some(Book {
        lines: lines.len() as u32,
        text_hash: book.text_hash,
    }))
}

/// The key of an embedded text: the first 8 bytes of its SHA-256 (the published sets' key),
/// big-endian. The full digest is [`digest`].
pub fn key(text: &str) -> u64 {
    u64::from_be_bytes(digest(text)[..8].try_into().expect("32 bytes"))
}

pub fn digest(text: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(text.as_bytes()).into()
}
