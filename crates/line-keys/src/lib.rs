//! The key file: every embedded window of one library version, by book, line and window, with
//! the 64-bit key its vector is stored under. The server writes it in the pass that plans the
//! vectors ([`KeyFileWriter`]), publishes it against the last release's, and ships what changed
//! as a key delta in that release's package ([`delta`]); a device maps it ([`KeyFile`]) and resolves a scan's hits to
//! `(book.id, lineIndex)` over it ([`KeyFileResolver`]), reading no text.
//!
//! A line here is a row of the book in `(lineIndex, id)` order, which is its `lineIndex` in
//! a library whose line indices run 0.. without gaps (every `seforim.db` so far).

#[cfg(not(target_endian = "little"))]
compile_error!("the key file is read in place as little-endian words");

pub mod delta;
mod file;
mod resolver;

pub use file::{BookBlock, BookEntry, Error, KeyFile, KeyFileSummary, KeyFileWriter};
pub use resolver::{Admission, KeyFileResolver, ScanPlan};

/// The key file's name in a base release package.
pub const FILE_NAME: &str = "keys.olk";

/// The key delta's name in a release package.
pub const DELTA_FILE_NAME: &str = "keys.kdelta";

/// The `RecordRef::book` / `ResolvedLine::file_path` of a library book.
pub fn book_key(id: i64) -> String {
    format!("id:{id}")
}

/// The book id of a `book_key`, `None` for any other key.
pub fn book_id(key: &str) -> Option<i64> {
    key.strip_prefix("id:")?.parse().ok()
}
