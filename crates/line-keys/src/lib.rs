//! The key file: every embedded window of one library version, by book, line and window, with
//! the 64-bit key its vector is stored under. The server writes it in the pass that plans the
//! vectors ([`KeyFileWriter`]) and publishes it with its blocks ordered by the release that last
//! changed each book, so a device at any older version downloads one suffix ([`update`]); a
//! device maps it ([`KeyFile`]) and resolves a scan's hits to
//! `(book.id, lineIndex)` over it ([`KeyFileResolver`]), reading no text.
//!
//! A line here is a row of the book in `(lineIndex, id)` order, which is its `lineIndex` in
//! a library whose line indices run 0.. without gaps (every `seforim.db` so far).

#[cfg(not(target_endian = "little"))]
compile_error!("the key file is read in place as little-endian words");

mod file;
mod resolver;
pub mod update;

pub use file::{BookBlock, BookEntry, Error, KeyFile, KeyFileSummary, KeyFileWriter};
pub use resolver::{Admission, KeyFileResolver, ScanPlan};

/// The key file's name in a generation's directory of the set.
pub const FILE_NAME: &str = "keys.olk";

/// The `RecordRef::book` / `ResolvedLine::file_path` of a library book.
pub fn book_key(id: i64) -> String {
    format!("id:{id}")
}

/// The book id of a `book_key`, `None` for any other key.
pub fn book_id(key: &str) -> Option<i64> {
    key.strip_prefix("id:")?.parse().ok()
}
