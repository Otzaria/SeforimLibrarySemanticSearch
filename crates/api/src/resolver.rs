//! Where a search's hits are tied to the host's lines.
//!
//! A keyed set opens each generation with the key directory [`DirectorySource`] opens or
//! builds for it, over the key file and key extras of the library version it is for
//! (`keys/v<N>.olk`, `keys/v<N>.oka`); the same directory resolves its hits
//! ([`line_keys::KeyFileResolver`]). Key files are kept by library version, not inside a
//! generation, so a compaction (a new generation of the same version) keeps its key file, and
//! an update writes the next version's before the engine's install flips `CURRENT`.

use line_keys::{DirectorySource, KeyFileResolver};
use otzaria_semantic_search::semantic::resolve::CandidateResolver;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The set's directory of key files.
pub fn keys_dir(vectors_dir: &Path) -> PathBuf {
    vectors_dir.join("keys")
}

/// Where the set at `vectors_dir` keeps the key file of library version `library_version`.
pub fn key_file_path(vectors_dir: &Path, library_version: u32) -> PathBuf {
    line_keys::key_file_path(vectors_dir, library_version)
}

/// Where the set at `vectors_dir` keeps the key extras of library version `library_version`.
pub fn extras_path(vectors_dir: &Path, library_version: u32) -> PathBuf {
    line_keys::extras_path(vectors_dir, library_version)
}

/// The resolver of generation `generation` of the set at `vectors_dir`: over the directory
/// `source` opened when the engine opened that generation; `None` without one, for want of
/// the key file of its library version.
///
/// Its `ResolvedLine`s name the book as `id:<book.id>` and the line by `segment` =
/// `lineIndex`; `line_id` only has to be unique within a book (the coordinator merges on
/// `(book, line_id)`), so `lineIndex` serves.
pub fn resolver_for(
    source: &DirectorySource,
    vectors_dir: &Path,
    generation: u64,
) -> Option<Arc<dyn CandidateResolver>> {
    source
        .cached(&vectors_dir.join(format!("gen-{generation:06}")))
        .map(|directory| {
            Arc::new(KeyFileResolver::new(directory, generation)) as Arc<dyn CandidateResolver>
        })
}

/// The engine's key for a book of the official library.
pub fn book_key(book_id: u64) -> String {
    format!("id:{book_id}")
}

/// The `book.id` of an engine book key ([`book_key`]'s); `None` for any other key.
pub fn book_id_of(key: &str) -> Option<u64> {
    key.strip_prefix("id:")?.parse().ok()
}
