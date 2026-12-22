//! Where a search's hits are tied to the host's lines.
//!
//! A keyed set opens each generation with the key directory [`DirectorySource`] opens or
//! builds for it, over the key file and key extras of the library version it is for
//! (`keys/v<N>.olk`, `keys/v<N>.oka`); the same directory resolves its hits
//! ([`line_keys::KeyFileResolver`]). Key files are kept by library version, not inside a
//! generation, so a compaction (a new generation of the same version) keeps its key file, and
//! an update writes the next version's before the engine's install flips `CURRENT`.

use line_keys::{DirectorySource, KeyFileResolver};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, ResolveError, ResolvedLine, SelectedSlot, SlotRef, VectorHit,
};
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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

/// Passes every question to `inner` and remembers the window and best vector score of each line
/// it resolves, which the coordinator's result does not carry (for grouped lines not at all).
pub(crate) struct RecordingResolver<'a> {
    pub inner: &'a dyn CandidateResolver,
    pub windows: Mutex<HashMap<(String, u64), (u8, f32)>>,
}

impl<'a> RecordingResolver<'a> {
    pub fn new(inner: &'a dyn CandidateResolver) -> Self {
        Self {
            inner,
            windows: Mutex::new(HashMap::new()),
        }
    }

    pub fn window_of(&self, book: &str, line: u64) -> Option<u8> {
        self.semantic_of(book, line).map(|(window, _)| window)
    }

    /// The window of the line's best-scoring vector and that score, when the semantic side
    /// resolved the line.
    pub fn semantic_of(&self, book: &str, line: u64) -> Option<(u8, f32)> {
        self.windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(book.to_string(), line))
            .copied()
    }
}

impl CandidateResolver for RecordingResolver<'_> {
    fn generation(&self) -> u64 {
        self.inner.generation()
    }

    fn selected_slots(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<SelectedSlot>>, ResolveError> {
        self.inner.selected_slots(filters, set_generation, cancel)
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        self.inner.admissible_books(filters)
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let lines = self.inner.resolve(hits, filters, cancel)?;
        let mut windows = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        for line in &lines {
            let score = hits
                .get(line.hit as usize)
                .map_or(f32::NEG_INFINITY, |h| h.score);
            windows
                .entry((line.file_path.clone(), line.segment))
                .and_modify(|(window, best)| {
                    if score > *best {
                        (*window, *best) = (line.window, score);
                    }
                })
                .or_insert((line.window, score));
        }
        Ok(lines)
    }

    fn unreached(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> Result<Vec<SlotRef>, ResolveError> {
        self.inner.unreached(filters, set_generation, cancel)
    }
}
