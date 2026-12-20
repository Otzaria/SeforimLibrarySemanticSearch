//! Where a search's hits are tied to the host's lines.
//!
//! [`resolver_for`] and [`live_keys_for`] are the one seam: today they give the engine's
//! `NoResolver` and no live keys, so an official set's hits resolve to nothing. The key-file
//! resolver (S3) replaces their bodies; nothing else in this crate changes.

use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, LiveKeySource, NoResolver, ResolveError, ResolvedLine,
    SelectedSlot, SlotRef, VectorHit,
};
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// The resolver searches of `generation` of the set at `vectors_dir` use. It reads only the
/// engine's own files: the host passes nothing about its books.
///
/// Its `ResolvedLine`s name the book as `id:<book.id>` and the line by `segment` =
/// `lineIndex`; `line_id` only has to be unique within a book (the coordinator merges on
/// `(book, line_id)`), so `lineIndex` serves.
pub fn resolver_for(
    _vectors_dir: &Path,
    _generation: u64,
) -> Result<Arc<dyn CandidateResolver>, String> {
    Ok(Arc::new(NoResolver))
}

/// The live keys a compaction re-anchors records on; `None` keeps them as they are.
pub fn live_keys_for(_vectors_dir: &Path) -> Result<Option<Box<dyn LiveKeySource>>, String> {
    Ok(None)
}

/// The engine's key for a book of the official library.
pub fn book_key(book_id: u64) -> String {
    format!("id:{book_id}")
}

pub fn book_id_of(key: &str) -> Option<u64> {
    key.strip_prefix("id:")?.parse().ok()
}

/// Passes every question to `inner` and remembers the window of each line it resolves, which
/// the coordinator's result does not carry.
pub(crate) struct RecordingResolver<'a> {
    pub inner: &'a dyn CandidateResolver,
    pub windows: Mutex<HashMap<(String, u64), u8>>,
}

impl<'a> RecordingResolver<'a> {
    pub fn new(inner: &'a dyn CandidateResolver) -> Self {
        Self {
            inner,
            windows: Mutex::new(HashMap::new()),
        }
    }

    pub fn window_of(&self, book: &str, line: u64) -> Option<u8> {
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
            windows
                .entry((line.file_path.clone(), line.segment))
                .or_insert(line.window);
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
