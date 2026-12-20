//! Where a search's hits are tied to the host's lines.
//!
//! [`resolver_for`] and [`live_keys_for`] are the one seam: the key file of the set's
//! generation (`gen-NNNNNN/keys.olk`, S2) resolves its hits ([`line_keys::KeyFileResolver`]);
//! a generation without one gets the engine's `NoResolver`, whose hits resolve to nothing.

use line_keys::{KeyFile, KeyFileResolver};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, LiveKeySource, NoResolver, ResolveError, ResolvedLine,
    SelectedSlot, SlotRef, VectorHit,
};
use otzaria_semantic_search::semantic::segment_set;
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Where generation `generation` of the set at `vectors_dir` keeps its key file.
pub fn key_file_path(vectors_dir: &Path, generation: u64) -> PathBuf {
    vectors_dir
        .join(format!("gen-{generation:06}"))
        .join(line_keys::FILE_NAME)
}

/// The key file of generation `generation`, `None` when it has none.
pub fn key_file_for(vectors_dir: &Path, generation: u64) -> crate::Result<Option<Arc<KeyFile>>> {
    let path = key_file_path(vectors_dir, generation);
    if !path.exists() {
        return Ok(None);
    }
    KeyFile::open(&path)
        .map(|file| Some(Arc::new(file)))
        .map_err(|e| crate::Error::Invalid(format!("{}: {e}", path.display())))
}

/// The resolver searches of `generation` of the set at `vectors_dir` use. It reads only the
/// engine's own files: the host passes nothing about its books.
///
/// Its `ResolvedLine`s name the book as `id:<book.id>` and the line by `segment` =
/// `lineIndex`; `line_id` only has to be unique within a book (the coordinator merges on
/// `(book, line_id)`), so `lineIndex` serves.
pub fn resolver_for(
    vectors_dir: &Path,
    generation: u64,
) -> crate::Result<Arc<dyn CandidateResolver>> {
    Ok(match key_file_for(vectors_dir, generation)? {
        Some(file) => Arc::new(KeyFileResolver::new(file)),
        None => Arc::new(NoResolver),
    })
}

/// The live keys a compaction re-anchors records on: the key file of the generation `CURRENT`
/// names; `None` (records kept as they are) without one.
pub fn live_keys_for(vectors_dir: &Path) -> crate::Result<Option<Box<dyn LiveKeySource>>> {
    let Some(info) = segment_set::info(vectors_dir)? else {
        return Ok(None);
    };
    Ok(key_file_for(vectors_dir, info.generation)?
        .map(|file| Box::new(KeyFileResolver::new(file)) as Box<dyn LiveKeySource>))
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

#[cfg(test)]
mod tests {
    use super::*;
    use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
    use otzaria_semantic_search::semantic::resolve::RecordRef;

    #[test]
    fn a_generation_with_a_key_file_resolves_through_it() {
        let dir = std::env::temp_dir().join(format!("api-resolver-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("gen-000003")).unwrap();
        let mut w = line_keys::KeyFileWriter::create(&key_file_path(&dir, 3), 44).unwrap();
        w.add_book(12, 44, &[1, 0, 1], &[7, 9], &[0, 0]).unwrap();
        w.finish().unwrap();

        let none = resolver_for(&dir, 2).unwrap();
        assert_eq!(none.generation(), 0);
        let resolver = resolver_for(&dir, 3).unwrap();
        let mut key = [0u8; 16];
        key[..8].copy_from_slice(&9u64.to_be_bytes());
        let hit = VectorHit {
            window_penalty: 0.0,
            applied_penalty: 0.0,
            score: 0.5,
            key: ChunkKey(key),
            records: vec![RecordRef {
                book: Arc::from(book_key(12)),
                hint: 1,
                window: 0,
                anchor: None,
            }],
            window: 0,
            seg: 0,
            slot: 0,
        };
        let lines = resolver
            .resolve(&[hit], None, &CancellationToken::new())
            .unwrap();
        assert_eq!(lines.len(), 1);
        assert_eq!(
            (lines[0].file_path.as_str(), lines[0].segment),
            ("id:12", 2)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
