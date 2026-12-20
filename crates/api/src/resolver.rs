//! Where a search's hits are tied to the host's lines.
//!
//! [`resolver_for`] and [`live_keys_for`] are the one seam: the key file of the library version
//! a generation of the set is for (`keys/v<N>.olk`, S2) resolves its hits
//! ([`line_keys::KeyFileResolver`]); without one, the engine's `NoResolver`, whose hits resolve
//! to nothing. Key files are kept by library version, not inside a generation, so a compaction
//! (a new generation of the same version) keeps its key file, and an update writes the next
//! version's before the engine's install flips `CURRENT`.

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

/// The set's directory of key files.
pub fn keys_dir(vectors_dir: &Path) -> PathBuf {
    vectors_dir.join("keys")
}

/// Where the set at `vectors_dir` keeps the key file of library version `library_version`.
pub fn key_file_path(vectors_dir: &Path, library_version: u32) -> PathBuf {
    keys_dir(vectors_dir).join(format!("v{library_version}.olk"))
}

/// The library version generation `generation` of the set is for, from its `set.json`.
fn library_version_of(vectors_dir: &Path, generation: u64) -> Option<u32> {
    let set = vectors_dir
        .join(format!("gen-{generation:06}"))
        .join("set.json");
    let document: serde_json::Value = serde_json::from_slice(&std::fs::read(set).ok()?).ok()?;
    u32::try_from(document.get("library_version")?.as_u64()?).ok()
}

/// The key file of the library version generation `generation` is for, `None` when the set
/// has none.
pub fn key_file_for(vectors_dir: &Path, generation: u64) -> crate::Result<Option<Arc<KeyFile>>> {
    let Some(version) = library_version_of(vectors_dir, generation) else {
        return Ok(None);
    };
    let path = key_file_path(vectors_dir, version);
    if !path.exists() {
        return Ok(None);
    }
    let file = KeyFile::open(&path)
        .map_err(|e| crate::Error::Invalid(format!("{}: {e}", path.display())))?;
    if file.library_version() != version {
        return Err(crate::Error::Invalid(format!(
            "{} holds library version {}, not {version}",
            path.display(),
            file.library_version()
        )));
    }
    Ok(Some(Arc::new(file)))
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

/// The live keys a compaction re-anchors records on: the key file of the library version
/// `CURRENT` is for; `None` (records kept as they are) without one.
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
    fn a_generation_whose_version_has_a_key_file_resolves_through_it() {
        let dir = std::env::temp_dir().join(format!("api-resolver-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("gen-000003")).unwrap();
        std::fs::create_dir_all(keys_dir(&dir)).unwrap();
        std::fs::write(
            dir.join("gen-000003/set.json"),
            r#"{"generation": 3, "library_version": 44}"#,
        )
        .unwrap();
        let mut w = line_keys::KeyFileWriter::create(&key_file_path(&dir, 44), 44).unwrap();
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

    #[test]
    fn a_key_file_for_another_version_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("api-resolver-misplaced-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("gen-000003")).unwrap();
        std::fs::create_dir_all(keys_dir(&dir)).unwrap();
        std::fs::write(
            dir.join("gen-000003/set.json"),
            r#"{"generation": 3, "library_version": 43}"#,
        )
        .unwrap();
        let mut w = line_keys::KeyFileWriter::create(&key_file_path(&dir, 43), 44).unwrap();
        w.add_book(12, 44, &[1], &[7], &[0]).unwrap();
        w.finish().unwrap();

        assert!(key_file_for(&dir, 3).is_err());
        assert!(resolver_for(&dir, 3).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
