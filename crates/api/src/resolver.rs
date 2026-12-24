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
pub use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, ResolveError, ResolvedLine, SelectedSlot, SlotRef, VectorHit,
};
pub use otzaria_semantic_search::semantic::types::SearchFilters;
use otzaria_semantic_search::semantic::types::FOUNDATIONAL_FACET;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The host's own resolver, as an option ([`Engine::set_resolver`](crate::Engine::set_resolver),
/// [`Engine::hybrid_search_with_resolver`](crate::Engine::hybrid_search_with_resolver)): given the
/// engine's resolver of the open generation (the key file of the set's library version), it
/// returns the resolver searches use in its place, usually one that wraps it, for example to
/// move each line the set names to where that line is in the host's library now.
///
/// Off by default, and rarely needed: a library update always comes together with the update of
/// its vector set (they are one atomic update), and a library updated without its set is a wrong
/// update, so the set's lines are the library's lines. It exists because Otzaria asked for it.
/// The engine never turns search off when the versions differ: it reports both
/// ([`Engine::library_version`](crate::Engine::library_version)) and the host decides.
///
/// The returned resolver's `generation` must change whenever its answers could (fold in the
/// host library's version), since the query cache is keyed on it.
pub type ResolverHook =
    dyn Fn(Arc<dyn CandidateResolver>) -> Arc<dyn CandidateResolver> + Send + Sync;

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

/// `inner` with the host's foundational books (`book.id`s, Otzaria's `/base` facet): their
/// lines carry [`FOUNDATIONAL_FACET`], and a filter on that facet admits those books only.
pub(crate) struct Foundational {
    inner: Arc<dyn CandidateResolver>,
    books: HashSet<u64>,
    generation: u64,
}

impl Foundational {
    pub(crate) fn new(inner: Arc<dyn CandidateResolver>, books: &[u64]) -> Self {
        let mut sorted = books.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        sorted.hash(&mut hasher);
        Self {
            generation: (inner.generation() ^ hasher.finish()) & !(1 << 63),
            inner,
            books: sorted.into_iter().collect(),
        }
    }

    /// `filters` with the foundational facet turned into its books (within the books the
    /// filter names, if any); unchanged without the facet.
    fn books_of(&self, filters: Option<&SearchFilters>) -> Option<SearchFilters> {
        let f = filters?;
        let facets = f.facets.as_deref().unwrap_or_default();
        if !facets.iter().any(|facet| facet == FOUNDATIONAL_FACET) {
            return Some(f.clone());
        }
        let mut out = f.clone();
        let rest: Vec<String> = facets
            .iter()
            .filter(|facet| *facet != FOUNDATIONAL_FACET)
            .cloned()
            .collect();
        out.facets = (!rest.is_empty()).then_some(rest);
        let named: Option<HashSet<u64>> = f
            .book_paths
            .as_ref()
            .filter(|paths| !paths.is_empty())
            .map(|paths| paths.iter().filter_map(|p| book_id_of(p)).collect());
        let mut books: Vec<u64> = self
            .books
            .iter()
            .copied()
            .filter(|b| named.as_ref().is_none_or(|n| n.contains(b)))
            .collect();
        books.sort_unstable();
        // No book left: a key no book has, so the filter admits nothing (an empty list
        // reads as no filter).
        out.book_paths = Some(if books.is_empty() {
            vec!["id:none".into()]
        } else {
            books.into_iter().map(book_key).collect()
        });
        Some(out)
    }
}

impl CandidateResolver for Foundational {
    fn generation(&self) -> u64 {
        self.generation
    }

    fn selected_slots(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<SelectedSlot>>, ResolveError> {
        self.inner
            .selected_slots(self.books_of(filters).as_ref(), set_generation, cancel)
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        self.inner.admissible_books(self.books_of(filters).as_ref())
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let mut lines = self
            .inner
            .resolve(hits, self.books_of(filters).as_ref(), cancel)?;
        let base: Arc<[String]> = Arc::from(vec![FOUNDATIONAL_FACET.to_string()]);
        for line in &mut lines {
            if book_id_of(&line.file_path).is_some_and(|b| self.books.contains(&b))
                && !line.facets.iter().any(|f| f == FOUNDATIONAL_FACET)
            {
                let mut facets = line.facets.to_vec();
                facets.push(FOUNDATIONAL_FACET.to_string());
                line.facets = if facets.len() == 1 {
                    base.clone()
                } else {
                    Arc::from(facets)
                };
            }
        }
        Ok(lines)
    }

    fn unreached(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> Result<Vec<SlotRef>, ResolveError> {
        self.inner
            .unreached(self.books_of(filters).as_ref(), set_generation, cancel)
    }
}
