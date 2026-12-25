//! Hits to lines over the key directory: the engine's [`CandidateResolver`] with no text
//! and no index behind it.
//!
//! A hit's key names its lines directly: every window that holds it
//! ([`KeyDirectory::windows_of`]) and every short line that borrows its vector
//! ([`KeyDirectory::aliases_of`]), in the books a filter admits — a line of each book first,
//! then the books' other lines, while [`MAX_LINES_PER_HIT`] lasts. Then today's finish:
//! aliases beside their owners left out, lines ordered by occurrence-adjusted score, a line
//! two hits share kept once for the better.
//!
//! What the file does not know is the host's: a [`ResolvedLine`] names its line by
//! `file_path = "id:<book.id>"` and `segment = lineIndex`; `line_id` is
//! `book.id << 32 | lineIndex`, `line_hash` the line's window-0 key (0 when it has none, which
//! groups nothing), and `section_id`, facets, title and reference are empty for the host to
//! fill when it reads the line. The engine takes nothing per book from the host: the key file
//! is for one library version ([`KeyFileResolver::library_version`]), and the host compares
//! that with its own `seforim.db` and decides what to do while they differ.

use crate::book_key;
use crate::directory::KeyDirectory;
use crate::file::KeyFile;
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::config::profiles::DEFAULT_ALIAS_PENALTY;
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, ResolveError, ResolvedLine, VectorHit, MAX_RECORDS_PER_HIT,
};
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

/// The most lines one hit resolves to, as today.
pub const MAX_LINES_PER_HIT: usize = MAX_RECORDS_PER_HIT;
/// How far a short line's owner may be from it.
const ALIAS_REACH: u64 = 2;

/// The host's filter to books: the `book.id`s `filters` admits, `None` for every book.
pub type Admission = dyn Fn(&SearchFilters) -> Result<Option<Vec<i64>>, ResolveError> + Send + Sync;

/// A filter's `book_paths`, and the books they are.
type LastFilter = (Vec<String>, Arc<[u32]>);

/// The engine's resolver over one generation's key directory and the host's books.
pub struct KeyFileResolver {
    directory: Arc<KeyDirectory>,
    generation: u64,
    alias_penalty: f32,
    admission: Option<Box<Admission>>,
    /// The last filter's `book_paths`, and the books they are: a search asks twice, and a
    /// host's next search often keeps its filter. Not a host's admission, which may change.
    last: Mutex<Option<LastFilter>>,
}

impl KeyFileResolver {
    /// Over `directory`, built for the set's generation `set_generation`.
    pub fn new(directory: Arc<KeyDirectory>, set_generation: u64) -> Self {
        // The key file, its extras and the indexes: a line found through any of them.
        let binding = directory.binding();
        Self {
            generation: (u64::from_le_bytes(binding[..8].try_into().expect("8")) ^ set_generation)
                & !(1 << 63),
            directory,
            alias_penalty: DEFAULT_ALIAS_PENALTY,
            admission: None,
            last: Mutex::default(),
        }
    }

    /// The host's filter to books. Without one, a filter admits its `book_paths` (`id:<n>`),
    /// and facets are refused: they are the host's to turn into books.
    pub fn with_admission(mut self, admission: Box<Admission>) -> Self {
        self.admission = Some(admission);
        self
    }

    pub fn set_alias_penalty(&mut self, penalty: f32) {
        self.alias_penalty = penalty;
    }

    pub fn file(&self) -> &KeyFile {
        self.directory.key_file()
    }

    pub fn directory(&self) -> &Arc<KeyDirectory> {
        &self.directory
    }

    /// The library version the key file is for.
    pub fn library_version(&self) -> u32 {
        self.file().library_version()
    }

    /// The books `filters` admits, by table index, ascending; `None` for every book.
    fn admitted(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<Arc<[u32]>>, ResolveError> {
        let Some(filters) = filters.filter(|f| f.compile().is_some()) else {
            return Ok(None);
        };
        if let Some(admission) = &self.admission {
            return Ok(admission(filters)?.map(|ids| self.indexes(ids)));
        }
        if filters.facets.as_ref().is_some_and(|f| !f.is_empty()) {
            return Err(ResolveError::Index {
                reason: "facets are the host's: pass the books they admit".into(),
            });
        }
        let Some(paths) = filters.book_paths.as_ref().filter(|p| !p.is_empty()) else {
            return Ok(None);
        };
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, books)) = last.as_ref().filter(|(held, _)| held == paths) {
            return Ok(Some(Arc::clone(books)));
        }
        let books = self.indexes(paths.iter().filter_map(|p| crate::book_id(p)));
        *last = Some((paths.clone(), Arc::clone(&books)));
        Ok(Some(books))
    }

    /// The table indexes of the books `ids` the key file holds, ascending, each once.
    fn indexes(&self, ids: impl IntoIterator<Item = i64>) -> Arc<[u32]> {
        let mut books: Vec<u32> = ids
            .into_iter()
            .filter_map(|id| self.file().find(id))
            .map(|i| i as u32)
            .collect();
        books.sort_unstable();
        books.dedup();
        books.into()
    }

    fn describe(&self, hit: usize, book: usize, line: u32, window: u8) -> ResolvedLine {
        let entry = &self.file().books()[book];
        ResolvedLine {
            window,
            hit: hit as u32,
            line_id: (entry.id as u64) << 32 | u64::from(line),
            file_path: book_key(entry.id),
            section_id: 0,
            line_hash: self
                .file()
                .block(book)
                .first_key(line as usize)
                .unwrap_or(0),
            segment: u64::from(line),
            is_pdf: false,
            facets: Arc::from(Vec::<String>::new()),
            title: String::new(),
            reference: String::new(),
        }
    }

    fn finish_resolved_lines(
        &self,
        hits: &[VectorHit],
        mut lines: Vec<ResolvedLine>,
    ) -> Vec<ResolvedLine> {
        let score = |line: &ResolvedLine| {
            let hit = &hits[line.hit as usize];
            hit.score + hit.applied_penalty
                - match line.window {
                    0 => 0.0,
                    ALIAS_WINDOW => self.alias_penalty,
                    _ => hit.window_penalty,
                }
        };
        drop_listed_owners_aliases(&mut lines);
        lines.sort_by(|a, b| score(b).total_cmp(&score(a)));
        let mut seen = HashSet::new();
        lines.retain(|line| seen.insert((line.file_path.clone(), line.line_id)));
        lines
    }
}

/// Leaves out each alias line whose owner (a window-0 line of the same hit and book, at most
/// [`ALIAS_REACH`] lines away) is a line too, as today.
fn drop_listed_owners_aliases(lines: &mut Vec<ResolvedLine>) {
    if !lines.iter().any(|line| line.window == ALIAS_WINDOW) {
        return;
    }
    let owners: HashSet<(u32, String, u64)> = lines
        .iter()
        .filter(|line| line.window == 0)
        .map(|line| (line.hit, line.file_path.clone(), line.segment))
        .collect();
    lines.retain(|line| {
        line.window != ALIAS_WINDOW
            || !(1..=ALIAS_REACH).any(|d| {
                [line.segment.checked_sub(d), line.segment.checked_add(d)]
                    .into_iter()
                    .flatten()
                    .any(|s| owners.contains(&(line.hit, line.file_path.clone(), s)))
            })
    });
}

impl CandidateResolver for KeyFileResolver {
    fn generation(&self) -> u64 {
        self.generation
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        Ok(self.admitted(filters)?.map(|books| {
            books
                .iter()
                .map(|&b| book_key(self.file().books()[b as usize].id))
                .collect()
        }))
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let admitted = self.admitted(filters)?;
        let admits = |book: usize| {
            admitted
                .as_ref()
                .is_none_or(|books| books.binary_search(&(book as u32)).is_ok())
        };
        let mut lines = Vec::new();
        let mut places: Vec<(usize, u32, u8)> = Vec::new();
        for (h, hit) in hits.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(ResolveError::Cancelled);
            }
            let key = hit.key.column_value();
            places.clear();
            places.extend(
                self.directory
                    .windows_of(key)
                    .filter_map(|ordinal| self.directory.place(ordinal)),
            );
            for &ordinal in self.directory.aliases_of(key) {
                if let Some((book, line, _)) = self.directory.place(ordinal) {
                    places.push((book, line, ALIAS_WINDOW));
                }
            }
            places.retain(|&(book, _, _)| admits(book));
            // A line once, at its smallest window; by book, then line.
            places.sort_unstable();
            places.dedup_by_key(|place| (place.0, place.1));
            let mut books = HashSet::new();
            let (firsts, others): (Vec<_>, Vec<_>) =
                places.iter().partition(|place| books.insert(place.0));
            for &(book, line, window) in firsts.into_iter().chain(others).take(MAX_LINES_PER_HIT) {
                lines.push(self.describe(h, book, line, window));
            }
        }
        Ok(self.finish_resolved_lines(hits, lines))
    }
}
