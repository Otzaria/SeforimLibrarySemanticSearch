//! Hits to lines over the key file: the engine's [`CandidateResolver`] and [`LiveKeySource`]
//! with no text and no index behind them.
//!
//! The algorithm is the lexical plugin's `LiveResolver`, with every key read from the file
//! instead of recomputed: each record at its hint; else the nearest line of its book that
//! holds the key; under a filter's plan, the admitted books the text arrived in; then each
//! book's other lines of the text while [`MAX_LINES_PER_HIT`] lasts; and for the hits still
//! unresolved, one pass over the whole file, kept per value for the resolver's life.
//!
//! What the file does not know is the host's: a [`ResolvedLine`] names its line by
//! `file_path = "id:<book.id>"` and `segment = lineIndex`; `line_id` is
//! `book.id << 32 | lineIndex`, `line_hash` the line's window-0 key (0 when it has none, which
//! groups nothing), and `section_id`, facets, title and reference are empty for the host to
//! fill when it reads the line. The engine takes nothing per book from the host: the file is
//! for one library version ([`KeyFileResolver::library_version`]), and the host compares
//! that with its own `seforim.db` and decides what to do while they differ.

use crate::file::{BookBlock, KeyFile};
use crate::{book_id, book_key};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::config::profiles::DEFAULT_ALIAS_PENALTY;
use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, LiveKeySource, RecordRef, ResolveError, ResolvedLine, SlotRef,
    VectorHit, MAX_RECORDS_PER_HIT,
};
use otzaria_semantic_search::semantic::segment_set::SegmentSet;
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// The most lines one hit resolves to, as today.
pub const MAX_LINES_PER_HIT: usize = MAX_RECORDS_PER_HIT;
/// Values whose places the whole-file pass keeps.
const MOVED_CACHE: usize = 1024;
/// Places kept per value.
const MOVED_PLACES: usize = 1024;
const PLAN_CACHE: usize = 16;
/// How far a short line's owner may be from it.
const ALIAS_REACH: u64 = 2;
/// Slots read between two looks at the token.
const SLOTS_PER_TASK: u32 = 65_536;

/// The host's filter to books: the `book.id`s `filters` admits, `None` for every book.
pub type Admission = dyn Fn(&SearchFilters) -> Result<Option<Vec<i64>>, ResolveError> + Send + Sync;

/// What a filtered search weighs besides its admitted books' records: the texts their lines
/// hold that the set does not record in them.
pub struct ScanPlan {
    /// The admitted books, by table index, ascending.
    pub books: Vec<u32>,
    /// By key value, the admitted books it arrived in and their first line of it.
    pub arrivals: HashMap<u64, Vec<(u32, u32)>>,
    /// The live slots of arrivals no admitted book's records reach.
    pub unreached: Vec<SlotRef>,
    pub set_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Place {
    book: u32,
    line: u32,
    ordinal: u8,
}

/// What a line must hold: `key` in any window, or, for a short line named by its alias, in
/// window 0 (and it resolves as [`ALIAS_WINDOW`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Target {
    key: u64,
    alias: bool,
}

impl Target {
    fn of(record: &RecordRef, key: u64) -> Option<Self> {
        if record.window == ALIAS_WINDOW {
            return Some(Self {
                key: record.anchor?.column_value(),
                alias: true,
            });
        }
        Some(Self { key, alias: false })
    }

    fn at(self, block: &BookBlock<'_>, line: usize) -> Option<u8> {
        if self.alias {
            (block.first_key(line) == Some(self.key)).then_some(ALIAS_WINDOW)
        } else {
            block.window_of(line, self.key)
        }
    }

    /// Every line of `block` that holds it, ascending, with the window it resolves as.
    fn lines(self, block: &BookBlock<'_>) -> Vec<(u32, u8)> {
        let hits: Vec<usize> = block
            .keys
            .iter()
            .enumerate()
            .filter(|&(w, &k)| k == self.key && (!self.alias || block.ordinals[w] == 0))
            .map(|(w, _)| w)
            .collect();
        let mut out = Vec::new();
        if hits.is_empty() {
            return out;
        }
        let (mut line, mut end) = (0usize, block.counts.first().map_or(0, |&c| c as usize));
        for w in hits {
            while w >= end {
                line += 1;
                end += block.counts[line] as usize;
            }
            if out.last().is_some_and(|&(l, _)| l as usize == line) {
                continue;
            }
            let window = if self.alias {
                ALIAS_WINDOW
            } else {
                block.ordinals[w]
            };
            out.push((line as u32, window));
        }
        out
    }
}

fn narrow_key(value: u64) -> ChunkKey {
    let mut key = [0u8; 16];
    key[..8].copy_from_slice(&value.to_be_bytes());
    ChunkKey(key)
}

/// Runs `f(0..n)` on a few threads and returns the results in order.
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n)
        .max(1);
    if threads == 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut part = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return part;
                        }
                        part.push((i, f(i)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("a resolver thread panicked"))
            .collect()
    });
    let mut all: Vec<(usize, T)> = parts.iter_mut().flat_map(std::mem::take).collect();
    all.sort_unstable_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, t)| t).collect()
}

/// The engine's resolver over one key file and the host's books.
pub struct KeyFileResolver {
    file: Arc<KeyFile>,
    generation: u64,
    alias_penalty: f32,
    admission: Option<Box<Admission>>,
    moved: Mutex<HashMap<u64, Arc<[Place]>>>,
    plans: Mutex<Vec<Arc<ScanPlan>>>,
}

impl KeyFileResolver {
    pub fn new(file: Arc<KeyFile>) -> Self {
        let sha = file.sha256();
        Self {
            generation: u64::from_le_bytes(sha[..8].try_into().expect("8")) & !(1 << 63),
            file,
            alias_penalty: DEFAULT_ALIAS_PENALTY,
            admission: None,
            moved: Mutex::default(),
            plans: Mutex::default(),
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
        &self.file
    }

    /// The library version the key file is for.
    pub fn library_version(&self) -> u32 {
        self.file.library_version()
    }

    fn book_index(&self, key: &str) -> Option<u32> {
        self.file.find(book_id(key)?).map(|i| i as u32)
    }

    /// The books `filters` admits, by table index, ascending; `None` for every book.
    fn admitted(&self, filters: Option<&SearchFilters>) -> Result<Option<Vec<u32>>, ResolveError> {
        let Some(filters) = filters.filter(|f| f.compile().is_some()) else {
            return Ok(None);
        };
        let ids = match &self.admission {
            Some(admission) => admission(filters)?,
            None => {
                if filters.facets.as_ref().is_some_and(|f| !f.is_empty()) {
                    return Err(ResolveError::Index {
                        reason: "facets are the host's: pass the books they admit".into(),
                    });
                }
                filters
                    .book_paths
                    .as_ref()
                    .filter(|p| !p.is_empty())
                    .map(|paths| paths.iter().filter_map(|p| book_id(p)).collect())
            }
        };
        Ok(ids.map(|ids| {
            let mut books: Vec<u32> = ids
                .into_iter()
                .filter_map(|id| self.file.find(id))
                .map(|i| i as u32)
                .collect();
            books.sort_unstable();
            books.dedup();
            books
        }))
    }

    fn plan_of(&self, books: &[u32]) -> Option<Arc<ScanPlan>> {
        let plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        plans.iter().rev().find(|p| p.books == books).cloned()
    }

    fn describe(&self, hit: usize, book: u32, line: u32, window: u8) -> ResolvedLine {
        let entry = &self.file.books()[book as usize];
        ResolvedLine {
            window,
            hit: hit as u32,
            line_id: (entry.id as u64) << 32 | u64::from(line),
            file_path: book_key(entry.id),
            section_id: 0,
            line_hash: self
                .file
                .block(book as usize)
                .first_key(line as usize)
                .unwrap_or(0),
            segment: u64::from(line),
            is_pdf: false,
            facets: Arc::from(Vec::<String>::new()),
            title: String::new(),
            reference: String::new(),
        }
    }

    /// Up to `limit` lines of `block` not `taken` that hold `target`, nearest `hint` first.
    fn nearest(
        target: Target,
        block: &BookBlock<'_>,
        book: u32,
        hint: u32,
        limit: usize,
        taken: &HashSet<(u32, u32)>,
    ) -> Vec<(u32, u8)> {
        let mut lines = target.lines(block);
        lines.retain(|&(line, _)| !taken.contains(&(book, line)));
        lines.sort_by_key(|&(line, _)| (line.abs_diff(hint), line));
        lines.truncate(limit);
        lines
    }

    /// The places of `values` in every book: one pass over the file for those it has not
    /// passed for yet.
    fn places(
        &self,
        values: &HashSet<u64>,
        cancel: &CancellationToken,
    ) -> Result<HashMap<u64, Arc<[Place]>>, ResolveError> {
        let mut found = HashMap::new();
        let mut wanted = HashSet::new();
        {
            let moved = self.moved.lock().unwrap_or_else(PoisonError::into_inner);
            for &v in values {
                match moved.get(&v) {
                    Some(p) => {
                        found.insert(v, Arc::clone(p));
                    }
                    None => {
                        wanted.insert(v);
                    }
                }
            }
        }
        if wanted.is_empty() {
            return Ok(found);
        }
        let mut filter = vec![0u64; 1024];
        for &v in &wanted {
            filter[(v as usize >> 6) & 1023] |= 1 << (v & 63);
        }
        let per_book = par_map(self.file.books().len(), |b| {
            let mut out: Vec<(u64, Place)> = Vec::new();
            if cancel.is_cancelled() {
                return out;
            }
            self.file.block(b).for_each(|line, ordinal, key| {
                if filter[(key as usize >> 6) & 1023] & (1 << (key & 63)) != 0
                    && wanted.contains(&key)
                {
                    out.push((
                        key,
                        Place {
                            book: b as u32,
                            line,
                            ordinal,
                        },
                    ));
                }
            });
            out
        });
        if cancel.is_cancelled() {
            return Err(ResolveError::Cancelled);
        }
        let mut passed: HashMap<u64, Vec<Place>> = HashMap::new();
        for (key, place) in per_book.into_iter().flatten() {
            let list = passed.entry(key).or_default();
            if list.len() < MOVED_PLACES
                && list
                    .last()
                    .is_none_or(|p: &Place| (p.book, p.line) != (place.book, place.line))
            {
                list.push(place);
            }
        }
        let mut moved = self.moved.lock().unwrap_or_else(PoisonError::into_inner);
        if moved.len() + wanted.len() > MOVED_CACHE {
            moved.clear();
        }
        for v in wanted {
            let places: Arc<[Place]> = passed.remove(&v).unwrap_or_default().into();
            moved.insert(v, Arc::clone(&places));
            found.insert(v, places);
        }
        Ok(found)
    }

    /// Plans a filtered search over the set `set`: the texts the admitted books' lines hold
    /// that the set records in none of them. `None` when `filters` admits every book. Kept for
    /// the admitted books and the set's generation; the host plans before it searches, as it
    /// does today.
    pub fn plan(
        &self,
        filters: &SearchFilters,
        set: &SegmentSet,
        cancel: &CancellationToken,
    ) -> Result<Option<Arc<ScanPlan>>, ResolveError> {
        let Some(books) = self.admitted(Some(filters))? else {
            return Ok(None);
        };
        if let Some(plan) = self
            .plan_of(&books)
            .filter(|p| p.set_generation == set.generation())
        {
            return Ok(Some(plan));
        }
        type BookPlan = (HashSet<u64>, Vec<(u64, u32)>);
        let per_book: Vec<BookPlan> = par_map(books.len(), |i| {
            let b = books[i] as usize;
            let mut records = Vec::new();
            if cancel.is_cancelled() {
                return (HashSet::new(), Vec::new());
            }
            set.book_occurrences(&book_key(self.file.books()[b].id), &mut records);
            let mut recorded = HashSet::with_capacity(records.len());
            for (key, record) in &records {
                recorded.insert(key.column_value());
                if let Some(anchor) = record.anchor.filter(|_| record.window == ALIAS_WINDOW) {
                    recorded.insert(anchor.column_value());
                }
            }
            let mut seen = HashSet::new();
            let mut arrived = Vec::new();
            self.file.block(b).for_each(|line, _, key| {
                if key != 0 && !recorded.contains(&key) && seen.insert(key) {
                    arrived.push((key, line));
                }
            });
            (recorded, arrived)
        });
        if cancel.is_cancelled() {
            return Err(ResolveError::Cancelled);
        }
        let mut reached: HashSet<u64> = HashSet::new();
        let mut arrivals: HashMap<u64, Vec<(u32, u32)>> = HashMap::new();
        for (&book, (recorded, arrived)) in books.iter().zip(per_book) {
            reached.extend(recorded);
            for (key, line) in arrived {
                arrivals.entry(key).or_default().push((book, line));
            }
        }
        let mut unreached = Vec::new();
        if !arrivals.is_empty() {
            let segments = set.segments();
            let tasks: Vec<(u16, u32)> = segments
                .iter()
                .enumerate()
                .flat_map(|(seg, s)| {
                    (0..s.slot_count())
                        .step_by(SLOTS_PER_TASK as usize)
                        .map(move |start| (seg as u16, start))
                })
                .collect();
            let held: Vec<Vec<SlotRef>> = par_map(tasks.len(), |t| {
                let (seg, start) = tasks[t];
                let segment = &segments[seg as usize];
                if cancel.is_cancelled() {
                    return Vec::new();
                }
                (start
                    ..start
                        .saturating_add(SLOTS_PER_TASK)
                        .min(segment.slot_count()))
                    .filter_map(|slot| {
                        let key = segment.key(slot);
                        (arrivals.contains_key(&key.column_value()) && set.is_live(seg, slot))
                            .then_some(SlotRef { seg, slot, key })
                    })
                    .collect()
            });
            if cancel.is_cancelled() {
                return Err(ResolveError::Cancelled);
            }
            let held: Vec<SlotRef> = held.into_iter().flatten().collect();
            let with_slot: HashSet<u64> = held.iter().map(|s| s.key.column_value()).collect();
            arrivals.retain(|key, _| with_slot.contains(key));
            unreached = held
                .into_iter()
                .filter(|s| !reached.contains(&s.key.column_value()))
                .collect();
            unreached.sort_unstable();
            unreached.dedup();
        }
        let plan = Arc::new(ScanPlan {
            books,
            arrivals,
            unreached,
            set_generation: set.generation(),
        });
        let mut plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        plans.retain(|p| p.books != plan.books);
        if plans.len() == PLAN_CACHE {
            plans.remove(0);
        }
        plans.push(Arc::clone(&plan));
        Ok(Some(plan))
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
    /// The file's, with the top bit set once a search was planned.
    fn generation(&self) -> u64 {
        let planned = !self
            .plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty();
        self.generation | u64::from(planned) << 63
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        Ok(self.admitted(filters)?.map(|books| {
            books
                .into_iter()
                .map(|b| book_key(self.file.books()[b as usize].id))
                .collect()
        }))
    }

    fn unreached(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        _cancel: &CancellationToken,
    ) -> Result<Vec<SlotRef>, ResolveError> {
        Ok(match self.admitted(filters)? {
            Some(books) => self
                .plan_of(&books)
                .filter(|p| p.set_generation == set_generation)
                .map(|p| p.unreached.clone())
                .unwrap_or_default(),
            None => Vec::new(),
        })
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let admitted = self.admitted(filters)?;
        let plan = admitted.as_deref().and_then(|books| self.plan_of(books));
        let admits = |book: u32| {
            admitted
                .as_ref()
                .is_none_or(|books| books.binary_search(&book).is_ok())
        };
        let mut lines = Vec::new();
        let mut taken: HashSet<(u32, u32)> = HashSet::new();
        let mut unresolved = Vec::new();
        for (h, hit) in hits.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(ResolveError::Cancelled);
            }
            taken.clear();
            let key = hit.key.column_value();
            let mut emitted = 0usize;
            let mut found: Vec<(u32, u32, u8)> = Vec::new();
            let mut missed: Vec<(u32, &RecordRef)> = Vec::new();
            let emit = |lines: &mut Vec<ResolvedLine>, b: u32, line: u32, window: u8| {
                lines.push(self.describe(h, b, line, window));
            };
            // Each record at its hint.
            for record in &hit.records {
                if emitted == MAX_LINES_PER_HIT {
                    break;
                }
                let Some(b) = self.book_index(&record.book).filter(|&b| admits(b)) else {
                    continue;
                };
                let Some(target) = Target::of(record, key) else {
                    continue;
                };
                let block = self.file.block(b as usize);
                let at = (record.hint as usize) < block.lines();
                match at
                    .then(|| target.at(&block, record.hint as usize))
                    .flatten()
                {
                    Some(window) => {
                        if taken.insert((b, record.hint)) {
                            emit(&mut lines, b, record.hint, window);
                            emitted += 1;
                            found.push((b, record.hint, window));
                        }
                    }
                    None => missed.push((b, record)),
                }
            }
            // A record whose line moved: the nearest line of its book that holds it.
            let mut searched = HashSet::new();
            for &(b, record) in &missed {
                if emitted == MAX_LINES_PER_HIT {
                    break;
                }
                let target = Target::of(record, key).expect("checked above");
                if !searched.insert((b, target)) {
                    continue;
                }
                let block = self.file.block(b as usize);
                if let Some(&(line, window)) =
                    Self::nearest(target, &block, b, record.hint, 1, &taken).first()
                {
                    taken.insert((b, line));
                    emit(&mut lines, b, line, window);
                    emitted += 1;
                    found.push((b, line, window));
                }
            }
            // Under a plan, the admitted books the text arrived in.
            if let Some(arrived) = plan.as_ref().and_then(|p| p.arrivals.get(&key)) {
                for &(b, first) in arrived {
                    if emitted == MAX_LINES_PER_HIT {
                        break;
                    }
                    let block = self.file.block(b as usize);
                    let own = Target { key, alias: false };
                    let aliases = hit
                        .records
                        .iter()
                        .filter(|r| r.window == ALIAS_WINDOW)
                        .filter_map(|r| Target::of(r, key));
                    let place = std::iter::once(own).chain(aliases).find_map(|t| {
                        Self::nearest(t, &block, b, first, 1, &taken)
                            .first()
                            .copied()
                    });
                    if let Some((line, window)) = place {
                        taken.insert((b, line));
                        emit(&mut lines, b, line, window);
                        emitted += 1;
                        found.push((b, line, window));
                    }
                }
            }
            // Then each book's other lines of the text, nearest first, listed by line.
            let mut room = MAX_LINES_PER_HIT - emitted;
            for &(b, line, window) in &found {
                if room == 0 {
                    break;
                }
                let block = self.file.block(b as usize);
                let target = if window == ALIAS_WINDOW {
                    match block.first_key(line as usize) {
                        Some(anchor) => Target {
                            key: anchor,
                            alias: true,
                        },
                        None => continue,
                    }
                } else {
                    Target { key, alias: false }
                };
                let mut held = Self::nearest(target, &block, b, line, room, &taken);
                held.sort_unstable();
                room -= held.len();
                for &(other, window) in &held {
                    taken.insert((b, other));
                    emit(&mut lines, b, other, window);
                    emitted += 1;
                }
            }
            if emitted == 0 && !hit.records.is_empty() {
                unresolved.push(h);
            }
        }

        // Texts that left every book their records name: one pass over the file. A filtered
        // plan needs none, as today: an admitted book that holds a text records it or has it
        // among its arrivals.
        if !unresolved.is_empty() && plan.is_none() {
            let mut values = HashSet::new();
            for &h in &unresolved {
                let hit = &hits[h];
                values.insert(hit.key.column_value());
                values.extend(
                    hit.records
                        .iter()
                        .filter(|r| r.window == ALIAS_WINDOW)
                        .filter_map(|r| r.anchor.map(ChunkKey::column_value)),
                );
            }
            let places = self.places(&values, cancel)?;
            for h in unresolved {
                taken.clear();
                let hit = &hits[h];
                let mut emitted = 0usize;
                let mut targets: Vec<Target> = vec![Target {
                    key: hit.key.column_value(),
                    alias: false,
                }];
                targets.extend(
                    hit.records
                        .iter()
                        .filter(|r| r.window == ALIAS_WINDOW)
                        .filter_map(|r| Target::of(r, 0)),
                );
                for target in targets {
                    let Some(list) = places.get(&target.key) else {
                        continue;
                    };
                    let usable = list
                        .iter()
                        .filter(|p| admits(p.book) && (!target.alias || p.ordinal == 0));
                    // A line of each book first, then the books' other lines by book and line.
                    let mut books = HashSet::new();
                    let (firsts, others): (Vec<&Place>, Vec<&Place>) =
                        usable.partition(|p| books.insert(p.book));
                    for p in firsts.into_iter().chain(others) {
                        if emitted == MAX_LINES_PER_HIT {
                            break;
                        }
                        if !taken.insert((p.book, p.line)) {
                            continue;
                        }
                        let window = if target.alias {
                            ALIAS_WINDOW
                        } else {
                            p.ordinal
                        };
                        lines.push(self.describe(h, p.book, p.line, window));
                        emitted += 1;
                    }
                }
            }
        }
        Ok(self.finish_resolved_lines(hits, lines))
    }
}

impl LiveKeySource for KeyFileResolver {
    fn library_version(&self) -> u32 {
        self.file.library_version()
    }

    fn resolve_record(
        &self,
        key: ChunkKey,
        record: &RecordRef,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<RecordRef>>, ResolveError> {
        if cancel.is_cancelled() {
            return Err(ResolveError::Cancelled);
        }
        let Some(b) = self.book_index(&record.book) else {
            return Ok(None);
        };
        let Some(target) = Target::of(record, key.column_value()) else {
            return Ok(Some(Vec::new()));
        };
        let block = self.file.block(b as usize);
        let found = Self::nearest(target, &block, b, record.hint, usize::MAX, &HashSet::new());
        Ok(Some(
            found
                .into_iter()
                .map(|(line, window)| RecordRef {
                    book: Arc::clone(&record.book),
                    hint: line,
                    window,
                    anchor: block.first_key(line as usize).map(narrow_key),
                })
                .collect(),
        ))
    }

    fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError> {
        out.clear();
        let Some(b) = self.book_index(book) else {
            return Ok(false);
        };
        let block = self.file.block(b as usize);
        out.extend(
            (0..block.lines()).map(|line| (line as u32, block.first_key(line).unwrap_or(0))),
        );
        Ok(true)
    }
}
