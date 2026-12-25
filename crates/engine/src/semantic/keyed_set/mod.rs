//! The vector set a device holds: IVF indexes whose ids are the texts' keys
//! ([`ChunkKey::column_value`]), and nothing else of the server's segments.
//!
//! A set is a base index — or one compacted or relisted on the device — and the deltas'
//! indexes after it, oldest first, all on one quantizer. Each **generation** names them in
//! `gen-NNNNNN/set.json` (format [`FORMAT`]); `CURRENT` names the live generation and
//! `PREVIOUS` the one before it, flipped in one rename as for the server's segment sets
//! (`segment_set`), whose directory, lock, recovery and collection this set shares.
//!
//! What ties a code to the lines that hold its text is the host's: a [`KeyCatalog`] over the
//! key file of the generation's library version, which says whether a key is held by a live
//! line (and in which window), which codes the books of a filter hold, and which codes no
//! line holds any more. A **position** numbers every code of a generation: the segments in
//! order, each segment's lists in order, each list's codes in order.
//!
//! | operation | what it needs | what it changes |
//! |---|---|---|
//! | [`KeyedSet::open`] | the directory | nothing, unless it can clean up after a crash |
//! | [`install`] | a release manifest and its IVF files | a new generation |
//! | [`compact`] | the set and its catalog | a new generation of one index |
//! | [`install_retrain`] | a server's retrain release and the catalog | a new generation, every index relisted |
//! | [`info`] | the directory | nothing |
//! | [`scrub`] | the directory | marks a damaged index |

mod compact;
mod install;
mod retrain;
#[cfg(test)]
mod tests;

pub use compact::{compact, KeyedCompactionReport};
pub use install::{install, IvfFiles};
pub use retrain::{
    install_retrain, install_retrain_within, RetrainFile, RetrainFiles, RetrainManifest,
    RetrainReport, RETRAIN_FORMAT, RETRAIN_FORMAT_VERSION,
};

use crate::cancellation::{CancellationToken, SCAN_CHECK_INTERVAL};
use crate::distribution::package::PackageKind;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::ivf::layout::{IvfLayout, Run};
use crate::semantic::ivf::{prefetch, IvfVectors};
use crate::semantic::oxv::occurrence::ALIAS_WINDOW;
use crate::semantic::resolve::{BookSet, VectorHit};
use crate::semantic::segment_set::files::{
    self, corrupted, generation_path, read_pointer, Pointer, PointerFault, SetLock, CURRENT,
    PREVIOUS, SEGMENTS_DIR, SET_FILE,
};
use crate::semantic::segment_set::{
    collect_garbage_of, recover_with, CompactionPolicy, OpenedGeneration, SegmentInfo, SetInfo,
};
use crate::semantic::versioning::{IndexVersion, VectorProvenance};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// `format` of a keyed set's `set.json`.
pub const FORMAT: &str = "otzaria-keyed-set";
/// `format_version` of a keyed set's `set.json`.
pub const FORMAT_VERSION: u32 = 1;
/// The lists every search probes. Fixed, so every machine returns the same hits; passed with
/// each search, so a set whose file stores another `nprobe` (64, before) is searched at this.
/// The Otzaria team measured it on the real library (Otzaria/SeforimSearchEngine#54): recall@10
/// against the f32 truth 0.979 (0.956 at 64), about 19 ms a search (5 at 64).
pub const NPROBE: usize = 256;
/// A filter admitting at most this many of a segment's codes scores every one of them;
/// past it, [`NPROBE`] of the lists it reaches.
pub const EXACT_FILTER_MAX: usize = 20_000;
/// The host's key directory, in a generation's directory: derived from the generation and
/// the key file, rebuilt when missing.
pub const DIRECTORY_FILE: &str = "keys.okd";

/// The codes a filter's books hold, by position, each once, with the smallest window of
/// the admitted lines that use it ([`ALIAS_WINDOW`] for a short line's borrowed vector).
#[derive(Debug, Default)]
pub struct Admitted {
    positions: Vec<u32>,
    roles: Vec<u8>,
    /// What of each segment is admitted: derived once, by the set the catalog describes.
    reached: OnceLock<Vec<Reached>>,
}

/// The codes of one segment a filter admits.
#[derive(Debug, Default)]
struct Reached {
    /// Their runs, in list order, and each run's first index into [`Admitted::positions`].
    runs: Vec<(Run, u32)>,
    /// The lists that hold any, ascending, and each one's first run.
    lists: Vec<(u32, u32)>,
    count: usize,
}

impl Reached {
    /// The runs in the `at`th of its lists.
    fn runs_of(&self, at: usize) -> &[(Run, u32)] {
        let end = self
            .lists
            .get(at + 1)
            .map_or(self.runs.len(), |&(_, first)| first as usize);
        &self.runs[self.lists[at].1 as usize..end]
    }
}

impl Admitted {
    /// From `(position, window)` pairs in any order, repeats allowed.
    pub fn new(mut pairs: Vec<(u32, u8)>) -> Self {
        pairs.sort_unstable();
        pairs.dedup_by_key(|pair| pair.0);
        let (positions, roles) = pairs.into_iter().unzip();
        Self {
            positions,
            roles,
            reached: OnceLock::new(),
        }
    }

    /// From positions ascending, each once, and their roles.
    ///
    /// # Panics
    ///
    /// When the two differ in length.
    pub fn from_sorted(positions: Vec<u32>, roles: Vec<u8>) -> Self {
        assert_eq!(positions.len(), roles.len(), "a role per position");
        debug_assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        Self {
            positions,
            roles,
            reached: OnceLock::new(),
        }
    }

    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    pub fn roles(&self) -> &[u8] {
        &self.roles
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// What the host knows of a generation's codes, from the key file of its library version.
pub trait KeyCatalog: Send + Sync {
    /// The smallest window of the lines that hold `key` — [`ALIAS_WINDOW`] when only short
    /// lines borrow its vector — or `None` when no line holds it: a dead key.
    fn role(&self, key: u64) -> Option<u8>;
    /// The codes the books of `books` use.
    fn admit(&self, books: &BookSet) -> Arc<Admitted>;
    /// Whether some line uses the code at `position`, and it is its key's newest code.
    fn is_live(&self, position: u32) -> bool;
    /// How many of the generation's codes are not live ([`Self::is_live`]).
    fn dead(&self) -> u64;
    /// The first window, in the key file's order, that uses the code at `position`; `None`
    /// for a dead one. Orders a compaction's and a retrain's codes.
    fn ordinal(&self, position: u32) -> Option<u32>;
    /// How many windows the key file holds.
    fn windows(&self) -> u64;
    /// SHA-256 of the key file.
    fn key_file_sha256(&self) -> [u8; 32];
    /// How many books the key file holds.
    fn books(&self) -> u32;
}

/// Where a set finds the catalog of a generation it opens.
pub trait KeyCatalogSource: Send + Sync {
    /// The catalog of `set`'s generation: the same `Arc` for as long as what it is made from
    /// is the same, so a reload tells by it that a generation's catalog was replaced.
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String>;

    /// [`Self::catalog`], every byte it answers from checked first: a compaction or a retrain
    /// drops for good the codes it says no line uses. A source that keeps its catalogs in
    /// files overrides it.
    fn checked_catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        self.catalog(set)
    }
}

/// A file of a segment, as a generation names it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRef {
    /// Relative to the vectors directory.
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// One index of a generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyedSegment {
    /// 32 hex digits: the release's segment id, or the content's for one made here.
    pub id: String,
    pub kind: PackageKind,
    pub from: u32,
    pub to: u32,
    pub index: FileRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<FileRef>,
    pub vectors: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_digest: Option<String>,
    pub provenance: VectorProvenance,
}

/// `gen-NNNNNN/set.json` of a keyed set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct KeyedDocument {
    pub format: String,
    pub format_version: u32,
    pub generation: u64,
    pub identity: IndexVersion,
    pub identity_digest: String,
    pub codec_params_sha256: String,
    pub library_version: u32,
    pub library_release_tag: String,
    pub segments: Vec<KeyedSegment>,
    pub created_at: String,
}

impl KeyedDocument {
    fn check(&self, generation: u64) -> Result<(), String> {
        if self.format != FORMAT || self.format_version != FORMAT_VERSION {
            return Err(format!(
                "it is {} version {}, and this build reads {FORMAT} version {FORMAT_VERSION}",
                self.format, self.format_version
            ));
        }
        if self.generation != generation {
            return Err(format!(
                "it is generation {}, and its pointer names {generation}",
                self.generation
            ));
        }
        if self.identity_digest != self.identity.identity_digest_hex() {
            return Err("its identity digest is not its identity's".to_string());
        }
        let Some(newest) = self.segments.last() else {
            return Err("it names no index".to_string());
        };
        let mut ids = HashSet::new();
        for (index, segment) in self.segments.iter().enumerate() {
            if !files::is_segment_id(&segment.id) || !ids.insert(&segment.id) {
                return Err(format!(
                    "index {index}'s id {:?} is not one, or repeats",
                    segment.id
                ));
            }
            if (index == 0) == (segment.kind == PackageKind::Delta) {
                return Err(format!(
                    "index {index} is a {}, and a set is one base or compacted index followed \
                     by deltas",
                    segment.kind
                ));
            }
            if segment.index.file != index_file(&segment.id)
                || segment
                    .rotation
                    .as_ref()
                    .is_some_and(|rotation| rotation.file != rotation_file(&segment.id))
            {
                return Err(format!("index {index}'s files are not named by its id"));
            }
        }
        if self.library_version != newest.to {
            return Err("its library version is not its newest index's".to_string());
        }
        Ok(())
    }
}

/// `segments/<id>.ivf.faiss`.
pub(crate) fn index_file(id: &str) -> String {
    format!("{SEGMENTS_DIR}/{id}.ivf.faiss")
}

/// `segments/<id>.ivf.rot`.
pub(crate) fn rotation_file(id: &str) -> String {
    format!("{SEGMENTS_DIR}/{id}.ivf.rot")
}

/// The error for a file a set names that could not be used: damage when it is missing,
/// otherwise the disk's own.
fn unreadable(context: String, source: std::io::Error) -> SemanticSearchError {
    if source.kind() == std::io::ErrorKind::NotFound {
        corrupted(format!("{context}: {source}")).into()
    } else {
        ArtifactError::Io { context, source }.into()
    }
}

/// The error for a pointer of the set at `dir` that was not read.
fn no_pointer(dir: &Path, fault: PointerFault) -> SemanticSearchError {
    match fault.io {
        Some(kind) => unreadable(
            dir.display().to_string(),
            std::io::Error::new(kind, fault.reason),
        ),
        None => corrupted(format!("{}: {fault}", dir.display())).into(),
    }
}

/// The error for an index a generation names that did not open: bytes that are not an index
/// this build reads are damage, since the install read them.
fn not_opened(error: VectorStoreError) -> SemanticSearchError {
    match error {
        VectorStoreError::OpenFailed { reason } => corrupted(reason).into(),
        VectorStoreError::Unreadable { context, source } => unreadable(context, source),
        other => other.into(),
    }
}

/// The document `pointer` names, checked against its digest and itself.
pub(crate) fn read_document(
    dir: &Path,
    pointer: &Pointer,
) -> Result<KeyedDocument, SemanticSearchError> {
    let path = dir.join(&pointer.set);
    let bytes = std::fs::read(&path)
        .map_err(|error| unreadable(format!("reading {}", path.display()), error))?;
    let damaged = |reason: String| corrupted(format!("{}: {reason}", path.display()));
    if files::sha256_hex(&bytes) != pointer.set_sha256 {
        return Err(damaged("not the document its pointer names".to_string()).into());
    }
    let document: KeyedDocument =
        serde_json::from_slice(&bytes).map_err(|error| damaged(error.to_string()))?;
    document.check(pointer.generation).map_err(damaged)?;
    Ok(document)
}

pub(crate) fn segment_ids(dir: &Path, pointer: &Pointer) -> Result<Vec<String>, String> {
    Ok(read_document(dir, pointer)
        .map_err(|error| error.to_string())?
        .segments
        .into_iter()
        .map(|segment| segment.id)
        .collect())
}

pub(crate) fn recover(dir: &Path) -> Result<(), ArtifactError> {
    recover_with(dir, &segment_ids)
}

pub(crate) fn collect_garbage(dir: &Path) {
    collect_garbage_of(dir, &segment_ids, |_| 0);
}

/// Whether the set at `dir` is a keyed set: what `CURRENT` — or `PREVIOUS` — names declares
/// [`FORMAT`].
pub fn is_keyed(dir: &Path) -> bool {
    [CURRENT, PREVIOUS].into_iter().any(|name| {
        let Ok(Some(pointer)) = read_pointer(dir, name) else {
            return false;
        };
        std::fs::read(dir.join(&pointer.set))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|document| document["format"] == FORMAT)
    })
}

fn segment_infos(document: &KeyedDocument) -> Vec<SegmentInfo> {
    document
        .segments
        .iter()
        .map(|segment| SegmentInfo {
            id: segment.id.clone(),
            kind: segment.kind,
            from_library_version: segment.from,
            to_library_version: segment.to,
            slots: segment.vectors,
            slots_dead: 0,
            foreign_unresolved: 0,
            size: segment.index.size + segment.rotation.as_ref().map_or(0, |r| r.size),
            sha256: segment.index.sha256.clone(),
            provenance: segment.provenance.clone(),
        })
        .collect()
}

/// What the set's generation is, `dead` of its codes no line uses.
fn info_of(document: &KeyedDocument, dead: u64, recovered_from_previous: bool) -> SetInfo {
    let segments = segment_infos(document);
    let slots: u64 = segments.iter().map(|segment| segment.slots).sum();
    let mut info = SetInfo {
        generation: document.generation,
        identity: document.identity.clone(),
        identity_digest: document.identity_digest.clone(),
        codec_params_sha256: document.codec_params_sha256.clone(),
        library_version: document.library_version,
        library_release_tag: document.library_release_tag.clone(),
        bytes_on_disk: segments.iter().map(|segment| segment.size).sum(),
        segments,
        slots_live: slots.saturating_sub(dead),
        slots_dead: dead,
        needs_compaction: false,
        recovered_from_previous,
    };
    info.needs_compaction = CompactionPolicy::default().wants(&info).is_some();
    info
}

/// What is installed at `dir`, without opening an index: `None` when nothing is.
/// No code counts as dead: [`info_counting`] is told which are.
pub fn info(dir: &Path) -> Result<Option<SetInfo>, SemanticSearchError> {
    info_counting(dir, &|_, _| None)
}

/// [`info`], `dead` giving how many of a generation's codes no line uses, from its directory
/// and how many it holds; `None` counts none.
pub fn info_counting(
    dir: &Path,
    dead: &dyn Fn(&Path, u64) -> Option<u64>,
) -> Result<Option<SetInfo>, SemanticSearchError> {
    across_flips(dir, || info_once(dir, dead))
}

/// Flips by another process an open or [`info`] may meet before it gives up.
const FLIP_RETRIES: usize = 3;

/// `read` again while `CURRENT` changes under it: another process's install or compaction
/// may collect the generation it was reading.
fn across_flips<T>(
    dir: &Path,
    mut read: impl FnMut() -> Result<T, SemanticSearchError>,
) -> Result<T, SemanticSearchError> {
    let mut before = read_pointer(dir, CURRENT);
    for _ in 0..FLIP_RETRIES {
        match read() {
            Err(error) => {
                let now = read_pointer(dir, CURRENT);
                if now == before {
                    return Err(error);
                }
                before = now;
            }
            read => return read,
        }
    }
    read()
}

#[cfg(test)]
thread_local! {
    /// Run once on this thread between a read of the pointers and of their generations.
    pub(crate) static BETWEEN_READS: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

fn between_reads() {
    #[cfg(test)]
    if let Some(then) = BETWEEN_READS.with(|hook| hook.borrow_mut().take()) {
        then();
    }
}

fn info_once(
    dir: &Path,
    dead: &dyn Fn(&Path, u64) -> Option<u64>,
) -> Result<Option<SetInfo>, SemanticSearchError> {
    let current = read_pointer(dir, CURRENT);
    let previous = read_pointer(dir, PREVIOUS);
    between_reads();
    let read = |pointer: &Pointer| {
        read_document(dir, pointer).and_then(|document| match condemnation(dir, &document) {
            Some(reason) => Err(corrupted(reason).into()),
            None => Ok(document),
        })
    };
    let info_of = |document: &KeyedDocument, recovered: bool| {
        let vectors: u64 = document
            .segments
            .iter()
            .map(|segment| segment.vectors)
            .sum();
        let dead = dead(&generation_path(dir, document.generation), vectors);
        info_of(document, dead.unwrap_or(0), recovered)
    };
    match (current, previous) {
        (Ok(None), Ok(None)) => Ok(None),
        (current, previous) => {
            let first = match current {
                Ok(Some(pointer)) => match read(&pointer) {
                    Ok(document) => return Ok(Some(info_of(&document, false))),
                    Err(error) => error,
                },
                Ok(None) => corrupted(format!("{}: there is no CURRENT", dir.display())).into(),
                Err(fault) => no_pointer(dir, fault),
            };
            match previous {
                Ok(Some(pointer)) if first.is_damage() => match read(&pointer) {
                    Ok(document) => Ok(Some(info_of(&document, true))),
                    Err(_) => Err(first),
                },
                _ => Err(first),
            }
        }
    }
}

/// Why a verdict condemns `document`, if one does.
fn condemnation(dir: &Path, document: &KeyedDocument) -> Option<String> {
    document.segments.iter().find_map(|segment| {
        files::verdict_against(dir, &segment.id, &segment.index.sha256).map(|verdict| {
            format!(
                "index {} does not hold the bytes this generation names, as a scrub found ({}); \
                 the set has to be installed again",
                segment.id, verdict.reason
            )
        })
    })
}

/// One index of an open generation.
struct OpenSegment {
    id: String,
    vectors: IvfVectors,
    /// Each list's first position in the segment, and the segment's count last.
    starts: Box<[u32]>,
    #[cfg(feature = "faiss-ivf")]
    faiss: crate::semantic::ivf::faiss::FaissIvf,
    /// The centroids, then each list, once asked for ahead.
    prefetched: Box<[AtomicBool]>,
}

impl OpenSegment {
    fn layout(&self) -> &IvfLayout {
        self.vectors.layout()
    }

    /// Where the code at `position` of the segment is: `(list, offset)`.
    fn locate(&self, position: u32) -> Option<(usize, usize)> {
        if position >= self.starts[self.starts.len() - 1] {
            return None;
        }
        let list = self.starts.partition_point(|&start| start <= position) - 1;
        Some((list, (position - self.starts[list]) as usize))
    }

    /// The `nprobe` lists nearest `query` (in the index's space), best first.
    fn coarse(&self, query: &[f32], nprobe: usize) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        #[cfg(feature = "faiss-ivf")]
        {
            self.faiss.coarse(query, nprobe)
        }
        #[cfg(not(feature = "faiss-ivf"))]
        {
            let layout = self.layout();
            if query.len() != layout.dim() {
                return Err(VectorStoreError::DimensionMismatch {
                    store_dim: layout.dim() as u32,
                    vector_dim: query.len() as u32,
                });
            }
            let mut lists: Vec<(u32, f32)> = (0..layout.nlist())
                .map(|list| {
                    let score =
                        crate::semantic::oxv::kernel::dot_f32(query, layout.centroid_bytes(list));
                    (list as u32, score)
                })
                .collect();
            let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            let nprobe = nprobe.clamp(1, lists.len());
            if lists.len() > nprobe {
                lists.select_nth_unstable_by(nprobe, order);
                lists.truncate(nprobe);
            }
            lists.sort_unstable_by(order);
            Ok(lists)
        }
    }

    /// The best `k` codes for `query` (in the index's space) in `lists`, as [`Self::coarse`]
    /// gives them: `(key, score)`, best first.
    fn search(
        &self,
        query: &[f32],
        k: usize,
        lists: &[(u32, f32)],
    ) -> Result<Vec<(u64, f32)>, VectorStoreError> {
        #[cfg(feature = "faiss-ivf")]
        {
            Ok(self
                .faiss
                .search_lists(query, k, lists)?
                .into_iter()
                .map(|(id, score)| (id as u64, score))
                .collect())
        }
        #[cfg(not(feature = "faiss-ivf"))]
        {
            let layout = self.layout();
            let scorer = layout.scorer(query)?;
            let mut found = Vec::new();
            let mut scores = Vec::new();
            for &(list, _) in lists {
                let list = list as usize;
                scores.clear();
                scorer.score_run(list, 0, layout.list_len(list), &mut scores);
                found.extend(
                    layout
                        .ids(list)
                        .iter()
                        .map(|id| id as u64)
                        .zip(scores.iter().copied()),
                );
            }
            let order = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if found.len() > k {
                found.select_nth_unstable_by(k, order);
                found.truncate(k);
            }
            found.sort_unstable_by(order);
            Ok(found)
        }
    }

    fn prefetch_lists(&self, lists: &[(u32, f32)]) {
        // A residual code is scored with its list's centroid.
        if self.layout().by_residual() {
            self.prefetch_centroids();
        }
        let cold = lists
            .iter()
            .map(|&(list, _)| list as usize)
            .filter(|&list| !self.prefetched[list + 1].swap(true, Ordering::Relaxed));
        let layout = self.layout();
        layout.willneed(prefetch::lists(layout, cold, true));
    }

    fn prefetch_centroids(&self) {
        if !self.prefetched[0].swap(true, Ordering::Relaxed) {
            let layout = self.layout();
            layout.willneed([prefetch::centroids(layout)]);
        }
    }
}

/// One generation of a keyed set, open for searches.
pub struct KeyedSet {
    dir: PathBuf,
    pointer: Pointer,
    document: KeyedDocument,
    segments: Vec<OpenSegment>,
    /// Each segment's first position in the generation, and the generation's count last.
    bases: Box<[u32]>,
    catalog: Option<Arc<dyn KeyCatalog>>,
    info: SetInfo,
}

impl std::fmt::Debug for KeyedSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyedSet")
            .field("dir", &self.dir)
            .field("generation", &self.document.generation)
            .field("segments", &self.segments.len())
            .finish_non_exhaustive()
    }
}

/// One code a search keeps: its rank, key and place.
#[derive(Clone, Copy)]
struct Found {
    score: f32,
    penalty: f32,
    key: u64,
    window: u8,
    seg: u16,
    position: u32,
}

fn better(a: &Found, b: &Found) -> std::cmp::Ordering {
    b.score
        .total_cmp(&a.score)
        .then(a.key.cmp(&b.key))
        .then(a.seg.cmp(&b.seg))
        .then(a.position.cmp(&b.position))
}

/// What one index was asked for, and gave: `(key, score)`, best first.
struct Fetched {
    asked: usize,
    hits: Vec<(u64, f32)>,
}

/// What of the fetched codes is live and can be among the best.
struct Ranked {
    found: Vec<Found>,
    /// Each index's live codes, as far as the ranking went.
    live: Vec<usize>,
    /// The last of the best `k`'s score, once there are `k`.
    worst: Option<f32>,
}

/// A score with a total order, for a heap.
#[derive(Clone, Copy, PartialEq)]
struct OrderedScore(f32);

impl Eq for OrderedScore {}

impl PartialOrd for OrderedScore {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedScore {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn best(mut found: Vec<Found>, k: usize) -> Vec<Found> {
    if found.len() > k {
        found.select_nth_unstable_by(k, better);
        found.truncate(k);
    }
    found.sort_unstable_by(better);
    found
}

fn narrow(key: u64) -> ChunkKey {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&key.to_be_bytes());
    ChunkKey(bytes)
}

/// The penalties a search takes off a code's score by the role of its best line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalties {
    pub window: f32,
    pub alias: f32,
}

impl Penalties {
    fn of(&self, window: u8) -> f32 {
        match window {
            0 => 0.0,
            ALIAS_WINDOW => self.alias,
            _ => self.window,
        }
    }

    fn check(&self) -> Result<(), VectorStoreError> {
        if [self.window, self.alias]
            .iter()
            .any(|penalty| !penalty.is_finite() || *penalty < 0.0)
        {
            return Err(VectorStoreError::SearchFailed {
                reason: "penalties must be finite and nonnegative".to_string(),
            });
        }
        Ok(())
    }
}

impl KeyedSet {
    /// Open the generation `CURRENT` names — or `PREVIOUS`'s when it is damaged — after
    /// cleaning up what a crash left, when the lock is free.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] for damage
    /// ([`is_damage`](SemanticSearchError::is_damage)); [`ArtifactError::Io`] for a file the
    /// system would not give; [`ArtifactError::MetadataUnusable`] when nothing is installed.
    pub fn open(dir: &Path) -> Result<Self, SemanticSearchError> {
        if let Ok(Some(_lock)) = SetLock::try_take(dir) {
            if let Err(error) = recover(dir) {
                log::warn!("Recovery of {} did not finish: {error}", dir.display());
            }
        }
        Self::open_unlocked(dir)
    }

    /// The same open, without the lock, recovery or collection: what a reader beside a
    /// session that opened the set uses. A generation another process collects while it is
    /// being opened is passed over for the one `CURRENT` names then.
    pub fn open_without_recovery(dir: &Path) -> Result<Self, SemanticSearchError> {
        Self::open_unlocked(dir)
    }

    pub(crate) fn open_unlocked(dir: &Path) -> Result<Self, SemanticSearchError> {
        across_flips(dir, || Self::open_once(dir))
    }

    fn open_once(dir: &Path) -> Result<Self, SemanticSearchError> {
        let current = read_pointer(dir, CURRENT);
        let previous = read_pointer(dir, PREVIOUS);
        between_reads();
        let first = match current {
            Ok(Some(pointer)) => match Self::open_generation(dir, &pointer) {
                Ok(set) => return Ok(set),
                Err(error) => error,
            },
            Ok(None) => {
                if !matches!(previous, Ok(Some(_))) {
                    return Err(ArtifactError::MetadataUnusable {
                        path: dir.join(CURRENT).display().to_string(),
                        reason: "no vector set is installed here".to_string(),
                    }
                    .into());
                }
                corrupted(format!(
                    "{}: there is a PREVIOUS and no CURRENT",
                    dir.display()
                ))
                .into()
            }
            Err(fault) => no_pointer(dir, fault),
        };
        match previous {
            // A file held or refused now is there the next time: only damage falls back.
            Ok(Some(pointer)) if first.is_damage() => match Self::open_generation(dir, &pointer) {
                Ok(mut set) => {
                    log::warn!(
                        "{}: CURRENT does not open ({first}); serving PREVIOUS",
                        dir.display()
                    );
                    set.info.recovered_from_previous = true;
                    Ok(set)
                }
                Err(_) => Err(first),
            },
            _ => Err(first),
        }
    }

    fn open_generation(dir: &Path, pointer: &Pointer) -> Result<Self, SemanticSearchError> {
        let document = read_document(dir, pointer)?;
        if let Some(reason) = condemnation(dir, &document) {
            return Err(corrupted(reason).into());
        }
        let mut segments = Vec::with_capacity(document.segments.len());
        let mut bases = Vec::with_capacity(document.segments.len() + 1);
        let mut total = 0u64;
        for entry in &document.segments {
            let path = dir.join(&entry.index.file);
            let disagree = |what: String| -> SemanticSearchError {
                corrupted(format!(
                    "index {} is not the one its set names: {what}",
                    entry.id
                ))
                .into()
            };
            let size = std::fs::metadata(&path)
                .map_err(|error| unreadable(format!("reading {}", path.display()), error))?
                .len();
            if size != entry.index.size {
                return Err(disagree(format!("{size} bytes, not {}", entry.index.size)));
            }
            let vectors = IvfVectors::open(&path).map_err(not_opened)?;
            let layout = vectors.layout();
            if layout.ntotal() != entry.vectors {
                return Err(disagree(format!(
                    "{} vectors, not {}",
                    layout.ntotal(),
                    entry.vectors
                )));
            }
            if vectors.rotated() != entry.rotation.is_some() {
                return Err(disagree("its rotation is not the one named".to_string()));
            }
            if !layout.kind().scores_alone() {
                return Err(disagree(format!("it holds {} codes", layout.kind())));
            }
            if layout.dim() != document.identity.model.embedding_dim as usize {
                return Err(disagree(format!("its width is {}", layout.dim())));
            }
            if let Some(first) = segments.first() {
                let first: &OpenSegment = first;
                if !layout.same_quantizer(first.layout()) {
                    return Err(disagree("it is not on the base's quantizer".to_string()));
                }
                if vectors.rotation_crc32() != first.vectors.rotation_crc32() {
                    return Err(disagree("its rotation is not the base's".to_string()));
                }
            }
            let mut starts = Vec::with_capacity(layout.nlist() + 1);
            let mut at = 0u32;
            for list in 0..layout.nlist() {
                starts.push(at);
                at += layout.list_len(list) as u32;
            }
            starts.push(at);
            bases.push(total as u32);
            total += layout.ntotal();
            if total > u64::from(u32::MAX) {
                return Err(disagree(
                    "the set holds more codes than positions".to_string(),
                ));
            }
            let prefetched = (0..=layout.nlist())
                .map(|_| AtomicBool::new(false))
                .collect();
            #[cfg(feature = "faiss-ivf")]
            let faiss = crate::semantic::ivf::faiss::FaissIvf::open(&path).map_err(|error| {
                match error {
                    // Its bytes were just read as an index above: the system refused FAISS
                    // the file, its mapping or memory.
                    VectorStoreError::OpenFailed { reason } => {
                        SemanticSearchError::from(ArtifactError::Io {
                            context: "opening an index with FAISS".to_string(),
                            source: std::io::Error::other(reason),
                        })
                    }
                    other => not_opened(other),
                }
            })?;
            segments.push(OpenSegment {
                id: entry.id.clone(),
                vectors,
                starts: starts.into_boxed_slice(),
                #[cfg(feature = "faiss-ivf")]
                faiss,
                prefetched,
            });
        }
        bases.push(total as u32);
        let info = info_of(&document, 0, false);
        Ok(Self {
            dir: dir.to_path_buf(),
            pointer: pointer.clone(),
            document,
            segments,
            bases: bases.into_boxed_slice(),
            catalog: None,
            info,
        })
    }

    /// Ties the set to `catalog`, which describes this generation's codes; searches need one.
    pub fn attach(&mut self, catalog: Arc<dyn KeyCatalog>) {
        self.info = info_of(
            &self.document,
            catalog.dead(),
            self.info.recovered_from_previous,
        );
        self.catalog = Some(catalog);
    }

    pub fn catalog(&self) -> Option<&Arc<dyn KeyCatalog>> {
        self.catalog.as_ref()
    }

    fn catalog_or_refuse(&self) -> Result<&Arc<dyn KeyCatalog>, VectorStoreError> {
        self.catalog
            .as_ref()
            .ok_or_else(|| VectorStoreError::SearchFailed {
                reason: format!(
                    "{}: generation {} has no key catalog attached",
                    self.dir.display(),
                    self.generation()
                ),
            })
    }

    pub fn info(&self) -> &SetInfo {
        &self.info
    }

    pub fn generation(&self) -> u64 {
        self.document.generation
    }

    pub fn library_version(&self) -> u32 {
        self.document.library_version
    }

    pub fn identity(&self) -> &IndexVersion {
        &self.document.identity
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn pointer(&self) -> &Pointer {
        &self.pointer
    }

    pub(crate) fn document(&self) -> &KeyedDocument {
        &self.document
    }

    pub(crate) fn opened_generation(&self) -> OpenedGeneration {
        OpenedGeneration::of(self.pointer.clone())
    }

    /// The directory of the generation: where the host keeps what it derives from it.
    pub fn generation_dir(&self) -> PathBuf {
        generation_path(&self.dir, self.generation())
    }

    /// Whether the indexes hold their vectors rotated.
    pub fn rotated(&self) -> bool {
        self.segments[0].vectors.rotated()
    }

    /// The width of the vectors.
    pub fn dim(&self) -> usize {
        self.segments[0].layout().dim()
    }

    /// Every code of the generation.
    pub fn positions(&self) -> u32 {
        self.bases[self.bases.len() - 1]
    }

    /// The generation's indexes, oldest first: their ids, and what they hold.
    pub fn segment_ids(&self) -> impl Iterator<Item = &str> {
        self.segments.iter().map(|segment| segment.id.as_str())
    }

    /// Index `seg`'s layout: its lists and their ids.
    pub fn layout(&self, seg: usize) -> &IvfLayout {
        self.segments[seg].layout()
    }

    /// Each segment's first position, and the generation's count last.
    pub fn bases(&self) -> &[u32] {
        &self.bases
    }

    /// `(segment, position in it)` of a generation's position.
    pub fn split(&self, position: u32) -> Option<(u16, u32)> {
        if position >= self.positions() {
            return None;
        }
        let seg = self.bases.partition_point(|&base| base <= position) - 1;
        Some((seg as u16, position - self.bases[seg]))
    }

    /// The key of the code at `position` of segment `seg`.
    pub fn key_at(&self, seg: u16, position: u32) -> Option<u64> {
        let segment = self.segments.get(seg as usize)?;
        let (list, offset) = segment.locate(position)?;
        Some(segment.layout().ids(list).get(offset) as u64)
    }

    /// The vector of the code at `position` of segment `seg`, when it holds `key`; decoded
    /// as the index scores it.
    pub fn decode(&self, seg: u16, position: u32, key: ChunkKey) -> Option<Vec<f32>> {
        let segment = self.segments.get(seg as usize)?;
        let (list, offset) = segment.locate(position)?;
        if !key.same_text(narrow(segment.layout().ids(list).get(offset) as u64)) {
            return None;
        }
        let mut out = vec![0f32; segment.layout().dim()];
        segment.vectors.decode(list, offset, &mut out);
        Some(out)
    }

    /// The best `top_k` codes for `query`, a unit vector of the set's width, in the books
    /// `books` admits when given: each its key's best, ranked by score less the penalty of
    /// its best line's role; a key no line holds is passed over.
    ///
    /// Unfiltered, each index's [`NPROBE`] nearest lists are searched for
    /// `max(4k, k + 64)` candidates, and for more while dead or superseded codes take the
    /// place of live ones that could still enter. Filtered, each index scores the codes the
    /// books use ([`KeyCatalog::admit`]) — all of them up to [`EXACT_FILTER_MAX`], and past that those
    /// in the [`NPROBE`] lists nearest the query among the lists that hold any.
    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        books: Option<&BookSet>,
        penalties: Penalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, VectorStoreError> {
        cancel.scan_checkpoint(0)?;
        penalties.check()?;
        if query.len() != self.dim() {
            return Err(VectorStoreError::DimensionMismatch {
                store_dim: self.dim() as u32,
                vector_dim: query.len() as u32,
            });
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let catalog = self.catalog_or_refuse()?;
        let found = match books {
            None => self.search_all(query, top_k, catalog.as_ref(), penalties, cancel)?,
            Some(books) => {
                let admitted = catalog.admit(books);
                self.search_admitted(query, &admitted, penalties, EXACT_FILTER_MAX, cancel)?
            }
        };
        Ok(best(found, top_k)
            .into_iter()
            .map(|found| VectorHit {
                window_penalty: penalties.window,
                applied_penalty: found.penalty,
                score: found.score,
                key: narrow(found.key),
                records: Vec::new(),
                window: found.window,
                seg: found.seg,
                slot: found.position,
            })
            .collect())
    }

    fn search_all(
        &self,
        query: &[f32],
        k: usize,
        catalog: &dyn KeyCatalog,
        penalties: Penalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<Found>, VectorStoreError> {
        let candidates = (4 * k).max(k + 64);
        // One quantizer and one rotation serve every index, so the query is carried to their
        // space, and the lists ranked for it, once.
        let first = &self.segments[0];
        let index_query = first.vectors.index_query(query);
        first.prefetch_centroids();
        let lists = first.coarse(&index_query, NPROBE)?;
        let mut fetched = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            cancel.check_scan_cancelled()?;
            segment.prefetch_lists(&lists);
            fetched.push(Fetched {
                asked: candidates,
                hits: segment.search(&index_query, candidates, &lists)?,
            });
        }
        loop {
            let ranked = self.rank(&fetched, k, catalog, penalties);
            let mut complete = true;
            for (seg, segment) in self.segments.iter().enumerate() {
                let held = &fetched[seg];
                let codes = segment.layout().ntotal() as usize;
                let Some(&(_, last)) = held.hits.last() else {
                    continue;
                };
                // Complete: as many live codes as were asked for, or no code left, or none
                // left that could still enter.
                if ranked.live[seg] >= candidates
                    || held.hits.len() < held.asked
                    || held.asked >= codes
                    || ranked.worst.is_some_and(|worst| worst > last)
                {
                    continue;
                }
                cancel.check_scan_cancelled()?;
                let asked = (2 * held.asked).min(codes);
                fetched[seg] = Fetched {
                    asked,
                    hits: segment.search(&index_query, asked, &lists)?,
                };
                complete = false;
            }
            if complete {
                return Ok(ranked.found);
            }
        }
    }

    /// The live codes among each index's `fetched` that can be among the best `k`: a key a
    /// later delta shipped again served by its newest code.
    fn rank(
        &self,
        fetched: &[Fetched],
        k: usize,
        catalog: &dyn KeyCatalog,
        penalties: Penalties,
    ) -> Ranked {
        let mut pool: Vec<(f32, u64, u16)> = Vec::new();
        let mut newest: std::collections::HashMap<u64, u16> = std::collections::HashMap::new();
        for (seg, held) in fetched.iter().enumerate().rev() {
            for &(key, raw) in &held.hits {
                newest.entry(key).or_insert(seg as u16);
                pool.push((raw, key, seg as u16));
            }
        }
        pool.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // Best raw score first: a penalty only lowers a score, so once `k` hits score at
        // least the next raw score, no later candidate enters, and its role is not asked.
        let mut kept: std::collections::BinaryHeap<std::cmp::Reverse<OrderedScore>> =
            std::collections::BinaryHeap::new();
        let mut found = Vec::new();
        let mut live = vec![0usize; fetched.len()];
        for (raw, key, seg) in pool {
            if kept.len() == k && kept.peek().is_some_and(|worst| worst.0 .0 > raw) {
                break;
            }
            if newest.get(&key) != Some(&seg) {
                continue;
            }
            newest.remove(&key);
            let Some(window) = catalog.role(key) else {
                continue;
            };
            live[seg as usize] += 1;
            let score = raw - penalties.of(window);
            kept.push(std::cmp::Reverse(OrderedScore(score)));
            if kept.len() > k {
                kept.pop();
            }
            found.push(Found {
                score,
                penalty: penalties.of(window),
                key,
                window,
                seg,
                // FAISS names no code's place.
                position: u32::MAX,
            });
        }
        Ranked {
            worst: kept
                .peek()
                .filter(|_| kept.len() == k)
                .map(|worst| worst.0 .0),
            found,
            live,
        }
    }

    /// What of each segment `admitted` admits.
    fn reached<'a>(&self, admitted: &'a Admitted) -> &'a [Reached] {
        admitted.reached.get_or_init(|| {
            let mut out: Vec<Reached> = self.segments.iter().map(|_| Reached::default()).collect();
            let mut seg = 0usize;
            let mut list = 0usize;
            for (index, &position) in admitted.positions.iter().enumerate() {
                while seg + 1 < self.bases.len() - 1 && position >= self.bases[seg + 1] {
                    seg += 1;
                    list = 0;
                }
                let Some(segment) = self.segments.get(seg) else {
                    break;
                };
                let local = position - self.bases[seg];
                if local >= segment.starts[segment.starts.len() - 1] {
                    continue;
                }
                while segment.starts[list + 1] <= local {
                    list += 1;
                }
                let offset = local - segment.starts[list];
                let reached = &mut out[seg];
                reached.count += 1;
                if reached
                    .lists
                    .last()
                    .is_none_or(|&(last, _)| last as usize != list)
                {
                    reached.lists.push((list as u32, reached.runs.len() as u32));
                }
                match reached.runs.last_mut() {
                    Some((run, _))
                        if run.list as usize == list && run.offset + run.count == offset =>
                    {
                        run.count += 1;
                    }
                    _ => reached.runs.push((
                        Run {
                            list: list as u32,
                            offset,
                            count: 1,
                        },
                        index as u32,
                    )),
                }
            }
            out
        })
    }

    fn search_admitted(
        &self,
        query: &[f32],
        admitted: &Admitted,
        penalties: Penalties,
        exact_max: usize,
        cancel: &CancellationToken,
    ) -> Result<Vec<Found>, VectorStoreError> {
        let first = &self.segments[0];
        let index_query = first.vectors.index_query(query);
        // Every list, best first: ranked once, and only when a segment needs it.
        let mut ranked: Option<Vec<(u32, f32)>> = None;
        let mut found = Vec::new();
        for (seg, reached) in self.reached(admitted).iter().enumerate() {
            cancel.check_scan_cancelled()?;
            if reached.runs.is_empty() {
                continue;
            }
            let segment = &self.segments[seg];
            let layout = segment.layout();
            let kept: Vec<&(Run, u32)> = if reached.count > exact_max {
                if ranked.is_none() {
                    first.prefetch_centroids();
                    ranked = Some(first.coarse(&index_query, layout.nlist())?);
                }
                let mut probed: Vec<usize> = ranked
                    .iter()
                    .flatten()
                    .filter_map(|&(list, _)| {
                        reached
                            .lists
                            .binary_search_by_key(&list, |&(held, _)| held)
                            .ok()
                    })
                    .take(NPROBE)
                    .collect();
                probed.sort_unstable();
                probed
                    .into_iter()
                    .flat_map(|at| reached.runs_of(at))
                    .collect()
            } else {
                reached.runs.iter().collect()
            };
            let plain: Vec<Run> = kept.iter().map(|(run, _)| *run).collect();
            let cold: Vec<Run> = plain
                .iter()
                .filter(|run| !segment.prefetched[run.list as usize + 1].load(Ordering::Relaxed))
                .copied()
                .collect();
            layout.willneed(prefetch::runs(layout, &cold, true));
            let mut scores = Vec::with_capacity(plain.iter().map(|run| run.count as usize).sum());
            layout.scorer(&index_query)?.score_runs(&plain, &mut scores);
            let mut scores = scores.into_iter();
            for (visited, (run, first)) in kept.into_iter().enumerate() {
                if visited.is_multiple_of(SCAN_CHECK_INTERVAL) {
                    cancel.scan_checkpoint(visited)?;
                }
                let ids = layout.ids(run.list as usize);
                for at in 0..run.count {
                    let raw = scores.next().expect("a score per code of the runs");
                    let index = (first + at) as usize;
                    let window = admitted.roles[index];
                    found.push(Found {
                        score: raw - penalties.of(window),
                        penalty: penalties.of(window),
                        key: ids.get((run.offset + at) as usize) as u64,
                        window,
                        seg: seg as u16,
                        position: admitted.positions[index] - self.bases[seg],
                    });
                }
            }
        }
        Ok(found)
    }
}

/// Every file of `set`'s generation against the SHA-256 it names: a code copied from damage
/// would land under a checksum computed afresh.
fn check_sources(set: &KeyedSet, cancel: &CancellationToken) -> Result<(), SemanticSearchError> {
    for entry in &set.document.segments {
        for file in std::iter::once(&entry.index).chain(entry.rotation.as_ref()) {
            let path = set.dir.join(&file.file);
            if files::hash_file(&path, cancel)? != file.sha256 {
                return Err(corrupted(format!(
                    "{} is not the file its generation names; scrub the set",
                    path.display()
                ))
                .into());
            }
        }
    }
    Ok(())
}

/// Files under `staging/`, removed when dropped if they are still there: what a write that
/// failed or was cancelled leaves.
#[derive(Default)]
struct Partials(Vec<PathBuf>);

impl Drop for Partials {
    fn drop(&mut self) {
        for path in &self.0 {
            match crate::semantic::segment_set::retry::remove_file(path) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    log::warn!("{} could not be removed: {error}", path.display());
                }
                _ => {}
            }
        }
    }
}

/// Read every byte of every index of the live generation against the SHA-256 its
/// generation names. An index that fails is condemned by a verdict
/// (`segments/<id>.corrupt`), so every later open passes its generation over, and the scrub
/// returns [`VectorStoreError::Corrupted`].
pub fn scrub(
    dir: &Path,
    cancel: &CancellationToken,
) -> Result<crate::semantic::segment_set::ScrubReport, SemanticSearchError> {
    let started = std::time::Instant::now();
    let set = KeyedSet::open(dir)?;
    let mut bytes = 0u64;
    for entry in &set.document.segments {
        for file in std::iter::once(&entry.index).chain(entry.rotation.as_ref()) {
            let path = dir.join(&file.file);
            let sha256 = files::hash_file(&path, cancel)?;
            bytes += file.size;
            if sha256 != file.sha256 {
                files::damage_found();
                let reason = format!(
                    "{} holds SHA-256 {sha256}, and its generation names {}",
                    path.display(),
                    file.sha256
                );
                let verdict = files::Verdict {
                    sha256: sha256.clone(),
                    reason: reason.clone(),
                };
                let verdict_path = files::verdict_path(dir, &entry.id);
                let json = serde_json::to_vec(&verdict).expect("a verdict serializes");
                files::write_atomically(&verdict_path, &json).map_err(files::io_error(format!(
                    "writing {}",
                    verdict_path.display()
                )))?;
                log::error!("Scrub of {}: {reason}", dir.display());
                return Err(corrupted(reason).into());
            }
        }
    }
    Ok(crate::semantic::segment_set::ScrubReport {
        generation: set.generation(),
        segments: set.segments.len() as u32,
        bytes_checked: bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
        superseded: false,
    })
}

/// [`retire_previous`](crate::semantic::segment_set::retire_previous) for a keyed set: drop
/// `PREVIOUS` once `CURRENT`'s generation opens, if it is still the one `opened` names.
pub fn retire_previous(
    dir: &Path,
    opened: Option<&OpenedGeneration>,
    cancel: &CancellationToken,
) -> Result<crate::semantic::segment_set::RetireReport, SemanticSearchError> {
    cancel.checkpoint()?;
    let _lock = SetLock::take(dir)?;
    let current = match read_pointer(dir, CURRENT) {
        Ok(Some(pointer)) => pointer,
        Ok(None) => {
            return Err(ArtifactError::MetadataUnusable {
                path: dir.join(CURRENT).display().to_string(),
                reason: "no vector set is installed here".to_string(),
            }
            .into())
        }
        Err(fault) => return Err(no_pointer(dir, fault)),
    };
    let previous = read_pointer(dir, PREVIOUS);
    let report = |retired, retired_generation| crate::semantic::segment_set::RetireReport {
        generation: current.generation,
        retired,
        retired_generation,
        bytes_freed: 0,
    };
    if opened.is_some_and(|opened| !opened.names(&current)) || matches!(previous, Ok(None)) {
        return Ok(report(false, None));
    }
    KeyedSet::open_generation(dir, &current)?;
    let retired_generation = previous.ok().flatten().map(|pointer| pointer.generation);
    files::remove_previous(dir).map_err(files::io_error(format!(
        "removing {}",
        dir.join(PREVIOUS).display()
    )))?;
    collect_garbage(dir);
    Ok(report(true, retired_generation))
}

/// The SET_FILE of a generation directory, for the host's own files beside it.
pub fn set_file(generation_dir: &Path) -> PathBuf {
    generation_dir.join(SET_FILE)
}
