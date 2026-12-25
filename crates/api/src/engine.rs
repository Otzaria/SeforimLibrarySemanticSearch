//! An installed vector set, opened through the engine's own coordinator, and one method per
//! capability the host uses.

use crate::error::{Error, Result};
use crate::highlight::{self, Highlight, HighlightRequest, QuickHighlights};
use crate::model::{self, LicenseText};
use crate::resolver::{
    book_id_of, book_key, resolver_for, BookSet, CandidateResolver, ResolveError, ResolvedLine,
    ResolverHook, SearchFilters, SelectedSlot, SlotRef, VectorHit,
};
use crate::update::{Update, UpdateRequest};
use line_keys::DirectorySource;
pub use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::errors::{SemanticSearchError, VectorStoreError};
use otzaria_semantic_search::hybrid::coordinator::{HybridCoordinator, HybridSearchParams};
use otzaria_semantic_search::semantic::embedding::EmbeddingDeployment;
use otzaria_semantic_search::semantic::keyed_set::{self, IvfFiles};
use otzaria_semantic_search::semantic::official_index::{
    readable_store_for, LocalModel, OfficialIndexConfig, OfficialSemanticIndex, ReloadOutcome,
};
use otzaria_semantic_search::semantic::segment_set::{
    CompactionPolicy, InstallExpectation, ReleaseManifest, ScrubReport,
};
use otzaria_semantic_search::semantic::types::SearchMode;
use otzaria_semantic_search::semantic::versioning::{
    IndexVersion, ModelIdentity, ModelPackage, TextIdentity,
};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Instant;

/// The line recipe the server builds the vectors under (`crates/seforim-text`).
pub const LINE_TEXT_VERSION: u32 = 4;
/// The most hits one search returns, and the furthest page offset.
pub const MAX_K: usize = 10_000;
/// Hits a search returns when the request does not say.
pub const DEFAULT_K: usize = 20;

/// What to open: the set directory, and where the ONNX Runtime library is; nothing about the
/// host's library. The query model is the one [`Engine::check_for_updates`] installed for the
/// set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenRequest {
    /// The vector set's directory.
    pub vectors_dir: PathBuf,
    /// The ONNX Runtime shared library; `None` tries `OTZARIA_ONNX_RUNTIME`, then the
    /// platform's file name beside the graph.
    pub onnx_runtime: Option<PathBuf>,
    /// Threads a scan uses; `None` or 0 takes the engine's default.
    pub scan_threads: Option<usize>,
}

impl OpenRequest {
    /// The set at `vectors_dir`, the other fields `None`.
    pub fn new(vectors_dir: impl Into<PathBuf>) -> Self {
        Self {
            vectors_dir: vectors_dir.into(),
            onnx_runtime: None,
            scan_threads: None,
        }
    }
}

/// A search by query text: see [`Engine::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    /// The query text.
    pub query: String,
    /// Hits to return, 1..=[`MAX_K`].
    pub k: usize,
    /// Hits to skip, for the next page.
    pub offset: usize,
    /// `book.id`s the hits may come from; `None` searches every book.
    pub books: Option<Vec<u64>>,
}

impl SearchRequest {
    /// `query` over every book, [`DEFAULT_K`] hits from the first.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            k: DEFAULT_K,
            offset: 0,
            books: None,
        }
    }
}

/// Lines like one line of the library, by its stored vector: no text crosses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarRequest {
    /// The line's `book.id`.
    pub book_id: u64,
    /// The line's `lineIndex` in its book.
    pub line_index: u64,
    /// Hits to return, 1..=[`MAX_K`].
    pub k: usize,
    /// `book.id`s the hits may come from; `None` searches every book.
    pub books: Option<Vec<u64>>,
}

impl SimilarRequest {
    /// Lines like line `line_index` of book `book_id`, over every book, [`DEFAULT_K`] hits.
    pub fn new(book_id: u64, line_index: u64) -> Self {
        Self {
            book_id,
            line_index,
            k: DEFAULT_K,
            books: None,
        }
    }
}

/// When to compact; `None` fields take the engine's defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactPolicy {
    /// Compact once the deltas together are this fraction of the base or more.
    pub max_delta_ratio: Option<f64>,
    /// Compact once the set has more segments than this.
    pub max_segments: Option<u32>,
    /// Compact once this fraction of the vectors is dead.
    pub max_dead_ratio: Option<f64>,
    /// Refuse to start without this many times the output's size free.
    pub min_free_space_factor: Option<f64>,
    /// Compact whatever the thresholds say.
    pub force: Option<bool>,
}

/// One line a search found: the host reads its text by `(book_id, line_index)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// The line's `book.id`.
    pub book_id: u64,
    /// The line's `lineIndex` in its book.
    pub line_index: u64,
    /// The window of the line whose vector matched; 0 is its first.
    pub window: u8,
    /// The similarity the hits are ranked by; higher is nearer.
    pub score: f32,
}

/// What a search or [`Engine::similar`] found.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// The hits, best first.
    pub hits: Vec<SearchHit>,
    /// The set generation searched.
    pub generation: u64,
    /// `false` when the semantic side could not serve the search; `fallback_reason` says why.
    pub semantic_available: bool,
    /// Why the semantic side could not serve it, when it could not.
    pub fallback_reason: Option<String>,
    /// How long the search took, in milliseconds.
    pub latency_ms: u64,
}

/// What an open engine holds: see [`Engine::info`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Info {
    /// The vector set's directory.
    pub vectors_dir: PathBuf,
    /// The open generation.
    pub generation: u64,
    /// The library version the data is for.
    pub library_version: u32,
    /// The release tag of that library version.
    pub library_release_tag: String,
    /// How many books the key file of the open generation holds.
    pub set_books: u32,
    /// The open generation's segments: its base and its deltas.
    pub segments: usize,
    /// Vectors some line uses.
    pub slots_live: u64,
    /// Vectors no line uses any more, which a compaction drops.
    pub slots_dead: u64,
    /// What the segments occupy on disk.
    pub bytes_on_disk: u64,
    /// Whether the default [`CompactPolicy`] would compact the set now.
    pub needs_compaction: bool,
    /// `CURRENT`'s generation could not be opened, and this is `PREVIOUS`'s.
    pub recovered_from_previous: bool,
    /// SHA-256 of the set's identity (text recipe, model and store), as hex.
    pub identity_digest: String,
    /// The model family the vectors are of, as `<repository>@<revision>`.
    pub model_family: String,
    /// The vectors' dimension.
    pub embedding_dim: u32,
    /// Whether the query model is loaded yet.
    pub model_loaded: bool,
    /// The loaded embedding backend's id; `None` before the model is loaded.
    pub embedding_backend: Option<String>,
}

/// What a set directory holds, read without opening it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorsInfo {
    /// The generation `CURRENT` names.
    pub generation: u64,
    /// The library version the data is for.
    pub library_version: u32,
    /// The release tag of that library version.
    pub library_release_tag: String,
    /// The generation's segments: its base and its deltas.
    pub segments: usize,
    /// Vectors some line uses.
    pub slots_live: u64,
    /// What the segments occupy on disk.
    pub bytes_on_disk: u64,
    /// Whether the default [`CompactPolicy`] would compact the set now.
    pub needs_compaction: bool,
    /// The model family the vectors are of, as `<repository>@<revision>`.
    pub model_family: String,
    /// The precisions of the installed models the set accepts; empty when it needs a model
    /// downloaded.
    pub models_installed: Vec<String>,
}

/// The query model an engine opened.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// The model family, as `<repository>@<revision>`.
    pub family_id: String,
    /// SHA-256 of the family's `tokenizer.json`, as hex.
    pub tokenizer_checksum: String,
    /// The package checksum (`otzaria-onnx-package-v1`).
    pub checksum: String,
    /// The package's precision (`"int8"`, `"fp32"`).
    pub quantization: String,
    /// The vectors' dimension.
    pub embedding_dim: u32,
    /// The ONNX graph the engine runs.
    pub graph: PathBuf,
    /// The model's licence and notices, to show the user.
    pub license: Vec<LicenseText>,
}

/// What [`Engine::reload`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadResult {
    /// Whether another generation was opened.
    pub reloaded: bool,
    /// The generation open afterwards.
    pub generation: u64,
}

/// What [`Engine::compact`] did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactResult {
    /// Whether the set was merged.
    pub compacted: bool,
    /// Why it was merged, or why not.
    pub reason: String,
    /// The set's generation afterwards.
    pub generation: u64,
    /// What the segments occupied before.
    pub bytes_before: u64,
    /// What they occupy after.
    pub bytes_after: u64,
    /// Vectors before.
    pub vectors_before: u64,
    /// Vectors after.
    pub vectors_after: u64,
    /// How long it took, in milliseconds.
    pub elapsed_ms: u64,
    /// Whether the engine moved to the compacted generation.
    pub reloaded: bool,
}

/// What [`Engine::verify`] read.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyResult {
    /// The generation read.
    pub generation: u64,
    /// Segments read.
    pub segments: u32,
    /// Bytes read against their checksums.
    pub bytes_checked: u64,
    /// How long it took, in milliseconds.
    pub elapsed_ms: u64,
    /// The set changed while it was read; verify again.
    pub superseded: bool,
}

/// What [`Engine::retire_previous`] did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetireResult {
    /// The generation `CURRENT` names.
    pub generation: u64,
    /// Whether `PREVIOUS` was removed; `false` when there was none.
    pub retired: bool,
    /// The generation `PREVIOUS` named; `None` when there was none, or it did not read.
    pub retired_generation: Option<u64>,
}

/// Texts' lengths as queries: see [`Engine::query_tokens`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryTokens {
    /// Each text's length as a query, special tokens included; 0 for nothing to embed.
    pub counts: Vec<u32>,
    /// The cap a query is cut at.
    pub query_max_tokens: u32,
    /// What an empty query counts: the role prefix and the special tokens.
    pub overhead_tokens: u32,
}

/// An installed vector set, open for search. Every method takes `&self`, so one engine
/// serves many threads.
pub struct Engine {
    pub(crate) coordinator: HybridCoordinator,
    pub(crate) vectors_dir: PathBuf,
    /// Each generation's key directory, opened or built as the engine opens it.
    pub(crate) directories: Arc<DirectorySource>,
    /// The open generation and the key file's resolver of its library version; `None` without
    /// one. Written for the whole of a reload.
    resolver: RwLock<Option<(u64, Arc<dyn CandidateResolver>)>>,
    /// The host's own resolver ([`Engine::set_resolver`]); `None` (the default) uses the key
    /// file's.
    resolver_hook: RwLock<Option<Arc<ResolverHook>>>,
    /// The query model, for the highlight cache's keys.
    model_key: String,
    model: OpenedModel,
    highlights: highlight::Cache,
}

struct OpenedModel {
    spec: ModelSpec,
    license: Vec<String>,
}

/// One search's key file resolver. A reload may come between a search taking its resolver and
/// scanning: the coordinator names the generation it scans to
/// [`CandidateResolver::selected_slots`] first, and every answer from then on is that one's.
pub(crate) struct OpenResolver {
    directories: Arc<DirectorySource>,
    vectors_dir: PathBuf,
    /// The generation it answers for, and that one's resolver.
    of: Mutex<(u64, Arc<dyn CandidateResolver>)>,
}

impl OpenResolver {
    fn now(&self) -> (u64, Arc<dyn CandidateResolver>) {
        self.of
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The generation searched: the one the coordinator scanned, once it has.
    pub(crate) fn set_generation(&self) -> u64 {
        self.now().0
    }

    /// Answers for `generation`, which the caller holds open, from now on.
    fn follow(&self, generation: u64) -> std::result::Result<(), ResolveError> {
        let mut of = self.of.lock().unwrap_or_else(PoisonError::into_inner);
        if of.0 != generation {
            let resolver = resolver_for(&self.directories, &self.vectors_dir, generation)
                .ok_or_else(|| ResolveError::Index {
                    reason: "the vector set changed during the search; search again".into(),
                })?;
            *of = (generation, resolver);
        }
        Ok(())
    }
}

impl CandidateResolver for OpenResolver {
    fn generation(&self) -> u64 {
        self.now().1.generation()
    }

    fn selected_slots(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> std::result::Result<Option<Vec<SelectedSlot>>, ResolveError> {
        self.follow(set_generation)?;
        self.now().1.selected_slots(filters, set_generation, cancel)
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> std::result::Result<Option<BookSet>, ResolveError> {
        self.now().1.admissible_books(filters)
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> std::result::Result<Vec<ResolvedLine>, ResolveError> {
        self.now().1.resolve(hits, filters, cancel)
    }

    fn unreached(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> std::result::Result<Vec<SlotRef>, ResolveError> {
        self.now().1.unreached(filters, set_generation, cancel)
    }
}

/// The host's resolver over `open`, which is told the generation scanned whether or not the
/// host's passes [`CandidateResolver::selected_slots`] on.
struct Hooked {
    open: Arc<OpenResolver>,
    host: Arc<dyn CandidateResolver>,
}

impl CandidateResolver for Hooked {
    fn generation(&self) -> u64 {
        self.host.generation()
    }

    fn selected_slots(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> std::result::Result<Option<Vec<SelectedSlot>>, ResolveError> {
        self.open.follow(set_generation)?;
        self.host.selected_slots(filters, set_generation, cancel)
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> std::result::Result<Option<BookSet>, ResolveError> {
        self.host.admissible_books(filters)
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> std::result::Result<Vec<ResolvedLine>, ResolveError> {
        self.host.resolve(hits, filters, cancel)
    }

    fn unreached(
        &self,
        filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> std::result::Result<Vec<SlotRef>, ResolveError> {
        self.host.unreached(filters, set_generation, cancel)
    }
}

/// `hook`'s resolver over `open`.
pub(crate) fn hooked(open: Arc<OpenResolver>, hook: &ResolverHook) -> Arc<dyn CandidateResolver> {
    let host = hook(open.clone());
    Arc::new(Hooked { open, host })
}

/// `scrub`'s report on the set at `vectors_dir`, and whether `CURRENT` changed while it read;
/// without a report when a generation collected meanwhile stopped it.
fn scrubbed(
    vectors_dir: &Path,
    scrub: impl FnOnce() -> std::result::Result<ScrubReport, SemanticSearchError>,
) -> Result<(Option<ScrubReport>, bool)> {
    let current = || std::fs::read(vectors_dir.join("CURRENT")).ok();
    let before = current();
    let report = scrub();
    let superseded = current() != before;
    match report {
        Ok(report) => Ok((Some(report), superseded)),
        Err(
            error @ (SemanticSearchError::Cancelled
            | SemanticSearchError::VectorStore(VectorStoreError::Corrupted { .. })),
        ) => Err(error.into()),
        Err(_) if superseded => Ok((None, true)),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn check_id(id: u64) -> Result<u64> {
    if id > i64::MAX as u64 {
        Err(Error::Invalid(format!(
            "book id {id} is out of range: ids are 0..=i64::MAX"
        )))
    } else {
        Ok(id)
    }
}

pub(crate) fn check_k(k: usize) -> Result<()> {
    if k == 0 || k > MAX_K {
        return Err(Error::Invalid(format!("k must be 1..={MAX_K}, not {k}")));
    }
    Ok(())
}

/// [`Error::Cancelled`] once `cancel` is.
pub(crate) fn cancel_check(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

pub(crate) fn book_keys(ids: &[u64]) -> Result<Vec<String>> {
    ids.iter().map(|&id| check_id(id).map(book_key)).collect()
}

/// A query model: its graph, the family it belongs to, and which of the family's packages it
/// is.
#[derive(Debug, Clone)]
pub(crate) struct ModelSpec {
    pub graph: PathBuf,
    pub family: ModelIdentity,
    pub package: ModelPackage,
}

impl ModelSpec {
    fn local(&self) -> LocalModel {
        LocalModel::of_family(self.graph.clone(), &self.family, &self.package.quantization)
    }
}

/// The installed model the set at `vectors_dir` accepts; refused with what the set needs and
/// what is there.
fn installed_model(vectors_dir: &Path) -> Result<model::Installed> {
    let info = keyed_set::info(vectors_dir)?.ok_or_else(|| {
        Error::NotFound(format!(
            "no vector set is installed at {}; check for updates first",
            vectors_dir.display()
        ))
    })?;
    let family = info.identity.model;
    let installed = model::installed(vectors_dir);
    if let Some(found) = model::choose(&installed, &family) {
        return Ok(found.clone());
    }
    let list = |packages: Vec<String>| match packages.is_empty() {
        true => "none".to_string(),
        false => packages.join(", "),
    };
    Err(Error::ModelMissing(format!(
        "the vectors at {} need a model of family {} ({}), and the installed models are {}; \
         check for updates to download it",
        vectors_dir.display(),
        family.family_id,
        list(
            family
                .query_packages
                .iter()
                .map(|p| format!("{} {}", p.quantization, p.checksum))
                .collect()
        ),
        list(
            installed
                .iter()
                .map(|m| format!(
                    "{} {} {}",
                    m.record.family_id, m.record.quantization, m.record.checksum
                ))
                .collect()
        ),
    )))
}

/// The family `model_json` declares, and the package at `model_path` as one of its members:
/// for tests that open a fixed model instead of the installed one.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn explicit_model(model_path: &Path, model_json: Option<&str>) -> Result<ModelSpec> {
    use otzaria_semantic_search::semantic::model_package::validate_model;
    let text = match model_json {
        Some(text) => text.to_string(),
        None => {
            let beside = model_path.with_file_name("model.json");
            std::fs::read_to_string(&beside)
                .map_err(|e| Error::Invalid(format!("cannot read {}: {e}", beside.display())))?
        }
    };
    let family: ModelIdentity = serde_json::from_str(&text)
        .map_err(|e| Error::Invalid(format!("model.json is not a model identity: {e}")))?;
    let checksum = validate_model(model_path)
        .map_err(|e| Error::Invalid(e.to_string()))?
        .checksum()
        .to_string();
    let package = family
        .query_packages
        .iter()
        .find(|p| p.checksum == checksum)
        .cloned()
        .ok_or_else(|| {
            Error::Invalid(format!(
                "the model at {} (package {checksum}) is not one of the family's query packages",
                model_path.display()
            ))
        })?;
    Ok(ModelSpec {
        graph: model_path.to_path_buf(),
        family,
        package,
    })
}

impl Engine {
    /// Opens the set at `request.vectors_dir` with the installed query model it accepts;
    /// refused when no set is installed or no installed model fits it (check for updates first).
    pub fn open(request: OpenRequest) -> Result<Self> {
        let found = installed_model(&request.vectors_dir)?;
        let family = keyed_set::info(&request.vectors_dir)?
            .map(|info| info.identity.model)
            .ok_or_else(|| Error::NotFound("the vector set is gone".into()))?;
        Self::open_with(
            request,
            OpenedModel {
                spec: ModelSpec {
                    graph: found.graph(),
                    package: found.package(),
                    family,
                },
                license: found.record.license,
            },
        )
    }

    /// The set at `request.vectors_dir` with the fixed model at `model_path` (its
    /// `model.json` beside it), for tests.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn open_with_model(request: OpenRequest, model_path: &Path) -> Result<Self> {
        Self::open_with(
            request,
            OpenedModel {
                spec: explicit_model(model_path, None)?,
                license: Vec::new(),
            },
        )
    }

    fn open_with(request: OpenRequest, opened: OpenedModel) -> Result<Self> {
        let (family, package) = (&opened.spec.family, &opened.spec.package);
        let model = opened.spec.local();
        let model_key = format!("{}/{}", family.family_id, package.checksum);
        let directories = Arc::new(DirectorySource::new());
        let index = OfficialSemanticIndex::open_keyed(
            OfficialIndexConfig {
                vectors_dir: request.vectors_dir.clone(),
                text: TextIdentity::with_line_text_version(LINE_TEXT_VERSION),
                model,
                deployment: EmbeddingDeployment {
                    onnx_runtime: request.onnx_runtime.clone(),
                    ..Default::default()
                },
                scan_threads: request.scan_threads.and_then(NonZeroUsize::new),
            },
            directories.clone(),
        )?;
        let loaded = &index.identity().model;
        if family.tokenizer_checksum != loaded.tokenizer_checksum {
            return Err(Error::Invalid(format!(
                "model.json declares tokenizer_checksum '{}', and the model and the set have '{}'",
                family.tokenizer_checksum, loaded.tokenizer_checksum
            )));
        }
        let generation = index.generation();
        let resolver = resolver_for(&directories, &request.vectors_dir, generation)
            .map(|resolver| (generation, resolver));
        Ok(Self {
            coordinator: HybridCoordinator::with_official_index(index),
            vectors_dir: request.vectors_dir,
            directories,
            resolver: RwLock::new(resolver),
            resolver_hook: RwLock::new(None),
            model_key,
            model: opened,
            highlights: Default::default(),
        })
    }

    /// Starts fetching and installing updates on its own thread; see [`Update`]. No engine
    /// is needed, and an open one sees the new data after [`Self::reload`].
    pub fn check_for_updates(request: UpdateRequest) -> Update {
        Update::start(request)
    }

    /// What `vectors_dir` holds, without opening it; `None` when nothing is installed.
    pub fn vectors_info(vectors_dir: &Path) -> Result<Option<VectorsInfo>> {
        Ok(line_keys::info(vectors_dir)?.map(|info| VectorsInfo {
            models_installed: model::precisions(vectors_dir, &info.identity.model),
            generation: info.generation,
            library_version: info.library_version,
            library_release_tag: info.library_release_tag,
            segments: info.segments.len(),
            slots_live: info.slots_live,
            bytes_on_disk: info.bytes_on_disk,
            needs_compaction: info.needs_compaction,
            model_family: info.identity.model.family_id,
        }))
    }

    /// The generation of the installed set this engine searches now (it changes on a reload).
    pub fn generation(&self) -> u64 {
        self.coordinator
            .vector_set_info()
            .map_or(0, |info| info.generation)
    }

    /// This engine's resolver for generation `generation`, which is open; refused once it
    /// is not.
    pub(crate) fn resolver_at(&self, generation: u64) -> Result<Arc<dyn CandidateResolver>> {
        let open = self.open_resolver()?;
        open.follow(generation)
            .map_err(|e| Error::NotFound(e.to_string()))?;
        Ok(self.host_resolver(open))
    }

    /// `open` through the host's resolver ([`Self::set_resolver`]), when one is set.
    pub(crate) fn host_resolver(&self, open: Arc<OpenResolver>) -> Arc<dyn CandidateResolver> {
        let hook = self
            .resolver_hook
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match hook {
            Some(hook) => hooked(open, &*hook),
            None => open,
        }
    }

    /// Gives searches the host's own resolver, made by `hook` from the engine's resolver of
    /// the open generation (again after every reload); `None` (the default) goes back to the
    /// engine's. An option: see [`ResolverHook`] for why it is rarely needed. Applies to
    /// [`Self::search`], [`Self::similar`] and the hybrid searches.
    pub fn set_resolver(&self, hook: Option<Arc<ResolverHook>>) {
        *self
            .resolver_hook
            .write()
            .unwrap_or_else(|e| e.into_inner()) = hook;
        self.coordinator.clear_query_cache();
    }

    /// The open generation's key file resolver for one search, with no host hook: it says what
    /// generation the search was of.
    pub(crate) fn open_resolver(&self) -> Result<Arc<OpenResolver>> {
        let open = self
            .resolver
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(of) = open else {
            let version = self
                .coordinator
                .vector_set_info()
                .map_or(String::new(), |info| format!(" {}", info.library_version));
            return Err(Error::NotFound(format!(
                "the vectors at {} have no key file for their library version{version}: \
                 no result can be tied to a line; check for updates",
                self.vectors_dir.display()
            )));
        };
        Ok(Arc::new(OpenResolver {
            directories: self.directories.clone(),
            vectors_dir: self.vectors_dir.clone(),
            of: Mutex::new(of),
        }))
    }

    /// The library version the open data is for; the host compares it with its own
    /// `seforim.db` and decides what to do with results.
    pub fn library_version(&self) -> Result<u32> {
        self.coordinator
            .vector_set_info()
            .map(|info| info.library_version)
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))
    }

    /// What the open set holds, and the query model's state.
    pub fn info(&self) -> Result<Info> {
        let info = self
            .coordinator
            .vector_set_info()
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))?;
        let status = self.coordinator.status();
        Ok(Info {
            vectors_dir: self.vectors_dir.clone(),
            generation: info.generation,
            library_version: info.library_version,
            library_release_tag: info.library_release_tag,
            set_books: status.indexed_book_count,
            segments: info.segments.len(),
            slots_live: info.slots_live,
            slots_dead: info.slots_dead,
            bytes_on_disk: info.bytes_on_disk,
            needs_compaction: info.needs_compaction,
            recovered_from_previous: info.recovered_from_previous,
            identity_digest: info.identity_digest,
            model_family: info.identity.model.family_id,
            embedding_dim: info.identity.model.embedding_dim,
            model_loaded: status.model_loaded,
            embedding_backend: status.embedding_backend,
        })
    }

    /// The query model this engine opened, with its licence.
    pub fn model_info(&self) -> ModelInfo {
        let spec = &self.model.spec;
        ModelInfo {
            family_id: spec.family.family_id.clone(),
            tokenizer_checksum: spec.family.tokenizer_checksum.clone(),
            checksum: spec.package.checksum.clone(),
            quantization: spec.package.quantization.clone(),
            embedding_dim: spec.family.embedding_dim,
            graph: spec.graph.clone(),
            license: model::license_texts(&model_package_dir(&spec.graph), &self.model.license),
        }
    }

    /// Opens the generation `CURRENT` names now, after an update or a compaction, or the open
    /// one again when its key file or key extras were fetched again. Vectors
    /// that need another model are refused: open the engine again.
    pub fn reload(&self) -> Result<ReloadResult> {
        if let Some(info) = keyed_set::info(&self.vectors_dir)? {
            if !info
                .identity
                .model
                .query_packages
                .contains(&self.model.spec.package)
            {
                return Err(Error::Invalid(format!(
                    "the installed vectors need another model than the open one ({} {}); open \
                     the engine again",
                    self.model.spec.package.quantization, self.model.spec.package.checksum
                )));
            }
        }
        // Searches go on meanwhile; one that starts before the resolver below is the new one
        // follows the generation it scans ([`OpenResolver::follow`]).
        let outcome = self.coordinator.reload_semantic_vectors()?;
        let reloaded = matches!(outcome, Some(ReloadOutcome::Reloaded { .. }));
        if reloaded {
            let mut resolver = self
                .resolver
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            // Read under the lock, so the later of two reloads leaves the open one's.
            let generation = self.generation();
            *resolver = resolver_for(&self.directories, &self.vectors_dir, generation)
                .map(|resolver| (generation, resolver));
            drop(resolver);
            self.coordinator.clear_query_cache();
        }
        Ok(ReloadResult {
            reloaded,
            generation: self.generation(),
        })
    }

    /// The lines nearest `request.query`: `request.k` hits from `request.offset`, in the
    /// books `request.books` names. Refused when `k` is not 1..=[`MAX_K`], the offset is past
    /// it, or the open generation has no key file; an empty `books` finds nothing.
    pub fn search(
        &self,
        request: &SearchRequest,
        cancel: &CancellationToken,
    ) -> Result<SearchResult> {
        check_k(request.k)?;
        self.run(
            &request.query,
            None,
            request.k,
            request.offset,
            request.books.as_deref(),
            cancel,
        )
    }

    /// Lines like a line of the library, the line itself left out.
    pub fn similar(
        &self,
        request: &SimilarRequest,
        cancel: &CancellationToken,
    ) -> Result<SearchResult> {
        check_k(request.k)?;
        let mut result = loop {
            let generation = self.generation();
            let found = self
                .line_vector(request.book_id, request.line_index, generation)
                .and_then(|vector| {
                    self.run(
                        "",
                        Some(vector),
                        request.k + 1,
                        0,
                        request.books.as_deref(),
                        cancel,
                    )
                });
            // The line's place is its generation's: again when a reload came between.
            if self.generation() == generation || matches!(found, Err(Error::Cancelled)) {
                break found?;
            }
        };
        result
            .hits
            .retain(|h| (h.book_id, h.line_index) != (request.book_id, request.line_index));
        result.hits.truncate(request.k);
        Ok(result)
    }

    /// Each `(book_id, line_index)` line's identical-text key as the semantic side gives it
    /// (`line_hash` of a line it finds: its first window's key in the open generation's key
    /// file), so a host's full-text line groups with the copies the semantic side finds; `None`
    /// for a line the set holds no window of, or with no key directory open.
    pub fn line_hashes(&self, lines: &[(u64, u64)]) -> Vec<Option<u64>> {
        let generation = self.generation();
        let Some(directory) = self
            .directories
            .cached(&self.vectors_dir.join(format!("gen-{generation:06}")))
        else {
            return vec![None; lines.len()];
        };
        let file = directory.key_file();
        lines
            .iter()
            .map(|&(book_id, line_index)| {
                let book = i64::try_from(book_id).ok().and_then(|id| file.find(id))?;
                let line = usize::try_from(line_index).ok()?;
                (line < file.books()[book].lines as usize)
                    .then(|| file.block(book).first_key(line))
                    .flatten()
            })
            .collect()
    }

    /// The stored vector of a line: the code its first window with one uses, through the
    /// key directory of `generation`, the open one.
    fn line_vector(&self, book_id: u64, line_index: u64, generation: u64) -> Result<Vec<f32>> {
        let directory = self
            .directories
            .cached(&self.vectors_dir.join(format!("gen-{generation:06}")))
            .ok_or_else(|| Error::NotFound("no key directory is open".into()))?;
        let position = i64::try_from(check_id(book_id)?)
            .ok()
            .and_then(|id| directory.key_file().find(id))
            .zip(usize::try_from(line_index).ok())
            .and_then(|(book, line)| directory.line_code(book, line))
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "book {book_id} line {line_index} has no vector in this set"
                ))
            })?;
        self.coordinator
            .decode_position(position, generation)?
            .ok_or_else(|| {
                Error::NotFound("the set changed while reading the line's vector".into())
            })
    }

    fn run(
        &self,
        query: &str,
        query_vector: Option<Vec<f32>>,
        k: usize,
        offset: usize,
        books: Option<&[u64]>,
        cancel: &CancellationToken,
    ) -> Result<SearchResult> {
        let open = self.open_resolver()?;
        if offset > MAX_K {
            return Err(Error::Invalid(format!("offset must be at most {MAX_K}")));
        }
        if books.is_some_and(<[u64]>::is_empty) {
            return Ok(SearchResult {
                hits: Vec::new(),
                generation: open.set_generation(),
                semantic_available: true,
                fallback_reason: None,
                latency_ms: 0,
            });
        }
        let filters = books
            .map(|ids| -> Result<SearchFilters> {
                Ok(SearchFilters {
                    book_paths: Some(book_keys(ids)?),
                    ..Default::default()
                })
            })
            .transpose()?;
        let params = HybridSearchParams {
            limit: k,
            offset,
            filters,
            force_mode: Some(SearchMode::SemanticOnly),
            query_vector,
            ..Default::default()
        };
        let resolver = self.host_resolver(open.clone());
        let result = self.coordinator.search_cancellable(
            query,
            Vec::new(),
            &params,
            resolver.as_ref(),
            cancel,
        )?;
        let hits = result
            .results
            .iter()
            .filter_map(|item| {
                Some(SearchHit {
                    book_id: book_id_of(&item.file_path)?,
                    line_index: item.segment,
                    window: crate::hybrid::window_of(item).unwrap_or(0),
                    score: item.semantic_score.unwrap_or(item.fused_score),
                })
            })
            .collect();
        Ok(SearchResult {
            hits,
            generation: open.set_generation(),
            semantic_available: result.semantic_available,
            fallback_reason: result.fallback_reason,
            latency_ms: result.latency_ms,
        })
    }

    /// Each text's vector in the open model, as a query or as a stored line.
    pub fn embed(
        &self,
        texts: &[&str],
        as_passage: bool,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(if as_passage {
            self.coordinator.embed_passages(texts, cancel)?
        } else {
            self.coordinator.embed_queries(texts, cancel)?
        })
    }

    /// For each text, the span of its clause nearest the query, or `None` when the line is
    /// short or no clause clearly fits; in order, one entry per text. A clause that shares
    /// two or more query words, more than any other, is chosen by them; the clauses left go
    /// to the model together, in as few padded runs as pay. At most 48 clauses go to the
    /// model in one call, up to 3 a line, so lines past that budget get `None`: ask for the
    /// lines on screen.
    pub fn highlights(
        &self,
        request: &HighlightRequest,
        cancel: &CancellationToken,
    ) -> Result<Vec<Option<Highlight>>> {
        highlight::highlights(
            request,
            &self.model_key,
            &self.highlights,
            || {
                Ok(self
                    .coordinator
                    .embed_query_cached(&request.query, cancel)?)
            },
            |texts| Ok(self.coordinator.embed_for_highlights(texts, cancel)?),
        )
    }

    /// The clause vectors [`Self::highlights`] compares, for its calibration test: the
    /// highlight session's, loaded first, or the query session's, which serves until then.
    #[cfg(test)]
    pub(crate) fn highlight_vectors(&self, texts: &[&str], loaded: bool) -> Result<Vec<Vec<f32>>> {
        let cancel = CancellationToken::new();
        if !loaded {
            return Ok(self.coordinator.embed_passages(texts, &cancel)?);
        }
        self.coordinator.wait_for_highlight_session();
        Ok(self.coordinator.embed_for_highlights(texts, &cancel)?)
    }

    /// At once, without the model: what [`Self::highlights`] gives for each line that the
    /// cache, its length or its words settle, and which lines are left for it. A host shows
    /// these as a line scrolls into view and asks `highlights` for the pending ones.
    pub fn highlights_now(&self, request: &HighlightRequest) -> Result<QuickHighlights> {
        highlight::highlights_now(request, &self.model_key, &self.highlights)
    }

    /// Each text's length as a query, in the model's tokens.
    pub fn query_tokens(&self, texts: &[&str]) -> Result<QueryTokens> {
        let counts = self.coordinator.query_token_counts(texts)?;
        Ok(QueryTokens {
            counts: counts.counts,
            query_max_tokens: counts.query_max_tokens,
            overhead_tokens: counts.overhead_tokens,
        })
    }

    /// Merges the set when the policy asks, then reloads.
    pub fn compact(
        &self,
        policy: &CompactPolicy,
        cancel: &CancellationToken,
    ) -> Result<CompactResult> {
        let default = CompactionPolicy::default();
        let policy = CompactionPolicy {
            max_delta_ratio: policy.max_delta_ratio.unwrap_or(default.max_delta_ratio),
            max_segments: policy.max_segments.unwrap_or(default.max_segments),
            max_dead_ratio: policy.max_dead_ratio.unwrap_or(default.max_dead_ratio),
            min_free_space_factor: policy
                .min_free_space_factor
                .unwrap_or(default.min_free_space_factor),
            refresh_hints: false,
            force: policy.force.unwrap_or(default.force),
        };
        let report = keyed_set::compact(
            &self.vectors_dir,
            &policy,
            self.directories.as_ref(),
            cancel,
        )?;
        let reload = self.reload()?;
        Ok(CompactResult {
            compacted: report.compacted,
            reason: report.reason,
            generation: report.generation,
            bytes_before: report.bytes_before,
            bytes_after: report.bytes_after,
            vectors_before: report.vectors_before,
            vectors_after: report.vectors_after,
            elapsed_ms: report.elapsed_ms,
            reloaded: reload.reloaded,
        })
    }

    /// Reads every byte of the set against its checksums (the whole set: the indexes, the key
    /// file, the key extras and the key directory). A damaged file is taken away or condemned, so
    /// the next update check or open replaces it.
    pub fn verify(&self, cancel: &CancellationToken) -> Result<VerifyResult> {
        let started = Instant::now();
        let (report, superseded) = scrubbed(&self.vectors_dir, || {
            line_keys::scrub(&self.vectors_dir, cancel)
        })?;
        let Some(report) = report else {
            return Ok(VerifyResult {
                generation: self.generation(),
                segments: 0,
                bytes_checked: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
                superseded,
            });
        };
        Ok(VerifyResult {
            generation: report.generation,
            segments: report.segments,
            bytes_checked: report.bytes_checked,
            elapsed_ms: report.elapsed_ms,
            superseded: superseded || report.superseded,
        })
    }

    /// Frees the fallback generation's disk, only while the open one is still current.
    pub fn retire_previous(&self, cancel: &CancellationToken) -> Result<RetireResult> {
        let opened = self
            .coordinator
            .opened_vector_generation()
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))?;
        let report = keyed_set::retire_previous(&self.vectors_dir, Some(&opened), cancel)?;
        Ok(RetireResult {
            generation: report.generation,
            retired: report.retired,
            retired_generation: report.retired_generation,
        })
    }
}

fn model_package_dir(graph: &Path) -> PathBuf {
    otzaria_semantic_search::semantic::model_package::onnx_package_root(graph)
}

/// The release files to install, all already verified.
pub(crate) struct InstallFiles<'a> {
    pub vectors_dir: &'a Path,
    pub model: &'a ModelSpec,
    pub line_text_version: u32,
    pub manifest: &'a Path,
    pub published_sha256: Option<String>,
    pub ivf_index: &'a Path,
    /// The index's bytes were checked against the manifest's SHA-256 as they came.
    pub ivf_index_verified: bool,
    pub ivf_rotation: Option<&'a Path>,
    pub cancel: &'a CancellationToken,
}

/// Installs one release through the engine's install path, giving the library version it
/// reaches; what the updater runs.
pub(crate) fn install(files: &InstallFiles<'_>) -> Result<u32> {
    let manifest_json = std::fs::read_to_string(files.manifest)
        .map_err(|e| Error::Update(format!("cannot read {}: {e}", files.manifest.display())))?;
    let manifest: ReleaseManifest = serde_json::from_str(&manifest_json).map_err(|e| {
        Error::Update(format!(
            "{} is not a release manifest: {e}",
            files.manifest.display()
        ))
    })?;
    let expect = InstallExpectation {
        identity: IndexVersion {
            text: TextIdentity::with_line_text_version(files.line_text_version),
            model: ModelIdentity {
                query_packages: vec![files.model.package.clone()],
                ..files.model.family.clone()
            },
            store: readable_store_for(&manifest.identity.store),
        },
        published_manifest_sha256: files.published_sha256.clone(),
    };
    let report = keyed_set::install(
        files.vectors_dir,
        &manifest_json,
        &IvfFiles {
            index: files.ivf_index,
            rotation: files.ivf_rotation,
            index_verified: files.ivf_index_verified,
        },
        &expect,
        files.cancel,
    )?;
    Ok(report.library_version)
}

#[cfg(test)]
mod tests {
    use super::*;
    use otzaria_semantic_search::errors::ArtifactError;

    /// A flip of `CURRENT` during a scrub is reported, also when it took away the files being
    /// read; damage and a cancel stay errors.
    #[test]
    fn a_set_that_changes_while_it_is_verified_is_superseded() {
        let dir = std::env::temp_dir().join(format!("sem-engine-scrub-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let current = dir.join("CURRENT");
        std::fs::write(&current, "1").unwrap();
        let flip = || std::fs::write(&current, "2").unwrap();
        let back = || std::fs::write(&current, "1").unwrap();
        let report = || ScrubReport {
            generation: 1,
            segments: 1,
            bytes_checked: 8,
            elapsed_ms: 0,
            superseded: false,
        };
        let gone = || {
            SemanticSearchError::from(ArtifactError::Io {
                context: "reading segments/x".into(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            })
        };

        let (read, superseded) = scrubbed(&dir, || Ok(report())).unwrap();
        assert!(read.is_some() && !superseded);
        let (read, superseded) = scrubbed(&dir, || {
            flip();
            Ok(report())
        })
        .unwrap();
        assert!(read.is_some() && superseded);
        back();
        let (read, superseded) = scrubbed(&dir, || {
            flip();
            Err(gone())
        })
        .unwrap();
        assert!(read.is_none() && superseded);
        back();
        assert!(scrubbed(&dir, || Err(gone())).is_err());
        let damaged = scrubbed(&dir, || {
            flip();
            Err(SemanticSearchError::from(VectorStoreError::Corrupted {
                reason: "damage".into(),
            }))
        });
        assert!(damaged.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
