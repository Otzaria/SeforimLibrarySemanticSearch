//! The application's path: open an installed vector set and query it, read-only.
//!
//! [`OfficialSemanticIndex`] is a [`SegmentSet`] and the model a query is embedded with,
//! opened in the order that lets every refusal name what disagreed:
//!
//! 1. **recover** — what an interrupted install left in the set's directory is removed, and
//!    a `CURRENT` that does not open falls back to `PREVIOUS` (see [`segment_set`]);
//! 2. **the set** — every segment mapped and checked, every derived file read;
//! 3. **the model** — loaded, so its package checksum and its tokenizer's are known;
//! 4. **the identity** — the set's against this installation's: the line recipe of the
//!    index the caller has open, the model family it runs with the package it loaded, and
//!    the store this build reads.
//!
//! A search embeds the query, scans the set and returns [`VectorHit`]s — keys and the
//! records where they were built, not lines. Turning them into live lines is the caller's
//! [`CandidateResolver`](crate::semantic::resolve::CandidateResolver), which the
//! [`HybridCoordinator`](crate::hybrid::coordinator::HybridCoordinator) asks.
//!
//! # Which failure is which
//!
//! | Error | Means |
//! |---|---|
//! | [`ArtifactError::MetadataUnusable`] | no set is installed |
//! | [`ArtifactError::IdentityMismatch`] | the wrong set — the field names what disagreed; a v1 artifact names `store.backend_id` |
//! | [`VectorStoreError::Corrupted`](crate::errors::VectorStoreError::Corrupted) | neither generation opens: a segment or a derived file is damaged |
//! | [`EmbeddingError`](crate::errors::EmbeddingError) | the model is missing or does not fit this configuration |

use crate::cancellation::CancellationToken;
use crate::config::profiles::DEFAULT_WINDOW_PENALTY;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::backend::Pooling;
use crate::semantic::embedding::{EmbeddingConfig, EmbeddingDeployment, EmbeddingRuntime};
use crate::semantic::keyed_set::{self, KeyCatalogSource, KeyedSet, Penalties};
use crate::semantic::model_package::{validate_model, OnnxPackage};
use crate::semantic::oxv::codec::ROT_I8I4_NAME;
use crate::semantic::oxv::format::{SEGMENT_FORMAT_V3, SEGMENT_FORMAT_VERSION};
use crate::semantic::oxv::scan::{default_scan_threads, ScanPenalties, ScanRequest};
use crate::semantic::recipe::{EmbeddingTextRecipe, TextNormalizationRecipe};
use crate::semantic::resolve::{BookSet, SelectedSlot, SlotRef, VectorHit};
use crate::semantic::segment_set::{self, SegmentSet, SetInfo, STORE_BACKEND_ID};
use crate::semantic::types::SemanticStatus;
use crate::semantic::versioning::{
    IndexVersion, ModelIdentity, ModelPackage, StoreIdentity, TextIdentity,
};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The default store: `otzaria-oxv` segments, format 2, in the `i8-sym-vec` codec — what
/// a plan declares, and what every release of the anchor family is.
///
/// What the installation *requires*, not something read out of the set: a set in another
/// codec or format is a rejection naming `store.vector_precision` or
/// `store.store_format_version`. See [`readable_store_identities`] for every store this build
/// opens.
pub fn readable_store_identity() -> StoreIdentity {
    StoreIdentity {
        backend_id: STORE_BACKEND_ID.to_string(),
        store_format_version: SEGMENT_FORMAT_VERSION,
        vector_precision: "i8-sym-vec".to_string(),
        vector_normalization: None,
    }
}

/// Every store this build opens: the default, and format 3 — 8-byte keys — in
/// `rot192-i8i4`.
pub fn readable_store_identities() -> [StoreIdentity; 2] {
    [
        readable_store_identity(),
        StoreIdentity {
            backend_id: STORE_BACKEND_ID.to_string(),
            store_format_version: SEGMENT_FORMAT_V3,
            vector_precision: ROT_I8I4_NAME.to_string(),
            vector_normalization: None,
        },
    ]
}

/// The store an installation requires of an artifact that declares `declared`: that one
/// when this build reads it, and otherwise the default, so the rejection names what differs.
pub fn readable_store_for(declared: &StoreIdentity) -> StoreIdentity {
    if declared.vector_normalization.as_deref() == Some("rot-head-source-norm-v1") {
        let mut legacy = declared.clone();
        legacy.vector_normalization = None;
        if readable_store_identities().contains(&legacy) && legacy.vector_precision == "rot192-i8i4"
        {
            return declared.clone();
        }
    }
    readable_store_identities()
        .into_iter()
        .find(|readable| readable == declared)
        .unwrap_or_else(readable_store_identity)
}

/// The model this installation will embed queries with, and the text recipe it
/// implements.
///
/// Some of these are facts about the file (the dimension and pooling a real backend reads
/// out of the model and this struct must agree with) and some are declarations about how
/// the artifact's vectors were built (`embedding_text_version`, `normalization_version`,
/// `chunking_identity`). The read path derives none of the second group: a query is not
/// chunked, so nothing here could infer them. They are compared anyway, because an
/// artifact built from differently-chunked or differently-normalized text is a different
/// artifact — the results would be plausible and subtly wrong.
///
/// The package's checksum and its tokenizer's are not declared at all: the loaded runtime
/// computes both, and the package must be one the artifact accepts for queries.
#[derive(Debug, Clone)]
pub struct LocalModel {
    pub model_path: PathBuf,
    /// The family the package at `model_path` belongs to — see
    /// [`ModelIdentity::family_id`].
    pub family_id: String,
    /// Quantization of the package at `model_path`, e.g. `"int8"`. Redundant against its
    /// checksum by design: it is what makes a rejection readable.
    pub model_quantization: String,
    pub embedding_dim: u32,
    pub pooling: String,
    pub max_tokens: usize,
    pub query_max_tokens: Option<usize>,
    /// Verified FP32 sibling used lazily for role-capped passage highlights.
    pub passage_package: Option<ModelPackage>,
    pub embedding_text_version: u32,
    pub normalization_version: u32,
    pub chunking_identity: u64,
}

impl LocalModel {
    /// The package at `model_path`, of precision `quantization`, as a member of `family` —
    /// the family a deployment declares (`config/models/meivin-round2-onnx/model.json`).
    pub fn of_family(model_path: PathBuf, family: &ModelIdentity, quantization: &str) -> Self {
        Self {
            model_path,
            family_id: family.family_id.clone(),
            model_quantization: quantization.to_string(),
            embedding_dim: family.embedding_dim,
            pooling: family.pooling.clone(),
            max_tokens: family.max_tokens,
            query_max_tokens: family.query_max_tokens,
            passage_package: family.query_max_tokens.and_then(|_| {
                family
                    .query_packages
                    .iter()
                    .find(|p| p.quantization == "fp32")
                    .cloned()
            }),
            embedding_text_version: family.embedding_text_version,
            normalization_version: family.normalization_version,
            chunking_identity: family.chunking_identity,
        }
    }

    /// Compose the model half of the identity from what was declared here and what the
    /// loaded runtime knows: the one package it loaded, and that package's tokenizer.
    fn identity(&self, runtime: &EmbeddingRuntime) -> Result<ModelIdentity, SemanticSearchError> {
        let unknown = |what: &str| {
            SemanticSearchError::Config(format!(
                "the embedding runtime reports no {what} after loading {}, so the \
                 artifact's model identity cannot be compared",
                self.model_path.display()
            ))
        };

        Ok(ModelIdentity {
            family_id: self.family_id.clone(),
            tokenizer_checksum: runtime
                .tokenizer_checksum()
                .ok_or_else(|| unknown("tokenizer checksum"))?
                .to_string(),
            embedding_dim: self.embedding_dim,
            pooling: self.pooling.clone(),
            max_tokens: self.max_tokens,
            query_max_tokens: self.query_max_tokens,
            embedding_text_version: self.embedding_text_version,
            normalization_version: self.normalization_version,
            chunking_identity: self.chunking_identity,
            query_packages: vec![ModelPackage {
                checksum: runtime
                    .model_checksum()
                    .ok_or_else(|| unknown("model checksum"))?
                    .to_string(),
                quantization: self.model_quantization.clone(),
            }],
        })
    }

    /// The typed pooling strategy, refusing a spelling [`Pooling`] cannot parse and one
    /// no backend implements — the caller's configuration error either way.
    fn pooling_strategy(&self) -> Result<Pooling, SemanticSearchError> {
        let pooling = Pooling::parse(&self.pooling)
            .map_err(|e| SemanticSearchError::Config(e.to_string()))?;
        crate::semantic::backend::ensure_pooling_is_implemented(pooling)
            .map_err(|e| SemanticSearchError::Config(e.to_string()))?;
        Ok(pooling)
    }
}

const FP32_PASSAGE_GRAPH: &str = "document.fp32.onnx";

fn verify_passage_membership(
    identity: &IndexVersion,
    package: &ModelPackage,
) -> Result<(), SemanticSearchError> {
    if !identity
        .model
        .query_packages
        .iter()
        .any(|accepted| accepted.quantization == "fp32" && accepted == package)
    {
        return Err(SemanticSearchError::Config(
            "the declared FP32 passage package is not accepted by the installed vector set"
                .to_string(),
        ));
    }
    Ok(())
}

/// How long the highlight session stays loaded after the last highlight call. Two minutes
/// outlast a pause to read a screen of results, so steady scrolling keeps it; after them
/// the reader has left the results, and its memory (~250–350 MB) goes back. Reloading
/// costs a few seconds of one core in the background, and no call waits for it.
const HIGHLIGHT_SESSION_IDLE: Duration = Duration::from_secs(120);

/// A second session of the query graph for highlights: int8 arithmetic, so that a run
/// does not dequantize every weight ([`EmbeddingDeployment::int8_arithmetic`]); never for
/// a stored vector. Loaded in the background by the first call that finds it absent, which
/// the query session serves meanwhile, and dropped after [`HIGHLIGHT_SESSION_IDLE`]
/// without a call.
struct LazyHighlightRuntime(Arc<HighlightSession>);

struct HighlightSession {
    config: EmbeddingConfig,
    deployment: EmbeddingDeployment,
    /// The query runtime's package, which this one must load too.
    package: OnnxPackage,
    idle: Duration,
    state: Mutex<HighlightState>,
    changed: Condvar,
}

#[derive(Default)]
struct HighlightState {
    /// Shared with the calls running on it, so a drop waits for none of them.
    runtime: Option<Arc<EmbeddingRuntime>>,
    loading: bool,
    /// A load failed: the query session serves every call from then on.
    failed: bool,
    last_call: Option<Instant>,
    /// The index is gone; the thread keeping the session ends.
    closed: bool,
}

impl LazyHighlightRuntime {
    fn new(config: EmbeddingConfig, deployment: EmbeddingDeployment, package: OnnxPackage) -> Self {
        Self::with_idle(config, deployment, package, HIGHLIGHT_SESSION_IDLE)
    }

    fn with_idle(
        config: EmbeddingConfig,
        deployment: EmbeddingDeployment,
        package: OnnxPackage,
        idle: Duration,
    ) -> Self {
        Self(Arc::new(HighlightSession {
            config,
            deployment,
            package,
            idle,
            state: Mutex::default(),
            changed: Condvar::new(),
        }))
    }

    /// The texts embedded by the session, or `None` while it is not loaded, after starting
    /// its load if none is under way.
    fn try_embed(
        &self,
        texts: &[&str],
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<Vec<f32>>>, SemanticSearchError> {
        let Some(runtime) = self.called() else {
            return Ok(None);
        };
        Ok(Some(runtime.embed_padded(texts, cancel)?))
    }

    /// The loaded session, after noting the call; `None` after starting its load if none
    /// is under way.
    fn called(&self) -> Option<Arc<EmbeddingRuntime>> {
        let mut state = self.0.lock();
        state.last_call = Some(Instant::now());
        if state.runtime.is_none() && !(state.loading || state.failed || state.closed) {
            state.loading = true;
            let session = Arc::clone(&self.0);
            let spawned = std::thread::Builder::new()
                .name("highlight-session".to_string())
                .spawn(move || session.keep());
            if let Err(e) = spawned {
                log::warn!("highlights stay on the query session: no thread to load theirs: {e}");
                state.loading = false;
                state.failed = true;
            }
        }
        state.runtime.clone()
    }

    /// Until no load is under way, starting one if the session is absent: for tests and
    /// measurements that need the session's own vectors.
    fn wait_until_loaded(&self) {
        drop(self.called());
        let mut state = self.0.lock();
        while state.loading {
            state = self.0.wait(state, None);
        }
    }
}

impl Drop for LazyHighlightRuntime {
    fn drop(&mut self) {
        self.0.lock().closed = true;
        self.0.changed.notify_all();
    }
}

impl HighlightSession {
    fn lock(&self) -> MutexGuard<'_, HighlightState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(
        &self,
        state: MutexGuard<'a, HighlightState>,
        timeout: Option<Duration>,
    ) -> MutexGuard<'a, HighlightState> {
        match timeout {
            Some(timeout) => {
                self.changed
                    .wait_timeout(state, timeout)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
            None => self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
        }
    }

    fn load(&self) -> Result<EmbeddingRuntime, SemanticSearchError> {
        let mut package = self.package.clone();
        if !package.is_unchanged() {
            package = validate_model(&self.config.model_path)?;
            if package.checksum() != self.package.checksum() {
                return Err(SemanticSearchError::Config(
                    "the query package changed after it was opened".to_string(),
                ));
            }
        }
        let mut runtime =
            EmbeddingRuntime::with_deployment(self.config.clone(), self.deployment.clone());
        runtime.load_validated(package)?;
        Ok(runtime)
    }

    /// The session's thread: load it, then drop it once idle or the index closes.
    fn keep(&self) {
        let loaded = self.load();
        let mut state = self.lock();
        state.loading = false;
        match loaded {
            Ok(runtime) => state.runtime = Some(Arc::new(runtime)),
            Err(e) => {
                log::warn!("highlights stay on the query session: theirs did not load: {e}");
                state.failed = true;
            }
        }
        self.changed.notify_all();
        while state.runtime.is_some() {
            let since = state.last_call.map_or(self.idle, |at| at.elapsed());
            if state.closed || since >= self.idle {
                let runtime = state.runtime.take();
                drop(state);
                drop(runtime);
                return_freed_memory();
                log::info!("highlight session dropped after {:?} without a call", since);
                return;
            }
            state = self.wait(state, Some(self.idle - since));
        }
    }
}

/// Hand the pages a dropped session freed back to the system where its allocator keeps
/// them: glibc held 70–170 MB of a highlight session until `malloc_trim` (x86, two CPUs).
/// Windows returned it all on the drop; macOS's `malloc_zone_pressure_relief` freed none.
fn return_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim` takes no pointer and only releases free memory.
    unsafe {
        libc::malloc_trim(0);
    }
}

struct LazyPassageRuntime {
    config: EmbeddingConfig,
    deployment: EmbeddingDeployment,
    package: ModelPackage,
    tokenizer_checksum: String,
    /// Locked while it loads, not while it embeds.
    runtime: Mutex<Option<Arc<EmbeddingRuntime>>>,
}

impl LazyPassageRuntime {
    fn with_runtime<T>(
        &self,
        cancel: &CancellationToken,
        use_runtime: impl FnOnce(&EmbeddingRuntime) -> Result<T, SemanticSearchError>,
    ) -> Result<T, SemanticSearchError> {
        let mut loaded = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        cancel.checkpoint()?;
        if loaded.is_none() {
            let package = validate_model(&self.config.model_path)?;
            if package.checksum() != self.package.checksum
                || package.tokenizer_checksum() != Some(self.tokenizer_checksum.as_str())
            {
                return Err(SemanticSearchError::Config(
                    "the FP32 passage package is not the family's verified package".to_string(),
                ));
            }
            let mut runtime =
                EmbeddingRuntime::with_deployment(self.config.clone(), self.deployment.clone());
            runtime.load_validated(package)?;
            *loaded = Some(Arc::new(runtime));
        }
        let runtime = Arc::clone(loaded.as_ref().expect("loaded above"));
        drop(loaded);
        use_runtime(&runtime)
    }
}

/// What to open, and what it has to agree with.
#[derive(Debug, Clone)]
pub struct OfficialIndexConfig {
    /// The vector set's directory — `<root>/vectors`, where
    /// [`install_package`](crate::semantic::segment_set::install_package) installs.
    pub vectors_dir: PathBuf,
    /// The line recipe of the index this installation actually has open, and the key
    /// version it computes keys with. Never this crate's constant.
    pub text: TextIdentity,
    pub model: LocalModel,
    /// Where this machine keeps what the model runs on: the ONNX Runtime library the
    /// application ships. Not part of what the set has to agree with — see
    /// [`EmbeddingDeployment`].
    pub deployment: EmbeddingDeployment,
    /// Threads a scan uses; [`default_scan_threads`] when `None`.
    pub scan_threads: Option<NonZeroUsize>,
}

/// What [`OfficialSemanticIndex::reload_vectors`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadOutcome {
    /// `CURRENT` still names the generation that is open.
    Unchanged { generation: u64 },
    /// A newer generation was opened, with the same model.
    Reloaded {
        from_generation: u64,
        to_generation: u64,
    },
}

/// The vectors an index searches: a server's segments, or a device's keyed indexes.
pub(crate) enum Vectors {
    Segments(SegmentSet),
    Keyed(KeyedSet),
}

impl Vectors {
    fn info(&self) -> &SetInfo {
        match self {
            Self::Segments(set) => set.info(),
            Self::Keyed(set) => set.info(),
        }
    }

    fn identity(&self) -> &IndexVersion {
        match self {
            Self::Segments(set) => set.identity(),
            Self::Keyed(set) => set.identity(),
        }
    }

    fn generation(&self) -> u64 {
        match self {
            Self::Segments(set) => set.generation(),
            Self::Keyed(set) => set.generation(),
        }
    }

    fn dir(&self) -> &Path {
        match self {
            Self::Segments(set) => set.dir(),
            Self::Keyed(set) => set.dir(),
        }
    }

    fn book_count(&self) -> u32 {
        match self {
            Self::Segments(set) => count_books(set),
            Self::Keyed(set) => set.catalog().map_or(0, |catalog| catalog.books()),
        }
    }

    /// The set at `dir`: keyed when it is one, opened through `catalogs`.
    fn open(
        dir: &Path,
        read_only: bool,
        catalogs: Option<&Arc<dyn KeyCatalogSource>>,
    ) -> Result<Self, SemanticSearchError> {
        if keyed_set::is_keyed(dir) {
            let Some(catalogs) = catalogs else {
                return Err(SemanticSearchError::Config(format!(
                    "{} holds a keyed vector set, and no key catalog was given to open it",
                    dir.display()
                )));
            };
            let mut set = if read_only {
                KeyedSet::open_without_recovery(dir)?
            } else {
                KeyedSet::open(dir)?
            };
            let catalog = catalogs
                .catalog(&set)
                .map_err(|reason| VectorStoreError::OpenFailed { reason })?;
            set.attach(catalog);
            return Ok(Self::Keyed(set));
        }
        Ok(Self::Segments(if read_only {
            SegmentSet::open_without_recovery(dir)?
        } else {
            SegmentSet::open(dir)?
        }))
    }

    fn unsupported(what: &str) -> SemanticSearchError {
        VectorStoreError::SearchFailed {
            reason: format!("a keyed vector set has no slots to {what}"),
        }
        .into()
    }
}

/// An installed vector set, verified and open for queries.
pub struct OfficialSemanticIndex {
    set: Vectors,
    /// Where a keyed set's catalog comes from, for every generation it opens.
    catalogs: Option<Arc<dyn KeyCatalogSource>>,
    runtime: EmbeddingRuntime,
    passage: Option<LazyPassageRuntime>,
    /// Where the query graph embeds passages too; see [`Self::embed_for_highlights`].
    highlight: Option<LazyHighlightRuntime>,
    /// The text normalization the vectors were built under, applied to every query.
    normalization: TextNormalizationRecipe,
    /// The text recipe likewise: under version 2 it marks every query as one, as the
    /// stored passages were marked as passages.
    text_recipe: EmbeddingTextRecipe,
    /// What this installation is, which every generation it opens must accept.
    expected: IndexVersion,
    scan_threads: usize,
    /// Distinct books the set holds records for, counted at open.
    book_count: u32,
    /// Opened by [`Self::open_read_only`]: every open of the set — the first and each
    /// reload — goes through [`SegmentSet::open_without_recovery`].
    read_only: bool,
}

impl OfficialSemanticIndex {
    /// Recover, open the set, load the model, and hold the set's identity to this
    /// installation's — see the module documentation for why in that order.
    pub fn open(config: OfficialIndexConfig) -> Result<Self, SemanticSearchError> {
        Self::open_with(config, false, None)
    }

    /// [`Self::open`] for a set that may be keyed, whose generations' catalogs `catalogs`
    /// gives.
    pub fn open_keyed(
        config: OfficialIndexConfig,
        catalogs: Arc<dyn KeyCatalogSource>,
    ) -> Result<Self, SemanticSearchError> {
        Self::open_with(config, false, Some(catalogs))
    }

    /// [`Self::open`] for a process that only reads a set the application owns — an MCP
    /// server or another reader beside the app. It never takes the set's lock, recovers, or
    /// collects garbage, on the first open or on [`Self::reload_vectors`], so it can never
    /// make an install or a compaction wait, nor remove anything an install still needs.
    /// The reader's contract is [`SegmentSet::open_without_recovery`]'s.
    pub fn open_read_only(config: OfficialIndexConfig) -> Result<Self, SemanticSearchError> {
        Self::open_with(config, true, None)
    }

    fn open_with(
        config: OfficialIndexConfig,
        read_only: bool,
        catalogs: Option<Arc<dyn KeyCatalogSource>>,
    ) -> Result<Self, SemanticSearchError> {
        let OfficialIndexConfig {
            vectors_dir,
            text,
            model,
            deployment,
            scan_threads,
        } = config;

        // Versions of this crate's code, settled before anything is opened: an
        // installation declaring a recipe nothing implements is refused here rather than
        // agreed with by a set that declares the same number.
        let text_recipe = EmbeddingTextRecipe::from_version(model.embedding_text_version)?;
        let normalization = TextNormalizationRecipe::from_version(model.normalization_version)?;
        let deployment = deployment.for_text_recipe(model.embedding_text_version);

        // Meivin uses a separate verified FP32 passage graph. Pardes has one
        // shared graph for both roles, while retaining the smaller query cap.
        let separate_passage = model.query_max_tokens.is_some()
            && text_recipe != EmbeddingTextRecipe::PardesLineOrNeighbourContext;
        let passage = if separate_passage {
            let package = model
                .passage_package
                .as_ref()
                .filter(|p| p.quantization == "fp32")
                .ok_or_else(|| {
                    SemanticSearchError::Config(
                        "a role-capped family requires its verified FP32 passage package"
                            .to_string(),
                    )
                })?;
            if !matches!(
                (
                    model.model_quantization.as_str(),
                    model.model_path.file_name().and_then(|name| name.to_str())
                ),
                ("int8", Some("query.int8.onnx")) | ("fp32", Some("document.fp32.onnx"))
            ) {
                return Err(SemanticSearchError::Config("a role-capped query package must use query.int8.onnx beside document.fp32.onnx".to_string()));
            }
            Some(LazyPassageRuntime {
                config: EmbeddingConfig {
                    model_path: model.model_path.with_file_name(FP32_PASSAGE_GRAPH),
                    embedding_dim: model.embedding_dim,
                    pooling: model.pooling_strategy()?,
                    max_tokens: model.max_tokens,
                    batch_size: 1,
                },
                deployment: deployment.clone(),
                package: package.clone(),
                tokenizer_checksum: String::new(),
                runtime: Mutex::new(None),
            })
        } else {
            None
        };
        let set = Vectors::open(&vectors_dir, read_only, catalogs.as_ref())?;
        if let Some(package) = model.passage_package.as_ref().filter(|_| separate_passage) {
            verify_passage_membership(set.identity(), package)?;
        }

        let runtime_config = EmbeddingConfig {
            model_path: model.model_path.clone(),
            embedding_dim: model.embedding_dim,
            pooling: model.pooling_strategy()?,
            max_tokens: model.max_tokens,
            // One query at a time is all this path ever embeds.
            batch_size: 1,
        };
        let highlight_deployment = EmbeddingDeployment {
            int8_arithmetic: true,
            ..deployment.clone()
        };
        let mut runtime = EmbeddingRuntime::with_deployment(runtime_config.clone(), deployment);
        runtime.load()?;

        let expected = IndexVersion {
            text,
            model: model.identity(&runtime)?,
            store: readable_store_for(&set.identity().store),
        };
        set.identity().verify_matches(&expected)?;
        let passage = passage
            .filter(|_| model.model_quantization != "fp32")
            .map(|mut passage| {
                passage.tokenizer_checksum = expected.model.tokenizer_checksum.clone();
                passage
            });
        let highlight = match (&passage, runtime.package()) {
            (None, Some(package)) => Some(LazyHighlightRuntime::new(
                runtime_config,
                highlight_deployment,
                package.clone(),
            )),
            _ => None,
        };
        let book_count = set.book_count();
        let index = Self {
            set,
            catalogs,
            runtime,
            passage,
            highlight,
            normalization,
            text_recipe,
            expected,
            scan_threads: scan_threads.map_or_else(default_scan_threads, NonZeroUsize::get),
            book_count,
            read_only,
        };
        log::info!(
            "Opened the vector set at {}: generation {}, library version {}, {} live vector(s) \
             across {} book(s) in {} segment(s){}",
            vectors_dir.display(),
            index.set.generation(),
            index.set_info().library_version,
            index.set_info().slots_live,
            book_count,
            index.set_info().segments.len(),
            if index.set_info().recovered_from_previous {
                ", recovered from PREVIOUS"
            } else {
                ""
            }
        );
        Ok(index)
    }

    /// Embed `query` and return the `top_k` closest stored vectors, in books `books`
    /// admits when given.
    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        books: Option<&BookSet>,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, SemanticSearchError> {
        cancel.checkpoint()?;
        let query_vector = self.embed_query(query)?;
        cancel.checkpoint()?;
        self.search_hits(&query_vector, top_k, books, cancel)
    }

    /// Scan with a vector this index's runtime already produced.
    pub fn search_hits(
        &self,
        query_vector: &[f32],
        top_k: usize,
        books: Option<&BookSet>,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, SemanticSearchError> {
        self.search_hits_with(
            query_vector,
            top_k,
            books,
            &[],
            DEFAULT_WINDOW_PENALTY,
            cancel,
        )
    }

    /// [`Self::search_hits`], weighing the vectors of `also` besides the ones `books`
    /// reaches: see [`SegmentSet::scan_with`]. Slots of this index's
    /// [generation](Self::generation). `window_penalty` is
    /// [`ScanRequest::window_penalty`].
    pub fn search_hits_with(
        &self,
        query_vector: &[f32],
        top_k: usize,
        books: Option<&BookSet>,
        also: &[SlotRef],
        window_penalty: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, SemanticSearchError> {
        self.search_hits_with_penalties(
            query_vector,
            top_k,
            books,
            also,
            ScanPenalties {
                window: window_penalty,
                alias: window_penalty,
            },
            cancel,
        )
    }

    /// [`Self::search_hits_with`] with an independent alias penalty used for top-k
    /// selection and subsequent occurrence score restoration.
    pub(crate) fn search_hits_with_penalties(
        &self,
        query_vector: &[f32],
        top_k: usize,
        books: Option<&BookSet>,
        also: &[SlotRef],
        penalties: ScanPenalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, SemanticSearchError> {
        Ok(match &self.set {
            Vectors::Segments(set) => set.scan_with_penalties(
                query_vector,
                &ScanRequest {
                    top_k,
                    books,
                    threads: self.scan_threads,
                    window_penalty: penalties.window,
                },
                also,
                penalties,
                cancel,
            )?,
            Vectors::Keyed(set) => set.search(
                query_vector,
                top_k,
                books,
                Penalties {
                    window: penalties.window,
                    alias: penalties.alias,
                },
                cancel,
            )?,
        })
    }

    pub(crate) fn search_selected_hits(
        &self,
        query_vector: &[f32],
        top_k: usize,
        selected: &[SelectedSlot],
        penalties: ScanPenalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, SemanticSearchError> {
        let Vectors::Segments(set) = &self.set else {
            return Err(Vectors::unsupported("select"));
        };
        Ok(set.scan_selected(
            query_vector,
            &ScanRequest {
                top_k,
                books: None,
                threads: 1,
                window_penalty: penalties.window,
            },
            selected,
            penalties,
            cancel,
        )?)
    }

    /// The same hits as [`Self::search_hits_with`] with no additional slots, for each query
    /// vector in input order: one pass over a segment set ([`SegmentSet::scan_many`]), one
    /// index search per vector on a keyed set.
    pub fn search_hits_many(
        &self,
        query_vectors: &[&[f32]],
        top_k: usize,
        books: Option<&BookSet>,
        window_penalty: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<VectorHit>>, SemanticSearchError> {
        let set = match &self.set {
            Vectors::Segments(set) => set,
            Vectors::Keyed(_) => {
                return query_vectors
                    .iter()
                    .map(|query| {
                        self.search_hits_with(query, top_k, books, &[], window_penalty, cancel)
                    })
                    .collect()
            }
        };
        Ok(set.scan_many_with_penalties(
            query_vectors,
            &ScanRequest {
                top_k,
                books,
                threads: self.scan_threads,
                window_penalty,
            },
            ScanPenalties {
                window: window_penalty,
                alias: window_penalty,
            },
            cancel,
        )?)
    }

    /// Embed a query separately, so the coordinator can cache the vector.
    pub(crate) fn embed_query(&self, query: &str) -> Result<Vec<f32>, SemanticSearchError> {
        // The same recipe the stored vectors were built under. A query embedded from raw
        // text against vectors built from normalized text — or without the role prefix
        // its passages were built with — scores nonsense with full confidence.
        let text =
            crate::semantic::recipe::query_input(self.text_recipe, self.normalization, query)?;
        Ok(self
            .runtime
            .embed_one_capped(&text, self.query_max_tokens())?)
    }

    /// The most tokens of a query the model sees: the sequence `embed_query`
    /// embeds is cut there, special tokens included.
    pub fn query_max_tokens(&self) -> usize {
        self.expected
            .model
            .query_max_tokens
            .unwrap_or(self.expected.model.max_tokens)
    }

    /// How long each of `texts` is as a query: the tokens of the sequence
    /// `embed_query` would feed the model — normalized and marked as a query under
    /// this set's recipes, special tokens included — before the cap
    /// ([`Self::query_max_tokens`]) cuts it. A text with nothing left once normalized
    /// counts 0; it is not a query at all.
    ///
    /// For a host that cuts a long passage into windows that each fit: a text whose count
    /// is at most the cap is embedded whole.
    ///
    /// # Errors
    ///
    /// [`EmbeddingError::TokenizationUnsupported`](crate::errors::EmbeddingError) when the
    /// loaded backend has no tokenizer to count with.
    pub fn query_token_counts(
        &self,
        texts: &[&str],
    ) -> Result<QueryTokenCounts, SemanticSearchError> {
        let count = |input: &str| -> Result<u32, SemanticSearchError> {
            match self.runtime.untruncated_token_count(input)? {
                Some(count) => Ok(count.min(u32::MAX as usize) as u32),
                None => Err(crate::errors::EmbeddingError::TokenizationUnsupported {
                    backend: self.runtime.backend_id().unwrap_or("none").to_string(),
                    reason: "the loaded backend reports no token counts".to_string(),
                }
                .into()),
            }
        };
        let mut counts = Vec::with_capacity(texts.len());
        for text in texts {
            if self.normalization.apply(text).trim().is_empty() {
                counts.push(0);
                continue;
            }
            let input =
                crate::semantic::recipe::query_input(self.text_recipe, self.normalization, text)?;
            counts.push(count(&input)?);
        }
        Ok(QueryTokenCounts {
            counts,
            query_max_tokens: self.query_max_tokens().min(u32::MAX as usize) as u32,
            overhead_tokens: count(&self.text_recipe.query_text(""))?,
        })
    }

    /// The width of the set's vectors.
    pub fn dim(&self) -> usize {
        match &self.set {
            Vectors::Segments(set) => set.codec().dim(),
            Vectors::Keyed(set) => set.dim(),
        }
    }

    /// Each text embedded as a stored passage is, under the recipe these vectors were built
    /// with, so it compares with a query this index embeds; one vector per text, in order.
    /// In as few padded runs as pay where the graph allows it, so to rounding of a stored one;
    /// between two runs a waiting query gets in and `cancel` is seen.
    pub fn embed_passages(
        &self,
        texts: &[&str],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, SemanticSearchError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        cancel.checkpoint()?;
        let inputs: Vec<String> = texts
            .iter()
            .map(|text| {
                self.text_recipe
                    .passage_text(&self.normalization.apply(text))
                    .into_owned()
            })
            .collect();
        let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let embed = |runtime: &EmbeddingRuntime| {
            cancel.checkpoint()?;
            runtime.embed_padded(&inputs, cancel)
        };
        match &self.passage {
            Some(passage) => passage.with_runtime(cancel, embed),
            None => embed(&self.runtime),
        }
    }

    /// Each text as [`Self::embed_passages`] embeds it, for comparing with a query within one
    /// call (highlights), never for storing: where the query graph embeds passages, by a
    /// second session of it with int8 arithmetic once loaded, which the first call starts
    /// in the background; by the query session until then.
    pub fn embed_for_highlights(
        &self,
        texts: &[&str],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, SemanticSearchError> {
        let Some(highlight) = &self.highlight else {
            return self.embed_passages(texts, cancel);
        };
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> = texts
            .iter()
            .map(|text| {
                self.text_recipe
                    .passage_text(&self.normalization.apply(text))
                    .into_owned()
            })
            .collect();
        let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        cancel.checkpoint()?;
        match highlight.try_embed(&inputs, cancel)? {
            Some(vectors) => Ok(vectors),
            None => self.runtime.embed_padded(&inputs, cancel),
        }
    }

    /// Until the highlight session [`Self::embed_for_highlights`] uses is loaded, starting
    /// its load: for tests and measurements that need its vectors.
    pub fn wait_for_highlight_session(&self) {
        if let Some(highlight) = &self.highlight {
            highlight.wait_until_loaded();
        }
    }

    /// Open the generation `CURRENT` names now, if it is not the open one, keeping the
    /// model. The new generation is held to the same identity; until it opens, the old
    /// one stays in service.
    pub fn reload_vectors(&mut self) -> Result<ReloadOutcome, SemanticSearchError> {
        Ok(match self.open_next()? {
            Some(set) => self.serve(set),
            None => ReloadOutcome::Unchanged {
                generation: self.set.generation(),
            },
        })
    }

    /// Whether the open generation's key catalog is no longer the one a search answers from:
    /// what it is made from (a key file, its extras) came back or changed, or it was damaged
    /// and made again.
    fn catalog_replaced(&self) -> bool {
        let (Vectors::Keyed(set), Some(catalogs)) = (&self.set, &self.catalogs) else {
            return false;
        };
        match (catalogs.catalog(set), set.catalog()) {
            (Ok(now), Some(served)) => !Arc::ptr_eq(&now, served),
            (Ok(_), None) => true,
            (Err(reason), _) => {
                log::warn!(
                    "{}: the open key catalog stays in service: {reason}",
                    set.dir().display()
                );
                false
            }
        }
    }

    /// The generation `CURRENT` names now, opened and verified for [`Self::serve`]; `None`
    /// when it is the open one, its key catalog too. The long half of [`Self::reload_vectors`] (a key directory may
    /// have to be built), so a caller can search meanwhile.
    pub(crate) fn open_next(&self) -> Result<Option<Vectors>, SemanticSearchError> {
        let from_generation = self.set.generation();
        let dir = self.set.dir().to_path_buf();
        let info = if keyed_set::is_keyed(&dir) {
            keyed_set::info(&dir)?
        } else {
            segment_set::info(&dir)?
        };
        let Some(info) = info else {
            return Err(ArtifactError::MetadataUnusable {
                path: dir.display().to_string(),
                reason: "the vector set is gone".to_string(),
            }
            .into());
        };
        let replaced = info.generation == from_generation && self.catalog_replaced();
        if info.generation == from_generation && !info.recovered_from_previous && !replaced {
            return Ok(None);
        }
        let set = Vectors::open(&dir, self.read_only, self.catalogs.as_ref())?;
        set.identity().verify_matches(&self.expected)?;
        if self.expected.model.query_max_tokens.is_some()
            && self.text_recipe != EmbeddingTextRecipe::PardesLineOrNeighbourContext
        {
            let passage_package = self
                .passage
                .as_ref()
                .map(|p| &p.package)
                .or_else(|| {
                    self.expected
                        .model
                        .query_packages
                        .iter()
                        .find(|p| p.quantization == "fp32")
                })
                .ok_or_else(|| {
                    SemanticSearchError::Config(
                        "the role-capped model has no verified FP32 passage package".to_string(),
                    )
                })?;
            verify_passage_membership(set.identity(), passage_package)?;
        }
        Ok((replaced || set.generation() != from_generation).then_some(set))
    }

    /// Searches `set`, from [`Self::open_next`], from now on.
    pub(crate) fn serve(&mut self, set: Vectors) -> ReloadOutcome {
        let from_generation = self.set.generation();
        self.book_count = set.book_count();
        self.set = set;
        log::info!(
            "Reloaded the vector set at {}: generation {from_generation} → {}",
            self.set.dir().display(),
            self.set.generation()
        );
        ReloadOutcome::Reloaded {
            from_generation,
            to_generation: self.set.generation(),
        }
    }

    /// Operational status, in the same shape the self-built path reports.
    pub fn status(&self) -> SemanticStatus {
        let info = self.set.info();
        let vector_count = info.slots_live.min(u64::from(u32::MAX)) as u32;
        SemanticStatus {
            available: vector_count > 0 && self.runtime.is_loaded(),
            model_loaded: self.runtime.is_loaded(),
            indexed_book_count: self.book_count,
            vector_count,
            model_id: self.expected.model.family_id.clone(),
            embedding_dim: self.expected.model.embedding_dim,
            embedding_backend: self.runtime.backend_id().map(str::to_string),
            vector_backend: STORE_BACKEND_ID.to_string(),
            vectors_persisted: true,
            needs_full_reindex: None,
            last_error: None,
        }
    }

    /// The open generation: its identity, segments and counts.
    pub fn set_info(&self) -> &SetInfo {
        self.set.info()
    }

    pub(crate) fn opened_generation(&self) -> super::segment_set::OpenedGeneration {
        match &self.set {
            Vectors::Segments(set) => set.opened_generation(),
            Vectors::Keyed(set) => set.opened_generation(),
        }
    }

    /// The keyed set open, when the vectors are a device's.
    pub fn keyed(&self) -> Option<&KeyedSet> {
        match &self.set {
            Vectors::Keyed(set) => Some(set),
            Vectors::Segments(_) => None,
        }
    }

    /// The identity the set declares, which this installation accepted.
    pub fn identity(&self) -> &IndexVersion {
        self.set.identity()
    }

    pub fn vectors_dir(&self) -> &Path {
        self.set.dir()
    }

    /// The open generation's number: what a query cache keys on.
    pub fn generation(&self) -> u64 {
        self.set.generation()
    }

    /// Books the set holds records for, as counted when the generation was opened.
    pub fn book_count(&self) -> u32 {
        self.book_count
    }
}

/// Token counts for texts embedded as queries: see
/// [`OfficialSemanticIndex::query_token_counts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryTokenCounts {
    /// Each text's count as a query, special tokens and role prefix included; 0 for a
    /// text with nothing to embed.
    pub counts: Vec<u32>,
    /// The cap the query sequence is cut at.
    pub query_max_tokens: u32,
    /// What an empty query counts: the role prefix and the special tokens. A text of `n`
    /// tokens of its own counts about `n + overhead_tokens` — about, since a tokenizer may
    /// join a prefix's last piece with a text's first.
    pub overhead_tokens: u32,
}

fn count_books(set: &SegmentSet) -> u32 {
    let books: BTreeSet<&str> = set
        .segments()
        .iter()
        .flat_map(|segment| segment.books().iter().map(|book| &*book.name))
        .collect();
    books.len().min(u32::MAX as usize) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distribution::builder::{
        build, BuildRequest, RELEASE_MANIFEST_FILENAME, SEGMENT_FILENAME,
    };
    use crate::distribution::corpus::{CorpusIdentity, CorpusLine, CorpusLineRecord, JsonlCorpus};
    use crate::errors::EmbeddingError;
    use crate::semantic::chunk_key::ChunkKey;
    use crate::semantic::chunker::ChunkerConfig;
    use crate::semantic::embedding::mock;
    use crate::semantic::oxv::testing::TempDir;
    use crate::semantic::segment_set::{install_package, InstallExpectation, InstallSource};
    use crate::semantic::versioning::IdentityField;
    use std::fs;

    const DIM: u32 = 64;
    const GENESIS: &str = "otzaria/tanach/genesis.txt";
    const BERACHOT: &str = "otzaria/mishna/berachot.txt";

    /// `(book, text)`, every one long enough to be embedded as itself.
    const LINES: [(&str, &str); 3] = [
        (GENESIS, "בראשית ברא אלקים את השמים ואת הארץ"),
        (GENESIS, "והארץ היתה תהו ובהו וחשך על פני תהום"),
        (
            BERACHOT,
            "מאימתי קורין את שמע בערבית משעה שהכהנים נכנסין לאכול בתרומתן",
        ),
    ];

    fn package(path: &Path, quantization: &str) -> ModelPackage {
        ModelPackage {
            checksum: validate_model(path).unwrap().checksum().to_string(),
            quantization: quantization.to_string(),
        }
    }

    /// The family a test set is built for: the packages it accepts for queries, every other
    /// field the stub's.
    fn family(query_packages: Vec<ModelPackage>, embedding_text_version: u32) -> ModelIdentity {
        let chunking = ChunkerConfig {
            embedding_text_version,
            ..ChunkerConfig::default()
        };
        ModelIdentity {
            family_id: "otzaria-test-family".to_string(),
            tokenizer_checksum: mock::stub_tokenizer_checksum(),
            embedding_dim: DIM,
            pooling: "in-graph".to_string(),
            max_tokens: 512,
            query_max_tokens: None,
            embedding_text_version,
            normalization_version: 1,
            chunking_identity: chunking.identity(),
            query_packages,
        }
    }

    /// Build a base of [`LINES`] for library `version` with the package at `model_path`,
    /// and install it into `vectors`.
    fn install(
        dir: &TempDir,
        name: &str,
        vectors: &Path,
        model_path: &Path,
        model: &ModelIdentity,
        version: u32,
    ) {
        let identity_path = dir.join(&format!("{name}-identity.json"));
        let lines_path = dir.join(&format!("{name}-lines.jsonl"));
        let corpus = CorpusIdentity {
            text: TextIdentity::with_line_text_version(1),
            library_version: version,
            library_release_tag: format!("v{version}-20260930120000"),
            document_id_scheme_version: 1,
        };
        fs::write(&identity_path, serde_json::to_vec(&corpus).unwrap()).unwrap();
        let mut ordinals = std::collections::HashMap::new();
        let body: String = LINES
            .iter()
            .map(|(book, text)| {
                let ordinal: &mut u64 = ordinals.entry(*book).or_default();
                *ordinal += 1;
                let catalogue = if *book == BERACHOT { 2 } else { 1 };
                serde_json::to_string(&CorpusLineRecord {
                    line_id: (catalogue << 32) + *ordinal,
                    line: CorpusLine {
                        semantic_text: None,
                        semantic_notes: Vec::new(),
                        source_book_key: book.to_string(),
                        title: String::new(),
                        reference: String::new(),
                        section_id: 1,
                        segment: 0,
                        is_pdf: false,
                        line_hash: 0,
                        content_hash: 1,
                        facets: Vec::new(),
                        text: text.to_string(),
                    },
                })
                .unwrap()
                    + "\n"
            })
            .collect();
        fs::write(&lines_path, body).unwrap();

        let out = dir.join(name);
        let report = build(
            BuildRequest {
                output_path: out.clone(),
                model_path: model_path.to_path_buf(),
                model: model.clone(),
                chunking: ChunkerConfig {
                    embedding_text_version: model.embedding_text_version,
                    normalization_version: model.normalization_version,
                    ..ChunkerConfig::default()
                },
                created_at: "2026-10-01T00:00:00Z".to_string(),
                batch_size: 2,
                codec: crate::semantic::oxv::codec::CodecSpec::default(),
                allow_non_semantic_backend: true,
            },
            &JsonlCorpus::load(&identity_path, &lines_path).unwrap(),
        )
        .unwrap();
        install_package(
            vectors,
            &InstallSource {
                segment: &out.join(SEGMENT_FILENAME),
                manifest_json: &fs::read_to_string(out.join(RELEASE_MANIFEST_FILENAME)).unwrap(),
            },
            &InstallExpectation {
                identity: report.manifest.identity.clone(),
                published_manifest_sha256: Some(report.manifest_sha256),
            },
            &CancellationToken::new(),
        )
        .unwrap();
    }

    fn config(
        vectors: &Path,
        model_path: &Path,
        model: &ModelIdentity,
        quantization: &str,
    ) -> OfficialIndexConfig {
        OfficialIndexConfig {
            vectors_dir: vectors.to_path_buf(),
            text: TextIdentity::with_line_text_version(1),
            model: LocalModel::of_family(model_path.to_path_buf(), model, quantization),
            deployment: EmbeddingDeployment::default(),
            scan_threads: NonZeroUsize::new(1),
        }
    }

    /// The stub package, and a set of [`LINES`] built with it and installed.
    fn installed(dir: &TempDir) -> (PathBuf, PathBuf, ModelIdentity) {
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let model = family(vec![package(&model_path, "int8")], 1);
        let vectors = dir.join("vectors");
        install(dir, "v30", &vectors, &model_path, &model, 30);
        (model_path, vectors, model)
    }

    fn refused_field(
        result: Result<OfficialSemanticIndex, SemanticSearchError>,
    ) -> Vec<IdentityField> {
        match result.map(|index| index.generation()) {
            Err(SemanticSearchError::Artifact(ArtifactError::IdentityMismatch { mismatches })) => {
                mismatches.iter().map(|mismatch| mismatch.field).collect()
            }
            other => panic!("expected an identity mismatch, got {other:?}"),
        }
    }

    /// The shortest complete path: an installed set opens, reports itself, and a query for
    /// a line's own text finds the key of that text, at the line's position in its book.
    #[test]
    fn an_installed_set_opens_and_a_query_finds_the_line_it_was_built_from() {
        let dir = TempDir::new("official_open");
        let (model_path, vectors, model) = installed(&dir);
        let index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();

        let status = index.status();
        assert!(status.available && status.model_loaded && status.vectors_persisted);
        assert_eq!(status.vector_count, LINES.len() as u32);
        assert_eq!(status.indexed_book_count, 2);
        assert_eq!(status.vector_backend, STORE_BACKEND_ID);
        assert_eq!(index.set_info().library_version, 30);
        assert_eq!(index.identity().store, readable_store_identity());

        let cancel = CancellationToken::new();
        for (hint, (book, text)) in [(0, LINES[0]), (1, LINES[1]), (0, LINES[2])] {
            let hits = index.search(text, 2, None, &cancel).unwrap();
            assert_eq!(hits.len(), 2);
            assert_eq!(hits[0].key, ChunkKey::of(text));
            assert_eq!(
                (&*hits[0].records[0].book, hits[0].records[0].hint),
                (book, hint)
            );
            assert!(hits[0].score > 0.99, "{}", hits[0].score);
        }

        // A filter is books, and only books it admits are scanned.
        let berachot: BookSet = [BERACHOT].into_iter().collect();
        let hits = index
            .search(LINES[0].1, 5, Some(&berachot), &cancel)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(&*hits[0].records[0].book, BERACHOT);
    }

    /// A set's passages come from one package of a family, and a query may come from any
    /// package the set accepts. An installation running the int8 package and one running
    /// the fp32 package both open a set built from fp32 that accepts the two; one running a
    /// package outside the list, a package with another tokenizer, another family or
    /// another recipe is refused, by the field that disagreed.
    #[test]
    fn an_installation_opens_a_set_with_any_package_the_set_accepts() {
        let dir = TempDir::new("official_packages");
        let int8 = mock::write_stub_onnx_package(&dir.join("int8"));
        let fp32 = mock::write_stub_onnx_package(&dir.join("fp32"));
        fs::write(&fp32, mock::onnx::stub_graph_named("fp32 weights")).unwrap();
        let model = family(vec![package(&int8, "int8"), package(&fp32, "fp32")], 1);
        let vectors = dir.join("vectors");
        // Built with fp32: the passages' package is on record, and compared by nothing.
        install(&dir, "fp32-built", &vectors, &fp32, &model, 30);

        for (model_path, quantization) in [(&int8, "int8"), (&fp32, "fp32")] {
            let index =
                OfficialSemanticIndex::open(config(&vectors, model_path, &model, quantization))
                    .unwrap_or_else(|error| panic!("{quantization} must open the set: {error}"));
            assert_eq!(index.set_info().slots_live, LINES.len() as u64);
            let provenance = &index.set_info().segments[0].provenance;
            assert_eq!(provenance.passage_package, package(&fp32, "fp32"));
        }

        let int4 = mock::write_stub_onnx_package(&dir.join("int4"));
        fs::write(&int4, mock::onnx::stub_graph_named("int4 weights")).unwrap();
        let retokenized = mock::write_stub_onnx_package(&dir.join("retokenized"));
        fs::write(
            retokenized.with_file_name("tokenizer.json"),
            mock::STUB_TOKENIZER_JSON.replace("[UNK]", "[unk]"),
        )
        .unwrap();
        let mut another_family = config(&vectors, &int8, &model, "int8");
        another_family.model.family_id.push_str("-round3");
        let mut another_recipe = config(&vectors, &int8, &model, "int8");
        another_recipe.model.chunking_identity += 1;
        let mut another_line_recipe = config(&vectors, &int8, &model, "int8");
        another_line_recipe.text.line_text_version = 2;

        for (config, field) in [
            (
                config(&vectors, &int4, &model, "int4"),
                IdentityField::QueryPackages,
            ),
            (
                config(&vectors, &retokenized, &model, "int8"),
                IdentityField::TokenizerChecksum,
            ),
            (another_family, IdentityField::FamilyId),
            (another_recipe, IdentityField::ChunkingIdentity),
            (another_line_recipe, IdentityField::LineTextVersion),
        ] {
            let fields = refused_field(OfficialSemanticIndex::open(config));
            assert!(fields.contains(&field), "{field} must be among {fields:?}");
        }
    }

    /// No set, and a v1 artifact where a set should be, are two different refusals: one is
    /// fixed by installing, the other is a store this build does not read.
    #[test]
    fn no_set_and_a_version_one_artifact_are_refused_by_name() {
        let dir = TempDir::new("official_absent");
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let model = family(vec![package(&model_path, "int8")], 1);
        let vectors = dir.join("vectors");

        match OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8"))
            .map(|i| i.generation())
        {
            Err(SemanticSearchError::Artifact(ArtifactError::MetadataUnusable { .. })) => {}
            other => panic!("an empty directory holds no set, got {other:?}"),
        }

        fs::create_dir_all(&vectors).unwrap();
        fs::write(
            vectors.join(crate::distribution::package::MANIFEST_FILENAME),
            r#"{"metadata_version":2,"identity":{"store":{"backend_id":"zevc-persistent-v1"}}}"#,
        )
        .unwrap();
        let fields = refused_field(OfficialSemanticIndex::open(config(
            &vectors,
            &model_path,
            &model,
            "int8",
        )));
        assert_eq!(fields, [IdentityField::StoreBackendId]);
    }

    /// A set built under text recipe 2 is queried the way its passages were built:
    /// normalized, then marked as a query — once.
    #[test]
    fn a_version_two_set_embeds_every_query_with_its_role_prefix() {
        let dir = TempDir::new("official_prefix");
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let model = family(vec![package(&model_path, "int8")], 2);
        let vectors = dir.join("vectors");
        install(&dir, "v2", &vectors, &model_path, &model, 30);
        let index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();

        let query = LINES[1].1;
        let embedded = |text: &str| {
            let mut vector = mock::hash_embedding(text, DIM);
            crate::semantic::embedding::normalize_validated(&mut vector, DIM).unwrap();
            vector
        };
        let produced = index.embed_query(query).unwrap();
        assert_eq!(produced, embedded(&format!("[QUERY] {query}")));
        assert_ne!(produced, embedded(query));
        assert_ne!(produced, embedded(&format!("[QUERY] [QUERY] {query}")));
        assert!(
            index.embed_query("   ").is_err(),
            "an empty query has nothing to embed"
        );

        // And the passages were stored as passages.
        let stored = index
            .search(query, 1, None, &CancellationToken::new())
            .unwrap();
        assert_eq!(stored[0].key, ChunkKey::of(&format!("[PASSAGE] {query}")));
    }

    /// A text's length as a query is the length of what `embed_query` embeds: normalized,
    /// marked with the role prefix, special tokens included. A text with nothing to embed
    /// counts 0, and an empty query's count is what the prefix and the specials add. A
    /// backend without a tokenizer refuses to count rather than guess.
    #[test]
    fn a_query_s_token_count_is_the_length_of_what_embed_query_embeds() {
        let dir = TempDir::new("official_token_counts");
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let model = family(vec![package(&model_path, "int8")], 2);
        let vectors = dir.join("vectors");
        install(&dir, "v2", &vectors, &model_path, &model, 30);
        let mut index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();

        match index.query_token_counts(&[LINES[0].1]) {
            Err(SemanticSearchError::EmbeddingRuntime(
                EmbeddingError::TokenizationUnsupported { .. },
            )) => {}
            other => panic!("the stand-in has no tokenizer, got {other:?}"),
        }

        // A tokenizer that counts words, and 2 specials.
        index.runtime = crate::distribution::testing::counting_runtime(&model_path, 512);
        let texts = [LINES[0].1, "   ", "שלש מלים כאן"];
        let counts = index.query_token_counts(&texts).unwrap();
        let words = |text: &str| text.split_whitespace().count() as u32;
        assert_eq!(
            counts,
            QueryTokenCounts {
                // "[QUERY]", the text's words, and the specials.
                counts: vec![1 + words(LINES[0].1) + 2, 0, 1 + 3 + 2],
                query_max_tokens: 512,
                overhead_tokens: 1 + 2,
            }
        );
        assert_eq!(index.query_max_tokens(), 512);
    }

    #[test]
    fn daas_coordinator_token_counts_follow_the_raw_query_recipe() {
        let dir = TempDir::new("daas_coordinator_token_counts");
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let mut model = family(vec![package(&model_path, "int8")], 3);
        model.normalization_version = 4;
        model.chunking_identity = ChunkerConfig {
            embedding_text_version: 3,
            normalization_version: 4,
            ..Default::default()
        }
        .identity();
        let vectors = dir.join("vectors");
        install(&dir, "daas", &vectors, &model_path, &model, 30);
        let mut index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        index.runtime = crate::distribution::testing::counting_runtime(&model_path, 512);
        let texts = ["<\u{05b0}>", "<>", "<\u{05b0}>הלכה"];
        let expected = index.query_token_counts(&texts).unwrap();
        assert_eq!(expected.counts, vec![0, 4, 4]);
        let coordinator = crate::hybrid::coordinator::HybridCoordinator::with_official_index(index);
        assert_eq!(coordinator.query_token_counts(&texts).unwrap(), expected);
    }

    /// Where this machine keeps the runtime is no part of what a set must agree with: the
    /// same set opens, under the same identity, whatever the deployment says.
    #[test]
    fn the_deployment_is_not_compared_with_the_set() {
        let dir = TempDir::new("official_deployment");
        let (model_path, vectors, model) = installed(&dir);
        let plain =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        let index = OfficialSemanticIndex::open(OfficialIndexConfig {
            deployment: EmbeddingDeployment {
                disable_kleidiai: false,
                int8_arithmetic: false,
                onnx_runtime: Some(dir.join("bundled").join("onnxruntime.dll")),
            },
            ..config(&vectors, &model_path, &model, "int8")
        })
        .unwrap();
        assert_eq!(index.identity(), plain.identity());
    }

    /// The application's path, cancelled: before the query is embedded the set is never
    /// scanned, and once the scan has begun it stops there — the same error either way, and
    /// the index answers the next query as if nothing had happened.
    #[test]
    fn a_cancelled_query_stops_before_the_scan_or_inside_it() {
        use crate::cancellation::probe;

        let dir = TempDir::new("official_cancel");
        let (model_path, vectors, model) = installed(&dir);
        let index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        let text = LINES[1].1;

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let (result, checkpoints) =
            probe::checkpoints_of(|| index.search(text, 3, None, &cancelled));
        assert!(
            matches!(result, Err(SemanticSearchError::Cancelled)),
            "{result:?}"
        );
        assert!(checkpoints.is_empty(), "the scan must never have started");

        let cancel = CancellationToken::new();
        let (result, checkpoints) =
            probe::cancelling_at(&cancel, 0, || index.search(text, 3, None, &cancel));
        assert!(
            matches!(result, Err(SemanticSearchError::Cancelled)),
            "{result:?}"
        );
        assert_eq!(checkpoints, [0]);

        let hits = index
            .search(text, 3, None, &CancellationToken::new())
            .unwrap();
        assert_eq!(hits[0].key, ChunkKey::of(text));
    }

    /// A missing model is not a broken set, and the host has to be able to tell them apart
    /// — one is fixed by fetching the model, the other by fetching the vectors.
    #[test]
    fn a_missing_model_is_reported_as_an_embedding_error() {
        let dir = TempDir::new("official_no_model");
        let (_, vectors, model) = installed(&dir);
        let absent = dir.join("not-installed.onnx");
        match OfficialSemanticIndex::open(config(&vectors, &absent, &model, "int8"))
            .map(|i| i.generation())
        {
            Err(SemanticSearchError::EmbeddingRuntime(EmbeddingError::ModelNotFound { path })) => {
                assert!(path.contains("not-installed.onnx"), "{path}")
            }
            other => panic!("expected a model error, got {other:?}"),
        }
    }

    /// A reader beside the application leaves what recovery would remove (`staging/`, an
    /// install in progress) where it is, on its first open and on a reload — which a plain
    /// open, given the lock, removes — and opens while the application holds the lock.
    #[test]
    fn a_read_only_open_never_recovers_or_collects() {
        use crate::semantic::segment_set::{TestSetLock as SetLock, TEST_STAGING_DIR};
        let dir = TempDir::new("official_read_only");
        let (model_path, vectors, model) = installed(&dir);
        let staging = vectors
            .join(TEST_STAGING_DIR)
            .join("an-install-in-progress");
        fs::create_dir_all(&staging).unwrap();

        let mut index =
            OfficialSemanticIndex::open_read_only(config(&vectors, &model_path, &model, "int8"))
                .unwrap();
        assert!(staging.is_dir(), "a read-only open must not recover");
        let cancel = CancellationToken::new();
        let hits = index.search(LINES[2].1, 1, None, &cancel).unwrap();
        assert_eq!(hits[0].key, ChunkKey::of(LINES[2].1));

        install(&dir, "v31", &vectors, &model_path, &model, 31);
        fs::create_dir_all(&staging).unwrap();
        assert!(matches!(
            index.reload_vectors().unwrap(),
            ReloadOutcome::Reloaded { .. }
        ));
        assert_eq!(index.set_info().library_version, 31);
        assert!(staging.is_dir(), "a read-only reload must not recover");

        // the application holds the lock: a reader still opens
        let app = SetLock::take(&vectors).unwrap();
        drop(
            OfficialSemanticIndex::open_read_only(config(&vectors, &model_path, &model, "int8"))
                .unwrap(),
        );
        drop(app);

        drop(OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap());
        assert!(!staging.exists(), "a plain open, given the lock, recovers");
    }

    /// A catalog of codes every one of which some line uses.
    struct AllLive;

    impl keyed_set::KeyCatalog for AllLive {
        fn role(&self, _: u64) -> Option<u8> {
            Some(0)
        }
        fn admit(&self, _: &crate::semantic::resolve::BookSet) -> Arc<keyed_set::Admitted> {
            Arc::default()
        }
        fn is_live(&self, _: u32) -> bool {
            true
        }
        fn dead(&self) -> u64 {
            0
        }
        fn ordinal(&self, position: u32) -> Option<u32> {
            Some(position)
        }
        fn windows(&self) -> u64 {
            LINES.len() as u64
        }
        fn key_file_sha256(&self) -> [u8; 32] {
            [0; 32]
        }
        fn books(&self) -> u32 {
            2
        }
    }

    struct Kept(std::sync::Mutex<Arc<dyn keyed_set::KeyCatalog>>);

    impl KeyCatalogSource for Kept {
        fn catalog(&self, _: &KeyedSet) -> Result<Arc<dyn keyed_set::KeyCatalog>, String> {
            Ok(self.0.lock().unwrap().clone())
        }
    }

    /// Key extras restored, or a key directory built again, change no generation: a reload
    /// takes the new catalog all the same, once.
    #[test]
    fn a_catalog_made_again_is_reloaded_under_the_same_generation() {
        use crate::semantic::segment_set::{ReleaseIvf, ReleaseManifest, ReleaseSegment};
        let dir = TempDir::new("official_catalog_replaced");
        let (model_path, _, model) = installed(&dir);
        let out = dir.join("v30");
        let mut manifest: ReleaseManifest =
            serde_json::from_slice(&fs::read(out.join(RELEASE_MANIFEST_FILENAME)).unwrap())
                .unwrap();
        let index = dir.join("v30.ivf.faiss");
        let segment =
            crate::semantic::oxv::reader::Segment::open(&out.join(SEGMENT_FILENAME)).unwrap();
        crate::semantic::ivf::fixture::index_of_segment(&segment, None, 2, &index).unwrap();
        let bytes = fs::read(&index).unwrap();
        manifest.ivf = Some(ReleaseIvf {
            index: ReleaseSegment {
                sha256: crate::semantic::segment_set::files::sha256_hex(&bytes),
                size: bytes.len() as u64,
            },
            nlist: 2,
            rotation: None,
            base_segment_id: None,
        });
        let vectors = dir.join("keyed");
        keyed_set::install(
            &vectors,
            &manifest.to_json(),
            &keyed_set::IvfFiles {
                index: &index,
                rotation: None,
                index_verified: false,
            },
            &InstallExpectation {
                identity: manifest.identity.clone(),
                published_manifest_sha256: None,
            },
            &CancellationToken::new(),
        )
        .unwrap();

        let first: Arc<dyn keyed_set::KeyCatalog> = Arc::new(AllLive);
        let source = Arc::new(Kept(std::sync::Mutex::new(first)));
        let mut index = OfficialSemanticIndex::open_keyed(
            config(&vectors, &model_path, &model, "int8"),
            source.clone(),
        )
        .unwrap();
        let generation = index.generation();
        let unchanged = ReloadOutcome::Unchanged { generation };
        assert_eq!(index.reload_vectors().unwrap(), unchanged);
        *source.0.lock().unwrap() = Arc::new(AllLive);
        assert_eq!(
            index.reload_vectors().unwrap(),
            ReloadOutcome::Reloaded {
                from_generation: generation,
                to_generation: generation,
            }
        );
        assert_eq!(index.reload_vectors().unwrap(), unchanged);
    }

    /// An install beside an open index changes nothing until it reloads; a reload opens the
    /// new generation with the same model; and a generation this installation does not
    /// accept is refused while the open one stays in service.
    #[test]
    fn a_reload_opens_the_new_generation_and_keeps_the_old_one_until_it_does() {
        let dir = TempDir::new("official_reload");
        let (model_path, vectors, model) = installed(&dir);
        let mut index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        let first = index.generation();
        assert_eq!(
            index.reload_vectors().unwrap(),
            ReloadOutcome::Unchanged { generation: first }
        );

        install(&dir, "v31", &vectors, &model_path, &model, 31);
        assert_eq!(
            index.set_info().library_version,
            30,
            "nothing changes until a reload"
        );
        let ReloadOutcome::Reloaded {
            from_generation,
            to_generation,
        } = index.reload_vectors().unwrap()
        else {
            panic!("the new generation must be opened")
        };
        assert_eq!(from_generation, first);
        assert!(to_generation > first);
        assert_eq!(index.generation(), to_generation);
        assert_eq!(index.set_info().library_version, 31);

        // A base of another family replaces the set on disk; this installation does not
        // accept it, and goes on serving the generation it has open.
        let other = ModelIdentity {
            family_id: "otzaria-other-family".to_string(),
            ..model.clone()
        };
        install(&dir, "other", &vectors, &model_path, &other, 32);
        let fields = match index.reload_vectors() {
            Err(SemanticSearchError::Artifact(ArtifactError::IdentityMismatch { mismatches })) => {
                mismatches
                    .iter()
                    .map(|mismatch| mismatch.field)
                    .collect::<Vec<_>>()
            }
            other => panic!("another family must be refused, got {other:?}"),
        };
        assert_eq!(fields, [IdentityField::FamilyId]);
        assert_eq!(index.generation(), to_generation);
        let hits = index
            .search(LINES[0].1, 1, None, &CancellationToken::new())
            .unwrap();
        assert_eq!(hits[0].key, ChunkKey::of(LINES[0].1));
    }

    /// The build opens the anchor's store and format 3 in `rot192-i8i4`, each as itself; any
    /// other store is held to the default, so its rejection names what differs.
    #[test]
    fn both_readable_stores_are_expected_as_themselves() {
        let [anchor, rotated] = readable_store_identities();
        assert_eq!(anchor, readable_store_identity());
        assert_eq!(
            (
                rotated.store_format_version,
                rotated.vector_precision.as_str()
            ),
            (3, "rot192-i8i4")
        );
        assert_eq!(readable_store_for(&rotated), rotated);
        assert_eq!(readable_store_for(&anchor), anchor);
        let mut source_norm = rotated.clone();
        source_norm.vector_normalization = Some("rot-head-source-norm-v1".to_string());
        assert_eq!(readable_store_for(&source_norm), source_norm);
        source_norm.vector_normalization = Some("future".to_string());
        assert_eq!(readable_store_for(&source_norm), anchor);
        let mixed = StoreIdentity {
            store_format_version: 3,
            ..anchor.clone()
        };
        assert_eq!(readable_store_for(&mixed), anchor);
    }
    #[test]
    fn local_model_keeps_passage_and_query_caps_distinct() {
        let mut identity = family(
            vec![ModelPackage {
                checksum: "a".repeat(64),
                quantization: "int8".to_string(),
            }],
            2,
        );
        identity.max_tokens = 256;
        identity.query_max_tokens = Some(128);
        let local = LocalModel::of_family(PathBuf::from("query.int8.onnx"), &identity, "int8");
        assert_eq!(local.max_tokens, 256);
        assert_eq!(local.query_max_tokens, Some(128));
    }

    #[test]
    fn highlight_session_loads_in_the_background_and_is_dropped_when_idle() {
        let dir = TempDir::new("official_highlight_session");
        let (model_path, vectors, model) = installed(&dir);
        let mut index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        let session = &index
            .highlight
            .take()
            .expect("the query graph embeds passages")
            .0;
        let idle = Duration::from_millis(300);
        index.highlight = Some(LazyHighlightRuntime::with_idle(
            session.config.clone(),
            session.deployment.clone(),
            session.package.clone(),
            idle,
        ));
        // Verified when the index opened: loading it again reads its size and time, not its
        // bytes, so what is written under the same ones goes unseen.
        let modified = fs::metadata(&model_path).unwrap().modified().unwrap();
        let mut bytes = fs::read(&model_path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&model_path, &bytes).unwrap();
        fs::File::options()
            .write(true)
            .open(&model_path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let session = Arc::downgrade(&index.highlight.as_ref().unwrap().0);
        let loaded = || {
            session
                .upgrade()
                .unwrap()
                .lock()
                .runtime
                .as_ref()
                .map(Arc::downgrade)
        };
        let never = CancellationToken::new();
        let texts = ["והארץ היתה תהו ובהו"];
        let passages = index.embed_passages(&texts, &never).unwrap();

        // Absent: the query session serves, and the load starts.
        assert_eq!(
            index.embed_for_highlights(&texts, &never).unwrap(),
            passages
        );
        index.wait_for_highlight_session();
        let runtime = loaded().expect("loaded in the background");
        assert_eq!(
            index.embed_for_highlights(&texts, &never).unwrap(),
            passages
        );

        // Idle: dropped, and nothing else holds it.
        let until = Instant::now() + Duration::from_secs(10);
        while runtime.upgrade().is_some() && Instant::now() < until {
            std::thread::sleep(idle / 4);
        }
        assert!(runtime.upgrade().is_none() && loaded().is_none());

        // The next call loads it again; closing the index ends its thread.
        assert_eq!(
            index.embed_for_highlights(&texts, &never).unwrap(),
            passages
        );
        index.wait_for_highlight_session();
        assert!(loaded().is_some());
        drop(index);
        while session.upgrade().is_some() && Instant::now() < until {
            std::thread::sleep(idle / 4);
        }
        assert!(session.upgrade().is_none(), "the session's thread ended");
    }

    #[test]
    fn pardes_shared_graph_search_highlighting_and_reload() {
        let dir = TempDir::new("official_pardes_shared_graph");
        let model_path = mock::write_stub_onnx_package(&dir.join("model"));
        let mut model = family(vec![package(&model_path, "int8")], 3);
        // The hash-only backend has no tokenizer and cannot apply a distinct
        // query cap; the real 128/512 policy is covered by the ONNX parity run.
        model.query_max_tokens = Some(512);
        model.normalization_version = 2;
        model.chunking_identity = ChunkerConfig {
            embedding_text_version: 3,
            normalization_version: 2,
            ..ChunkerConfig::default()
        }
        .identity();
        let vectors = dir.join("vectors");
        install(&dir, "pardes30", &vectors, &model_path, &model, 30);
        let mut index =
            OfficialSemanticIndex::open(config(&vectors, &model_path, &model, "int8")).unwrap();
        let raw = "<b>מִצְוַת</b>  תפילין";
        let clean = crate::semantic::pardes_clean::clean(raw);
        let expected = |text: &str| {
            let mut vector = mock::hash_embedding(text, DIM);
            crate::semantic::embedding::normalize_validated(&mut vector, DIM).unwrap();
            vector
        };
        assert_eq!(
            index.embed_query(raw).unwrap(),
            expected(&format!("query: {clean}"))
        );
        assert_eq!(
            index
                .embed_passages(&[raw], &CancellationToken::new())
                .unwrap(),
            vec![expected(&clean)]
        );
        assert!(
            index.passage.is_none(),
            "Pardes must not load a second graph"
        );
        install(&dir, "pardes31", &vectors, &model_path, &model, 31);
        index.reload_vectors().unwrap();
        assert_eq!(index.set_info().library_version, 31);
    }
}
