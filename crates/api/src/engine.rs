//! An installed vector set, opened through the engine's own coordinator, and one method per
//! capability the host uses.

use crate::error::{Error, Result};
use crate::highlight::{self, Highlight, HighlightRequest, QuickHighlights};
use crate::model::{self, LicenseText};
use crate::resolver::{book_id_of, book_key, live_keys_for, resolver_for, RecordingResolver};
use crate::update::{Update, UpdateRequest};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::config::profiles::DEFAULT_WINDOW_PENALTY;
use otzaria_semantic_search::hybrid::coordinator::{HybridCoordinator, HybridSearchParams};
use otzaria_semantic_search::semantic::embedding::EmbeddingDeployment;
use otzaria_semantic_search::semantic::model_package::validate_model;
use otzaria_semantic_search::semantic::official_index::{
    readable_store_for, LocalModel, OfficialIndexConfig, OfficialSemanticIndex, ReloadOutcome,
};
use otzaria_semantic_search::semantic::resolve::{BookSet, CandidateResolver};
use otzaria_semantic_search::semantic::segment_set::{
    self, CompactionPolicy, InstallExpectation, InstallSource, IvfFiles, ReleaseManifest,
};
use otzaria_semantic_search::semantic::types::{SearchFilters, SearchMode};
use otzaria_semantic_search::semantic::versioning::{
    IndexVersion, ModelIdentity, ModelPackage, TextIdentity,
};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// The line recipe the server builds the vectors under (`crates/seforim-text`).
pub const LINE_TEXT_VERSION: u32 = 4;
/// The most hits one search returns, and the furthest page offset.
pub const MAX_K: usize = 10_000;
/// Hits a search returns when the request does not say.
pub const DEFAULT_K: usize = 20;

/// What to open: the set directory, and where the ONNX Runtime library is; nothing about the
/// host's library.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenRequest {
    pub vectors_dir: PathBuf,
    /// A query model the host keeps itself (its ONNX graph, `tokenizer.json` beside it);
    /// `None` opens the model [`Engine::check_for_updates`] installed for the set.
    pub model_path: Option<PathBuf>,
    /// With `model_path`: the family's `model.json` text; `None` reads the one beside it.
    pub model_json: Option<String>,
    /// The installed model's precision, `"int8"` or `"fp32"`; `None` takes int8 when it is
    /// installed, else whichever is.
    #[serde(default)]
    pub precision: Option<String>,
    pub onnx_runtime: Option<PathBuf>,
    /// `None` is [`LINE_TEXT_VERSION`].
    pub line_text_version: Option<u32>,
    pub scan_threads: Option<usize>,
}

impl OpenRequest {
    /// The set at `vectors_dir` with the model installed for it.
    pub fn installed(vectors_dir: impl Into<PathBuf>) -> Self {
        Self {
            vectors_dir: vectors_dir.into(),
            model_path: None,
            model_json: None,
            precision: None,
            onnx_runtime: None,
            line_text_version: None,
            scan_threads: None,
        }
    }

    /// The set at `vectors_dir` with the host's own model at `model_path`.
    pub fn new(vectors_dir: impl Into<PathBuf>, model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: Some(model_path.into()),
            ..Self::installed(vectors_dir)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    pub k: usize,
    /// Hits to skip, for the next page.
    pub offset: usize,
    /// `book.id`s the hits may come from; `None` searches every book.
    pub books: Option<Vec<u64>>,
}

impl SearchRequest {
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
    pub book_id: u64,
    pub line_index: u64,
    pub k: usize,
    pub books: Option<Vec<u64>>,
}

impl SimilarRequest {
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
    pub max_delta_ratio: Option<f64>,
    pub max_segments: Option<u32>,
    pub max_dead_ratio: Option<f64>,
    pub min_free_space_factor: Option<f64>,
    pub refresh_hints: Option<bool>,
    pub force: Option<bool>,
}

/// One line a search found: the host reads its text by `(book_id, line_index)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub book_id: u64,
    pub line_index: u64,
    pub window: u8,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub hits: Vec<SearchHit>,
    pub generation: u64,
    /// `false` when the semantic side could not serve the search; `fallback_reason` says why.
    pub semantic_available: bool,
    pub fallback_reason: Option<String>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Info {
    pub vectors_dir: PathBuf,
    pub generation: u64,
    /// The library version the data is for.
    pub library_version: u32,
    pub library_release_tag: String,
    pub set_books: u32,
    pub segments: usize,
    pub slots_live: u64,
    pub slots_dead: u64,
    pub bytes_on_disk: u64,
    pub needs_compaction: bool,
    pub recovered_from_previous: bool,
    pub identity_digest: String,
    pub model_family: String,
    pub embedding_dim: u32,
    pub model_loaded: bool,
    pub embedding_backend: Option<String>,
}

/// What a set directory holds, read without opening it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorsInfo {
    pub generation: u64,
    pub library_version: u32,
    pub library_release_tag: String,
    pub segments: usize,
    pub slots_live: u64,
    pub bytes_on_disk: u64,
    pub needs_compaction: bool,
    pub model_family: String,
    /// The precisions of the installed models the set accepts; empty when it needs a model
    /// downloaded.
    pub models_installed: Vec<String>,
}

/// The query model an engine opened.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub family_id: String,
    pub tokenizer_checksum: String,
    /// The package checksum (`otzaria-onnx-package-v1`).
    pub checksum: String,
    pub quantization: String,
    pub embedding_dim: u32,
    pub graph: PathBuf,
    /// Installed by the engine, not named by the host.
    pub managed: bool,
    /// The model's licence and notices, to show the user.
    pub license: Vec<LicenseText>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadResult {
    pub reloaded: bool,
    pub generation: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactResult {
    pub compacted: bool,
    pub reason: String,
    pub generation: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub slots_before: u64,
    pub slots_after: u64,
    pub records_pruned: u64,
    pub hints_refreshed: u64,
    pub elapsed_ms: u64,
    /// Whether the engine moved to the compacted generation.
    pub reloaded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyResult {
    pub generation: u64,
    pub segments: u32,
    pub bytes_checked: u64,
    pub elapsed_ms: u64,
    /// The set changed while it was read; verify again.
    pub superseded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetireResult {
    pub generation: u64,
    pub retired: bool,
    pub retired_generation: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryTokens {
    /// Each text's length as a query, special tokens included; 0 for nothing to embed.
    pub counts: Vec<u32>,
    pub query_max_tokens: u32,
    pub overhead_tokens: u32,
}

/// A scan hit before resolution: where its text was when the set was built.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanHit {
    pub key: String,
    pub score: f32,
    pub window: u8,
    pub records: Vec<ScanRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanRecord {
    pub book: String,
    pub book_id: Option<u64>,
    pub line_index: u32,
    pub window: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugScan {
    pub generation: u64,
    pub hits: Vec<ScanHit>,
}

/// What an install did (inside [`crate::update`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallReport {
    pub kind: String,
    pub library_version: u32,
    pub generation: u64,
    pub segments: u32,
    pub slots_added: u64,
    pub already_applied: bool,
    pub needs_compaction: bool,
}

/// An installed vector set, open for search. Every method takes `&self`, so one engine
/// serves many threads.
pub struct Engine {
    coordinator: HybridCoordinator,
    vectors_dir: PathBuf,
    resolver: RwLock<Arc<dyn CandidateResolver>>,
    /// The query model, for the highlight cache's keys.
    model_key: String,
    model: OpenedModel,
    highlights: highlight::Cache,
}

struct OpenedModel {
    spec: ModelSpec,
    managed: bool,
    license: Vec<String>,
}

fn check_id(id: u64) -> Result<u64> {
    if id > i64::MAX as u64 {
        Err(Error::Invalid(format!(
            "book id {id} is out of range: ids are 0..=i64::MAX"
        )))
    } else {
        Ok(id)
    }
}

fn check_k(k: usize) -> Result<()> {
    if k == 0 || k > MAX_K {
        return Err(Error::Invalid(format!("k must be 1..={MAX_K}, not {k}")));
    }
    Ok(())
}

fn book_keys(ids: &[u64]) -> Result<Vec<String>> {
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

/// The installed model the set at `vectors_dir` accepts, of `precision` when asked; refused
/// with what the set needs and what is there.
fn installed_model(vectors_dir: &Path, precision: Option<&str>) -> Result<model::Installed> {
    let info = segment_set::info(vectors_dir)?.ok_or_else(|| {
        Error::NotFound(format!(
            "no vector set is installed at {}; check for updates first",
            vectors_dir.display()
        ))
    })?;
    let family = info.identity.model;
    let installed = model::installed(vectors_dir);
    if let Some(found) = model::choose(&installed, &family, precision) {
        return Ok(found.clone());
    }
    let list = |packages: Vec<String>| match packages.is_empty() {
        true => "none".to_string(),
        false => packages.join(", "),
    };
    Err(Error::Invalid(format!(
        "the vectors at {} need a model of family {} ({}{}), and the installed models are {}; \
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
        precision.map_or(String::new(), |p| format!("; {p} asked")),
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

/// The family `model_json` declares, and the package at `model_path` as one of its members.
pub(crate) fn explicit_model(model_path: &Path, model_json: Option<&str>) -> Result<ModelSpec> {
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
    pub fn open(request: OpenRequest) -> Result<Self> {
        let opened = match &request.model_path {
            Some(path) => OpenedModel {
                spec: explicit_model(path, request.model_json.as_deref())?,
                managed: false,
                license: model::license_names(&model_package_dir(path)),
            },
            None => {
                let found = installed_model(&request.vectors_dir, request.precision.as_deref())?;
                let family = segment_set::info(&request.vectors_dir)?
                    .map(|info| info.identity.model)
                    .ok_or_else(|| Error::NotFound("the vector set is gone".into()))?;
                OpenedModel {
                    spec: ModelSpec {
                        graph: found.graph(),
                        package: found.package(),
                        family,
                    },
                    managed: true,
                    license: found.record.license,
                }
            }
        };
        let (family, package) = (&opened.spec.family, &opened.spec.package);
        let model = opened.spec.local();
        let model_key = format!("{}/{}", family.family_id, package.checksum);
        let index = OfficialSemanticIndex::open(OfficialIndexConfig {
            vectors_dir: request.vectors_dir.clone(),
            text: TextIdentity::with_line_text_version(
                request.line_text_version.unwrap_or(LINE_TEXT_VERSION),
            ),
            model,
            deployment: EmbeddingDeployment {
                onnx_runtime: request.onnx_runtime.clone(),
                ..Default::default()
            },
            scan_threads: request.scan_threads.and_then(NonZeroUsize::new),
        })?;
        let loaded = &index.identity().model;
        if family.tokenizer_checksum != loaded.tokenizer_checksum {
            return Err(Error::Invalid(format!(
                "model.json declares tokenizer_checksum '{}', and the model and the set have '{}'",
                family.tokenizer_checksum, loaded.tokenizer_checksum
            )));
        }
        let resolver = resolver_for(&request.vectors_dir, index.generation())?;
        Ok(Self {
            coordinator: HybridCoordinator::with_official_index(index),
            vectors_dir: request.vectors_dir,
            resolver: RwLock::new(resolver),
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
        Ok(segment_set::info(vectors_dir)?.map(|info| VectorsInfo {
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

    fn generation(&self) -> u64 {
        self.coordinator
            .vector_set_info()
            .map_or(0, |info| info.generation)
    }

    fn current_resolver(&self) -> Arc<dyn CandidateResolver> {
        self.resolver
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The library version the open data is for; the host compares it with its own
    /// `seforim.db` and decides what to do with results.
    pub fn library_version(&self) -> Result<u32> {
        self.coordinator
            .vector_set_info()
            .map(|info| info.library_version)
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))
    }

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
            managed: self.model.managed,
            license: model::license_texts(&model_package_dir(&spec.graph), &self.model.license),
        }
    }

    /// Opens the generation `CURRENT` names now, after an update or a compaction. Vectors
    /// that need another model are refused: open the engine again.
    pub fn reload(&self) -> Result<ReloadResult> {
        if let Some(info) = segment_set::info(&self.vectors_dir)? {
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
        let outcome = self.coordinator.reload_semantic_vectors()?;
        let reloaded = matches!(outcome, Some(ReloadOutcome::Reloaded { .. }));
        if reloaded {
            let resolver = resolver_for(&self.vectors_dir, self.generation())?;
            *self.resolver.write().unwrap_or_else(|e| e.into_inner()) = resolver;
            self.coordinator.clear_query_cache();
        }
        Ok(ReloadResult {
            reloaded,
            generation: self.generation(),
        })
    }

    pub fn search(&self, request: &SearchRequest) -> Result<SearchResult> {
        self.search_with(request, self.current_resolver().as_ref())
    }

    /// [`Self::search`] through `resolver` instead of the seam's.
    #[doc(hidden)]
    pub fn search_with(
        &self,
        request: &SearchRequest,
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResult> {
        self.run(
            &request.query,
            None,
            request.k,
            request.offset,
            request.books.as_deref(),
            resolver,
        )
    }

    /// Lines like a line of the library, the line itself left out.
    pub fn similar(&self, request: &SimilarRequest) -> Result<SearchResult> {
        self.similar_with(request, self.current_resolver().as_ref())
    }

    /// [`Self::similar`] through `resolver` instead of the seam's.
    #[doc(hidden)]
    pub fn similar_with(
        &self,
        request: &SimilarRequest,
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResult> {
        check_k(request.k)?;
        let vector = self.line_vector(request.book_id, request.line_index)?;
        let mut result = self.run(
            "",
            Some(vector),
            request.k + 1,
            0,
            request.books.as_deref(),
            resolver,
        )?;
        result
            .hits
            .retain(|h| (h.book_id, h.line_index) != (request.book_id, request.line_index));
        result.hits.truncate(request.k);
        Ok(result)
    }

    /// The stored vector of a line: the book's slot holding the line's first window key in
    /// the key file, wherever the line was when the set was built; without a key file, through
    /// the set's records, right while the host's library version is the set's.
    fn line_vector(&self, book_id: u64, line_index: u64) -> Result<Vec<f32>> {
        let slots = self.coordinator.book_slots(&book_key(check_id(book_id)?))?;
        let keys =
            crate::resolver::key_file_for(&self.vectors_dir, slots.generation)?.and_then(|file| {
                let index = file.find(i64::try_from(book_id).ok()?)?;
                let block = file.block(index);
                let line = usize::try_from(line_index)
                    .ok()
                    .filter(|&l| l < block.lines())?;
                Some(block.keys[block.windows(line)].to_vec())
            });
        let by_key = keys.as_ref().and_then(|keys| {
            keys.iter().find_map(|&key| {
                slots
                    .slots
                    .iter()
                    .find(|s| s.slot.key.column_value() == key)
            })
        });
        let slot = by_key
            .or_else(|| {
                slots
                    .slots
                    .iter()
                    .filter(|s| u64::from(s.hint) == line_index)
                    .min_by_key(|s| s.window)
            })
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "book {book_id} line {line_index} has no vector in this set"
                ))
            })?;
        self.coordinator
            .decode_slots(&[slot.slot], slots.generation)?
            .pop()
            .flatten()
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
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResult> {
        check_k(k)?;
        if offset > MAX_K {
            return Err(Error::Invalid(format!("offset must be at most {MAX_K}")));
        }
        let generation = self.generation();
        if books.is_some_and(<[u64]>::is_empty) {
            return Ok(SearchResult {
                hits: Vec::new(),
                generation,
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
        let recording = RecordingResolver::new(resolver);
        let result = self.coordinator.search_cancellable(
            query,
            Vec::new(),
            &params,
            &recording,
            &CancellationToken::new(),
        )?;
        let hits = result
            .results
            .iter()
            .filter_map(|item| {
                Some(SearchHit {
                    book_id: book_id_of(&item.file_path)?,
                    line_index: item.segment,
                    window: recording
                        .window_of(&item.file_path, item.segment)
                        .unwrap_or(0),
                    score: item.semantic_score.unwrap_or(item.fused_score),
                })
            })
            .collect();
        Ok(SearchResult {
            hits,
            generation,
            semantic_available: result.semantic_available,
            fallback_reason: result.fallback_reason,
            latency_ms: result.latency_ms,
        })
    }

    /// Each text's vector in the open model, as a query or as a stored line.
    pub fn embed(&self, texts: &[&str], as_passage: bool) -> Result<Vec<Vec<f32>>> {
        let cancel = CancellationToken::new();
        Ok(if as_passage {
            self.coordinator.embed_passages(texts, &cancel)?
        } else {
            self.coordinator.embed_queries(texts, &cancel)?
        })
    }

    /// For each text, the span of its clause nearest the query, or `None` when the line is
    /// short or no clause clearly fits; in order, one entry per text. A clause that shares
    /// two or more query words, more than any other, is chosen by them; the clauses left go
    /// to the model together, in as few padded runs as pay.
    pub fn highlights(&self, request: &HighlightRequest) -> Result<Vec<Option<Highlight>>> {
        let cancel = CancellationToken::new();
        highlight::highlights(
            request,
            &self.model_key,
            &self.highlights,
            || {
                Ok(self
                    .coordinator
                    .embed_query_cached(&request.query, &cancel)?)
            },
            |texts| Ok(self.coordinator.embed_passages(texts, &cancel)?),
        )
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
    pub fn compact(&self, policy: &CompactPolicy) -> Result<CompactResult> {
        let default = CompactionPolicy::default();
        let policy = CompactionPolicy {
            max_delta_ratio: policy.max_delta_ratio.unwrap_or(default.max_delta_ratio),
            max_segments: policy.max_segments.unwrap_or(default.max_segments),
            max_dead_ratio: policy.max_dead_ratio.unwrap_or(default.max_dead_ratio),
            min_free_space_factor: policy
                .min_free_space_factor
                .unwrap_or(default.min_free_space_factor),
            refresh_hints: policy.refresh_hints.unwrap_or(default.refresh_hints),
            force: policy.force.unwrap_or(default.force),
        };
        let live = live_keys_for(&self.vectors_dir)?;
        let report = segment_set::compact(
            &self.vectors_dir,
            &policy,
            live.as_deref(),
            &CancellationToken::new(),
        )?;
        let reload = self.reload()?;
        Ok(CompactResult {
            compacted: report.compacted,
            reason: report.reason,
            generation: report.generation,
            bytes_before: report.bytes_before,
            bytes_after: report.bytes_after,
            slots_before: report.slots_before,
            slots_after: report.slots_after,
            records_pruned: report.records_pruned,
            hints_refreshed: report.hints_refreshed,
            elapsed_ms: report.elapsed_ms,
            reloaded: reload.reloaded,
        })
    }

    /// Reads every block of the set against its checksums (the whole set).
    pub fn verify(&self) -> Result<VerifyResult> {
        let report = segment_set::scrub(&self.vectors_dir, &CancellationToken::new())?;
        Ok(VerifyResult {
            generation: report.generation,
            segments: report.segments,
            bytes_checked: report.bytes_checked,
            elapsed_ms: report.elapsed_ms,
            superseded: report.superseded,
        })
    }

    /// Frees the fallback generation's disk, only while the open one is still current.
    pub fn retire_previous(&self) -> Result<RetireResult> {
        let opened = self
            .coordinator
            .opened_vector_generation()
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))?;
        let report = segment_set::retire_previous_for_open_generation(
            &self.vectors_dir,
            &opened,
            &CancellationToken::new(),
        )?;
        Ok(RetireResult {
            generation: report.generation,
            retired: report.retired,
            retired_generation: report.retired_generation,
        })
    }

    /// Diagnostics: the scan's own hits, before any resolver.
    pub fn debug_scan(&self, request: &SearchRequest) -> Result<DebugScan> {
        check_k(request.k)?;
        let cancel = CancellationToken::new();
        let vector = self
            .coordinator
            .embed_query_cached(&request.query, &cancel)?;
        let books = request
            .books
            .as_deref()
            .map(|ids| book_keys(ids).map(|keys| keys.into_iter().collect::<BookSet>()))
            .transpose()?;
        let found = self.coordinator.vector_hits_many(
            &[&vector],
            request.k,
            books.as_ref(),
            DEFAULT_WINDOW_PENALTY,
            &cancel,
        )?;
        let hits = found
            .per_query
            .into_iter()
            .next()
            .unwrap_or_default()
            .iter()
            .map(|hit| ScanHit {
                key: hit.key.to_hex(),
                score: hit.score,
                window: hit.window,
                records: hit
                    .records
                    .iter()
                    .map(|r| ScanRecord {
                        book: r.book.to_string(),
                        book_id: book_id_of(&r.book),
                        line_index: r.hint,
                        window: r.window,
                    })
                    .collect(),
            })
            .collect();
        Ok(DebugScan {
            generation: found.generation,
            hits,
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
    pub segment: &'a Path,
    pub published_sha256: Option<String>,
    pub ivf_index: Option<&'a Path>,
    pub ivf_rotation: Option<&'a Path>,
}

/// Installs one release through the engine's install path; what the updater runs.
pub(crate) fn install(files: &InstallFiles<'_>) -> Result<InstallReport> {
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
    let source = InstallSource {
        segment: files.segment,
        manifest_json: &manifest_json,
    };
    let cancel = CancellationToken::new();
    let report = match files.ivf_index {
        Some(index) => segment_set::install_package_with_ivf(
            files.vectors_dir,
            &source,
            &IvfFiles {
                index,
                rotation: files.ivf_rotation,
            },
            &expect,
            &cancel,
        ),
        None => segment_set::install_package(files.vectors_dir, &source, &expect, &cancel),
    }?;
    Ok(InstallReport {
        kind: serde_json::to_value(report.kind)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        library_version: report.library_version,
        generation: report.generation,
        segments: report.segments,
        slots_added: report.slots_added,
        already_applied: report.already_applied,
        needs_compaction: report.needs_compaction,
    })
}
