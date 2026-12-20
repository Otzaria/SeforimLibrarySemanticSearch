//! The engine behind a handle: an installed vector set opened through the engine's own
//! coordinator, and the calls the ABI exposes, in safe Rust.

use crate::resolver::{book_id_of, book_key, live_keys_for, resolver_for, RecordingResolver};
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
use serde_json::{json, Value};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// The line recipe the server builds the vectors under (`crates/seforim-text`).
pub const LINE_TEXT_VERSION: u32 = 4;
/// The most hits one search returns.
pub const MAX_K: usize = 10_000;

fn default_line_text_version() -> u32 {
    LINE_TEXT_VERSION
}

fn default_k() -> usize {
    20
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenRequest {
    pub vectors_dir: PathBuf,
    /// The query model's ONNX graph; `tokenizer.json` beside it.
    pub model_path: PathBuf,
    /// The family's `model.json` text; `None` reads the one beside the graph.
    #[serde(default)]
    pub model_json: Option<String>,
    #[serde(default)]
    pub onnx_runtime: Option<PathBuf>,
    #[serde(default = "default_line_text_version")]
    pub line_text_version: u32,
    #[serde(default)]
    pub scan_threads: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InstallRequest {
    pub vectors_dir: PathBuf,
    pub model_path: PathBuf,
    #[serde(default)]
    pub model_json: Option<String>,
    #[serde(default = "default_line_text_version")]
    pub line_text_version: u32,
    /// A release directory: `release.json` and `segment.oxv`.
    #[serde(default)]
    pub package_dir: Option<PathBuf>,
    /// Override the files in `package_dir`, or name them without one.
    #[serde(default)]
    pub segment: Option<PathBuf>,
    #[serde(default)]
    pub manifest: Option<PathBuf>,
    /// The manifest's SHA-256 as published outside it.
    #[serde(default)]
    pub published_sha256: Option<String>,
    /// The IVF index the manifest names, and its rotation when it has one.
    #[serde(default)]
    pub ivf_index: Option<PathBuf>,
    #[serde(default)]
    pub ivf_rotation: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default = "default_k")]
    pub k: usize,
    /// `book.id`s the hits may come from; absent searches every book.
    #[serde(default)]
    pub books: Option<Vec<u64>>,
    /// Hits to skip, for the next page.
    #[serde(default)]
    pub offset: usize,
}

/// Lines like one line of the library, by its stored vector: no text needed.
#[derive(Debug, Clone, Deserialize)]
pub struct SimilarRequest {
    pub book_id: u64,
    pub line_index: u64,
    #[serde(default = "default_k")]
    pub k: usize,
    #[serde(default)]
    pub books: Option<Vec<u64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextsRequest {
    pub texts: Vec<String>,
    /// Embed as stored lines are embedded, not as queries.
    #[serde(default)]
    pub as_passage: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CompactRequest {
    pub max_delta_ratio: Option<f64>,
    pub max_segments: Option<u32>,
    pub max_dead_ratio: Option<f64>,
    pub min_free_space_factor: Option<f64>,
    pub refresh_hints: Option<bool>,
    pub force: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchHit {
    pub book_id: u64,
    pub line_index: u64,
    pub window: u8,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub hits: Vec<SearchHit>,
    pub generation: u64,
    pub semantic_available: bool,
    pub fallback_reason: Option<String>,
    pub latency_ms: u64,
}

pub struct Engine {
    coordinator: HybridCoordinator,
    vectors_dir: PathBuf,
    resolver: RwLock<Arc<dyn CandidateResolver>>,
}

fn check_id(id: u64) -> Result<u64, String> {
    if id > i64::MAX as u64 {
        Err(format!(
            "book id {id} is out of range: ids are 0..=i64::MAX"
        ))
    } else {
        Ok(id)
    }
}

/// The family `model_json` declares, and the package at `model_path` as one of its members.
fn local_model(
    model_path: &Path,
    model_json: Option<&str>,
) -> Result<(LocalModel, ModelIdentity, ModelPackage), String> {
    let text = match model_json {
        Some(text) => text.to_string(),
        None => {
            let beside = model_path.with_file_name("model.json");
            std::fs::read_to_string(&beside)
                .map_err(|e| format!("cannot read {}: {e}", beside.display()))?
        }
    };
    let family: ModelIdentity = serde_json::from_str(&text)
        .map_err(|e| format!("model.json is not a model identity: {e}"))?;
    let checksum = validate_model(model_path)
        .map_err(|e| e.to_string())?
        .checksum()
        .to_string();
    let package = family
        .query_packages
        .iter()
        .find(|p| p.checksum == checksum)
        .cloned()
        .ok_or_else(|| {
            format!(
                "the model at {} (package {checksum}) is not one of the family's query packages",
                model_path.display()
            )
        })?;
    let local = LocalModel::of_family(model_path.to_path_buf(), &family, &package.quantization);
    Ok((local, family, package))
}

impl Engine {
    pub fn open(request: OpenRequest) -> Result<Self, String> {
        let (model, family, _) = local_model(&request.model_path, request.model_json.as_deref())?;
        let scan_threads = match request.scan_threads {
            None | Some(0) => None,
            Some(n) => NonZeroUsize::new(n),
        };
        let index = OfficialSemanticIndex::open(OfficialIndexConfig {
            vectors_dir: request.vectors_dir.clone(),
            text: TextIdentity::with_line_text_version(request.line_text_version),
            model,
            deployment: EmbeddingDeployment {
                onnx_runtime: request.onnx_runtime.clone(),
                ..Default::default()
            },
            scan_threads,
        })
        .map_err(|e| e.to_string())?;
        let loaded = &index.identity().model;
        if family.tokenizer_checksum != loaded.tokenizer_checksum {
            return Err(format!(
                "model.json declares tokenizer_checksum '{}', and the model and the set have '{}'",
                family.tokenizer_checksum, loaded.tokenizer_checksum
            ));
        }
        let resolver = resolver_for(&request.vectors_dir, index.generation())?;
        Ok(Self {
            coordinator: HybridCoordinator::with_official_index(index),
            vectors_dir: request.vectors_dir,
            resolver: RwLock::new(resolver),
        })
    }

    fn generation(&self) -> u64 {
        self.coordinator
            .vector_set_info()
            .map_or(0, |info| info.generation)
    }

    /// The library version the open generation's data is for; the host compares it with
    /// its own `seforim.db` and decides what to do with results.
    pub fn library_version(&self) -> Result<u32, String> {
        self.coordinator
            .vector_set_info()
            .map(|info| info.library_version)
            .ok_or_else(|| "no vector set is open".to_string())
    }

    fn refresh_resolver(&self) -> Result<(), String> {
        let resolver = resolver_for(&self.vectors_dir, self.generation())?;
        *self.resolver.write().unwrap_or_else(|e| e.into_inner()) = resolver;
        self.coordinator.clear_query_cache();
        Ok(())
    }

    /// Open the generation `CURRENT` names, after an install or a compaction.
    pub fn reload(&self) -> Result<Value, String> {
        let outcome = self
            .coordinator
            .reload_semantic_vectors()
            .map_err(|e| e.to_string())?;
        let reloaded = matches!(outcome, Some(ReloadOutcome::Reloaded { .. }));
        if reloaded {
            self.refresh_resolver()?;
        }
        Ok(json!({ "reloaded": reloaded, "generation": self.generation() }))
    }

    pub fn compact(&self, request: CompactRequest) -> Result<Value, String> {
        let default = CompactionPolicy::default();
        let policy = CompactionPolicy {
            max_delta_ratio: request.max_delta_ratio.unwrap_or(default.max_delta_ratio),
            max_segments: request.max_segments.unwrap_or(default.max_segments),
            max_dead_ratio: request.max_dead_ratio.unwrap_or(default.max_dead_ratio),
            min_free_space_factor: request
                .min_free_space_factor
                .unwrap_or(default.min_free_space_factor),
            refresh_hints: request.refresh_hints.unwrap_or(default.refresh_hints),
            force: request.force.unwrap_or(default.force),
        };
        let live = live_keys_for(&self.vectors_dir)?;
        let report = segment_set::compact(
            &self.vectors_dir,
            &policy,
            live.as_deref(),
            &CancellationToken::new(),
        )
        .map_err(|e| e.to_string())?;
        let reload = self.reload()?;
        Ok(json!({
            "compacted": report.compacted,
            "reason": report.reason,
            "generation": report.generation,
            "bytes_before": report.bytes_before,
            "bytes_after": report.bytes_after,
            "slots_before": report.slots_before,
            "slots_after": report.slots_after,
            "records_pruned": report.records_pruned,
            "hints_refreshed": report.hints_refreshed,
            "elapsed_ms": report.elapsed_ms,
            "reloaded": reload["reloaded"],
        }))
    }

    pub fn info(&self) -> Result<Value, String> {
        let info = self
            .coordinator
            .vector_set_info()
            .ok_or("no vector set is open")?;
        let status = self.coordinator.status();
        Ok(json!({
            "abi_version": crate::SEM_ABI_VERSION,
            "vectors_dir": self.vectors_dir.display().to_string(),
            "generation": info.generation,
            "library_version": info.library_version,
            "library_release_tag": info.library_release_tag,
            "set_books": status.indexed_book_count,
            "segments": info.segments.len(),
            "slots_live": info.slots_live,
            "slots_dead": info.slots_dead,
            "bytes_on_disk": info.bytes_on_disk,
            "needs_compaction": info.needs_compaction,
            "recovered_from_previous": info.recovered_from_previous,
            "identity_digest": info.identity_digest,
            "model_family": info.identity.model.family_id,
            "embedding_dim": info.identity.model.embedding_dim,
            "model_loaded": status.model_loaded,
            "embedding_backend": status.embedding_backend,
        }))
    }

    pub fn search(&self, request: &SearchRequest) -> Result<SearchResponse, String> {
        self.search_with(request, self.current_resolver().as_ref())
    }

    /// [`Self::search`] through `resolver` instead of the seam's.
    #[doc(hidden)]
    pub fn search_with(
        &self,
        request: &SearchRequest,
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResponse, String> {
        self.run(
            &request.query,
            None,
            request.k,
            request.offset,
            request.books.as_deref(),
            resolver,
        )
    }

    fn current_resolver(&self) -> Arc<dyn CandidateResolver> {
        self.resolver
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn similar(&self, request: &SimilarRequest) -> Result<SearchResponse, String> {
        self.similar_with(request, self.current_resolver().as_ref())
    }

    /// [`Self::similar`] through `resolver` instead of the seam's.
    #[doc(hidden)]
    pub fn similar_with(
        &self,
        request: &SimilarRequest,
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResponse, String> {
        check_k(request.k)?;
        let vector = self.line_vector(request.book_id, request.line_index)?;
        let mut response = self.run(
            "",
            Some(vector),
            request.k + 1,
            0,
            request.books.as_deref(),
            resolver,
        )?;
        response
            .hits
            .retain(|h| (h.book_id, h.line_index) != (request.book_id, request.line_index));
        response.hits.truncate(request.k);
        Ok(response)
    }

    /// The stored vector of a line, through the set's records: where the line was when the
    /// set was built, so right while the host's library version is the set's.
    fn line_vector(&self, book_id: u64, line_index: u64) -> Result<Vec<f32>, String> {
        let book = book_key(check_id(book_id)?);
        let slots = self
            .coordinator
            .book_slots(&book)
            .map_err(|e| e.to_string())?;
        let slot = slots
            .slots
            .iter()
            .filter(|s| u64::from(s.hint) == line_index)
            .min_by_key(|s| s.window)
            .ok_or_else(|| format!("book {book_id} line {line_index} has no vector in this set"))?;
        self.coordinator
            .decode_slots(&[slot.slot], slots.generation)
            .map_err(|e| e.to_string())?
            .pop()
            .flatten()
            .ok_or_else(|| "the set changed while reading the line's vector; try again".into())
    }

    fn run(
        &self,
        query: &str,
        query_vector: Option<Vec<f32>>,
        k: usize,
        offset: usize,
        books: Option<&[u64]>,
        resolver: &dyn CandidateResolver,
    ) -> Result<SearchResponse, String> {
        check_k(k)?;
        if offset > MAX_K {
            return Err(format!("offset must be at most {MAX_K}"));
        }
        let generation = self.generation();
        if books.is_some_and(<[u64]>::is_empty) {
            return Ok(SearchResponse {
                hits: Vec::new(),
                generation,
                semantic_available: true,
                fallback_reason: None,
                latency_ms: 0,
            });
        }
        let filters = books
            .map(|ids| -> Result<SearchFilters, String> {
                Ok(SearchFilters {
                    book_paths: Some(
                        ids.iter()
                            .map(|&id| check_id(id).map(book_key))
                            .collect::<Result<_, _>>()?,
                    ),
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
        let result = self
            .coordinator
            .search_cancellable(
                query,
                Vec::new(),
                &params,
                &recording,
                &CancellationToken::new(),
            )
            .map_err(|e| e.to_string())?;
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
        Ok(SearchResponse {
            hits,
            generation,
            semantic_available: result.semantic_available,
            fallback_reason: result.fallback_reason,
            latency_ms: result.latency_ms,
        })
    }

    /// Each text's vector, as a query or as a stored line.
    pub fn embed(&self, request: &TextsRequest) -> Result<Value, String> {
        let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
        let cancel = CancellationToken::new();
        let vectors = if request.as_passage {
            self.coordinator.embed_passages(&texts, &cancel)
        } else {
            self.coordinator.embed_queries(&texts, &cancel)
        }
        .map_err(|e| e.to_string())?;
        Ok(json!({ "vectors": vectors, "as_passage": request.as_passage }))
    }

    /// Each text's length as a query, in the model's tokens, and the cap a query is cut at.
    pub fn query_tokens(&self, request: &TextsRequest) -> Result<Value, String> {
        let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
        let counts = self
            .coordinator
            .query_token_counts(&texts)
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "counts": counts.counts,
            "query_max_tokens": counts.query_max_tokens,
            "overhead_tokens": counts.overhead_tokens,
        }))
    }

    /// Reads every block of the set against its checksums.
    pub fn verify(&self) -> Result<Value, String> {
        let report = segment_set::scrub(&self.vectors_dir, &CancellationToken::new())
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "generation": report.generation,
            "segments": report.segments,
            "bytes_checked": report.bytes_checked,
            "elapsed_ms": report.elapsed_ms,
            "superseded": report.superseded,
        }))
    }

    /// Removes the fallback generation, only while the open one is still `CURRENT`.
    pub fn retire_previous(&self) -> Result<Value, String> {
        let opened = self
            .coordinator
            .opened_vector_generation()
            .ok_or("no vector set is open")?;
        let report = segment_set::retire_previous_for_open_generation(
            &self.vectors_dir,
            &opened,
            &CancellationToken::new(),
        )
        .map_err(|e| e.to_string())?;
        Ok(json!({
            "generation": report.generation,
            "retired": report.retired,
            "retired_generation": report.retired_generation,
        }))
    }

    /// The scan's own hits, before any resolver: each vector's key, score and the records it
    /// was built at. For diagnostics and tests; a host shows only [`Self::search`]'s lines.
    pub fn debug_scan(&self, request: &SearchRequest) -> Result<Value, String> {
        check_k(request.k)?;
        let cancel = CancellationToken::new();
        let vector = self
            .coordinator
            .embed_query_cached(&request.query, &cancel)
            .map_err(|e| e.to_string())?;
        let books = request
            .books
            .as_ref()
            .map(|ids| {
                ids.iter()
                    .map(|&id| check_id(id).map(book_key))
                    .collect::<Result<BookSet, _>>()
            })
            .transpose()?;
        let found = self
            .coordinator
            .vector_hits_many(
                &[&vector],
                request.k,
                books.as_ref(),
                DEFAULT_WINDOW_PENALTY,
                &cancel,
            )
            .map_err(|e| e.to_string())?;
        let hits: Vec<Value> = found
            .per_query
            .into_iter()
            .next()
            .unwrap_or_default()
            .iter()
            .map(|hit| {
                json!({
                    "key": hit.key.to_hex(),
                    "score": hit.score,
                    "window": hit.window,
                    "records": hit.records.iter().map(|r| json!({
                        "book": &*r.book,
                        "book_id": book_id_of(&r.book),
                        "line_index": r.hint,
                        "window": r.window,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        Ok(json!({ "generation": found.generation, "hits": hits }))
    }
}

fn check_k(k: usize) -> Result<(), String> {
    if k == 0 || k > MAX_K {
        return Err(format!("k must be 1..={MAX_K}, not {k}"));
    }
    Ok(())
}

/// What is installed in `vectors_dir`, without opening it: `{"installed": false}` for none.
pub fn vectors_info(vectors_dir: &Path) -> Result<Value, String> {
    let Some(info) = segment_set::info(vectors_dir).map_err(|e| e.to_string())? else {
        return Ok(json!({ "installed": false }));
    };
    Ok(json!({
        "installed": true,
        "generation": info.generation,
        "library_version": info.library_version,
        "library_release_tag": info.library_release_tag,
        "segments": info.segments.len(),
        "slots_live": info.slots_live,
        "bytes_on_disk": info.bytes_on_disk,
        "needs_compaction": info.needs_compaction,
        "model_family": info.identity.model.family_id,
    }))
}

/// Install a release into `vectors_dir`: what `check_for_updates` runs on each verified
/// download. Not in the C ABI. An open engine sees it after `reload`.
#[doc(hidden)]
pub fn install(request: InstallRequest) -> Result<Value, String> {
    let in_package = |name: &str| request.package_dir.as_ref().map(|dir| dir.join(name));
    let manifest_path = request
        .manifest
        .clone()
        .or_else(|| in_package("release.json"))
        .ok_or("name a package_dir or a manifest")?;
    let segment = request
        .segment
        .clone()
        .or_else(|| in_package("segment.oxv"))
        .ok_or("name a package_dir or a segment")?;
    let manifest_json = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let manifest: ReleaseManifest = serde_json::from_str(&manifest_json)
        .map_err(|e| format!("{} is not a release manifest: {e}", manifest_path.display()))?;
    let (_, family, package) = local_model(&request.model_path, request.model_json.as_deref())?;
    let expect = InstallExpectation {
        identity: IndexVersion {
            text: TextIdentity::with_line_text_version(request.line_text_version),
            model: ModelIdentity {
                query_packages: vec![package],
                ..family
            },
            store: readable_store_for(&manifest.identity.store),
        },
        published_manifest_sha256: request.published_sha256.clone(),
    };
    let source = InstallSource {
        segment: &segment,
        manifest_json: &manifest_json,
    };
    let cancel = CancellationToken::new();
    let report = match &request.ivf_index {
        Some(index) => segment_set::install_package_with_ivf(
            &request.vectors_dir,
            &source,
            &IvfFiles {
                index,
                rotation: request.ivf_rotation.as_deref(),
            },
            &expect,
            &cancel,
        ),
        None => segment_set::install_package(&request.vectors_dir, &source, &expect, &cancel),
    }
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "kind": report.kind,
        "library_version": report.library_version,
        "generation": report.generation,
        "segments": report.segments,
        "slots_added": report.slots_added,
        "tombstones_applied": report.tombstones_applied,
        "duplicates_removed": report.duplicates_removed,
        "foreign_unresolved": report.foreign_unresolved,
        "bytes_on_disk": report.bytes_on_disk,
        "needs_compaction": report.needs_compaction,
        "already_applied": report.already_applied,
        "ivf": report.ivf.map(|ivf| json!({
            "segment_id": ivf.segment_id,
            "index_bytes": ivf.index_bytes,
            "runs": ivf.runs,
        })),
    }))
}
