//! Hybrid search: the host's word-search hits and this set's semantic hits, ranked as one
//! list by the engine's own hybrid coordinator (fusion, ranking profile, grouping).
//!
//! The engine runs no word search (requirement 8): the host passes its lexical hits, each
//! named by `(book.id, lineIndex)`, the key the semantic hits carry too, and the coordinator
//! merges the two on it.

use crate::engine::{book_keys, cancel_check, check_k, hooked, CancellationToken, Engine, MAX_K};
use crate::error::{Error, Result};
use crate::resolver::{book_id_of, book_key, Foundational, ResolverHook};
use otzaria_semantic_search::config::feature_flags::FeatureFlags;
pub use otzaria_semantic_search::config::profiles::{
    FusionStrategy, QueryTypeAlphas, RankingProfile, SearchProfile,
};
use otzaria_semantic_search::hybrid::coordinator::{
    HybridCoordinator, HybridSearchParams, PreparedSemantic,
};
use otzaria_semantic_search::semantic::resolve::{CandidateResolver, NoResolver};
use otzaria_semantic_search::semantic::types::{
    GroupingMode, HybridSearchResult, LexicalCandidate, ResultSource, SearchFilters, SearchMode,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Where a hybrid search takes its candidates from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridMode {
    /// Both, fused (the default). Without a usable semantic side the lexical hits alone,
    /// reported as `lexical`.
    #[default]
    Hybrid,
    /// The lexical hits only, ranked as the coordinator ranks a single source.
    Lexical,
    /// The semantic hits only; the lexical hits are ignored.
    Semantic,
}

impl From<HybridMode> for SearchMode {
    fn from(mode: HybridMode) -> Self {
        match mode {
            HybridMode::Hybrid => SearchMode::Hybrid,
            HybridMode::Lexical => SearchMode::LexicalOnly,
            HybridMode::Semantic => SearchMode::SemanticOnly,
        }
    }
}

impl From<SearchMode> for HybridMode {
    fn from(mode: SearchMode) -> Self {
        match mode {
            SearchMode::Hybrid => HybridMode::Hybrid,
            SearchMode::LexicalOnly => HybridMode::Lexical,
            SearchMode::SemanticOnly => HybridMode::Semantic,
        }
    }
}

/// How the ranked lines are grouped after fusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridGrouping {
    /// Lines of one section of one book (the hosts' `section`) become one hit; a line whose
    /// section is unknown (0) stays its own.
    SameSection,
    /// Lines with the same text (the hosts' `line_hash`) become one hit.
    IdenticalText,
}

impl From<HybridGrouping> for GroupingMode {
    fn from(grouping: HybridGrouping) -> Self {
        match grouping {
            HybridGrouping::SameSection => GroupingMode::SameSection,
            HybridGrouping::IdenticalText => GroupingMode::IdenticalText,
        }
    }
}

/// A line the host's word search found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexicalHit {
    /// The line's `book.id`, 0..=2^32-1 (the key the semantic lines are merged on).
    pub book_id: u64,
    /// The line's `lineIndex` in its book, 0..=2^32-1.
    pub line_index: u64,
    /// The word search's score (BM25 or the host's relevance); higher is better.
    pub score: f32,
    /// The line's text: read by the phrase and rare-word bonuses; empty gives none.
    #[serde(default)]
    pub text: String,
    /// The line's section in its book, for the section bonus and same-section grouping;
    /// 0 = unknown, which shares no section. A line only the semantic side found has none,
    /// unless the host's own resolver ([`ResolverHook`]) sets its `section_id`.
    #[serde(default)]
    pub section: u64,
    /// A hash of the line's text, for the duplicate penalty and identical-text grouping;
    /// 0 = none. A line only the semantic side found carries its window-0 vector key here.
    #[serde(default)]
    pub line_hash: u64,
    /// The book's facet paths, for the foundational-books bonus.
    #[serde(default)]
    pub facets: Vec<String>,
}

/// A user's mark on a line of the results: relevant or not. The text is the line's, as the
/// host shows it; the engine embeds it as a stored line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vote {
    /// The marked line's text.
    pub text: String,
    /// Marked relevant (`true`) or not.
    pub relevant: bool,
}

/// How far the votes move the query (Otzaria's Rocchio weights): the query, plus this times
/// the mean of the lines marked relevant.
pub const VOTE_RELEVANT_WEIGHT: f32 = 1.0;
/// ... minus this times the mean of the lines marked not relevant.
pub const VOTE_IRRELEVANT_WEIGHT: f32 = 0.3;

/// `query` plus [`VOTE_RELEVANT_WEIGHT`] times the mean of `relevant`, minus
/// [`VOTE_IRRELEVANT_WEIGHT`] times the mean of `irrelevant`, each vector at unit length and
/// the sum too; `None` with neither, or for a sum of zero length.
pub fn moved_query(query: &[f32], relevant: &[&[f32]], irrelevant: &[&[f32]]) -> Option<Vec<f32>> {
    if relevant.is_empty() && irrelevant.is_empty() {
        return None;
    }
    let norm = |vector: &[f32]| vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    let query_norm = norm(query).max(f32::EPSILON);
    let mut moved: Vec<f32> = query.iter().map(|x| x / query_norm).collect();
    for (weight, group) in [
        (VOTE_RELEVANT_WEIGHT, relevant),
        (-VOTE_IRRELEVANT_WEIGHT, irrelevant),
    ] {
        let share = weight / group.len().max(1) as f32;
        for vector in group {
            let scale = share / norm(vector).max(f32::EPSILON);
            for (sum, x) in moved.iter_mut().zip(*vector) {
                *sum += scale * x;
            }
        }
    }
    let moved_norm = norm(&moved);
    (moved_norm > f32::EPSILON).then(|| {
        for value in &mut moved {
            *value /= moved_norm;
        }
        moved
    })
}

/// A hybrid search: see [`Engine::hybrid_search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HybridRequest {
    /// The query text the semantic side embeds; the query type the ranking weighs by is
    /// read from it too.
    pub query: String,
    /// Hits to return, 1..=[`MAX_K`].
    pub k: usize,
    /// Hits to skip, for the next page.
    pub offset: usize,
    /// `book.id`s the semantic hits may come from; `None` searches every book. The host
    /// limits its own lexical hits the same way.
    pub books: Option<Vec<u64>>,
    /// Where the candidates come from.
    pub mode: HybridMode,
    /// Grouping after fusion; `None` keeps one hit per line.
    pub grouping: Option<HybridGrouping>,
    /// The preset ranking (`Fast`, `Balanced`, `Best`); `None` = `Balanced`.
    pub profile: Option<SearchProfile>,
    /// Every ranking parameter, in place of the preset; validated, a value out of range
    /// fails the search naming it.
    pub ranking: Option<RankingProfile>,
    /// The user's marks on lines of the results: the semantic side searches with the query
    /// moved toward the lines marked relevant and away from the others (Otzaria's votes).
    /// Ignored in `lexical` mode.
    pub votes: Vec<Vote>,
    /// Optional (an Otzaria feature; empty by default): the host's foundational books
    /// (`book.id`s, Otzaria's `/base` facet). The semantic side's lines of these books carry
    /// the facet, so the ranking's `foundational_bonus` is added to them as to the host's own
    /// lines of them, and the ranking's foundational-books query
    /// (`foundational_candidate_share`) searches them. Empty: no line carries the facet and
    /// that query does not run.
    pub foundational_books: Vec<u64>,
}

impl Default for HybridRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            k: crate::engine::DEFAULT_K,
            offset: 0,
            books: None,
            mode: HybridMode::Hybrid,
            grouping: None,
            profile: None,
            ranking: None,
            votes: Vec::new(),
            foundational_books: Vec::new(),
        }
    }
}

impl HybridRequest {
    /// `query`, hybrid, every book, the default page.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Self::default()
        }
    }
}

/// Which side found a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitSource {
    /// Both sides.
    Both,
    /// The host's word search only.
    Lexical,
    /// The semantic side only.
    Semantic,
}

impl From<ResultSource> for HitSource {
    fn from(source: ResultSource) -> Self {
        match source {
            ResultSource::Both => HitSource::Both,
            ResultSource::Lexical => HitSource::Lexical,
            ResultSource::Semantic => HitSource::Semantic,
        }
    }
}

/// A line grouped under a hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedLine {
    /// The line's `book.id`.
    pub book_id: u64,
    /// The line's `lineIndex` in its book.
    pub line_index: u64,
    /// The line's vector score as fusion took it (the occurrence it scored the line by), when
    /// fusion took one from the semantic side; none when it left the line's vector out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_score: Option<f32>,
    /// The window of that occurrence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u8>,
}

/// One line of the ranked list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridHit {
    /// The line's `book.id`.
    pub book_id: u64,
    /// The line's `lineIndex` in its book.
    pub line_index: u64,
    /// Which side found it.
    pub source: HitSource,
    /// The fused score the list is ranked by; higher is better.
    pub score: f32,
    /// The host's lexical score, when the word search found it.
    pub lexical_score: Option<f32>,
    /// The semantic similarity, when the semantic side found it.
    pub semantic_score: Option<f32>,
    /// The window of the line whose vector matched, when the semantic side found it.
    pub window: Option<u8>,
    /// Lines the hit stands for under grouping, itself included; 1 without grouping.
    pub merged_count: u32,
    /// The other lines grouped under it.
    pub merged: Vec<GroupedLine>,
}

/// What a hybrid search found.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridResult {
    /// The page of the ranked list.
    pub hits: Vec<HybridHit>,
    /// Lines in the whole ranked list (the candidates both sides handed to fusion; under
    /// grouping, the grouped lines): not the library's number of matches.
    pub total: u32,
    /// Groups in the whole list, under grouping.
    pub group_count: Option<u32>,
    /// The mode that ran: `lexical` when a hybrid search had no usable semantic side.
    pub mode: HybridMode,
    /// `false` when the semantic side did not serve the search: it could not, and
    /// `fallback_reason` says why, or the search did not ask it
    /// ([`Self::semantic_skipped`]).
    pub semantic_available: bool,
    /// Why the semantic side could not serve it, when it could not.
    pub fallback_reason: Option<String>,
    /// The set generation searched; 0 with no set.
    pub generation: u64,
    /// How long the search took, in milliseconds.
    pub latency_ms: u64,
}

impl HybridResult {
    /// The search did not ask the semantic side, which may well be available: `lexical` mode,
    /// an empty `books`, or a hybrid query whose type gives that side no weight (a quoted
    /// phrase, by default).
    pub fn semantic_skipped(&self) -> bool {
        !self.semantic_available && self.fallback_reason.is_none()
    }
}

fn candidates(lexical: &[LexicalHit]) -> Result<Vec<LexicalCandidate>> {
    lexical
        .iter()
        .map(|hit| {
            if !hit.score.is_finite() {
                return Err(Error::Invalid(format!(
                    "lexical hit book {} line {}: the score must be a finite number",
                    hit.book_id, hit.line_index
                )));
            }
            if hit.book_id > u64::from(u32::MAX) || hit.line_index > u64::from(u32::MAX) {
                return Err(Error::Invalid(format!(
                    "lexical hit book {} line {}: a book id and a line index are 0..=2^32-1",
                    hit.book_id, hit.line_index
                )));
            }
            Ok(LexicalCandidate {
                title: String::new(),
                reference: String::new(),
                text: hit.text.clone(),
                // The key the resolver gives a semantic line (line-keys `describe`), so a line
                // both sides found is merged.
                line_id: hit.book_id << 32 | hit.line_index,
                section_id: hit.section,
                line_hash: hit.line_hash,
                segment: hit.line_index,
                is_pdf: false,
                file_path: book_key(hit.book_id),
                bm25_score: hit.score,
                facets: hit.facets.clone(),
            })
        })
        .collect()
}

fn params(request: &HybridRequest) -> Result<HybridSearchParams> {
    check_k(request.k)?;
    if request.offset > MAX_K {
        return Err(Error::Invalid(format!("offset must be at most {MAX_K}")));
    }
    let filters = request
        .books
        .as_deref()
        .map(|ids| -> Result<SearchFilters> {
            Ok(SearchFilters {
                book_paths: Some(book_keys(ids)?),
                ..Default::default()
            })
        })
        .transpose()?;
    Ok(HybridSearchParams {
        limit: request.k,
        offset: request.offset,
        grouping: request.grouping.map(Into::into),
        filters,
        force_mode: Some(request.mode.into()),
        profile: request.profile,
        ranking: request.ranking.clone().map(|mut ranking| {
            // No foundational books: their query has nothing to search, so it does not run.
            if request.foundational_books.is_empty() {
                ranking.foundational_candidate_share = 0.0;
            }
            ranking
        }),
        // No host reads the coordinator's telemetry through this API.
        feature_flags: Some(FeatureFlags {
            telemetry_enabled: Some(false),
            telemetry_per_query: Some(false),
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// The resolver a hybrid search runs with: `own` (the engine's, or the host's), with the
/// request's foundational books when it names any.
fn with_foundational(
    request: &HybridRequest,
    own: Arc<dyn CandidateResolver>,
) -> Arc<dyn CandidateResolver> {
    if request.foundational_books.is_empty() {
        own
    } else {
        Arc::new(Foundational::new(own, &request.foundational_books))
    }
}

fn run(
    coordinator: &HybridCoordinator,
    request: &HybridRequest,
    lexical: &[LexicalHit],
    resolver: &dyn CandidateResolver,
    generation: &dyn Fn() -> u64,
    cancel: &CancellationToken,
) -> Result<HybridResult> {
    cancel_check(cancel)?;
    let mut params = params(request)?;
    let lexical = candidates(lexical)?;
    // An empty `books` leaves the semantic side nothing to search (the coordinator reads an
    // empty filter list as no filter): a hybrid search ranks the lexical hits alone.
    if request.books.as_ref().is_some_and(Vec::is_empty) {
        match request.mode {
            HybridMode::Hybrid => params.force_mode = Some(SearchMode::LexicalOnly),
            HybridMode::Semantic => {
                return Ok(HybridResult {
                    hits: Vec::new(),
                    total: 0,
                    group_count: None,
                    mode: HybridMode::Semantic,
                    semantic_available: true,
                    fallback_reason: None,
                    generation: generation(),
                    latency_ms: 0,
                })
            }
            HybridMode::Lexical => {}
        }
    }
    let result: HybridSearchResult = match voted_query(coordinator, request, &params, cancel) {
        Ok(vector) => {
            params.query_vector = vector;
            coordinator.search_cancellable(&request.query, lexical, &params, resolver, cancel)?
        }
        Err(error) => {
            let failed = votes_failed(coordinator, request, &params, error)?;
            coordinator.fuse_prepared(lexical, failed, &params, cancel)?
        }
    };
    Ok(finish(&result, generation()))
}

/// The semantic half of a search whose votes could not be embedded: like any other failure of
/// that side, it leaves the lexical hits, with the reason.
fn votes_failed(
    coordinator: &HybridCoordinator,
    request: &HybridRequest,
    params: &HybridSearchParams,
    error: Error,
) -> Result<PreparedSemantic> {
    match error {
        Error::Cancelled => Err(error),
        error => Ok(coordinator.semantic_failed(&request.query, params, error.to_string())?),
    }
}

/// The semantic half of a search, for [`run_parallel`]: the votes' vector, then the
/// embedding, scan and resolution.
fn prepare(
    coordinator: &HybridCoordinator,
    request: &HybridRequest,
    params: &mut HybridSearchParams,
    resolver: &dyn CandidateResolver,
    cancel: &CancellationToken,
) -> Result<PreparedSemantic> {
    match voted_query(coordinator, request, params, cancel) {
        Ok(vector) => {
            params.query_vector = vector;
            Ok(coordinator.prepare_semantic(&request.query, params, resolver, cancel)?)
        }
        Err(error) => votes_failed(coordinator, request, params, error),
    }
}

/// The semantic half of one search, kept by the host while the user pages through it, so that
/// a wider window of word hits does not embed, scan and resolve again: pass it to
/// [`Engine::hybrid_search_pooled`] with every page. It holds one search's candidates and
/// takes the next search's by itself when anything but the page or the grouping changes (the
/// votes, the vector set, the resolver's answers).
#[derive(Debug, Default)]
pub struct SemanticPool {
    depth: usize,
    held: Option<Held>,
}

#[derive(Debug)]
struct Held {
    /// [`search_of`] the request it was found for.
    search: HybridRequest,
    generation: u64,
    resolver: u64,
    /// The last rank a page may reach.
    reach: usize,
    prepared: PreparedSemantic,
}

/// `request` without what only the fusion reads.
fn search_of(request: &HybridRequest) -> HybridRequest {
    HybridRequest {
        k: 0,
        offset: 0,
        grouping: None,
        ..request.clone()
    }
}

impl SemanticPool {
    /// Each scan reaches the first `depth` ranks at least (at most [`MAX_K`]), so the pages
    /// up to there share it. 0 scans for the page asked for, as a search without a pool does.
    pub fn new(depth: usize) -> Self {
        Self {
            depth: depth.min(MAX_K),
            held: None,
        }
    }

    /// The held half, when it is this search's and reaches its page.
    fn held(
        &self,
        request: &HybridRequest,
        generation: u64,
        resolver: u64,
    ) -> Option<PreparedSemantic> {
        self.held
            .as_ref()
            .filter(|held| {
                (held.generation, held.resolver) == (generation, resolver)
                    && request.offset + request.k <= held.reach
                    && held.search == search_of(request)
            })
            .map(|held| held.prepared.again())
    }
}

/// [`run`] with the host's word search (`lexical`) on this thread while the semantic side
/// runs on another; the two meet in the coordinator's fusion. The outer error is the host's.
/// With `pool`, the semantic half comes from it when it holds this search's, and goes to it.
/// `generation`: the set's, final once the semantic side has scanned.
fn run_parallel<E>(
    coordinator: &HybridCoordinator,
    request: &HybridRequest,
    lexical: impl FnOnce() -> std::result::Result<Vec<LexicalHit>, E>,
    resolver: &dyn CandidateResolver,
    generation: &dyn Fn() -> u64,
    pool: Option<&mut SemanticPool>,
    cancel: &CancellationToken,
) -> std::result::Result<Result<HybridResult>, E> {
    if let Err(e) = cancel_check(cancel) {
        return Ok(Err(e));
    }
    let params = match params(request) {
        Ok(params) => params,
        Err(e) => return Ok(Err(e)),
    };
    // Nothing for a semantic side to do: the host's search, then the serial path.
    if request.mode == HybridMode::Lexical
        || request.books.as_ref().is_some_and(Vec::is_empty)
        || !coordinator.has_semantic_index()
    {
        let hits = lexical()?;
        return Ok(run(
            coordinator,
            request,
            &hits,
            resolver,
            generation,
            cancel,
        ));
    }
    let fuse = |hits: &[LexicalHit], prepared: PreparedSemantic| -> Result<HybridResult> {
        let lexical = candidates(hits)?;
        let result = coordinator.fuse_prepared(lexical, prepared, &params, cancel)?;
        Ok(finish(&result, generation()))
    };
    let resolved_by = resolver.generation();
    if let Some(prepared) = pool
        .as_ref()
        .and_then(|pool| pool.held(request, generation(), resolved_by))
    {
        return Ok(fuse(&lexical()?, prepared));
    }
    // What the scan is for: the page, or as far as the pool is to hold.
    let mut scan = params.clone();
    if let Some(pool) = &pool {
        scan.limit = (request.offset + request.k).max(pool.depth);
        scan.offset = 0;
    }
    let reach = scan.offset + scan.limit;
    let shared = resolver;
    // The semantic side stops with the search, and at once when the word search fails.
    let semantic_cancel = cancel.child();
    let semantic_token = &semantic_cancel;
    let (hits, prepared) = std::thread::scope(|scope| {
        let semantic =
            scope.spawn(move || prepare(coordinator, request, &mut scan, shared, semantic_token));
        // A panic in the word search unwinds through this guard: the semantic side stops
        // before the scope waits for it.
        let guard = CancelOnDrop(&semantic_cancel);
        let hits = lexical();
        std::mem::forget(guard);
        if hits.is_err() {
            semantic_cancel.cancel();
        }
        let prepared = semantic
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (hits, prepared)
    });
    let hits = hits?;
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(e) => return Ok(Err(e)),
    };
    if let Some(pool) = pool {
        pool.held = prepared.is_complete().then(|| Held {
            search: search_of(request),
            generation: generation(),
            resolver: resolver.generation(),
            reach,
            prepared: prepared.again(),
        });
    }
    Ok(fuse(&hits, prepared))
}

/// The window of the occurrence fusion scored `item` by, when it took one from the semantic side.
pub(crate) fn window_of(
    item: &otzaria_semantic_search::semantic::types::HybridResultItem,
) -> Option<u8> {
    item.provenance.as_ref().and_then(|p| p.semantic_window)
}

/// The coordinator's result as the API's: lines named by `(book.id, lineIndex)`.
fn finish(result: &HybridSearchResult, generation: u64) -> HybridResult {
    let hit = |item: &otzaria_semantic_search::semantic::types::HybridResultItem| {
        let book_id = book_id_of(&item.file_path)?;
        let semantic = item.semantic_score.is_some();
        Some(HybridHit {
            book_id,
            line_index: item.segment,
            source: item.source.into(),
            score: item.fused_score,
            lexical_score: item.lexical_score,
            semantic_score: item.semantic_score,
            window: semantic.then(|| window_of(item)).flatten(),
            merged_count: item.merged_count,
            merged: item
                .merged
                .iter()
                .filter_map(|line| {
                    // The score fusion took for the line (none when it took none from the
                    // semantic side), and the window of that same occurrence.
                    Some(GroupedLine {
                        book_id: book_id_of(&line.file_path)?,
                        line_index: line.segment,
                        semantic_score: line.semantic_score,
                        window: line.semantic_window,
                    })
                })
                .collect(),
        })
    };
    HybridResult {
        hits: result.results.iter().filter_map(hit).collect(),
        total: result.total_count,
        group_count: result.group_count,
        mode: result.search_mode.into(),
        semantic_available: result.semantic_available,
        fallback_reason: result.fallback_reason.clone(),
        generation,
        latency_ms: result.latency_ms,
    }
}

/// The query vector the votes move, or `None` without votes (or for a search that does not
/// consult the semantic side, or with none to embed them).
fn voted_query(
    coordinator: &HybridCoordinator,
    request: &HybridRequest,
    params: &HybridSearchParams,
    cancel: &CancellationToken,
) -> Result<Option<Vec<f32>>> {
    if request.votes.is_empty()
        || !coordinator.has_semantic_index()
        || !coordinator.consults_semantic(&request.query, params)?
    {
        return Ok(None);
    }
    let texts: Vec<&str> = request.votes.iter().map(|v| v.text.as_str()).collect();
    let lines = coordinator.embed_passages_cached(&texts, cancel)?;
    let query = coordinator.embed_query_cached(&request.query, cancel)?;
    let mut relevant = Vec::new();
    let mut irrelevant = Vec::new();
    for (vote, vector) in request.votes.iter().zip(&lines) {
        if vote.relevant {
            relevant.push(vector.as_slice());
        } else {
            irrelevant.push(vector.as_slice());
        }
    }
    Ok(moved_query(&query, &relevant, &irrelevant))
}

impl Engine {
    /// `lexical` (the host's word-search hits, best first) and this set's hits for
    /// `request.query`, ranked as one list by the coordinator, `request.k` hits from
    /// `request.offset`. Refused when `k` is not 1..=[`MAX_K`], the offset is past it, an id
    /// is out of range or a score is not a number; a semantic side that cannot serve (no key
    /// file for the set's library version, a query or vote it cannot embed, a failed scan)
    /// leaves the lexical hits, with the reason.
    pub fn hybrid_search(
        &self,
        request: &HybridRequest,
        lexical: &[LexicalHit],
        cancel: &CancellationToken,
    ) -> Result<HybridResult> {
        let open = self.open_resolver().ok();
        let resolver = open
            .clone()
            .map(|open| with_foundational(request, self.host_resolver(open)));
        let resolver: &dyn CandidateResolver = match &resolver {
            Some(resolver) => resolver.as_ref(),
            None => &NoResolver,
        };
        run(
            &self.coordinator,
            request,
            lexical,
            resolver,
            &|| {
                open.as_ref()
                    .map_or_else(|| self.generation(), |open| open.set_generation())
            },
            cancel,
        )
    }

    /// [`Self::hybrid_search`] with the host's word search run beside the semantic side:
    /// `lexical` runs on this thread while this set embeds and scans on another, then both
    /// are fused. The outer error is `lexical`'s own; the inner one is the search's, as
    /// [`Self::hybrid_search`]'s. Votes, a lexical-only request and an empty `books` behave
    /// as there. The query result cache is not used on this path.
    pub fn hybrid_search_with<E>(
        &self,
        request: &HybridRequest,
        lexical: impl FnOnce() -> std::result::Result<Vec<LexicalHit>, E>,
        cancel: &CancellationToken,
    ) -> std::result::Result<Result<HybridResult>, E> {
        self.hybrid_search_with_resolver(request, lexical, None, cancel)
    }

    /// [`Self::hybrid_search_with`], with `hook` (when given) making this search's resolver
    /// from the engine's in place of the one [`Self::set_resolver`] set: an option, for a host
    /// whose mapping of the set's lines belongs to one search (see [`ResolverHook`]).
    pub fn hybrid_search_with_resolver<E>(
        &self,
        request: &HybridRequest,
        lexical: impl FnOnce() -> std::result::Result<Vec<LexicalHit>, E>,
        hook: Option<&ResolverHook>,
        cancel: &CancellationToken,
    ) -> std::result::Result<Result<HybridResult>, E> {
        self.hybrid_search_in(request, lexical, hook, None, cancel)
    }

    /// [`Self::hybrid_search_with_resolver`] whose semantic half `pool` keeps for the next
    /// page: see [`SemanticPool`]. `total` counts the pool's whole depth from the first page.
    pub fn hybrid_search_pooled<E>(
        &self,
        request: &HybridRequest,
        lexical: impl FnOnce() -> std::result::Result<Vec<LexicalHit>, E>,
        hook: Option<&ResolverHook>,
        pool: &mut SemanticPool,
        cancel: &CancellationToken,
    ) -> std::result::Result<Result<HybridResult>, E> {
        self.hybrid_search_in(request, lexical, hook, Some(pool), cancel)
    }

    fn hybrid_search_in<E>(
        &self,
        request: &HybridRequest,
        lexical: impl FnOnce() -> std::result::Result<Vec<LexicalHit>, E>,
        hook: Option<&ResolverHook>,
        pool: Option<&mut SemanticPool>,
        cancel: &CancellationToken,
    ) -> std::result::Result<Result<HybridResult>, E> {
        let open = self.open_resolver().ok();
        let resolver = open.clone().map(|open| {
            let own = match hook {
                Some(hook) => hooked(open, hook),
                None => self.host_resolver(open),
            };
            with_foundational(request, own)
        });
        let resolver: &dyn CandidateResolver = match &resolver {
            Some(resolver) => resolver.as_ref(),
            None => &NoResolver,
        };
        run_parallel(
            &self.coordinator,
            request,
            lexical,
            resolver,
            &|| {
                open.as_ref()
                    .map_or_else(|| self.generation(), |open| open.set_generation())
            },
            pool,
            cancel,
        )
    }

    /// [`Self::hybrid_search`] for a host with no vector set open: the lexical hits ranked
    /// by the same coordinator as a single source, with the reason the semantic side is
    /// missing.
    pub fn hybrid_search_without_vectors(
        request: &HybridRequest,
        lexical: &[LexicalHit],
        cancel: &CancellationToken,
    ) -> Result<HybridResult> {
        run(
            &HybridCoordinator::new(None),
            request,
            lexical,
            &NoResolver,
            &|| 0,
            cancel,
        )
    }
}

/// Cancels its token when dropped (on a panic's unwinding; forgotten on the normal path).
struct CancelOnDrop<'a>(&'a CancellationToken);

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        self.0.cancel();
    }
}
