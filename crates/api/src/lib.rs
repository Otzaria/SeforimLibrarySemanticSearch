//! The semantic engine's host API (S4): plain Rust, one method per capability the host uses.
//!
//! The host passes no book text and no hashes, and the engine never opens `seforim.db`; ids
//! go in only where the host names lines or books (search filters, similar lines,
//! highlights). It opens with a directory (and the ONNX Runtime library the host ships):
//! [`Engine::check_for_updates`] finds the release of the host's library version, as the app
//! does, and fetches the vectors and the query model they need. [`Engine::library_version`]
//! says which library version the engine's data is for; the host compares it with its own and pauses or filters results. Results name lines
//! by `(book.id, lineIndex)`, which the host reads and merges with its lexical results.

#![warn(missing_docs)]

pub mod catalog;
mod coverage;
mod engine;
mod error;
mod highlight;
pub mod http;
mod hybrid;
pub mod locator;
pub mod model;
mod nearest;
pub mod release_assets;
pub mod resolver;
pub mod update;

pub use coverage::{Coverage, CoveredBooks};
pub use engine::{
    CancellationToken, CompactPolicy, CompactResult, Engine, Info, ModelInfo, OpenRequest,
    QueryTokens, ReloadResult, RetireResult, SearchHit, SearchRequest, SearchResult,
    SimilarRequest, VectorsInfo, VerifyResult, DEFAULT_K, LINE_TEXT_VERSION, MAX_K,
};
pub use error::{Error, Result};
pub use highlight::{
    window_span, Highlight, HighlightRequest, QuickHighlights, HIGHLIGHT_MIN_MARGIN,
    HIGHLIGHT_MIN_SCORE,
};
pub use http::{HttpClient, HttpRequest, HttpResponse, HttpsClient};
pub use hybrid::{
    moved_query, FusionStrategy, GroupedLine, HitSource, HybridGrouping, HybridHit, HybridMode,
    HybridRequest, HybridResult, LexicalHit, QueryTypeAlphas, RankingProfile, SearchProfile,
    SemanticPool, Vote, VOTE_IRRELEVANT_WEIGHT, VOTE_RELEVANT_WEIGHT,
};
pub use model::LicenseText;
pub use nearest::{
    LineSpan, NearestHit, NearestPoint, NearestPool, NearestRequest, NearestResponse,
    MAX_NEAREST_POINTS,
};
pub use resolver::ResolverHook;
pub use update::{
    ModelOutcome, PlannedRelease, Progress, ReleaseSource, Update, UpdateOutcome, UpdatePhase,
    UpdatePlan, UpdateRequest, UpdateState,
};
