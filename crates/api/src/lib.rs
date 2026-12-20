//! The semantic engine's host API (S4): plain Rust, one method per capability the host uses.
//!
//! The host passes nothing about its books: no text, no ids, no hashes, and the engine never
//! opens `seforim.db`. [`Engine::library_version`] says which library version the engine's data
//! is for; the host compares it with its own and pauses or filters results. Results name lines
//! by `(book.id, lineIndex)`, which the host reads and merges with its lexical results.

mod engine;
mod error;
mod highlight;
pub mod release_index;
pub mod resolver;
pub mod update;

pub use engine::{
    CompactPolicy, CompactResult, DebugScan, Engine, Info, InstallReport, OpenRequest, QueryTokens,
    ReloadResult, RetireResult, ScanHit, ScanRecord, SearchHit, SearchRequest, SearchResult,
    SimilarRequest, VectorsInfo, VerifyResult, DEFAULT_K, LINE_TEXT_VERSION, MAX_K,
};
pub use error::{Error, Result};
pub use highlight::{
    Highlight, HighlightRequest, QuickHighlights, HIGHLIGHT_MIN_MARGIN, HIGHLIGHT_MIN_SCORE,
};
pub use update::{Progress, Update, UpdateOutcome, UpdatePhase, UpdateRequest, UpdateState};
