use otzaria_semantic_search::errors::SemanticSearchError;

/// Why a call failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The request itself is wrong: a bad argument, a missing file it names.
    #[error("{0}")]
    Invalid(String),
    /// No vector set is open, or the line asked about has no vector.
    #[error("{0}")]
    NotFound(String),
    /// The engine refused or failed: identity mismatch, damaged set, model error.
    #[error(transparent)]
    Engine(SemanticSearchError),
    /// The update could not be fetched or checked: index, download, digest.
    #[error("{0}")]
    Update(String),
    /// The caller cancelled.
    #[error("cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<SemanticSearchError> for Error {
    fn from(error: SemanticSearchError) -> Self {
        match error {
            SemanticSearchError::Cancelled => Self::Cancelled,
            other => Self::Engine(other),
        }
    }
}
