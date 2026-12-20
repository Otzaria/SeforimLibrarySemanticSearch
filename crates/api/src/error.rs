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
    /// The update could not be checked or installed: the catalogue, the release, a digest.
    #[error("{0}")]
    Update(String),
    /// A file of this device could not be read or written: the disk, not the data.
    #[error("{0}")]
    Io(String),
    /// A server could not be reached, or did not answer in time.
    #[error("{0}")]
    Network(String),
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
