use otzaria_semantic_search::errors::{
    ArtifactError, EmbeddingError, SemanticSearchError, VectorStoreError,
};
use std::time::{Duration, SystemTime};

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
    /// GitHub's rate limit (`GithubRateLimitException`); `reset_at` is when it lifts, when the
    /// server said.
    #[error("{detail}")]
    RateLimited {
        /// When the limit lifts; `None` when the server did not say.
        reset_at: Option<SystemTime>,
        /// The message, naming what was refused.
        detail: String,
    },
    /// The disk lacks the space the work needs (`insufficientDiskSpace`).
    #[error(
        "Not enough free space: the operation needs {needed} byte(s) and {available} are available"
    )]
    InsufficientSpace {
        /// Bytes the operation needs.
        needed: u64,
        /// Bytes free.
        available: u64,
    },
    /// Another install or compaction, or another app's update, holds the set (`vectorsBusy`);
    /// try again later.
    #[error("{0}")]
    Busy(String),
    /// No ONNX Runtime library could be loaded (`onnxRuntimeMissing`).
    #[error("{0}")]
    OnnxRuntimeUnavailable(String),
    /// The query model the set needs is not installed, or is damaged (`modelMissing`).
    #[error("{0}")]
    ModelMissing(String),
    /// The caller cancelled.
    #[error("cancelled")]
    Cancelled,
}

impl Error {
    /// `minutesUntilReset`: whole minutes until a rate limit lifts (at least 1); `None` when
    /// the time is unknown or this is no rate limit.
    pub fn minutes_until_reset(&self, now: SystemTime) -> Option<u64> {
        let Self::RateLimited {
            reset_at: Some(reset),
            ..
        } = self
        else {
            return None;
        };
        let seconds = reset
            .duration_since(now)
            .unwrap_or(Duration::ZERO)
            .as_secs();
        Some(seconds.div_ceil(60).max(1))
    }
}

/// A result with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// The disk or the user's quota is full.
fn is_disk_full(error: &ArtifactError) -> bool {
    matches!(error, ArtifactError::Io { source, .. } if matches!(
        source.kind(),
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
    ))
}

fn is_lock_held(error: &ArtifactError) -> bool {
    matches!(error, ArtifactError::Io { source, .. } if source.kind() == std::io::ErrorKind::WouldBlock)
}

impl From<SemanticSearchError> for Error {
    fn from(error: SemanticSearchError) -> Self {
        match error {
            SemanticSearchError::Cancelled => Self::Cancelled,
            SemanticSearchError::Artifact(ArtifactError::InsufficientSpace {
                needed,
                available,
            }) => Self::InsufficientSpace { needed, available },
            SemanticSearchError::Artifact(busy) if is_lock_held(&busy) => {
                Self::Busy(busy.to_string())
            }
            SemanticSearchError::Artifact(full) if is_disk_full(&full) => {
                Self::Io(full.to_string())
            }
            // An index this device could not write.
            SemanticSearchError::VectorStore(VectorStoreError::CommitFailed { reason }) => {
                Self::Io(reason)
            }
            SemanticSearchError::EmbeddingRuntime(
                runtime @ EmbeddingError::OnnxRuntimeUnavailable { .. },
            ) => Self::OnnxRuntimeUnavailable(runtime.to_string()),
            SemanticSearchError::EmbeddingRuntime(
                model @ (EmbeddingError::ModelNotFound { .. }
                | EmbeddingError::TokenizerNotFound { .. }
                | EmbeddingError::InvalidModelFile { .. }),
            ) => Self::ModelMissing(model.to_string()),
            other => Self::Engine(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_s_errors_a_host_acts_on_have_their_own_variants() {
        let space = Error::from(SemanticSearchError::from(
            ArtifactError::InsufficientSpace {
                needed: 10,
                available: 1,
            },
        ));
        assert!(matches!(
            space,
            Error::InsufficientSpace {
                needed: 10,
                available: 1
            }
        ));
        let lock = |kind| ArtifactError::Io {
            context: "locking .lock".into(),
            source: std::io::Error::from(kind),
        };
        let busy = Error::from(SemanticSearchError::from(lock(
            std::io::ErrorKind::WouldBlock,
        )));
        assert!(
            matches!(&busy, Error::Busy(m) if m.contains("locking")),
            "{busy}"
        );
        let denied = Error::from(SemanticSearchError::from(lock(
            std::io::ErrorKind::PermissionDenied,
        )));
        assert!(matches!(denied, Error::Engine(_)), "{denied}");
        for unwritten in [
            SemanticSearchError::from(lock(std::io::ErrorKind::StorageFull)),
            SemanticSearchError::from(VectorStoreError::CommitFailed {
                reason: "staging/retrain-0: No space left on device".into(),
            }),
        ] {
            let error = Error::from(unwritten);
            assert!(matches!(error, Error::Io(_)), "{error}");
        }
        let runtime = Error::from(SemanticSearchError::from(
            EmbeddingError::OnnxRuntimeUnavailable {
                reason: "none found".into(),
            },
        ));
        assert!(
            matches!(&runtime, Error::OnnxRuntimeUnavailable(m) if m.contains("none found")),
            "{runtime}"
        );
        for model in [
            EmbeddingError::ModelNotFound { path: "m".into() },
            EmbeddingError::TokenizerNotFound { path: "t".into() },
            EmbeddingError::InvalidModelFile {
                path: "m".into(),
                reason: "truncated".into(),
            },
        ] {
            let error = Error::from(SemanticSearchError::from(model));
            assert!(matches!(error, Error::ModelMissing(_)), "{error}");
        }
    }

    #[test]
    fn minutes_until_a_rate_limit_lifts_as_the_app_counts_them() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let limited = |reset_at| Error::RateLimited {
            reset_at,
            detail: String::new(),
        };
        let after = |s| Some(now + Duration::from_secs(s));
        assert_eq!(limited(after(61)).minutes_until_reset(now), Some(2));
        assert_eq!(limited(after(60)).minutes_until_reset(now), Some(1));
        assert_eq!(limited(after(0)).minutes_until_reset(now), Some(1));
        assert_eq!(
            limited(Some(now - Duration::from_secs(5))).minutes_until_reset(now),
            Some(1)
        );
        assert_eq!(limited(None).minutes_until_reset(now), None);
        assert_eq!(Error::Network(String::new()).minutes_until_reset(now), None);
    }
}
