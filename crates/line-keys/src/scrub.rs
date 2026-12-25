//! The scrub of a whole set: its indexes (`keyed_set::scrub`), then the files that tie them to
//! the library's lines — the key file, the key extras and the generation's key directory.

use crate::directory::{is_built_from, set_aside};
use crate::extras::Extras;
use crate::file::Error;
use crate::source::{extras_path, key_file_path, open_keys, sources};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::errors::{SemanticSearchError, VectorStoreError};
use otzaria_semantic_search::semantic::keyed_set::{self, KeyedSet, DIRECTORY_FILE};
use otzaria_semantic_search::semantic::segment_set::{retry, ScrubReport};
use std::path::Path;
use std::time::Instant;

fn corrupted(reason: String) -> SemanticSearchError {
    log::error!("Scrub: {reason}");
    VectorStoreError::Corrupted { reason }.into()
}

/// The error for the file at `path`, `e` being why it is not whole: the disk's own when the
/// file could not be read; otherwise it is damaged, and is taken away, so an installer sees
/// that the set lacks it.
fn refused(path: &Path, e: Error) -> SemanticSearchError {
    match e.io_kind() {
        Some(std::io::ErrorKind::NotFound) => {}
        Some(kind) => return std::io::Error::new(kind, e.to_string()).into(),
        None => {
            let mut aside = path.as_os_str().to_owned();
            aside.push(".corrupt");
            let aside = Path::new(&aside);
            match retry::rename(path, aside) {
                // One still mapped on Windows stays, under a name nothing reads.
                Ok(()) => {
                    let _ = std::fs::remove_file(aside);
                }
                Err(error) => log::warn!("{} could not be set aside: {error}", path.display()),
            }
        }
    }
    corrupted(format!("{e}; the set has to be installed again"))
}

/// `check` again when it finds damage: an install may have replaced the file under it.
fn twice<T>(mut check: impl FnMut() -> Result<T, Error>) -> Result<T, Error> {
    match check() {
        Err(e) if e.io_kind().is_none() => check(),
        checked => checked,
    }
}

/// Read every byte the live generation of the set at `vectors_dir` stands on, against what it
/// must hold: its indexes and rotations ([`keyed_set::scrub`]), the key file and the key
/// extras of its library version, and its key directory, when one is built, against what a
/// build of it writes now.
///
/// A damaged index is condemned, as [`keyed_set::scrub`] says; a damaged key file or extras is
/// taken away, and the set has to be installed again; a damaged key directory is taken away,
/// and the next open builds it.
///
/// # Errors
///
/// [`VectorStoreError::Corrupted`] for a file that is damaged or missing;
/// [`SemanticSearchError::Cancelled`]; what opening the set or reading its files returns.
pub fn scrub(
    vectors_dir: &Path,
    cancel: &CancellationToken,
) -> Result<ScrubReport, SemanticSearchError> {
    let started = Instant::now();
    let mut report = keyed_set::scrub(vectors_dir, cancel)?;
    let set = KeyedSet::open_without_recovery(vectors_dir)?;
    if set.generation() != report.generation {
        report.superseded = true;
        return Ok(report);
    }
    let version = set.library_version();

    let keys_file = key_file_path(vectors_dir, version);
    let keys = twice(|| {
        let keys = open_keys(vectors_dir, version)?;
        let whole = keys
            .verify_while(|| !cancel.is_cancelled())
            .map_err(|e| e.context(keys_file.display()))?;
        Ok(whole.then_some(keys))
    })
    .map_err(|e| refused(&keys_file, e))?
    .ok_or(SemanticSearchError::Cancelled)?;
    report.bytes_checked += keys.len_bytes();

    let extras_file = extras_path(vectors_dir, version);
    let extras = twice(|| {
        let extras = Extras::read(&extras_file).map_err(|e| e.context(extras_file.display()))?;
        if extras.library_version != version {
            return Err(Error::new(format!(
                "{} holds library version {}, not {version}",
                extras_file.display(),
                extras.library_version
            )));
        }
        Ok(extras)
    })
    .map_err(|e| refused(&extras_file, e))?;
    report.bytes_checked += len(&extras_file);
    if cancel.is_cancelled() {
        return Err(SemanticSearchError::Cancelled);
    }

    let directory = set.generation_dir().join(DIRECTORY_FILE);
    if directory.exists() {
        let same = is_built_from(&directory, &keys, &extras, &sources(&set)).map_err(|e| {
            let kind = e.io_kind().unwrap_or(std::io::ErrorKind::InvalidData);
            std::io::Error::new(kind, e.context(directory.display()).to_string())
        })?;
        if !same {
            set_aside(&directory);
            return Err(corrupted(format!(
                "{} is damaged; the next open builds it again",
                directory.display()
            )));
        }
        report.bytes_checked += len(&directory);
    }
    report.elapsed_ms = started.elapsed().as_millis() as u64;
    Ok(report)
}

fn len(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |file| file.len())
}
