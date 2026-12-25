//! Compaction on a device: a keyed set's indexes merged into one, by copying codes.
//!
//! Every live code — one some line uses, its key's newest — is copied, with its key, into
//! the list it was in ([`write_merged`]); dead ones are left out. Within each list the codes
//! follow the key file's order of their first window ([`KeyCatalog::ordinal`]), so a book's
//! codes lie together and a filter's runs stay few. All the sources must be on one
//! quantizer and rotation, as a base and the deltas built on it with `--base-index` are.

use super::install::{commit, settle};
use super::{
    check_sources, index_file, recover, rotation_file, FileRef, KeyCatalogSource, KeyedDocument,
    KeyedSegment, KeyedSet, Partials,
};
use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::merge::write_merged;
use crate::semantic::segment_set::files::{
    self, hash_file, io_error, write_atomically, SetLock, SEGMENTS_DIR, STAGING_DIR,
};
use crate::semantic::segment_set::install::space_or_io;
use crate::semantic::segment_set::{space, CompactionPolicy};
use crate::semantic::versioning::hex;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::time::Instant;

/// What a compaction of a keyed set did.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyedCompactionReport {
    pub compacted: bool,
    pub reason: String,
    pub generation: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub vectors_before: u64,
    pub vectors_after: u64,
    pub elapsed_ms: u64,
}

/// The id of an index made on the device: the first 16 bytes of SHA-256 over
/// `"keyed-segment-id\n"` and the index file's SHA-256.
pub(super) fn made_id(index_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"keyed-segment-id\n");
    hasher.update(index_sha256.as_bytes());
    hex(&hasher.finalize()[..16])
}

/// Merge the keyed set at `dir` into one index when `policy` asks, its dead codes left out.
/// The catalog `catalogs` gives for the generation says which codes are live.
///
/// # Errors
///
/// [`ArtifactError::InsufficientSpace`]; [`VectorStoreError::Corrupted`] for an index whose
/// bytes are not the ones its generation names; [`VectorStoreError::OpenFailed`] for
/// indexes not on one quantizer; [`SemanticSearchError::Cancelled`].
pub fn compact(
    dir: &Path,
    policy: &CompactionPolicy,
    catalogs: &dyn KeyCatalogSource,
    cancel: &CancellationToken,
) -> Result<KeyedCompactionReport, SemanticSearchError> {
    let started = Instant::now();
    let _lock = SetLock::take(dir)?;
    recover(dir)?;
    let mut set = KeyedSet::open_unlocked(dir)?;
    let catalog = catalogs
        .catalog(&set)
        .map_err(|reason| VectorStoreError::OpenFailed { reason })?;
    set.attach(catalog);
    let info = set.info().clone();
    let vectors_before = info.slots_live + info.slots_dead;
    let unchanged = |reason: String| KeyedCompactionReport {
        compacted: false,
        reason,
        generation: info.generation,
        bytes_before: info.bytes_on_disk,
        bytes_after: info.bytes_on_disk,
        vectors_before,
        vectors_after: vectors_before,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };
    let Some(reason) = policy.wants(&info) else {
        return Ok(unchanged(
            "no threshold of the policy is reached".to_string(),
        ));
    };
    if info.slots_live == 0 {
        return Ok(unchanged("no code is live".to_string()));
    }
    let code = set.layout(0).code_size() as u64 + 8;
    let needed =
        ((info.slots_live * code + (8 << 20)) as f64 * policy.min_free_space_factor) as u64;
    if let Some(available) = space::available(dir) {
        if available < needed {
            return Err(ArtifactError::InsufficientSpace { needed, available }.into());
        }
    }

    check_sources(&set, cancel)?;
    let catalog = catalogs
        .checked_catalog(&set)
        .map_err(|reason| VectorStoreError::OpenFailed { reason })?;

    let staging = dir.join(STAGING_DIR);
    fs::create_dir_all(&staging).map_err(space_or_io(&staging, 0))?;
    let partial = staging.join("compacted.ivf.faiss.partial");
    let _cleanup = Partials(vec![partial.clone()]);
    let sources: Vec<&IvfLayout> = (0..set.document().segments.len())
        .map(|seg| set.layout(seg))
        .collect();
    let bases = set.bases().to_vec();
    let kept = write_merged(
        &sources,
        |seg, position, list, _| {
            let global = bases[seg] + position;
            Ok(catalog
                .is_live(global)
                .then(|| catalog.ordinal(global))
                .flatten()
                .map(|ordinal| (ordinal, list)))
        },
        &partial,
        cancel,
    )?;
    let sha256 = hash_file(&partial, cancel)?;
    let size = fs::metadata(&partial)
        .map_err(io_error(format!("inspecting {}", partial.display())))?
        .len();
    let id = made_id(&sha256);
    let document = set.document().clone();
    let base = set.pointer().clone();
    let rotation = document.segments[0].rotation.clone();
    drop(set);

    fs::create_dir_all(dir.join(SEGMENTS_DIR)).map_err(io_error(format!(
        "creating {}",
        dir.join(SEGMENTS_DIR).display()
    )))?;
    let target = dir.join(index_file(&id));
    files::rename_into_place(&partial, &target)
        .map_err(io_error(format!("placing {}", target.display())))?;
    let rotation = match rotation {
        Some(source) => {
            let from = dir.join(&source.file);
            let bytes = fs::read(&from).map_err(io_error(format!("reading {}", from.display())))?;
            let to = dir.join(rotation_file(&id));
            write_atomically(&to, &bytes).map_err(space_or_io(&to, bytes.len()))?;
            Some(FileRef {
                file: rotation_file(&id),
                ..source
            })
        }
        None => None,
    };
    settle(dir, &id, &sha256)?;
    let committed = commit(
        dir,
        KeyedDocument {
            segments: vec![KeyedSegment {
                id: id.clone(),
                kind: PackageKind::Compacted,
                from: 0,
                to: document.library_version,
                index: FileRef {
                    file: index_file(&id),
                    sha256,
                    size,
                },
                rotation,
                vectors: kept,
                package_digest: None,
                provenance: document.segments[0].provenance.clone(),
            }],
            ..document
        },
        Some(&base),
    )?;
    log::info!(
        "Compacted {} ({reason}): {} index(es) and {vectors_before} code(s) into one of {kept}",
        dir.display(),
        info.segments.len()
    );
    prepare_catalog(dir, catalogs);
    Ok(KeyedCompactionReport {
        compacted: true,
        reason,
        generation: committed.generation,
        bytes_before: info.bytes_on_disk,
        bytes_after: committed.segments.iter().map(|s| s.index.size).sum(),
        vectors_before,
        vectors_after: kept,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// Have `catalogs` derive what the generation just made needs — a key directory, seconds of
/// work — here, before a host reopens the set under the lock its searches wait for.
pub(super) fn prepare_catalog(dir: &Path, catalogs: &dyn KeyCatalogSource) {
    let prepared = KeyedSet::open_unlocked(dir)
        .map_err(|error| error.to_string())
        .and_then(|set| catalogs.catalog(&set).map(|_| ()));
    if let Err(reason) = prepared {
        // The next open derives it, or says why it cannot.
        log::warn!("{}: no catalog was prepared: {reason}", dir.display());
    }
}
