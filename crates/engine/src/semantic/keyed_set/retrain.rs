//! Installing a server's retrain release on a device: new coarse centroids for a keyed
//! set's non-residual indexes, and the list each window of the key file's codes goes to.
//!
//! A non-residual code is of its vector alone, so moving it to another list changes nothing
//! but which searches read it; the release ships no codes. Each index is relisted on its own
//! under the release's centroids ([`write_relisted`]), in bounded memory: every live code
//! goes to the list the release gives the first window that uses it
//! ([`KeyCatalog::ordinal`]), in the key file's order within each list; dead codes are left
//! out. The new indexes are written beside the old ones under new ids and published with a
//! new generation in one flip, so a crash at any step leaves the live generation serving.

use super::compact::{made_id, prepare_catalog};
use super::install::{commit, settle};
use super::{
    check_sources, index_file, recover, rotation_file, FileRef, KeyCatalogSource, KeyedDocument,
    KeyedSegment, KeyedSet, Partials,
};
use crate::cancellation::CancellationToken;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::merge::{write_relisted, DEFAULT_BUDGET};
use crate::semantic::segment_set::files::{
    self, hash_file, io_error, sha256_hex, write_atomically, SetLock, STAGING_DIR,
};
use crate::semantic::segment_set::install::space_or_io;
use crate::semantic::segment_set::space;
use crate::semantic::versioning::hex;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

/// `format` of a retrain manifest.
pub const RETRAIN_FORMAT: &str = "otzaria-ivf-retrain";
/// `formatVersion` of a retrain manifest: 2, its assignment by the key file's windows.
pub const RETRAIN_FORMAT_VERSION: u32 = 2;

/// What `tools/ivf/retrain_ivf.py release` writes as `<id>.retrain.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetrainManifest {
    pub format: String,
    pub format_version: u32,
    pub retrain_id: String,
    pub identity_digest: String,
    pub library_version: u32,
    /// SHA-256 of the key file of `library_version`, whose windows `assignment` follows.
    pub keys_sha256: String,
    pub windows: u64,
    pub d: usize,
    pub nlist: usize,
    pub codes: String,
    pub by_residual: bool,
    pub rotated: bool,
    /// SHA-256 of the SQ ranges every index must already hold: `vmin` then `vdiff`.
    pub sq_sha256: String,
    /// `nlist × d` little-endian `f32`s.
    pub centroids: RetrainFile,
    /// A little-endian `u16` list per window of the key file, in its order.
    pub assignment: RetrainFile,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrainFile {
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// A retrain release, downloaded and uncompressed.
#[derive(Debug, Clone, Copy)]
pub struct RetrainFiles<'a> {
    pub manifest_json: &'a str,
    pub centroids: &'a Path,
    pub assignment: &'a Path,
}

/// What an install of a retrain release did.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrainReport {
    pub retrain_id: String,
    /// Every index was already on the release's centroids; nothing changed.
    pub already_applied: bool,
    pub generation: u64,
    pub segments: u32,
    /// The codes kept, and those left out as dead.
    pub vectors: u64,
    pub dropped: u64,
    /// The largest list over the mean, summed over the set's indexes, before and after.
    pub max_over_mean_before: f64,
    pub max_over_mean_after: f64,
    pub elapsed_ms: u64,
}

/// The largest list over the mean of `layouts`' lists summed: what a search probing each
/// list in every index reads at worst, against a balanced set.
pub fn max_over_mean<'a>(layouts: impl IntoIterator<Item = &'a IvfLayout>) -> f64 {
    let mut sizes: Vec<u64> = Vec::new();
    for layout in layouts {
        sizes.resize(sizes.len().max(layout.nlist()), 0);
        for (list, size) in sizes.iter_mut().enumerate().take(layout.nlist()) {
            *size += layout.list_len(list) as u64;
        }
    }
    let total: u64 = sizes.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let max = sizes.iter().copied().max().unwrap_or(0);
    max as f64 * sizes.len() as f64 / total as f64
}

/// [`install_retrain_within`] in the default budget.
pub fn install_retrain(
    dir: &Path,
    files: &RetrainFiles<'_>,
    published: Option<&str>,
    catalogs: &dyn KeyCatalogSource,
    cancel: &CancellationToken,
) -> Result<RetrainReport, SemanticSearchError> {
    install_retrain_within(dir, files, published, catalogs, cancel, DEFAULT_BUDGET)
}

/// Install a retrain release into the keyed set at `dir`, holding about `budget` bytes of
/// codes at once. `published` is the manifest's published SHA-256, when known.
///
/// # Errors
///
/// [`ArtifactError::UnexpectedArtifactDigest`] for a manifest that is not the published one;
/// [`ArtifactError::DeltaDoesNotApply`] for a release of another identity, library version,
/// key file, quantizer or rotation; [`ArtifactError::PayloadChecksumFailed`] and
/// [`ArtifactError::ManifestDisagreesWithPayload`] for files that are not the ones it names;
/// [`VectorStoreError::Corrupted`] for an installed index whose bytes are not the ones its
/// generation names; [`ArtifactError::InsufficientSpace`]; [`SemanticSearchError::Cancelled`].
pub fn install_retrain_within(
    dir: &Path,
    files: &RetrainFiles<'_>,
    published: Option<&str>,
    catalogs: &dyn KeyCatalogSource,
    cancel: &CancellationToken,
    budget: usize,
) -> Result<RetrainReport, SemanticSearchError> {
    let started = Instant::now();
    if let Some(published) = published {
        let actual = sha256_hex(files.manifest_json.as_bytes());
        if actual != published {
            return Err(ArtifactError::UnexpectedArtifactDigest {
                expected: published.to_string(),
                actual,
            }
            .into());
        }
    }
    let manifest: RetrainManifest = serde_json::from_str(files.manifest_json).map_err(|error| {
        ArtifactError::MetadataUnusable {
            path: "retrain manifest".to_string(),
            reason: format!("it is not one this build reads: {error}"),
        }
    })?;
    if manifest.format != RETRAIN_FORMAT || manifest.format_version != RETRAIN_FORMAT_VERSION {
        return Err(ArtifactError::MetadataUnusable {
            path: "retrain manifest".to_string(),
            reason: format!(
                "it is {} version {}, and this build reads {RETRAIN_FORMAT} version \
                 {RETRAIN_FORMAT_VERSION}",
                manifest.format, manifest.format_version
            ),
        }
        .into());
    }
    let _lock = SetLock::take(dir)?;
    recover(dir)?;
    let mut set = KeyedSet::open_unlocked(dir)?;
    let catalog = catalogs
        .catalog(&set)
        .map_err(|reason| VectorStoreError::OpenFailed { reason })?;
    set.attach(catalog.clone());
    let refuse = |field: &'static str, reason: String| -> SemanticSearchError {
        ArtifactError::DeltaDoesNotApply { field, reason }.into()
    };
    let document = set.document().clone();
    if manifest.identity_digest != document.identity_digest {
        return Err(refuse(
            "retrain.identity",
            "it is for another identity".to_string(),
        ));
    }
    if manifest.library_version != document.library_version
        || manifest.keys_sha256 != hex(&catalog.key_file_sha256())
        || manifest.windows != catalog.windows()
    {
        return Err(refuse(
            "retrain.library_version",
            format!(
                "it is for library version {}'s key file, and the set stands at {}",
                manifest.library_version, document.library_version
            ),
        ));
    }
    let check = |path: &Path, expected: &RetrainFile| -> Result<(), SemanticSearchError> {
        let size = fs::metadata(path)
            .map_err(io_error(format!("inspecting {}", path.display())))?
            .len();
        if size != expected.size {
            return Err(ArtifactError::ManifestDisagreesWithPayload {
                reason: format!("{} is {size} bytes, not {}", path.display(), expected.size),
            }
            .into());
        }
        let sha256 = hash_file(path, cancel)?;
        if sha256 != expected.sha256 {
            return Err(ArtifactError::PayloadChecksumFailed {
                payload: path.display().to_string(),
                expected: expected.sha256.clone(),
                actual: sha256,
            }
            .into());
        }
        Ok(())
    };
    check(files.centroids, &manifest.centroids)?;
    check(files.assignment, &manifest.assignment)?;
    if manifest.centroids.size != (manifest.nlist * manifest.d * 4) as u64
        || manifest.assignment.size != manifest.windows * 2
    {
        return Err(ArtifactError::ManifestDisagreesWithPayload {
            reason: "the centroids or the assignment are not of the sizes the release declares"
                .to_string(),
        }
        .into());
    }
    let centroids = fs::read(files.centroids)
        .map_err(io_error(format!("reading {}", files.centroids.display())))?;
    let layouts: Vec<&IvfLayout> = (0..document.segments.len())
        .map(|seg| set.layout(seg))
        .collect();
    for (layout, entry) in layouts.iter().zip(&document.segments) {
        if layout.by_residual()
            || layout.nlist() != manifest.nlist
            || layout.dim() != manifest.d
            || sha256_hex(&layout.sq_bytes()) != manifest.sq_sha256
            || entry.rotation.is_some() != manifest.rotated
        {
            return Err(refuse(
                "retrain.quantizer",
                format!(
                    "index {} is not the release's codes: non-residual SQ8 of the same ranges, \
                     lists, width and rotation",
                    entry.id
                ),
            ));
        }
    }
    let before = max_over_mean(layouts.iter().copied());
    if layouts
        .iter()
        .all(|layout| layout.all_centroid_bytes() == centroids.as_slice())
    {
        return Ok(RetrainReport {
            retrain_id: manifest.retrain_id,
            already_applied: true,
            generation: document.generation,
            segments: document.segments.len() as u32,
            vectors: set.info().slots_live + set.info().slots_dead,
            dropped: 0,
            max_over_mean_before: before,
            max_over_mean_after: before,
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }
    // The new indexes hold at most the codes of the ones they replace, which stay beside
    // them until the commit.
    let needed: u64 = document.segments.iter().map(|s| s.index.size).sum();
    if let Some(available) = space::available(dir) {
        if available < needed {
            return Err(ArtifactError::InsufficientSpace { needed, available }.into());
        }
    }
    check_sources(&set, cancel)?;
    let catalog = catalogs
        .checked_catalog(&set)
        .map_err(|reason| VectorStoreError::OpenFailed { reason })?;
    let assignment_file = File::open(files.assignment)
        .map_err(io_error(format!("reading {}", files.assignment.display())))?;
    // SAFETY: read-only; the release's file is the install's for its duration.
    let assignment = unsafe { Mmap::map(&assignment_file) }
        .map_err(io_error(format!("mapping {}", files.assignment.display())))?;
    let list_of = |ordinal: u32| -> Result<usize, String> {
        let at = ordinal as usize * 2;
        let bytes = assignment
            .get(at..at + 2)
            .ok_or_else(|| format!("window {ordinal} is past the assignment's end"))?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]) as usize)
    };

    let staging = dir.join(STAGING_DIR);
    fs::create_dir_all(&staging).map_err(space_or_io(&staging, 0))?;
    let bases = set.bases().to_vec();
    // Each new index, still in `staging/`, with its SHA-256: hashed before any is placed, so a
    // cancel leaves nothing.
    let mut partials = Partials::default();
    let mut written = Vec::with_capacity(layouts.len());
    let mut kept_total = 0u64;
    for (seg, layout) in layouts.iter().enumerate() {
        let partial = staging.join(format!("retrain-{seg}.ivf.faiss.partial"));
        partials.0.push(partial.clone());
        kept_total += write_relisted(
            layout,
            &centroids,
            |position, _, _| {
                let global = bases[seg] + position;
                if !catalog.is_live(global) {
                    return Ok(None);
                }
                let Some(ordinal) = catalog.ordinal(global) else {
                    return Ok(None);
                };
                Ok(Some((ordinal, list_of(ordinal)?)))
            },
            &partial,
            budget,
            cancel,
        )?;
        let sha256 = hash_file(&partial, cancel)?;
        written.push((partial, sha256));
    }
    let dropped = (set.info().slots_live + set.info().slots_dead).saturating_sub(kept_total);
    let base = set.pointer().clone();
    drop(layouts);
    drop(set);

    let mut segments = Vec::with_capacity(document.segments.len());
    let mut new_layouts = Vec::with_capacity(document.segments.len());
    for (entry, (partial, sha256)) in document.segments.iter().zip(&written) {
        let size = fs::metadata(partial)
            .map_err(io_error(format!("inspecting {}", partial.display())))?
            .len();
        let id = made_id(sha256);
        let target = dir.join(index_file(&id));
        files::rename_into_place(partial, &target)
            .map_err(io_error(format!("placing {}", target.display())))?;
        let layout = IvfLayout::open(&target)?;
        let rotation = match &entry.rotation {
            Some(old) => {
                let mut bytes = fs::read(dir.join(&old.file))
                    .map_err(io_error(format!("reading {}", old.file)))?;
                let crc = u64::from(crc32fast::hash(layout.all_centroid_bytes()));
                bytes[16..24].copy_from_slice(&crc.to_le_bytes());
                let to = dir.join(rotation_file(&id));
                write_atomically(&to, &bytes).map_err(space_or_io(&to, bytes.len()))?;
                Some(FileRef {
                    file: rotation_file(&id),
                    sha256: sha256_hex(&bytes),
                    size: bytes.len() as u64,
                })
            }
            None => None,
        };
        settle(dir, &id, sha256)?;
        segments.push(KeyedSegment {
            id: id.clone(),
            index: FileRef {
                file: index_file(&id),
                sha256: sha256.clone(),
                size,
            },
            rotation,
            vectors: layout.ntotal(),
            package_digest: None,
            ..entry.clone()
        });
        new_layouts.push(layout);
    }
    let after = max_over_mean(new_layouts.iter());
    drop(new_layouts);
    let committed = commit(
        dir,
        KeyedDocument {
            segments,
            ..document
        },
        Some(&base),
    )?;
    log::info!(
        "Retrained {} ({}): {} index(es), {kept_total} code(s) relisted, {dropped} dead left out; \
         max/mean {before:.2} -> {after:.2}",
        dir.display(),
        manifest.retrain_id,
        committed.segments.len()
    );
    prepare_catalog(dir, catalogs);
    Ok(RetrainReport {
        retrain_id: manifest.retrain_id,
        already_applied: false,
        generation: committed.generation,
        segments: committed.segments.len() as u32,
        vectors: kept_total,
        dropped,
        max_over_mean_before: before,
        max_over_mean_after: after,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
