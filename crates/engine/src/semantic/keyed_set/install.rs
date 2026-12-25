//! Installing a release on a device: its IVF index (and rotation), as a base that replaces
//! the set or a delta added to it.
//!
//! 1. **lock** the set and clean up what a crash left;
//! 2. **check that the release applies**: its manifest is the published one, its identity
//!    is this installation's, its package digest is its own, it names an index, and a delta
//!    starts where the set stands and shares its identity and codec epoch;
//! 3. **verify** the files: size and SHA-256 against the manifest — a download the host
//!    left in `incoming/` read where it lies, any other file copied to `staging/` first —
//!    and the index: as many codes as the release has slots, 8-bit codes, the set's width,
//!    and for a delta its base's quantizer and rotation;
//! 4. **place** them in `segments/` — a download is taken only now, and given back should
//!    anything after it fail — with the manifest as `<id>.package.json`, and withdraw a
//!    scrub's verdict on the bytes that were there;
//! 5. **write a new generation** and **flip** the pointers to it, then collect garbage.

use super::{
    collect_garbage, index_file, read_document, recover, rotation_file, FileRef, KeyedDocument,
    KeyedSegment, KeyedSet, FORMAT, FORMAT_VERSION,
};
use crate::cancellation::CancellationToken;
use crate::distribution::package::{utc_timestamp, PackageKind};
use crate::errors::{ArtifactError, SemanticSearchError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::segment_set::files::{
    self, generation_of, generation_path, hash_file, io_error, next_generation, read_pointer,
    sha256_hex, sync_set_dir, write_atomically, Pointer, SetLock, CURRENT, INCOMING_DIR, PREVIOUS,
    SEGMENTS_DIR, SET_FILE, STAGING_DIR,
};
use crate::semantic::segment_set::install::{
    check_manifest, copy_hashing, publish_generation, reached, space_or_io, takes, Step,
};
use crate::semantic::segment_set::{
    retry, space, ApplyReport, InstallExpectation, ReleaseManifest, ReleaseSegment,
};
use std::fs;
use std::path::{Path, PathBuf};

/// The IVF files a release names ([`ReleaseManifest::ivf`]), downloaded and uncompressed.
/// Inside `incoming/` they are taken where they lie.
#[derive(Debug, Clone, Copy)]
pub struct IvfFiles<'a> {
    pub index: &'a Path,
    /// For an index built with a rotation, and only for one.
    pub rotation: Option<&'a Path>,
    /// The host has checked `index`'s bytes against the release's SHA-256, while it
    /// downloaded them: taken where it lies in `incoming/`, only its size is checked again.
    pub index_verified: bool,
}

/// A file staged for placing: where it is, whether it is the host's download, and what it
/// must be.
struct Staged {
    path: PathBuf,
    taken: bool,
    expected: ReleaseSegment,
}

/// Install a release's index into the keyed set at `dir`: a base replaces the set; a delta
/// is added to it. See the module documentation for the steps.
///
/// # Errors
///
/// [`ArtifactError::UnexpectedArtifactDigest`] for a manifest that is not the published
/// one; [`ArtifactError::IdentityMismatch`] for a release of another identity;
/// [`ArtifactError::MetadataUnusable`] for one that names no index, or files that are not
/// the ones it names; [`ArtifactError::DeltaDoesNotApply`] for a delta that does not start
/// where the set stands, or is of another identity, epoch, quantizer or rotation;
/// [`ArtifactError::PayloadChecksumFailed`] and [`ArtifactError::ManifestDisagreesWithPayload`]
/// for files that are not the ones the manifest describes;
/// [`ArtifactError::SegmentIdTaken`] for an index of the id a live generation serves with
/// other bytes; [`ArtifactError::InsufficientSpace`]; [`SemanticSearchError::Cancelled`].
pub fn install(
    dir: &Path,
    manifest_json: &str,
    ivf: &IvfFiles<'_>,
    expect: &InstallExpectation,
    cancel: &CancellationToken,
) -> Result<ApplyReport, SemanticSearchError> {
    // 1. The lock, and whatever a crash left behind.
    fs::create_dir_all(dir).map_err(io_error(format!("creating {}", dir.display())))?;
    let _lock = SetLock::take(dir)?;
    recover(dir)?;

    // 2. The release applies.
    if let Some(published) = &expect.published_manifest_sha256 {
        let actual = sha256_hex(manifest_json.as_bytes());
        if &actual != published {
            return Err(ArtifactError::UnexpectedArtifactDigest {
                expected: published.clone(),
                actual,
            }
            .into());
        }
    }
    let manifest: ReleaseManifest =
        serde_json::from_str(manifest_json).map_err(|error| ArtifactError::MetadataUnusable {
            path: "release manifest".to_string(),
            reason: format!("it is not one this build reads: {error}"),
        })?;
    check_manifest(&manifest, expect)?;
    let id = manifest.segment_id.clone();
    let Some(published) = manifest.ivf.clone() else {
        return Err(ArtifactError::MetadataUnusable {
            path: "release manifest".to_string(),
            reason: format!("release {id} publishes no IVF index"),
        }
        .into());
    };
    if published.rotation.is_some() != ivf.rotation.is_some() {
        return Err(ArtifactError::MetadataUnusable {
            path: ivf.index.display().to_string(),
            reason: format!(
                "release {id} {} a rotation, and {} given",
                if published.rotation.is_some() {
                    "names"
                } else {
                    "names no"
                },
                if ivf.rotation.is_some() {
                    "one is"
                } else {
                    "none is"
                }
            ),
        }
        .into());
    }
    let installed = !matches!(
        (read_pointer(dir, CURRENT), read_pointer(dir, PREVIOUS)),
        (Ok(None), Ok(None))
    );
    let current = match (manifest.kind, installed) {
        (PackageKind::Delta, false) => {
            return Err(ArtifactError::DeltaDoesNotApply {
                field: "delta.from_library_version",
                reason: "no base is installed for it to apply to".to_string(),
            }
            .into())
        }
        (PackageKind::Delta, true) => Some(KeyedSet::open_unlocked(dir)?),
        (_, true) => KeyedSet::open_unlocked(dir).ok(),
        (_, false) => None,
    };
    if let (PackageKind::Delta, Some(set)) = (manifest.kind, &current) {
        if let Some(report) = check_delta(&manifest, set)? {
            return Ok(report);
        }
    }
    let base = current.as_ref().map(|set| set.pointer().clone());

    // 3. The files, verified.
    let staging = dir.join(STAGING_DIR);
    let incoming = dir.join(INCOMING_DIR);
    let mut staged = Vec::new();
    let result = (|| {
        staged.push(stage(
            dir,
            &staging,
            &incoming,
            ivf.index,
            ivf.index_verified,
            &format!("{id}.ivf.faiss"),
            &published.index,
            cancel,
        )?);
        if let (Some(from), Some(expected)) = (ivf.rotation, &published.rotation) {
            staged.push(stage(
                dir,
                &staging,
                &incoming,
                from,
                false,
                &format!("{id}.ivf.rot"),
                expected,
                cancel,
            )?);
        }
        let layout = IvfLayout::open(&staged[0].path)?;
        let disagree = |reason: String| -> SemanticSearchError {
            ArtifactError::ManifestDisagreesWithPayload { reason }.into()
        };
        if layout.ntotal() != manifest.counts.slots
            || layout.nlist() as u32 != published.nlist
            || layout.dim() != manifest.identity.model.embedding_dim as usize
        {
            return Err(disagree(format!(
                "index {id} holds {} codes in {} lists of width {}, and its release {} slots in \
                 {} lists of width {}",
                layout.ntotal(),
                layout.nlist(),
                layout.dim(),
                manifest.counts.slots,
                published.nlist,
                manifest.identity.model.embedding_dim
            )));
        }
        if !layout.kind().scores_alone() {
            return Err(disagree(format!(
                "index {id} holds {} codes",
                layout.kind()
            )));
        }
        let rotation_crc = match staged.get(1) {
            Some(rotation) => {
                Some(crate::semantic::ivf::vectors::read_rotation(&rotation.path, &layout)?.1)
            }
            None => None,
        };
        if let (PackageKind::Delta, Some(set)) = (manifest.kind, &current) {
            let base_layout = set.layout(0);
            let base_rotation = set.segments[0].vectors.rotation_crc32();
            if !layout.same_quantizer(base_layout) || rotation_crc != base_rotation {
                return Err(ArtifactError::DeltaDoesNotApply {
                    field: "delta.quantizer",
                    reason: format!(
                        "index {id} is not on the set's quantizer and rotation: build it with \
                         --base-index"
                    ),
                }
                .into());
            }
        }
        Ok(())
    })();
    let drop_copies = |staged: &[Staged]| {
        for file in staged.iter().filter(|file| !file.taken) {
            let _ = retry::remove_file(&file.path);
        }
    };
    if let Err(error) = result {
        drop_copies(&staged);
        return Err(error);
    }
    reached(Step::Staged)?;

    // 4. Place them — never over bytes a generation that opens serves.
    let mut entry = KeyedSegment {
        id: id.clone(),
        kind: manifest.kind,
        from: manifest.from_library_version,
        to: manifest.to_library_version,
        index: FileRef {
            file: index_file(&id),
            sha256: published.index.sha256.clone(),
            size: published.index.size,
        },
        rotation: published.rotation.as_ref().map(|rotation| FileRef {
            file: rotation_file(&id),
            sha256: rotation.sha256.clone(),
            size: rotation.size,
        }),
        vectors: manifest.counts.slots,
        package_digest: Some(manifest.package_digest.clone()),
        provenance: manifest.provenance.clone(),
    };
    let mut segments = match (manifest.kind, &current) {
        (PackageKind::Delta, Some(set)) => set.document().segments.clone(),
        _ => Vec::new(),
    };
    let identity = manifest.identity.clone();
    drop(current);
    fs::create_dir_all(dir.join(SEGMENTS_DIR)).map_err(io_error(format!(
        "creating {}",
        dir.join(SEGMENTS_DIR).display()
    )))?;
    let targets: Vec<PathBuf> = std::iter::once(&entry.index)
        .chain(entry.rotation.as_ref())
        .map(|file| dir.join(&file.file))
        .collect();
    let mut placed: Vec<(PathBuf, PathBuf)> = Vec::new();
    let outcome = (|| {
        for (file, target) in staged.iter().zip(&targets) {
            if place(dir, &id, file, target, cancel)? {
                placed.push((file.path.clone(), target.clone()));
            }
        }
        settle(dir, &id, &entry.index.sha256)?;
        let provenance = dir.join(SEGMENTS_DIR).join(format!("{id}.package.json"));
        write_atomically(&provenance, manifest_json.as_bytes())
            .map_err(space_or_io(&provenance, 0))?;
        reached(Step::Moved)?;

        // 5. The new generation, and the flip.
        entry.package_digest = Some(manifest.package_digest.clone());
        segments.push(entry.clone());
        commit(
            dir,
            KeyedDocument {
                format: FORMAT.to_string(),
                format_version: FORMAT_VERSION,
                generation: 0,
                identity_digest: identity.identity_digest_hex(),
                identity: identity.clone(),
                codec_params_sha256: manifest.codec_params_sha256.clone(),
                library_version: manifest.to_library_version,
                library_release_tag: manifest.library_release_tag.clone(),
                segments: std::mem::take(&mut segments),
                created_at: String::new(),
            },
            base.as_ref(),
        )
    })();
    let document = match outcome {
        Ok(document) => document,
        Err(error) => {
            for (from, to) in placed.iter().rev() {
                if staged.iter().any(|file| file.taken && &file.path == from) {
                    if let Err(error) = retry::rename(to, from) {
                        log::warn!(
                            "{} could not go back to {}: {error}",
                            to.display(),
                            from.display()
                        );
                    }
                }
            }
            drop_copies(&staged);
            return Err(error);
        }
    };
    drop_copies(&staged);
    let info = super::info_of(&document, 0, false);
    log::info!(
        "Installed {} index {id} into {}: generation {}, library version {}, {} code(s)",
        manifest.kind,
        dir.display(),
        document.generation,
        document.library_version,
        manifest.counts.slots
    );
    Ok(ApplyReport {
        kind: manifest.kind,
        library_version: document.library_version,
        generation: document.generation,
        segments: document.segments.len() as u32,
        slots_added: manifest.counts.slots,
        tombstones_applied: 0,
        duplicates_removed: 0,
        foreign_unresolved: 0,
        bytes_on_disk: info.bytes_on_disk,
        needs_compaction: info.needs_compaction,
        already_applied: false,
    })
}

/// A delta applies when it starts where the set stands and shares its identity and epoch;
/// one the set has absorbed is reported as such, and changes nothing.
fn check_delta(
    manifest: &ReleaseManifest,
    set: &KeyedSet,
) -> Result<Option<ApplyReport>, ArtifactError> {
    let document = set.document();
    if manifest.identity_digest != document.identity_digest {
        let mismatches = manifest.identity.mismatches_against(&document.identity);
        if !mismatches.is_empty() {
            return Err(ArtifactError::IdentityMismatch { mismatches });
        }
        return Err(ArtifactError::DeltaDoesNotApply {
            field: "delta.identity",
            reason: format!(
                "its identity digest is {}, and the set's is {}",
                manifest.identity_digest, document.identity_digest
            ),
        });
    }
    if manifest.codec_params_sha256 != document.codec_params_sha256 {
        return Err(ArtifactError::DeltaDoesNotApply {
            field: "delta.codec_params",
            reason: format!(
                "it is of codec epoch {}, and the set of {}",
                manifest.codec_params_sha256, document.codec_params_sha256
            ),
        });
    }
    let stands = document.library_version;
    if manifest.to_library_version <= stands {
        let info = set.info();
        return Ok(Some(ApplyReport {
            kind: PackageKind::Delta,
            library_version: stands,
            generation: document.generation,
            segments: document.segments.len() as u32,
            slots_added: 0,
            tombstones_applied: 0,
            duplicates_removed: 0,
            foreign_unresolved: 0,
            bytes_on_disk: info.bytes_on_disk,
            needs_compaction: info.needs_compaction,
            already_applied: true,
        }));
    }
    if manifest.from_library_version != stands {
        return Err(ArtifactError::DeltaDoesNotApply {
            field: "delta.from_library_version",
            reason: format!(
                "it goes from version {} to {}, and the set stands at {stands}",
                manifest.from_library_version, manifest.to_library_version
            ),
        });
    }
    Ok(None)
}

/// `from`, checked against `expected`: taken where it lies when it is a download in
/// `incoming/` — hashed here unless the host `verified` it — else copied to
/// `staging/<name>`.
#[allow(clippy::too_many_arguments)]
fn stage(
    dir: &Path,
    staging: &Path,
    incoming: &Path,
    from: &Path,
    verified: bool,
    name: &str,
    expected: &ReleaseSegment,
    cancel: &CancellationToken,
) -> Result<Staged, SemanticSearchError> {
    let taken = takes(incoming, from);
    let (path, sha256) = if taken {
        let sha256 = match verified {
            true => expected.sha256.clone(),
            false => hash_file(from, cancel)?,
        };
        (from.to_path_buf(), sha256)
    } else {
        if let Some(available) = space::available(dir) {
            if available < expected.size {
                return Err(ArtifactError::InsufficientSpace {
                    needed: expected.size,
                    available,
                }
                .into());
            }
        }
        fs::create_dir_all(staging).map_err(space_or_io(staging, 0))?;
        let to = staging.join(name);
        let sha256 = copy_hashing(from, &to, expected.size, cancel)?;
        (to, sha256)
    };
    let staged = Staged {
        path,
        taken,
        expected: expected.clone(),
    };
    let size = fs::metadata(&staged.path)
        .map_err(io_error(format!("inspecting {}", staged.path.display())))?
        .len();
    let refuse = |error: SemanticSearchError| {
        if !staged.taken {
            let _ = retry::remove_file(&staged.path);
        }
        Err(error)
    };
    if size != expected.size {
        return refuse(
            ArtifactError::ManifestDisagreesWithPayload {
                reason: format!(
                    "{name} is {size} bytes, and its manifest declares {}",
                    expected.size
                ),
            }
            .into(),
        );
    }
    if sha256 != expected.sha256 {
        return refuse(
            ArtifactError::PayloadChecksumFailed {
                payload: name.to_string(),
                expected: expected.sha256.clone(),
                actual: sha256,
            }
            .into(),
        );
    }
    Ok(staged)
}

/// Put `file` at `target`: whether it moved. A file already there with its bytes stays —
/// mapped, perhaps; one with other bytes that a generation which opens serves refuses the
/// install, and any other is replaced.
fn place(
    dir: &Path,
    id: &str,
    file: &Staged,
    target: &Path,
    cancel: &CancellationToken,
) -> Result<bool, SemanticSearchError> {
    if target.exists() {
        let held = hash_file(target, cancel)?;
        if held == file.expected.sha256 {
            return Ok(false);
        }
        let served = [CURRENT, PREVIOUS].into_iter().any(|name| {
            let Ok(Some(pointer)) = read_pointer(dir, name) else {
                return false;
            };
            read_document(dir, &pointer).is_ok_and(|document| {
                document.segments.iter().any(|segment| {
                    segment.id == id
                        && std::iter::once(&segment.index)
                            .chain(segment.rotation.as_ref())
                            .any(|named| dir.join(&named.file) == target && named.sha256 == held)
                })
            })
        });
        if served {
            return Err(ArtifactError::SegmentIdTaken {
                id: id.to_string(),
                installed_sha256: held,
                offered_sha256: file.expected.sha256.clone(),
            }
            .into());
        }
    }
    files::rename_into_place(&file.path, target)
        .map_err(io_error(format!("placing {}", target.display())))?;
    Ok(true)
}

/// The files of index `id`, whose own bytes are `sha256`, are in place and verified: flush
/// their entries, and withdraw what a scrub said of the bytes there before them.
pub(super) fn settle(dir: &Path, id: &str, sha256: &str) -> Result<(), SemanticSearchError> {
    let segments = dir.join(SEGMENTS_DIR);
    sync_set_dir(&segments).map_err(io_error(format!("flushing {}", segments.display())))?;
    let named_otherwise = || {
        fs::read_dir(dir).ok()?.flatten().find_map(|entry| {
            let generation = generation_of(&entry.file_name().to_string_lossy())?;
            let bytes = fs::read(entry.path().join(SET_FILE)).ok()?;
            let document: KeyedDocument = serde_json::from_slice(&bytes).ok()?;
            document.check(generation).ok()?;
            document
                .segments
                .into_iter()
                .find(|segment| segment.id == id && segment.index.sha256 != sha256)
                .map(|segment| (generation, segment.index.sha256))
        })
    };
    files::settle_verdict_against(dir, id, sha256, named_otherwise())?;
    Ok(())
}

/// Write `document` as a new generation, numbered past every one on disk, and flip the
/// pointers to it. `base` is the generation it was built on.
pub(super) fn commit(
    dir: &Path,
    mut document: KeyedDocument,
    base: Option<&Pointer>,
) -> Result<KeyedDocument, SemanticSearchError> {
    let generation = next_generation(dir)?;
    let path = generation_path(dir, generation);
    fs::create_dir(&path).map_err(space_or_io(&path, 0))?;
    document.generation = generation;
    document.created_at = utc_timestamp(std::time::SystemTime::now());
    let bytes = serde_json::to_vec_pretty(&document).expect("a set serializes");
    publish_generation(
        dir,
        generation,
        &bytes,
        &document.identity,
        base,
        &|dir, pointer| {
            read_document(dir, pointer)
                .map(|document| document.identity)
                .map_err(|error| error.to_string())
        },
        &collect_garbage,
    )?;
    Ok(document)
}
