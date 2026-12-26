//! What a vectors release carries beside the IVF index its manifest lists, by asset name: the
//! key file and key extras of a base, their deltas in a delta, the IVF rotation the manifest
//! names, and a retrain a delta may carry. The only place these names live; the locator itself
//! is the app's and knows none of them.
//!
//! The manifest does not list the key assets, so each is held, as the app holds the manifest,
//! to a SHA-256 published outside it: the release notes' value after its name or the GitHub
//! asset's `digest`, both when both are given; and to the asset's `size` (read from github.com
//! when the API's rate limit is used up, the digest from the page of assets). Their own headers
//! (library versions, and the SHA-256 a delta names for its result) are checked when they are
//! staged. The rotation is held to the size and SHA-256 the verified manifest states. A
//! retrain's three files are held as the key assets are.

use crate::locator::{asset_sha256, published_after_name, Failure, VectorsFile, VectorsRelease};
use otzaria_semantic_search::semantic::segment_set::ReleaseManifest;
use serde_json::{Map, Value};

/// A base release's key file and key extras.
pub const KEY_FILE_ASSET: &str = line_keys::FILE_NAME;
/// The key extras' asset name.
pub const KEY_EXTRAS_ASSET: &str = line_keys::extras::FILE_NAME;
/// A delta release's key delta and key extras delta.
pub const KEY_DELTA_ASSET: &str = line_keys::DELTA_FILE_NAME;
/// The key extras delta's asset name.
pub const KEY_EXTRAS_DELTA_ASSET: &str = line_keys::extras::DELTA_FILE_NAME;
/// The IVF rotation's asset ends so.
pub const IVF_ROTATION_SUFFIX: &str = ".ivf.rot";
/// A delta's retrain (`tools/ivf/retrain_ivf.py release`): `<id>.retrain.json`, its manifest.
pub const RETRAIN_MANIFEST_SUFFIX: &str = ".retrain.json";
/// The retrain's centroids, `<id>.centroids.f32`.
pub const RETRAIN_CENTROIDS_SUFFIX: &str = ".centroids.f32";
/// The retrain's list per window of the key file, `<id>.assign.u16`.
pub const RETRAIN_ASSIGNMENT_SUFFIX: &str = ".assign.u16";

/// A retrain a delta carries, installed after it: its quantizer is the one later releases are
/// built on.
#[derive(Debug, Clone)]
pub struct Retrain {
    /// `<id>.retrain.json`.
    pub manifest: VectorsFile,
    /// `<id>.centroids.f32`.
    pub centroids: VectorsFile,
    /// `<id>.assign.u16`.
    pub assignment: VectorsFile,
}

impl Retrain {
    /// Its files, as downloaded.
    pub fn files(&self) -> [&VectorsFile; 3] {
        [&self.manifest, &self.centroids, &self.assignment]
    }

    /// Their bytes.
    pub fn bytes(&self) -> u64 {
        self.files().iter().map(|f| f.size).sum()
    }
}

/// The release's files beyond the manifest's.
#[derive(Debug, Clone)]
pub struct Extras {
    /// The key file (a base) or the key delta (a delta).
    pub keys: VectorsFile,
    /// The key extras (a base) or their delta (a delta).
    pub key_extras: VectorsFile,
    /// The IVF rotation the manifest names; `None` when it names none.
    pub ivf_rotation: Option<VectorsFile>,
    /// The retrain a delta carries; `None` when it carries none.
    pub retrain: Option<Retrain>,
}

impl Extras {
    /// Every file, as downloaded.
    pub fn files(&self) -> impl Iterator<Item = &VectorsFile> {
        [
            Some(&self.keys),
            Some(&self.key_extras),
            self.ivf_rotation.as_ref(),
        ]
        .into_iter()
        .flatten()
        .chain(self.retrain.iter().flat_map(Retrain::files))
    }

    /// Their bytes, as downloaded.
    pub fn bytes(&self) -> u64 {
        self.files().map(|f| f.size).sum()
    }
}

fn malformed(detail: String) -> Failure {
    Failure::ReleaseMalformed(detail)
}

fn asset_file(
    name: &str,
    asset: &Map<String, Value>,
    size: u64,
    sha256: String,
) -> Result<VectorsFile, Failure> {
    Ok(VectorsFile {
        name: name.to_string(),
        download_url: asset
            .get("browser_download_url")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed(format!("{name} download URL missing")))?
            .to_string(),
        size,
        sha256,
        asset_id: asset.get("id").map(Value::to_string).unwrap_or_default(),
    })
}

/// Whether the base `release` carries a key file and key extras at all (their hashes and sizes
/// are [`extras`]' to check).
pub fn has_keys(release: &VectorsRelease) -> bool {
    [KEY_FILE_ASSET, KEY_EXTRAS_ASSET]
        .iter()
        .all(|name| release.assets.iter().any(|(n, _)| n == name))
}

/// Whether asset `name` is one whose size and SHA-256 only the release's list of assets gives:
/// those [`published`] reads, which the manifest does not list.
pub(crate) fn held_to_the_listing(name: &str) -> bool {
    [
        KEY_FILE_ASSET,
        KEY_EXTRAS_ASSET,
        KEY_DELTA_ASSET,
        KEY_EXTRAS_DELTA_ASSET,
    ]
    .contains(&name)
        || [
            RETRAIN_MANIFEST_SUFFIX,
            RETRAIN_CENTROIDS_SUFFIX,
            RETRAIN_ASSIGNMENT_SUFFIX,
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

/// The asset `name`, held to its published SHA-256 and size.
fn published(release: &VectorsRelease, name: &str) -> Result<VectorsFile, Failure> {
    let asset = release
        .assets
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, a)| a)
        .ok_or_else(|| {
            malformed(format!(
                "asset {name} missing from release {}",
                release.release_tag
            ))
        })?;
    let digest = asset_sha256(asset);
    let notes = published_after_name(release.notes.as_deref(), name);
    let sha256 = match (&digest, &notes) {
        (Some(a), Some(b)) if a != b => {
            return Err(Failure::ArtifactNotPublished(format!(
                "{name} of {} is published as {a} and as {b}",
                release.release_tag
            )))
        }
        (Some(sha), _) | (None, Some(sha)) => sha.clone(),
        (None, None) => {
            return Err(Failure::ReleaseUnverified(format!(
                "no published SHA-256 for {name} of {}",
                release.release_tag
            )))
        }
    };
    let size = asset
        .get("size")
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(format!("{name}.size missing")))?;
    asset_file(name, asset, size, sha256)
}

/// The retrain a delta carries: one `<id>.retrain.json` and its two files, each published.
fn retrain(release: &VectorsRelease) -> Result<Option<Retrain>, Failure> {
    if !release.is_delta() {
        return Ok(None);
    }
    let manifests: Vec<&str> = release
        .assets
        .iter()
        .filter_map(|(n, _)| n.strip_suffix(RETRAIN_MANIFEST_SUFFIX))
        .collect();
    let id = match manifests.as_slice() {
        [] => return Ok(None),
        [id] => *id,
        _ => {
            return Err(malformed(format!(
                "{}: {} {RETRAIN_MANIFEST_SUFFIX} assets",
                release.release_tag,
                manifests.len()
            )))
        }
    };
    Ok(Some(Retrain {
        manifest: published(release, &format!("{id}{RETRAIN_MANIFEST_SUFFIX}"))?,
        centroids: published(release, &format!("{id}{RETRAIN_CENTROIDS_SUFFIX}"))?,
        assignment: published(release, &format!("{id}{RETRAIN_ASSIGNMENT_SUFFIX}"))?,
    }))
}

/// What `release` carries beyond its manifest's files; refused when a key asset or a retrain
/// file is missing or unverified, or the rotation the manifest names is not there once.
pub fn extras(release: &VectorsRelease) -> Result<Extras, Failure> {
    let (keys, key_extras) = if release.is_delta() {
        (KEY_DELTA_ASSET, KEY_EXTRAS_DELTA_ASSET)
    } else {
        (KEY_FILE_ASSET, KEY_EXTRAS_ASSET)
    };
    let manifest: ReleaseManifest = serde_json::from_str(&release.manifest_json)
        .map_err(|e| malformed(format!("{}: {e}", release.release_tag)))?;
    let rotation = manifest.ivf.as_ref().and_then(|i| i.rotation.as_ref());
    let ivf_rotation = match rotation {
        None => None,
        Some(expected) => {
            let found: Vec<&(String, Map<String, Value>)> = release
                .assets
                .iter()
                .filter(|(n, _)| n.ends_with(IVF_ROTATION_SUFFIX))
                .collect();
            match found.as_slice() {
                [(name, asset)] => Some(asset_file(
                    name,
                    asset,
                    expected.size,
                    expected.sha256.to_lowercase(),
                )?),
                _ => {
                    return Err(malformed(format!(
                        "{}: the manifest names a rotation, and the release has {} \
                         {IVF_ROTATION_SUFFIX} assets",
                        release.release_tag,
                        found.len()
                    )))
                }
            }
        }
    };
    Ok(Extras {
        keys: published(release, keys)?,
        key_extras: published(release, key_extras)?,
        ivf_rotation,
        retrain: retrain(release)?,
    })
}
