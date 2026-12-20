//! The server's side of [`crate::update`]: the release index written from the package
//! directories, beside the reader so the two cannot drift. `tools/release-index` runs it.
//!
//! A package directory is what the release build left: one release manifest (`release.json`
//! or `<stem>.manifest.json`); the IVF index, as the files the manifest lists (compressed,
//! perhaps split) or else the `*.ivf.faiss` it names, and its rotation (`*.ivf.rot`);
//! and the key file and key extras (a base) or their deltas (a delta) `key-delta pack` put
//! there. The server's segment is not published. Every file is hashed (streamed) and checked
//! against the manifest.
//!
//! A model directory holds `model.json` (the family's identity) and no release manifest: its
//! graphs, each checked to be one of the family's query packages, `tokenizer.json`, any
//! external data, and the licence and notice files. Every package must accept one of them.

use crate::error::{Error, Result};
use crate::model::{is_license_name, safe_name};
use crate::update::{
    delta_chain, IndexFile, IndexModel, IndexModelPackage, IndexPackage, IndexPart, ReleaseIndex,
    INDEX_FORMAT, INDEX_FORMAT_VERSION,
};
use otzaria_semantic_search::distribution::package::PackageKind;
use otzaria_semantic_search::semantic::model_package::{
    names_an_onnx_graph, validate_model, ONNX_TOKENIZER_FILE,
};
use otzaria_semantic_search::semantic::segment_set::{ReleaseManifest, ReleaseSegment};
use otzaria_semantic_search::semantic::versioning::ModelIdentity;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

fn bad(e: impl std::fmt::Display) -> Error {
    Error::Invalid(e.to_string())
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Size and SHA-256 of `path`, streamed, fed to `whole` too.
fn digest(path: &Path, mut whole: Option<&mut Sha256>) -> Result<(u64, String)> {
    let mut file = File::open(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| bad(format!("{}: {e}", path.display())))?;
        if n == 0 {
            return Ok((size, hex(&hasher.finalize())));
        }
        hasher.update(&buf[..n]);
        if let Some(whole) = whole.as_deref_mut() {
            whole.update(&buf[..n]);
        }
        size += n as u64;
    }
}

/// `path` as a file of the index at `url`.
pub fn index_file(path: &Path, url: String) -> Result<IndexFile> {
    let (size, sha256) = digest(path, None)?;
    Ok(IndexFile {
        url,
        size,
        sha256,
        ..IndexFile::default()
    })
}

fn name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `dir`'s files whose names end with `suffix`.
fn ending(dir: &Path, suffix: &str) -> Result<Vec<PathBuf>> {
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| bad(format!("{}: {e}", dir.display())))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && name(p).ends_with(suffix))
        .collect();
    found.sort();
    Ok(found)
}

/// The release manifest of `dir`, if it holds one; two are refused.
fn manifest_path(dir: &Path) -> Result<Option<PathBuf>> {
    let mut found = ending(dir, ".manifest.json")?;
    let release = dir.join("release.json");
    if release.is_file() {
        found.push(release);
    }
    match found.len() {
        0 | 1 => Ok(found.pop()),
        _ => Err(bad(format!(
            "{} holds more than one release manifest",
            dir.display()
        ))),
    }
}

/// `path` checked against what the manifest says of it.
fn checked(path: &Path, url: String, expected: &ReleaseSegment) -> Result<IndexFile> {
    let file = index_file(path, url)?;
    if file.size != expected.size || file.sha256 != expected.sha256 {
        return Err(bad(format!(
            "{} is not the file its manifest names ({} bytes, SHA-256 {})",
            path.display(),
            expected.size,
            expected.sha256
        )));
    }
    Ok(file)
}

/// The one file of `dir` ending with `suffix`, when the manifest names one (`expected`).
fn sidecar(
    dir: &Path,
    prefix: &str,
    suffix: &str,
    expected: Option<&ReleaseSegment>,
) -> Result<Option<IndexFile>> {
    let found = ending(dir, suffix)?;
    match (found.as_slice(), expected) {
        ([], None) => Ok(None),
        ([path], Some(expected)) => {
            checked(path, format!("{prefix}{}", name(path)), expected).map(Some)
        }
        ([], Some(_)) => Err(bad(format!(
            "{}: the manifest names a {suffix} file and there is none",
            dir.display()
        ))),
        (_, _) => Err(bad(format!(
            "{}: {} {suffix} files, and the manifest names {}",
            dir.display(),
            found.len(),
            usize::from(expected.is_some())
        ))),
    }
}

/// The IVF index as published: the files the manifest lists, in order (compressed, perhaps
/// split), or the one `.ivf.faiss` beside it.
fn ivf_file(
    dir: &Path,
    prefix: &str,
    manifest: &ReleaseManifest,
    index: &ReleaseSegment,
) -> Result<IndexFile> {
    if manifest.files.is_empty() {
        return Ok(sidecar(dir, prefix, ".ivf.faiss", Some(index))?.expect("named"));
    }
    let compression = &manifest.files[0].compression;
    let mut whole = Sha256::new();
    let mut parts = Vec::new();
    for listed in &manifest.files {
        if listed.compression != *compression
            || listed.uncompressed_sha256 != index.sha256
            || listed.uncompressed_size != index.size
        {
            return Err(bad(format!(
                "{}: the manifest lists files compressed differently, or of another index",
                dir.display()
            )));
        }
        let path = dir.join(&listed.file);
        let (size, sha256) = digest(&path, Some(&mut whole))?;
        if size != listed.size || sha256 != listed.sha256 {
            return Err(bad(format!(
                "{} is not the file its manifest lists",
                path.display()
            )));
        }
        parts.push(IndexPart {
            url: format!("{prefix}{}", listed.file),
            size,
            sha256,
        });
    }
    let mut file = IndexFile {
        size: parts.iter().map(|p| p.size).sum(),
        sha256: hex(&whole.finalize()),
        compression: match compression.as_str() {
            "" | "none" => None,
            other => Some(other.to_string()),
        },
        ..IndexFile::default()
    };
    match <[IndexPart; 1]>::try_from(parts) {
        Ok([one]) => file.url = one.url,
        Err(parts) => file.parts = parts,
    }
    Ok(file)
}

/// The library versions a key delta's header names: from, to.
fn delta_versions(path: &Path) -> Result<(u32, u32)> {
    let mut header = [0u8; 20];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|e| bad(format!("{}: {e}", path.display())))?;
    if header[..8] != line_keys::delta::MAGIC {
        return Err(bad(format!("{} is not a key delta", path.display())));
    }
    let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().expect("4 bytes"));
    Ok((word(12), word(16)))
}

fn read_manifest(dir: &Path) -> Result<Option<(PathBuf, ReleaseManifest)>> {
    let Some(manifest_path) = manifest_path(dir)? else {
        return Ok(None);
    };
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| bad(format!("{}: {e}", manifest_path.display())))?;
    let manifest = serde_json::from_str(&text).map_err(|e| {
        bad(format!(
            "{} is not a release manifest: {e}",
            manifest_path.display()
        ))
    })?;
    Ok(Some((manifest_path, manifest)))
}

/// The package in `dir`, its files' URLs `prefix` followed by their names; `None` when `dir`
/// holds no release manifest.
pub fn package(dir: &Path, prefix: &str) -> Result<Option<IndexPackage>> {
    let Some((manifest_path, manifest)) = read_manifest(dir)? else {
        return Ok(None);
    };
    let to = manifest.to_library_version;
    let from = match manifest.kind {
        PackageKind::Base => None,
        PackageKind::Delta if manifest.from_library_version < to => {
            Some(manifest.from_library_version)
        }
        kind => {
            return Err(bad(format!(
                "{}: a {kind:?} from {} to {to} is not a published package",
                manifest_path.display(),
                manifest.from_library_version
            )))
        }
    };
    let (key_file, key_delta) = (
        dir.join(line_keys::FILE_NAME),
        dir.join(line_keys::DELTA_FILE_NAME),
    );
    let keys = match (from, key_file.exists(), key_delta.exists()) {
        (_, false, false) => None,
        (None, true, false) => {
            let file = line_keys::KeyFile::open(&key_file)
                .map_err(|e| bad(format!("{}: {}", key_file.display(), e.0)))?;
            if file.library_version() != to {
                return Err(bad(format!(
                    "{} is for library {}, the package reaches {to}",
                    key_file.display(),
                    file.library_version()
                )));
            }
            Some(&key_file)
        }
        (Some(from), false, true) => {
            let versions = delta_versions(&key_delta)?;
            if versions != (from, to) {
                return Err(bad(format!(
                    "{} leads from {} to {}, the package from {from} to {to}",
                    key_delta.display(),
                    versions.0,
                    versions.1
                )));
            }
            Some(&key_delta)
        }
        _ => {
            return Err(bad(format!(
                "{}: a base carries the key file only, a delta the key delta only",
                dir.display()
            )))
        }
    };
    let (extras_file, extras_delta) = (
        dir.join(line_keys::extras::FILE_NAME),
        dir.join(line_keys::extras::DELTA_FILE_NAME),
    );
    let extras = match (from, extras_file.exists(), extras_delta.exists()) {
        (_, false, false) => None,
        (None, true, false) => {
            let read = line_keys::Extras::read(&extras_file)
                .map_err(|e| bad(format!("{}: {}", extras_file.display(), e.0)))?;
            if read.library_version != to {
                return Err(bad(format!(
                    "{} is for library {}, the package reaches {to}",
                    extras_file.display(),
                    read.library_version
                )));
            }
            Some(&extras_file)
        }
        (Some(from), false, true) => {
            let versions = line_keys::extras::delta_versions(&extras_delta)
                .map_err(|e| bad(format!("{}: {}", extras_delta.display(), e.0)))?;
            if versions != (from, to) {
                return Err(bad(format!(
                    "{} leads from {} to {}, the package from {from} to {to}",
                    extras_delta.display(),
                    versions.0,
                    versions.1
                )));
            }
            Some(&extras_delta)
        }
        _ => {
            return Err(bad(format!(
                "{}: a base carries the key extras only, a delta their delta only",
                dir.display()
            )))
        }
    };
    let Some(ivf) = manifest.ivf.as_ref() else {
        return Err(bad(format!(
            "{}: the release names no IVF index, which is what devices download",
            manifest_path.display()
        )));
    };
    let ivf_index = ivf_file(dir, prefix, &manifest, &ivf.index)?;
    let published = |path: &Path| index_file(path, format!("{prefix}{}", name(path)));
    Ok(Some(IndexPackage {
        from,
        to,
        identity: Some(manifest.identity_digest.clone()),
        manifest: published(&manifest_path)?,
        ivf_index,
        ivf_rotation: sidecar(dir, prefix, ".ivf.rot", ivf.rotation.as_ref())?,
        keys: keys.map(|path| published(path)).transpose()?,
        key_extras: extras.map(|path| published(path)).transpose()?,
    }))
}

/// The packages to keep: the newest base, the one before it, and the deltas since that one
/// (all deltas when there is one base). The rest is returned second.
pub fn prune(packages: Vec<IndexPackage>) -> (Vec<IndexPackage>, Vec<IndexPackage>) {
    let mut bases: Vec<u32> = packages
        .iter()
        .filter(|p| p.from.is_none())
        .map(|p| p.to)
        .collect();
    bases.sort_unstable();
    bases.dedup();
    let previous = match bases.as_slice() {
        [.., previous, _] => *previous,
        _ => return (packages, Vec::new()),
    };
    let newest = bases[bases.len() - 1];
    packages.into_iter().partition(|p| match p.from {
        None => p.to == previous || p.to == newest,
        Some(from) => from >= previous,
    })
}

/// The index of `packages`, refused unless it is whole: no two packages alike, a base, every
/// delta after a package that carries a key file when it carries a key delta, and every
/// package's version leading to the latest by deltas.
pub fn index(packages: Vec<IndexPackage>) -> Result<ReleaseIndex> {
    let latest = packages
        .iter()
        .map(|p| p.to)
        .max()
        .ok_or_else(|| bad("no packages"))?;
    let mut index = ReleaseIndex {
        format: INDEX_FORMAT.to_string(),
        format_version: INDEX_FORMAT_VERSION,
        latest,
        packages,
        models: Vec::new(),
    };
    index.packages.sort_by_key(|p| (p.to, p.from));
    let named = |p: &IndexPackage| match p.from {
        None => format!("the base of {}", p.to),
        Some(from) => format!("the delta from {from} to {}", p.to),
    };
    for pair in index.packages.windows(2) {
        if (pair[0].from, pair[0].to) == (pair[1].from, pair[1].to) {
            return Err(bad(format!("{} is there twice", named(&pair[0]))));
        }
    }
    if index.packages.iter().all(|p| p.from.is_some()) {
        return Err(bad("there is no base to install from scratch"));
    }
    for p in &index.packages {
        if let Some(from) = p.from.filter(|_| p.keys.is_some()) {
            if let Some(before) = index
                .packages
                .iter()
                .find(|b| b.to == from && b.keys.is_none())
            {
                return Err(bad(format!(
                    "{} carries a key delta, and {} no key file to apply it to",
                    named(p),
                    named(before)
                )));
            }
        }
        if let Some(from) = p.from.filter(|_| p.key_extras.is_some()) {
            if let Some(before) = index
                .packages
                .iter()
                .find(|b| b.to == from && b.key_extras.is_none())
            {
                return Err(bad(format!(
                    "{} carries a key extras delta, and {} no key extras to apply it to",
                    named(p),
                    named(before)
                )));
            }
        }
        if p.to != latest && delta_chain(&index, p.to, usize::MAX).is_none() {
            return Err(bad(format!(
                "{} reaches {}, from which no deltas lead to {latest}",
                named(p),
                p.to
            )));
        }
    }
    Ok(index)
}

/// The model in `dir`, its files' URLs `prefix` followed by their names; `None` when `dir`
/// holds no `model.json` or is a package.
pub fn model(dir: &Path, prefix: &str) -> Result<Option<IndexModel>> {
    let identity = dir.join("model.json");
    if !identity.is_file() || manifest_path(dir)?.is_some() {
        return Ok(None);
    }
    let family: ModelIdentity = fs::read(&identity)
        .map_err(bad)
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(bad))
        .map_err(|e| {
            bad(format!(
                "{} is not a model identity: {e}",
                identity.display()
            ))
        })?;
    let mut files = BTreeMap::new();
    let mut packages = Vec::new();
    for path in ending(dir, "")? {
        let name = name(&path);
        if name.starts_with('.') || name.ends_with(".lock") || name.ends_with(".part") {
            continue;
        }
        if !safe_name(&name) {
            return Err(bad(format!(
                "{}: {name:?} is not a plain file name",
                dir.display()
            )));
        }
        if names_an_onnx_graph(&path) {
            let validated = validate_model(&path).map_err(bad)?;
            let package = family
                .query_packages
                .iter()
                .find(|p| p.checksum == validated.checksum())
                .ok_or_else(|| {
                    bad(format!(
                        "{} (package {}) is none of the family's query packages",
                        path.display(),
                        validated.checksum()
                    ))
                })?;
            let tokenizer = validated
                .files()
                .iter()
                .find(|f| f.relpath == ONNX_TOKENIZER_FILE);
            if tokenizer.is_none_or(|t| t.sha256 != family.tokenizer_checksum) {
                return Err(bad(format!(
                    "{}: tokenizer.json is not the family's",
                    dir.display()
                )));
            }
            packages.push(IndexModelPackage {
                checksum: package.checksum.clone(),
                quantization: package.quantization.clone(),
                graph: name.clone(),
            });
        }
        files.insert(name.clone(), index_file(&path, format!("{prefix}{name}"))?);
    }
    if packages.is_empty() {
        return Err(bad(format!("{} holds no graph", dir.display())));
    }
    Ok(Some(IndexModel {
        family_id: family.family_id,
        tokenizer_checksum: family.tokenizer_checksum,
        license: files
            .keys()
            .filter(|n| is_license_name(n))
            .cloned()
            .collect(),
        packages,
        files,
    }))
}

/// `models` added to `index`, refused unless every package's vectors accept one of them and
/// no package is published twice; `families` are the packages' model families, by
/// `(from, to)`.
pub fn with_models(
    mut index: ReleaseIndex,
    models: Vec<IndexModel>,
    families: &[((Option<u32>, u32), ModelIdentity)],
) -> Result<ReleaseIndex> {
    let mut seen = std::collections::BTreeSet::new();
    for package in models.iter().flat_map(|m| &m.packages) {
        if !seen.insert(&package.checksum) {
            return Err(bad(format!(
                "the model package {} is there twice",
                package.checksum
            )));
        }
    }
    for p in &index.packages {
        let Some((_, family)) = families.iter().find(|(key, _)| *key == (p.from, p.to)) else {
            continue;
        };
        let accepted = models.iter().any(|m| {
            m.family_id == family.family_id
                && m.tokenizer_checksum == family.tokenizer_checksum
                && m.packages
                    .iter()
                    .any(|q| family.query_packages.contains(&q.package()))
        });
        if !accepted {
            return Err(bad(format!(
                "the package reaching {} accepts none of the index's models (family {})",
                p.to, family.family_id
            )));
        }
    }
    index.models = models;
    Ok(index)
}

/// The index of every package directory under `root`, its files' URLs `base_url` followed by
/// `<directory>/<file>`, with the model directories beside them; pruned when asked, the
/// dropped packages returned second.
pub fn from_dir(
    root: &Path,
    base_url: &str,
    pruned: bool,
) -> Result<(ReleaseIndex, Vec<IndexPackage>)> {
    let mut packages = Vec::new();
    let mut models = Vec::new();
    let mut families = Vec::new();
    let mut dirs: Vec<PathBuf> = fs::read_dir(root)
        .map_err(|e| bad(format!("{}: {e}", root.display())))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let prefix = format!("{base_url}{}/", name(&dir));
        if let Some(p) = package(&dir, &prefix)? {
            if let Some((_, manifest)) = read_manifest(&dir)? {
                families.push(((p.from, p.to), manifest.identity.model));
            }
            packages.push(p);
        } else if let Some(m) = model(&dir, &prefix)? {
            models.push(m);
        }
    }
    let (kept, dropped) = if pruned {
        prune(packages)
    } else {
        (packages, Vec::new())
    };
    let index = index(kept)?;
    let index = if models.is_empty() {
        index
    } else {
        with_models(index, models, &families)?
    };
    Ok((index, dropped))
}

/// Writes `index` to `path` (through a temporary file beside it).
pub fn write(index: &ReleaseIndex, path: &Path) -> Result<()> {
    let json = serde_json::to_vec_pretty(index).map_err(bad)?;
    let partial = path.with_extension("json.partial");
    fs::write(&partial, json)
        .and_then(|()| fs::rename(&partial, path))
        .map_err(|e| bad(format!("{}: {e}", path.display())))
}
