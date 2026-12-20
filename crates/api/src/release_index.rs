//! The server's side of [`crate::update`]: the release index written from the package
//! directories, beside the reader so the two cannot drift. `tools/release-index` runs it.
//!
//! A package directory is what the release build left: one release manifest (`release.json`
//! or `<stem>.manifest.json`); the segment, as the files the manifest lists (compressed,
//! perhaps split) or else `segment.oxv`; the IVF files the manifest names (`*.ivf.faiss`,
//! `*.ivf.rot`); and the key file (a base) or key delta (a delta) `key-delta pack` put there.
//! Every file is hashed (streamed) and checked against the manifest.

use crate::error::{Error, Result};
use crate::update::{
    delta_chain, IndexFile, IndexPackage, IndexPart, ReleaseIndex, INDEX_FORMAT,
    INDEX_FORMAT_VERSION,
};
use otzaria_semantic_search::distribution::package::PackageKind;
use otzaria_semantic_search::semantic::segment_set::{ReleaseManifest, ReleaseSegment};
use sha2::{Digest, Sha256};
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

/// The segment as published: the files the manifest lists, in order, or `segment.oxv`.
fn segment(dir: &Path, prefix: &str, manifest: &ReleaseManifest) -> Result<IndexFile> {
    if manifest.files.is_empty() {
        return checked(
            &dir.join("segment.oxv"),
            format!("{prefix}segment.oxv"),
            &manifest.segment,
        );
    }
    let compression = &manifest.files[0].compression;
    let mut whole = Sha256::new();
    let mut parts = Vec::new();
    for listed in &manifest.files {
        if listed.compression != *compression {
            return Err(bad(format!(
                "{}: the manifest lists files compressed differently",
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

/// The package in `dir`, its files' URLs `prefix` followed by their names; `None` when `dir`
/// holds no release manifest.
pub fn package(dir: &Path, prefix: &str) -> Result<Option<IndexPackage>> {
    let Some(manifest_path) = manifest_path(dir)? else {
        return Ok(None);
    };
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| bad(format!("{}: {e}", manifest_path.display())))?;
    let manifest: ReleaseManifest = serde_json::from_str(&text).map_err(|e| {
        bad(format!(
            "{} is not a release manifest: {e}",
            manifest_path.display()
        ))
    })?;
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
    let ivf = manifest.ivf.as_ref();
    Ok(Some(IndexPackage {
        from,
        to,
        manifest: index_file(&manifest_path, format!("{prefix}{}", name(&manifest_path)))?,
        segment: segment(dir, prefix, &manifest)?,
        ivf_index: sidecar(dir, prefix, ".ivf.faiss", ivf.map(|i| &i.index))?,
        ivf_rotation: sidecar(
            dir,
            prefix,
            ".ivf.rot",
            ivf.and_then(|i| i.rotation.as_ref()),
        )?,
        keys: keys
            .map(|path| index_file(path, format!("{prefix}{}", name(path))))
            .transpose()?,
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

/// The index of every package directory under `root`, its files' URLs `base_url` followed by
/// `<directory>/<file>`; pruned when asked, the dropped packages returned second.
pub fn from_dir(
    root: &Path,
    base_url: &str,
    pruned: bool,
) -> Result<(ReleaseIndex, Vec<IndexPackage>)> {
    let mut packages = Vec::new();
    let mut dirs: Vec<PathBuf> = fs::read_dir(root)
        .map_err(|e| bad(format!("{}: {e}", root.display())))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        if let Some(p) = package(&dir, &format!("{base_url}{}/", name(&dir)))? {
            packages.push(p);
        }
    }
    let (kept, dropped) = if pruned {
        prune(packages)
    } else {
        (packages, Vec::new())
    };
    Ok((index(kept)?, dropped))
}

/// Writes `index` to `path` (through a temporary file beside it).
pub fn write(index: &ReleaseIndex, path: &Path) -> Result<()> {
    let json = serde_json::to_vec_pretty(index).map_err(bad)?;
    let partial = path.with_extension("json.partial");
    fs::write(&partial, json)
        .and_then(|()| fs::rename(&partial, path))
        .map_err(|e| bad(format!("{}: {e}", path.display())))
}
