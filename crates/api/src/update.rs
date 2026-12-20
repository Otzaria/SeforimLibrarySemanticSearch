//! Updates the engine fetches itself (S2a): read the server's release index, pick the
//! smallest download that reaches the latest library version, download each file into the
//! set's `incoming/` (resumable), check its SHA-256, and install it through the engine's
//! install path. A crash or a lost connection leaves the old generation in use. Unless the
//! host names its own, the query model the vectors need comes the same way, into
//! [`crate::model`], verified against the vectors' identity before they are installed.

use crate::catalog::{self, CatalogProfile};
use crate::engine::{explicit_model, install, InstallFiles, ModelSpec, LINE_TEXT_VERSION};
use crate::error::{Error, Result};
use crate::model::{self, Installed};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::keyed_set::{self, KeyedSet};
use otzaria_semantic_search::semantic::recipe::EmbeddingTextRecipe;
use otzaria_semantic_search::semantic::segment_set::{self, ReleaseManifest};
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const INDEX_FORMAT: &str = "otzaria-vectors-index";
pub const INDEX_FORMAT_VERSION: u32 = 2;

/// The release index the server publishes beside its packages ([`crate::release_index`]
/// writes it).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseIndex {
    pub format: String,
    pub format_version: u32,
    pub latest: u32,
    pub packages: Vec<IndexPackage>,
    /// The query models the packages' vectors accept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<IndexModel>,
}

/// A model directory as published: its files by name, and the packages among them, each a
/// graph of the family (`otzaria-onnx-package-v1` checksum, precision).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexModel {
    pub family_id: String,
    pub tokenizer_checksum: String,
    pub packages: Vec<IndexModelPackage>,
    pub files: BTreeMap<String, IndexFile>,
    /// The files holding the model's licence and notices.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub license: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexModelPackage {
    pub checksum: String,
    pub quantization: String,
    pub graph: String,
}

impl IndexModelPackage {
    pub fn package(&self) -> ModelPackage {
        ModelPackage {
            checksum: self.checksum.clone(),
            quantization: self.quantization.clone(),
        }
    }
}

/// One package: a base (`from` absent) or a delta from `from`, both reaching `to`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexPackage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<u32>,
    pub to: u32,
    /// The vectors' identity digest (the manifest's `identity_digest`): a delta applies only
    /// to a set of the same identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<String>,
    /// The release manifest; its SHA-256 is the published manifest digest.
    pub manifest: IndexFile,
    /// The IVF index: the vectors, by key.
    pub ivf_index: IndexFile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_rotation: Option<IndexFile>,
    /// The key file (a base) or the key delta from `from` (S2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<IndexFile>,
    /// The key extras (a base) or their delta from `from`: alias pairs and book hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_extras: Option<IndexFile>,
}

/// A file of a package as downloaded: at `url`, or the concatenation of `parts` in order
/// (a host's per-file size limit); `size` and `sha256` are of the whole download, before
/// `compression` (`zstd`) is undone. URLs are absolute or relative to the index.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexFile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub url: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<IndexPart>,
    pub size: u64,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexPart {
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

impl IndexPackage {
    fn files(&self) -> impl Iterator<Item = &IndexFile> {
        [
            Some(&self.manifest),
            Some(&self.ivf_index),
            self.ivf_rotation.as_ref(),
            self.keys.as_ref(),
            self.key_extras.as_ref(),
        ]
        .into_iter()
        .flatten()
    }

    pub fn bytes(&self) -> u64 {
        self.files().map(|f| f.size).sum()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpdateRequest {
    pub vectors_dir: PathBuf,
    /// A query model the host keeps itself; `None` (the default) has the engine download the
    /// model the vectors need into `vectors_dir`.
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default)]
    pub model_json: Option<String>,
    /// The model precision to install, `"int8"` (`None`) or `"fp32"`; int8 when the one asked
    /// is not published.
    #[serde(default)]
    pub precision: Option<String>,
    #[serde(default)]
    pub line_text_version: Option<u32>,
    /// The release index: `https://`, `http://` or `file://`.
    pub index_url: String,
    /// Otzaria's model catalogue ([`crate::catalog`]), which says which model is current;
    /// `None` keeps the installed vectors' model family.
    #[serde(default)]
    pub catalog_url: Option<String>,
}

impl UpdateRequest {
    /// Updates `vectors_dir` from the release index at `index_url`, the model included.
    pub fn new(vectors_dir: impl Into<PathBuf>, index_url: impl Into<String>) -> Self {
        Self {
            vectors_dir: vectors_dir.into(),
            model_path: None,
            model_json: None,
            precision: None,
            line_text_version: None,
            index_url: index_url.into(),
            catalog_url: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateState {
    #[default]
    Running,
    Done,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdatePhase {
    #[default]
    Index,
    Download,
    Install,
    Finished,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Progress {
    pub state: UpdateState,
    pub phase: UpdatePhase,
    pub current_version: Option<u32>,
    pub latest_version: Option<u32>,
    pub packages_total: usize,
    pub packages_done: usize,
    pub bytes_total: u64,
    pub bytes_done: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlannedPackage {
    pub from: Option<u32>,
    pub to: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateOutcome {
    pub updated: bool,
    pub from: Option<u32>,
    pub to: Option<u32>,
    pub packages: Vec<PlannedPackage>,
    pub downloaded_bytes: u64,
    /// The model the installed vectors are now used with; `None` when the host keeps its own.
    pub model: Option<ModelOutcome>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelOutcome {
    /// The catalogue profile's name for it, to show the user.
    pub label: Option<String>,
    pub family_id: String,
    pub quantization: String,
    pub checksum: String,
    /// Downloaded by this check: an open engine opens again to use it.
    pub downloaded: bool,
}

/// The longest chain of deltas taken instead of a base, and its largest share of the base's
/// bytes; as Otzaria's own updater (`kSemanticDeltaChainLimits`).
pub const MAX_DELTA_STEPS: usize = 8;
pub const MAX_DELTA_SHARE: (u64, u64) = (1, 2);

/// What to download from `current` to `latest`: the cheapest chain of deltas from `current`
/// when it is at most [`MAX_DELTA_STEPS`] long and [`MAX_DELTA_SHARE`] of the cheapest base
/// (with the deltas after it), else that base. Empty when already there; `None` when
/// unreachable.
pub fn plan(index: &ReleaseIndex, current: Option<u32>) -> Option<Vec<IndexPackage>> {
    if current.is_some_and(|v| v >= index.latest) {
        return Some(Vec::new());
    }
    let base = index
        .packages
        .iter()
        .enumerate()
        .filter(|(_, p)| p.from.is_none() && current.is_none_or(|v| p.to > v))
        .filter_map(|(i, p)| {
            let (cost, mut path) = delta_chain(index, p.to, usize::MAX)?;
            path.insert(0, i);
            Some((cost + p.bytes(), path))
        })
        .min_by_key(|(cost, _)| *cost);
    let deltas = current.and_then(|v| delta_chain(index, v, MAX_DELTA_STEPS));
    let (num, den) = MAX_DELTA_SHARE;
    let path = match (deltas, base) {
        (Some(d), Some(b)) if d.0 * den <= b.0 * num => d.1,
        (Some(d), None) => d.1,
        (_, Some(b)) => b.1,
        (None, None) => return None,
    };
    Some(path.iter().map(|&i| index.packages[i].clone()).collect())
}

/// [`plan`] for a set at `current`, of identity digest `identity`: only the packages of the
/// newest base's identity count, and a set of another identity starts again from that base.
pub fn plan_for_set(
    index: &ReleaseIndex,
    current: Option<(u32, &str)>,
) -> Option<Vec<IndexPackage>> {
    let target = index
        .packages
        .iter()
        .filter(|p| p.from.is_none())
        .max_by_key(|p| p.to)
        .and_then(|p| p.identity.as_deref());
    let Some(target) = target else {
        return plan(index, current.map(|(version, _)| version));
    };
    let packages: Vec<IndexPackage> = index
        .packages
        .iter()
        .filter(|p| p.identity.as_deref().is_none_or(|i| i == target))
        .cloned()
        .collect();
    let same = ReleaseIndex {
        latest: packages.iter().map(|p| p.to).max().unwrap_or(index.latest),
        packages,
        ..index.clone()
    };
    let current = current
        .filter(|(_, identity)| *identity == target)
        .map(|(version, _)| version);
    plan(&same, current)
}

/// The cheapest chain of at most `max_steps` deltas from `from` to `latest`: its bytes and
/// the packages' places in the index.
pub(crate) fn delta_chain(
    index: &ReleaseIndex,
    from: u32,
    max_steps: usize,
) -> Option<(u64, Vec<usize>)> {
    // Bellman-Ford by steps; tiny graphs.
    let mut best: BTreeMap<u32, (u64, Vec<usize>)> = BTreeMap::from([(from, (0, Vec::new()))]);
    for _ in 0..max_steps.min(index.packages.len()) {
        let mut next = best.clone();
        for (&at, (cost, path)) in &best {
            for (i, p) in index.packages.iter().enumerate() {
                if p.from != Some(at) || p.to <= at {
                    continue;
                }
                let total = cost + p.bytes();
                if next.get(&p.to).is_none_or(|(c, _)| total < *c) {
                    let mut path = path.clone();
                    path.push(i);
                    next.insert(p.to, (total, path));
                }
            }
        }
        if next == best {
            break;
        }
        best = next;
    }
    best.remove(&index.latest)
}

/// `url` resolved against the index's own URL (RFC 3986): absolute, or relative with `..`
/// stepping up, so a package may name a file of a sibling release (`../<tag>/<asset>`).
fn resolve_url(index_url: &str, url: &str) -> Result<String> {
    url::Url::parse(index_url)
        .and_then(|index| index.join(url))
        .map(String::from)
        .map_err(|e| upd(format!("{url} against {index_url}: {e}")))
}

/// The local path of a `file:` URL (a drive letter on Windows).
fn file_path(url: &str) -> Option<PathBuf> {
    let url = url::Url::parse(url).ok().filter(|u| u.scheme() == "file")?;
    Some(
        url.to_file_path()
            .unwrap_or_else(|()| PathBuf::from(url.path())),
    )
}

/// HTTP through rustls with the ring provider, installed once for the process.
fn http_get(url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    static PROVIDER: std::sync::Once = std::sync::Once::new();
    // ring, not aws-lc: no C build for every mobile target; it lacks only post-quantum key
    // exchange, which rustls marks with a deprecation.
    #[allow(deprecated)]
    PROVIDER.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
    ureq::get(url)
}

fn fetch_small(url: &str) -> Result<Vec<u8>> {
    if let Some(path) = file_path(url) {
        return fs::read(&path).map_err(|e| upd(format!("cannot read {}: {e}", path.display())));
    }
    let mut response = http_get(url)
        .call()
        .map_err(|e| upd(format!("GET {url}: {e}")))?;
    response
        .body_mut()
        .with_config()
        .limit(16 << 20)
        .read_to_vec()
        .map_err(|e| upd(format!("GET {url}: {e}")))
}

/// Appends `url`'s bytes from `part`'s current length on (HTTP range or a seek).
fn fetch_into(
    url: &str,
    part: &Path,
    on_bytes: &mut dyn FnMut(u64),
    cancel: &CancellationToken,
) -> Result<()> {
    let mut offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut reader: Box<dyn Read> = if let Some(path) = file_path(url) {
        let mut file =
            File::open(&path).map_err(|e| upd(format!("cannot open {}: {e}", path.display())))?;
        file.seek(SeekFrom::Start(offset)).map_err(upd)?;
        Box::new(file)
    } else {
        let mut request = http_get(url);
        if offset > 0 {
            request = request.header("Range", format!("bytes={offset}-"));
        }
        let response = request.call().map_err(|e| upd(format!("GET {url}: {e}")))?;
        if offset > 0 && response.status() != 206 {
            offset = 0; // the server sent the whole file
        }
        Box::new(response.into_body().into_reader())
    };
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(part)
        .map_err(|e| upd(format!("cannot write {}: {e}", part.display())))?;
    out.set_len(offset).map_err(upd)?;
    out.seek(SeekFrom::Start(offset)).map_err(upd)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| upd(format!("reading {url}: {e}")))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(upd)?;
        on_bytes(n as u64);
    }
    out.sync_all().map_err(upd)
}

fn upd(e: impl std::fmt::Display) -> Error {
    Error::Update(e.to_string())
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(upd)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(upd)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn checked_sha(sha256: &str, url: &str) -> Result<String> {
    let sha = sha256.to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(upd(format!("the index gives {url} a bad SHA-256")));
    }
    Ok(sha)
}

/// A verified copy of the file at `url` in `incoming`, downloaded or resumed as needed.
fn fetch_verified(
    index_url: &str,
    file: &IndexPart,
    incoming: &Path,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let sha = checked_sha(&file.sha256, &file.url)?;
    let done = incoming.join(format!("dl-{sha}"));
    let part = incoming.join(format!("dl-{sha}.part"));
    let add = |n: u64| {
        progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes_done += n
    };
    if done.exists() && sha256_of(&done)? == sha {
        add(file.size);
        return Ok(done);
    }
    add(fs::metadata(&part)
        .map(|m| m.len().min(file.size))
        .unwrap_or(0));
    let url = resolve_url(index_url, &file.url)?;
    fetch_into(&url, &part, &mut |n| add(n), cancel)?;
    let actual = sha256_of(&part)?;
    if actual != sha {
        let _ = fs::remove_file(&part);
        return Err(upd(format!(
            "{url}: SHA-256 is {actual}, the index says {sha}"
        )));
    }
    fs::rename(&part, &done).map_err(upd)?;
    Ok(done)
}

/// What `file` stands for in `incoming`: downloaded (each part on its own, resumable), joined,
/// checked against the whole file's SHA-256, and decompressed.
fn download(
    index_url: &str,
    file: &IndexFile,
    incoming: &Path,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let whole = IndexPart {
        url: file.url.clone(),
        size: file.size,
        sha256: file.sha256.clone(),
    };
    let zstd = match file.compression.as_deref() {
        None => false,
        Some("zstd") => true,
        Some(other) => {
            return Err(upd(format!(
                "{} is compressed with {other}, which this build does not read",
                file.url
            )))
        }
    };
    if file.parts.is_empty() && !zstd {
        return fetch_verified(index_url, &whole, incoming, progress, cancel);
    }
    let sha = checked_sha(&file.sha256, &file.url)?;
    let out = incoming.join(format!("dl-{sha}.out"));
    if out.exists() {
        progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes_done += file.size;
        return Ok(out);
    }
    let pieces = if file.parts.is_empty() {
        vec![fetch_verified(
            index_url, &whole, incoming, progress, cancel,
        )?]
    } else {
        file.parts
            .iter()
            .map(|part| fetch_verified(index_url, part, incoming, progress, cancel))
            .collect::<Result<Vec<_>>>()?
    };
    join(&pieces, &sha, zstd, &out, cancel)?;
    for piece in pieces {
        let _ = fs::remove_file(piece);
    }
    Ok(out)
}

/// Hashes what passes through it.
struct Hashing<R> {
    inner: R,
    hasher: Sha256,
}

impl<R: Read> Read for Hashing<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

/// `pieces` in order into `out`, decompressed when `zstd`; kept only when their SHA-256 is
/// `sha`.
fn join(
    pieces: &[PathBuf],
    sha: &str,
    zstd: bool,
    out: &Path,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut chained: Box<dyn Read> = Box::new(std::io::empty());
    for piece in pieces {
        chained = Box::new(chained.chain(File::open(piece).map_err(upd)?));
    }
    let mut source = Hashing {
        inner: chained,
        hasher: Sha256::new(),
    };
    let partial = out.with_extension("out.part");
    let mut sink = File::create(&partial).map_err(upd)?;
    let copy = |from: &mut dyn Read, to: &mut File| -> Result<()> {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let n = from
                .read(&mut buf)
                .map_err(|e| upd(format!("{}: {e}", out.display())))?;
            if n == 0 {
                return Ok(());
            }
            to.write_all(&buf[..n]).map_err(upd)?;
        }
    };
    let copied = if zstd {
        zstd::stream::read::Decoder::new(&mut source)
            .map_err(upd)
            .and_then(|mut decoder| {
                copy(&mut decoder, &mut sink)?;
                // Whatever follows the last frame still counts towards the digest.
                std::io::copy(&mut decoder.finish(), &mut std::io::sink()).map_err(upd)?;
                Ok(())
            })
    } else {
        copy(&mut source, &mut sink)
    };
    let actual: String = source
        .hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let checked = copied.and_then(|()| {
        if actual == sha {
            Ok(())
        } else {
            Err(upd(format!(
                "{} downloaded whole has SHA-256 {actual}, the index says {sha}",
                out.display()
            )))
        }
    });
    let kept = checked
        .and_then(|()| sink.sync_all().map_err(upd))
        .and_then(|()| fs::rename(&partial, out).map_err(upd));
    if kept.is_err() {
        let _ = fs::remove_file(&partial);
    }
    kept
}

/// A key file written for an install, and whether it was not there before.
struct Staged {
    path: PathBuf,
    new: bool,
}

/// Writes `keys/v<to>.olk` from a package's `keys` file: a base's key file as it is, checked
/// whole, or a delta's key delta applied to `keys/v<from>.olk`, the result checked against
/// the SHA-256 the delta names. The download itself was checked against the index.
fn stage_keys(vectors_dir: &Path, package: &IndexPackage, keys: &Path) -> Result<Staged> {
    let dir = crate::resolver::keys_dir(vectors_dir);
    fs::create_dir_all(&dir).map_err(|e| upd(format!("cannot create {}: {e}", dir.display())))?;
    let path = crate::resolver::key_file_path(vectors_dir, package.to);
    let new = !path.exists();
    let bad = |e: line_keys::Error| upd(format!("the package's key file: {e}"));
    match package.from {
        None => {
            let file = line_keys::KeyFile::open(keys).map_err(bad)?;
            file.verify().map_err(bad)?;
            if file.library_version() != package.to {
                return Err(upd(format!(
                    "the package's key file is for library {}, not {}",
                    file.library_version(),
                    package.to
                )));
            }
            drop(file);
            fs::rename(keys, &path)
                .or_else(|_| fs::copy(keys, &path).map(drop))
                .map_err(|e| upd(format!("cannot write {}: {e}", path.display())))?;
        }
        Some(from) => {
            let old = crate::resolver::key_file_path(vectors_dir, from);
            if !old.exists() {
                return Err(upd(format!(
                    "no key file for library {from} to apply the key delta to; install a base"
                )));
            }
            let applied = line_keys::delta::apply(&old, keys, &path).map_err(bad)?;
            if applied.library_version != package.to {
                let _ = fs::remove_file(&path);
                return Err(upd(format!(
                    "the package's key delta reaches library {}, not {}",
                    applied.library_version, package.to
                )));
            }
        }
    }
    Ok(Staged { path, new })
}

/// Writes `keys/v<to>.oka` from a package's key extras: a base's file as it is, checked, or
/// a delta applied to `keys/v<from>.oka`, the result checked against the SHA-256 it names.
fn stage_extras(vectors_dir: &Path, package: &IndexPackage, extras: &Path) -> Result<Staged> {
    let path = crate::resolver::extras_path(vectors_dir, package.to);
    let new = !path.exists();
    let bad = |e: line_keys::Error| upd(format!("the package's key extras: {e}"));
    let read = match package.from {
        None => line_keys::Extras::read(extras).map_err(bad)?,
        Some(from) => {
            let old = crate::resolver::extras_path(vectors_dir, from);
            let old = line_keys::Extras::read(&old).map_err(|e| {
                upd(format!(
                    "no key extras for library {from} to apply the delta to ({e}); install a base"
                ))
            })?;
            line_keys::extras::apply_delta(&old, extras).map_err(bad)?
        }
    };
    if read.library_version != package.to {
        return Err(upd(format!(
            "the package's key extras are for library {}, not {}",
            read.library_version, package.to
        )));
    }
    read.write(&path).map_err(bad)?;
    Ok(Staged { path, new })
}

/// Removes the key files and extras of every library version but `keep`.
fn prune_keys(vectors_dir: &Path, keep: &[Option<u32>]) {
    let keep: Vec<PathBuf> = keep
        .iter()
        .flatten()
        .flat_map(|&v| {
            [
                crate::resolver::key_file_path(vectors_dir, v),
                crate::resolver::extras_path(vectors_dir, v),
            ]
        })
        .collect();
    let Ok(entries) = fs::read_dir(crate::resolver::keys_dir(vectors_dir)) else {
        return;
    };
    for entry in entries.flatten() {
        if !keep.contains(&entry.path()) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The release index at `url`.
fn read_index(url: &str) -> Result<ReleaseIndex> {
    let index: ReleaseIndex = serde_json::from_slice(&fetch_small(url)?).map_err(|e| {
        upd(format!(
            "the release index is not one this build reads: {e}"
        ))
    })?;
    if index.format != INDEX_FORMAT || index.format_version != INDEX_FORMAT_VERSION {
        return Err(upd(format!(
            "the release index is {} version {}; this build reads {INDEX_FORMAT} version {INDEX_FORMAT_VERSION}",
            index.format, index.format_version
        )));
    }
    Ok(index)
}

fn read_manifest(path: &Path) -> Result<ReleaseManifest> {
    let text = fs::read_to_string(path)
        .map_err(|e| upd(format!("cannot read {}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| upd(format!("{} is not a release manifest: {e}", path.display())))
}

/// The model of `family` to use, downloaded and installed when no installed one will do:
/// the precision asked (int8 by default) when installed or published, else int8 or any
/// other the family accepts. The second value says whether it was downloaded.
fn ensure_model(
    request: &UpdateRequest,
    index_url: &str,
    models: &[IndexModel],
    family: &ModelIdentity,
    incoming: &Path,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<(Installed, bool)> {
    let installed = model::installed(&request.vectors_dir);
    let want = request
        .precision
        .as_deref()
        .unwrap_or(model::DEFAULT_PRECISION);
    if let Some(found) = model::choose(&installed, family, Some(want)) {
        return Ok((found.clone(), false));
    }
    let published: Vec<(&IndexModel, &IndexModelPackage)> = models
        .iter()
        .filter(|m| {
            m.family_id == family.family_id && m.tokenizer_checksum == family.tokenizer_checksum
        })
        .flat_map(|m| m.packages.iter().map(move |p| (m, p)))
        .filter(|(_, p)| family.query_packages.contains(&p.package()))
        .collect();
    let of = |precision: &str| {
        published
            .iter()
            .find(|(_, p)| p.quantization == precision)
            .copied()
    };
    let pick = match of(want) {
        Some(pick) => Some(pick),
        None => {
            if let Some(found) = model::choose(&installed, family, None) {
                return Ok((found.clone(), false));
            }
            of(model::DEFAULT_PRECISION).or_else(|| published.first().copied())
        }
    };
    let (entry, package) = pick.ok_or_else(|| {
        upd(format!(
            "the release index publishes no model the vectors accept (family {}), and none is \
             installed",
            family.family_id
        ))
    })?;
    if !model::safe_name(&package.graph) || !entry.files.contains_key(&package.graph) {
        return Err(upd(format!(
            "the release index names the graph {:?}, which is not one of the model's files",
            package.graph
        )));
    }
    if let Some(name) = entry.files.keys().find(|name| !model::safe_name(name)) {
        return Err(upd(format!(
            "the release index names a model file {name:?}"
        )));
    }
    // The other precisions' graphs stay behind, but for a family whose passages need their
    // own FP32 graph beside the query's.
    let separate_passage = family.query_max_tokens.is_some()
        && EmbeddingTextRecipe::from_version(family.embedding_text_version).ok()
            != Some(EmbeddingTextRecipe::PardesLineOrNeighbourContext);
    let others: Vec<&str> = entry
        .packages
        .iter()
        .filter(|p| p.checksum != package.checksum)
        .filter(|p| !(separate_passage && p.quantization == "fp32"))
        .map(|p| p.graph.as_str())
        .collect();
    let files: Vec<(&String, &IndexFile)> = entry
        .files
        .iter()
        .filter(|(name, _)| !others.contains(&name.as_str()))
        .collect();
    progress
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bytes_total += files.iter().map(|(_, f)| f.size).sum::<u64>();
    let staging = model::staging(&request.vectors_dir, &package.checksum)?;
    for (name, file) in files {
        let path = download(index_url, file, incoming, progress, cancel)?;
        fs::rename(&path, staging.join(name)).map_err(upd)?;
    }
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let license: Vec<String> = entry
        .license
        .iter()
        .filter(|name| entry.files.contains_key(*name))
        .cloned()
        .collect();
    let installed = model::install(
        &request.vectors_dir,
        &staging,
        family,
        &package.package(),
        &package.graph,
        &license,
    )?;
    Ok((installed, true))
}

/// One whole check: index, plan, model, downloads, installs. Progress and cancel are shared
/// with the caller.
pub fn check_for_updates(
    request: &UpdateRequest,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<UpdateOutcome> {
    let set =
        |f: &dyn Fn(&mut Progress)| f(&mut progress.lock().unwrap_or_else(|e| e.into_inner()));
    set(&|p| p.phase = UpdatePhase::Index);
    let set_info = keyed_set::info(&request.vectors_dir)?;
    let current = set_info.as_ref().map(|info| info.library_version);
    let installed_family = set_info
        .as_ref()
        .map(|info| info.identity.model.family_id.as_str());
    let profile: Option<CatalogProfile> = match &request.catalog_url {
        Some(url) => Some(
            catalog::load(&request.vectors_dir, url, fetch_small)?
                .current(installed_family)
                .cloned()
                .ok_or_else(|| upd("the model catalogue names no current model"))?,
        ),
        None => None,
    };
    let index_url = request.index_url.as_str();
    let index = read_index(index_url)?;
    let installed = set_info
        .as_ref()
        .map(|info| (info.library_version, info.identity_digest.as_str()));
    let packages = plan_for_set(&index, installed).ok_or_else(|| {
        upd(format!(
            "no package in the index leads from {current:?} to library version {}",
            index.latest
        ))
    })?;
    set(&|p| {
        p.current_version = current;
        p.latest_version = Some(index.latest);
        p.packages_total = packages.len();
        p.bytes_total = packages.iter().map(IndexPackage::bytes).sum();
    });
    let incoming = segment_set::incoming_dir(&request.vectors_dir);
    fs::create_dir_all(&incoming)
        .map_err(|e| upd(format!("cannot create {}: {e}", incoming.display())))?;
    let (spec, model) = match &request.model_path {
        Some(_) if packages.is_empty() => (None, None),
        Some(path) => (
            Some(explicit_model(path, request.model_json.as_deref())?),
            None,
        ),
        None => {
            // The model is held to the identity of the vectors it will serve: the first
            // package's manifest (every package of a plan shares it), or the installed set's.
            let family = match packages.first() {
                Some(first) => {
                    let quiet = Mutex::default();
                    let manifest = download(index_url, &first.manifest, &incoming, &quiet, cancel)?;
                    read_manifest(&manifest)?.identity.model
                }
                None => set_info
                    .as_ref()
                    .map(|info| info.identity.model.clone())
                    .ok_or_else(|| upd("nothing is installed and nothing is planned"))?,
            };
            if let Some(profile) = &profile {
                let current = &profile.identity;
                let int8 = current
                    .query_packages
                    .iter()
                    .find(|p| p.quantization == "int8");
                if family.family_id != current.family_id
                    || family.tokenizer_checksum != current.tokenizer_checksum
                    || int8.is_none_or(|p| !family.query_packages.contains(p))
                {
                    return Err(upd(format!(
                        "the release index offers vectors of model family {}, and the \
                         catalogue's current model is {} ({})",
                        family.family_id, current.family_id, profile.id
                    )));
                }
            }
            set(&|p| p.phase = UpdatePhase::Download);
            let models: Vec<IndexModel> = profile
                .iter()
                .map(CatalogProfile::model)
                .chain(index.models.iter().cloned())
                .collect();
            let (installed, downloaded) = ensure_model(
                request, index_url, &models, &family, &incoming, progress, cancel,
            )?;
            let outcome = ModelOutcome {
                label: profile.as_ref().map(|p| p.label.clone()),
                family_id: family.family_id.clone(),
                quantization: installed.record.quantization.clone(),
                checksum: installed.record.checksum.clone(),
                downloaded,
            };
            let spec = ModelSpec {
                graph: installed.graph(),
                package: installed.package(),
                family,
            };
            (Some(spec), Some(outcome))
        }
    };
    let mut version = current;
    for package in &packages {
        let spec = spec.as_ref().expect("a model for every planned package");
        set(&|p| p.phase = UpdatePhase::Download);
        let mut get = |file: &IndexFile| download(index_url, file, &incoming, progress, cancel);
        let manifest = get(&package.manifest)?;
        let ivf_index = get(&package.ivf_index)?;
        let ivf_rotation = package.ivf_rotation.as_ref().map(&mut get).transpose()?;
        let keys = package.keys.as_ref().map(&mut get).transpose()?;
        let extras = package.key_extras.as_ref().map(&mut get).transpose()?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        set(&|p| p.phase = UpdatePhase::Install);
        // The key file of the version the package reaches, written before the install flips
        // `CURRENT`, and taken back if the install fails.
        let mut staged = Vec::new();
        let written = (|| {
            if let Some(keys) = keys.as_deref() {
                staged.push(stage_keys(&request.vectors_dir, package, keys)?);
            }
            if let Some(extras) = extras.as_deref() {
                staged.push(stage_extras(&request.vectors_dir, package, extras)?);
            }
            install(&InstallFiles {
                vectors_dir: &request.vectors_dir,
                model: spec,
                line_text_version: request.line_text_version.unwrap_or(LINE_TEXT_VERSION),
                manifest: &manifest,
                published_sha256: Some(package.manifest.sha256.to_ascii_lowercase()),
                ivf_index: &ivf_index,
                ivf_rotation: ivf_rotation.as_deref(),
            })
        })();
        let report = match written {
            Ok(report) => report,
            Err(error) => {
                for Staged { path, new } in &staged {
                    if *new {
                        let _ = fs::remove_file(path);
                    }
                }
                return Err(error);
            }
        };
        if !staged.is_empty() {
            prune_keys(&request.vectors_dir, &[Some(package.to), version]);
        }
        // The new generation's key directory, built now rather than at the next open.
        if let Ok(set) = KeyedSet::open_without_recovery(&request.vectors_dir) {
            if let Err(error) = line_keys::DirectorySource::new().directory(&set) {
                log::warn!("The key directory is built at the next open: {}", error.0);
            }
        }
        // The install took the IVF files; the rest is ours to remove.
        for leftover in [Some(manifest), Some(ivf_index), ivf_rotation, keys, extras]
            .into_iter()
            .flatten()
        {
            let _ = fs::remove_file(leftover);
        }
        version = Some(report.library_version);
        set(&|p| {
            p.packages_done += 1;
            p.current_version = version;
        });
    }
    // Only now that the vectors use it are other models removed.
    if let Some(model) = &model {
        model::prune(&request.vectors_dir, &[model.checksum.as_str()]);
    }
    Ok(UpdateOutcome {
        updated: !packages.is_empty(),
        from: current,
        to: version,
        downloaded_bytes: progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes_done,
        packages: packages
            .iter()
            .map(|p| PlannedPackage {
                from: p.from,
                to: p.to,
                bytes: p.bytes(),
            })
            .collect(),
        model,
    })
}

/// A check running on its own thread: poll [`Self::progress`], [`Self::cancel`], then
/// [`Self::wait`]. Dropping it cancels and waits.
pub struct Update {
    progress: Arc<Mutex<Progress>>,
    cancel: CancellationToken,
    thread: Mutex<Option<std::thread::JoinHandle<Result<UpdateOutcome>>>>,
}

impl Update {
    pub fn start(request: UpdateRequest) -> Self {
        let progress = Arc::new(Mutex::new(Progress::default()));
        let cancel = CancellationToken::new();
        let thread = {
            let (progress, cancel) = (progress.clone(), cancel.clone());
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    check_for_updates(&request, &progress, &cancel)
                }))
                .unwrap_or_else(|_| Err(upd("internal panic in the updater")));
                let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                p.phase = UpdatePhase::Finished;
                match &result {
                    Ok(_) => p.state = UpdateState::Done,
                    Err(_) if cancel.is_cancelled() => p.state = UpdateState::Cancelled,
                    Err(e) => {
                        p.state = UpdateState::Failed;
                        p.error = Some(e.to_string());
                    }
                }
                result
            })
        };
        Self {
            progress,
            cancel,
            thread: Mutex::new(Some(thread)),
        }
    }

    pub fn progress(&self) -> Progress {
        self.progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Blocks until the check ends; its outcome, once.
    pub fn wait(&self) -> Result<UpdateOutcome> {
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| Error::Invalid("this update was already waited for".into()))?;
        thread
            .join()
            .unwrap_or_else(|_| Err(upd("the updater thread panicked")))
    }
}

impl Drop for Update {
    fn drop(&mut self) {
        self.cancel();
        let _ = self.wait();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn urls_resolve_against_the_index() {
        let index = "https://github.com/o/r/releases/download/vectors-index/index.json";
        let resolve = |url| super::resolve_url(index, url).unwrap();
        assert_eq!(
            resolve("../v44/a.oxv.zst"),
            "https://github.com/o/r/releases/download/v44/a.oxv.zst"
        );
        assert_eq!(
            resolve("a.json"),
            "https://github.com/o/r/releases/download/vectors-index/a.json"
        );
        assert_eq!(resolve("https://x/y"), "https://x/y");
        assert_eq!(resolve("../../../../../../a"), "https://github.com/a");

        // A mirror folder: the index's own path, a drive letter and spaces included.
        let root = std::env::temp_dir().join("a mirror");
        let index = url::Url::from_file_path(root.join("idx").join("index.json")).unwrap();
        let file = super::resolve_url(index.as_str(), "../v44/a").unwrap();
        assert_eq!(super::file_path(&file).unwrap(), root.join("v44").join("a"));
        assert_eq!(super::file_path("https://x/y"), None);
    }

    /// A TLS handshake starts (and fails on a closed connection) instead of panicking for want
    /// of a crypto provider.
    #[test]
    fn https_has_a_provider() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || drop(listener.accept()));
        let error = super::fetch_small(&format!("https://{address}/index.json")).unwrap_err();
        assert!(error.to_string().starts_with("GET https://"), "{error}");
    }
}
