//! Updates the engine fetches itself (S2a): read the server's release index, pick the
//! smallest download that reaches the latest library version, download each file into the
//! set's `incoming/` (resumable), check its SHA-256, and install it through the engine's
//! install path. A crash or a lost connection leaves the old generation in use.

use crate::engine::{install, InstallFiles, LINE_TEXT_VERSION};
use crate::error::{Error, Result};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::segment_set;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const INDEX_FORMAT: &str = "otzaria-vectors-index";
pub const INDEX_FORMAT_VERSION: u32 = 1;

/// The release index the server publishes beside its packages ([`crate::release_index`]
/// writes it).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseIndex {
    pub format: String,
    pub format_version: u32,
    pub latest: u32,
    pub packages: Vec<IndexPackage>,
}

/// One package: a base (`from` absent) or a delta from `from`, both reaching `to`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexPackage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<u32>,
    pub to: u32,
    /// The release manifest; its SHA-256 is the published manifest digest.
    pub manifest: IndexFile,
    pub segment: IndexFile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_index: Option<IndexFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_rotation: Option<IndexFile>,
    /// The key file (a base) or the key delta from `from` (S2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<IndexFile>,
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
            Some(&self.segment),
            self.ivf_index.as_ref(),
            self.ivf_rotation.as_ref(),
            self.keys.as_ref(),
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
    pub model_path: PathBuf,
    #[serde(default)]
    pub model_json: Option<String>,
    #[serde(default)]
    pub line_text_version: Option<u32>,
    /// `https://`, `http://` or `file://`.
    pub index_url: String,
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

/// Removes the key files of every library version but `keep`.
fn prune_keys(vectors_dir: &Path, keep: &[Option<u32>]) {
    let keep: Vec<PathBuf> = keep
        .iter()
        .flatten()
        .map(|&v| crate::resolver::key_file_path(vectors_dir, v))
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

/// One whole check: index, plan, downloads, installs. Progress and cancel are shared with
/// the caller.
pub fn check_for_updates(
    request: &UpdateRequest,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<UpdateOutcome> {
    let set =
        |f: &dyn Fn(&mut Progress)| f(&mut progress.lock().unwrap_or_else(|e| e.into_inner()));
    set(&|p| p.phase = UpdatePhase::Index);
    let current = segment_set::info(&request.vectors_dir)?.map(|info| info.library_version);
    let index: ReleaseIndex =
        serde_json::from_slice(&fetch_small(&request.index_url)?).map_err(|e| {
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
    let packages = plan(&index, current).ok_or_else(|| {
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
    let mut version = current;
    for package in &packages {
        set(&|p| p.phase = UpdatePhase::Download);
        let mut get =
            |file: &IndexFile| download(&request.index_url, file, &incoming, progress, cancel);
        let manifest = get(&package.manifest)?;
        let segment = get(&package.segment)?;
        let ivf_index = package.ivf_index.as_ref().map(&mut get).transpose()?;
        let ivf_rotation = package.ivf_rotation.as_ref().map(&mut get).transpose()?;
        let keys = package.keys.as_ref().map(&mut get).transpose()?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        set(&|p| p.phase = UpdatePhase::Install);
        // The key file of the version the package reaches, written before the install flips
        // `CURRENT`, and taken back if the install fails.
        let staged = keys
            .as_deref()
            .map(|keys| stage_keys(&request.vectors_dir, package, keys))
            .transpose()?;
        let installed = install(&InstallFiles {
            vectors_dir: &request.vectors_dir,
            model_path: &request.model_path,
            model_json: request.model_json.as_deref(),
            line_text_version: request.line_text_version.unwrap_or(LINE_TEXT_VERSION),
            manifest: &manifest,
            segment: &segment,
            published_sha256: Some(package.manifest.sha256.to_ascii_lowercase()),
            ivf_index: ivf_index.as_deref(),
            ivf_rotation: ivf_rotation.as_deref(),
        });
        let report = match installed {
            Ok(report) => report,
            Err(error) => {
                if let Some(Staged { path, new: true }) = &staged {
                    let _ = fs::remove_file(path);
                }
                return Err(error);
            }
        };
        if staged.is_some() {
            prune_keys(&request.vectors_dir, &[Some(package.to), version]);
        }
        // The install took the segment (and the IVF files); the rest is ours to remove.
        for leftover in [Some(manifest), ivf_index, ivf_rotation, keys]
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
