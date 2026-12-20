//! Updates the engine fetches itself (S2a): read the server's release index, pick the
//! smallest download that reaches the latest library version, download each file into the
//! set's `incoming/` (resumable), check its SHA-256, and install it through the engine's
//! install path. A crash or a lost connection leaves the old generation in use.

use crate::engine::{install, InstallRequest};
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

/// The release index the server publishes beside its packages.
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
    #[serde(default)]
    pub from: Option<u32>,
    pub to: u32,
    /// `release.json`; its SHA-256 is the published manifest digest.
    pub manifest: IndexFile,
    pub segment: IndexFile,
    #[serde(default)]
    pub ivf_index: Option<IndexFile>,
    #[serde(default)]
    pub ivf_rotation: Option<IndexFile>,
}

/// A file of a package; `url` absolute or relative to the index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexFile {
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

#[derive(Debug, Clone, Default, Serialize)]
pub struct Progress {
    /// `running`, `done`, `failed` or `cancelled`.
    pub state: &'static str,
    /// `index`, `download`, `install` or `finished`.
    pub phase: &'static str,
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

/// The cheapest packages (by bytes) from `current` to `latest`: a base from anywhere, a delta
/// only from its own `from`. Empty when already there; `None` when unreachable.
pub fn plan(index: &ReleaseIndex, current: Option<u32>) -> Option<Vec<IndexPackage>> {
    if current.is_some_and(|v| v >= index.latest) {
        return Some(Vec::new());
    }
    // Dijkstra over library versions; tiny graphs.
    let mut best: BTreeMap<Option<u32>, (u64, Vec<usize>)> = BTreeMap::new();
    best.insert(current, (0, Vec::new()));
    let mut done: Vec<Option<u32>> = Vec::new();
    loop {
        let (&state, (cost, path)) = best
            .iter()
            .filter(|(s, _)| !done.contains(s))
            .min_by_key(|(_, (cost, _))| *cost)
            .map(|(s, v)| (s, v.clone()))?;
        if state == Some(index.latest) {
            return Some(path.iter().map(|&i| index.packages[i].clone()).collect());
        }
        done.push(state);
        for (i, package) in index.packages.iter().enumerate() {
            let applies = match package.from {
                None => true,
                Some(from) => state == Some(from),
            };
            if !applies || state.is_some_and(|s| package.to <= s) {
                continue;
            }
            let next = Some(package.to);
            let total = cost + package.bytes();
            if best.get(&next).is_none_or(|(c, _)| total < *c) {
                let mut p = path.clone();
                p.push(i);
                best.insert(next, (total, p));
            }
        }
    }
}

fn resolve_url(index_url: &str, url: &str) -> String {
    if url.contains("://") {
        return url.to_string();
    }
    match index_url.rfind('/') {
        Some(at) => format!("{}/{}", &index_url[..at], url.trim_start_matches('/')),
        None => url.to_string(),
    }
}

fn file_path(url: &str) -> Option<PathBuf> {
    url.strip_prefix("file://").map(PathBuf::from)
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

fn fetch_small(url: &str) -> Result<Vec<u8>, String> {
    if let Some(path) = file_path(url) {
        return fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()));
    }
    let mut response = http_get(url)
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?;
    response
        .body_mut()
        .with_config()
        .limit(16 << 20)
        .read_to_vec()
        .map_err(|e| format!("GET {url}: {e}"))
}

/// Appends `url`'s bytes from `part`'s current length on (HTTP range or a seek).
fn fetch_into(
    url: &str,
    part: &Path,
    on_bytes: &mut dyn FnMut(u64),
    cancel: &CancellationToken,
) -> Result<(), String> {
    let mut offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut reader: Box<dyn Read> = if let Some(path) = file_path(url) {
        let mut file =
            File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        Box::new(file)
    } else {
        let mut request = http_get(url);
        if offset > 0 {
            request = request.header("Range", format!("bytes={offset}-"));
        }
        let response = request.call().map_err(|e| format!("GET {url}: {e}"))?;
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
        .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    out.set_len(offset).map_err(|e| e.to_string())?;
    out.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("reading {url}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        on_bytes(n as u64);
    }
    out.sync_all().map_err(|e| e.to_string())
}

fn sha256_of(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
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

/// A verified copy of `file` in `incoming`, downloaded or resumed as needed.
fn download(
    index_url: &str,
    file: &IndexFile,
    incoming: &Path,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<PathBuf, String> {
    let sha = file.sha256.to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("the index gives {} a bad SHA-256", file.url));
    }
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
    let url = resolve_url(index_url, &file.url);
    fetch_into(&url, &part, &mut |n| add(n), cancel)?;
    let actual = sha256_of(&part)?;
    if actual != sha {
        let _ = fs::remove_file(&part);
        return Err(format!("{url}: SHA-256 is {actual}, the index says {sha}"));
    }
    fs::rename(&part, &done).map_err(|e| e.to_string())?;
    Ok(done)
}

/// One whole check: index, plan, downloads, installs. Progress and cancel are shared with
/// the caller.
pub fn check_for_updates(
    request: &UpdateRequest,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<UpdateOutcome, String> {
    let set =
        |f: &dyn Fn(&mut Progress)| f(&mut progress.lock().unwrap_or_else(|e| e.into_inner()));
    set(&|p| p.phase = "index");
    let current = segment_set::info(&request.vectors_dir)
        .map_err(|e| e.to_string())?
        .map(|info| info.library_version);
    let index: ReleaseIndex = serde_json::from_slice(&fetch_small(&request.index_url)?)
        .map_err(|e| format!("the release index is not one this build reads: {e}"))?;
    if index.format != INDEX_FORMAT || index.format_version != INDEX_FORMAT_VERSION {
        return Err(format!(
            "the release index is {} version {}; this build reads {INDEX_FORMAT} version {INDEX_FORMAT_VERSION}",
            index.format, index.format_version
        ));
    }
    let packages = plan(&index, current).ok_or_else(|| {
        format!(
            "no package in the index leads from {current:?} to library version {}",
            index.latest
        )
    })?;
    set(&|p| {
        p.current_version = current;
        p.latest_version = Some(index.latest);
        p.packages_total = packages.len();
        p.bytes_total = packages.iter().map(IndexPackage::bytes).sum();
    });
    let incoming = segment_set::incoming_dir(&request.vectors_dir);
    fs::create_dir_all(&incoming)
        .map_err(|e| format!("cannot create {}: {e}", incoming.display()))?;
    let mut version = current;
    for package in &packages {
        set(&|p| p.phase = "download");
        let mut get =
            |file: &IndexFile| download(&request.index_url, file, &incoming, progress, cancel);
        let manifest = get(&package.manifest)?;
        let segment = get(&package.segment)?;
        let ivf_index = package.ivf_index.as_ref().map(&mut get).transpose()?;
        let ivf_rotation = package.ivf_rotation.as_ref().map(&mut get).transpose()?;
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        set(&|p| p.phase = "install");
        let report = install(InstallRequest {
            vectors_dir: request.vectors_dir.clone(),
            model_path: request.model_path.clone(),
            model_json: request.model_json.clone(),
            line_text_version: request
                .line_text_version
                .unwrap_or(crate::engine::LINE_TEXT_VERSION),
            package_dir: None,
            segment: Some(segment),
            manifest: Some(manifest.clone()),
            published_sha256: Some(package.manifest.sha256.to_ascii_lowercase()),
            ivf_index: ivf_index.clone(),
            ivf_rotation: ivf_rotation.clone(),
        })?;
        // The install took the segment (and the IVF files); the rest is ours to remove.
        for leftover in [Some(manifest), ivf_index, ivf_rotation]
            .into_iter()
            .flatten()
        {
            let _ = fs::remove_file(leftover);
        }
        version = report["library_version"].as_u64().map(|v| v as u32);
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

/// A check running on its own thread, as the ABI hands it out.
pub struct Update {
    progress: Arc<Mutex<Progress>>,
    cancel: CancellationToken,
    thread: Mutex<Option<std::thread::JoinHandle<Result<UpdateOutcome, String>>>>,
}

impl Update {
    pub fn start(request: UpdateRequest) -> Self {
        let progress = Arc::new(Mutex::new(Progress {
            state: "running",
            phase: "index",
            ..Default::default()
        }));
        let cancel = CancellationToken::new();
        let thread = {
            let (progress, cancel) = (progress.clone(), cancel.clone());
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    check_for_updates(&request, &progress, &cancel)
                }))
                .unwrap_or_else(|_| Err("internal panic in the updater".into()));
                let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                p.phase = "finished";
                match &result {
                    Ok(_) => p.state = "done",
                    Err(_) if cancel.is_cancelled() => p.state = "cancelled",
                    Err(e) => {
                        p.state = "failed";
                        p.error = Some(e.clone());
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
    pub fn wait(&self) -> Result<UpdateOutcome, String> {
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or("this update was already waited for")?;
        thread
            .join()
            .unwrap_or_else(|_| Err("the updater thread panicked".into()))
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
    /// A TLS handshake starts (and fails on a closed connection) instead of panicking for want
    /// of a crypto provider.
    #[test]
    fn https_has_a_provider() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || drop(listener.accept()));
        let error = super::fetch_small(&format!("https://{address}/index.json")).unwrap_err();
        assert!(error.starts_with("GET https://"), "{error}");
    }
}
