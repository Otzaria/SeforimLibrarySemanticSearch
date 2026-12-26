//! Updates the engine fetches itself (S2a), in the order Otzaria's `_runJob` takes them: the
//! model catalogue refreshed ([`crate::catalog`]), the release of the host's library version
//! of the recommended profile's family located ([`crate::locator`]), a chain of deltas from
//! the installed version taken instead when it is cheap enough, the profile's model
//! downloaded, then each release (its IVF index, key file and key extras, or their deltas)
//! downloaded into the set's `incoming/` (resumable, every file checked by SHA-256) and
//! installed through the engine's install path. A delta that carries a retrain has it
//! installed right after it, in the same step. A delta that fails is replaced by the base
//! (`_installRelease`, `_isBrokenDelta`). A crash or a lost connection leaves the old
//! generation in use.

use crate::catalog::{self, CatalogFile, CatalogProfile};
use crate::engine::{install, InstallFiles, ModelSpec, LINE_TEXT_VERSION};
use crate::error::{Error, Result};
use crate::http::{status_error, upd, HttpClient, HttpRequest, HttpsClient};
use crate::locator::{
    Candidate, Failure, Locator, VectorsFamily, VectorsFile, VectorsRelease,
    DELTA_CHAIN_MAX_BASE_SIZE_RATIO,
};
use crate::model::{self, Installed};
use crate::release_assets::{self, Extras, Retrain};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::errors::{SemanticSearchError, VectorStoreError};
use otzaria_semantic_search::file_lock::FileLock;
use otzaria_semantic_search::semantic::keyed_set::{
    self, KeyedSet, RetrainFiles, RetrainManifest, RETRAIN_FORMAT, RETRAIN_FORMAT_VERSION,
};
use otzaria_semantic_search::semantic::official_index::readable_store_for;
use otzaria_semantic_search::semantic::segment_set::{self, ReleaseManifest, SetInfo};
use otzaria_semantic_search::semantic::versioning::{
    IndexVersion, ModelIdentity, ModelPackage, TextIdentity,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

/// `PatchDownloader.defaultNetworkRetryDelays`: the waits before each new try of a download the
/// network cut off; from the first again once a try brought it further.
pub const NETWORK_RETRY_DELAYS: [Duration; 3] = [
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(15),
];
/// The app's `_busyRetryDelay`: when another install, or another app's check, holds the set,
/// the check runs again after this.
pub const BUSY_RETRY_DELAY: Duration = Duration::from_secs(120);

/// Where the vectors releases are published: a GitHub repository's API and web bases (the
/// app's `defaultApiBase` and `defaultWebBase` are what Otzaria passes).
#[derive(Debug, Clone)]
pub struct ReleaseSource {
    /// `https://api.github.com/repos/<owner>/<repo>`.
    pub api_base: String,
    /// `https://github.com/<owner>/<repo>`: whether a release is there is asked of its page
    /// before the API, and the release is read from the pages when the API's rate limit (60
    /// calls an hour for an address, shared by all behind it) is used up. `None` does neither,
    /// and the limit is then [`Error::RateLimited`].
    pub web_base: Option<String>,
    /// The host's cached list of the repository's releases (GitHub's JSON, newest first),
    /// read before the API (the app's `cachedReleases`).
    pub cached_releases: Option<String>,
}

/// What [`Update::start`] checks for: see [`crate::Engine::check_for_updates`].
#[derive(Clone)]
pub struct UpdateRequest {
    /// The vector set's directory; the model is installed there too.
    pub vectors_dir: PathBuf,
    /// The host's library version: the engine's data is brought to it.
    pub library_version: u32,
    /// Its tag (`v<N>-<timestamp>`), when the host knows it; saves listing releases.
    pub library_tag: Option<String>,
    /// Otzaria's model catalogue.
    pub catalog_url: String,
    /// Where the vectors releases are published.
    pub releases: ReleaseSource,
    /// The client every request goes through; `None` is HTTPS on the network. A mirror
    /// answers the same URLs from elsewhere.
    pub client: Option<Arc<dyn HttpClient>>,
    /// The waits before each new try of a download the network cut off or its server failed,
    /// from the first again once a try brought it further; empty tries once. A local source is
    /// never tried again (`retryDelays`).
    pub network_retry_delays: Vec<Duration>,
    /// [`Update`] runs the check again after this while another install, or another app's
    /// check, holds the set (`_scheduleBusyRetry`); `None` fails with [`Error::Busy`] instead.
    pub busy_retry_delay: Option<Duration>,
    /// Plan only: the check stops before its first download and its outcome's
    /// [`UpdateOutcome::plan`] says what the update would fetch, for the host to ask the user
    /// first. Nothing is downloaded or installed (a retrain an interrupted update left half
    /// installed is finished, as every check does).
    pub check_only: bool,
}

impl UpdateRequest {
    /// A request with no tag, the network's HTTPS client and the default retry delays.
    pub fn new(
        vectors_dir: impl Into<PathBuf>,
        library_version: u32,
        catalog_url: impl Into<String>,
        releases: ReleaseSource,
    ) -> Self {
        Self {
            vectors_dir: vectors_dir.into(),
            library_version,
            library_tag: None,
            catalog_url: catalog_url.into(),
            releases,
            client: None,
            network_retry_delays: NETWORK_RETRY_DELAYS.to_vec(),
            busy_retry_delay: Some(BUSY_RETRY_DELAY),
            check_only: false,
        }
    }

    fn client(&self) -> Arc<dyn HttpClient> {
        self.client.clone().unwrap_or_else(|| Arc::new(HttpsClient))
    }
}

/// Whether a check is still running, and how it ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateState {
    /// Still running.
    #[default]
    Running,
    /// Ended; [`Update::wait`] gives the outcome.
    Done,
    /// Ended with [`Progress::error`].
    Failed,
    /// Ended by [`Update::cancel`].
    Cancelled,
}

/// What a running check is doing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdatePhase {
    /// Reading the model catalogue and finding the releases.
    #[default]
    Index,
    /// Downloading the model and the release files.
    Download,
    /// Installing a downloaded release.
    Install,
    /// Ended; [`Progress::state`] says how.
    Finished,
}

/// A check's progress, as [`Update::progress`] reads it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Progress {
    /// Whether it is running, and how it ended.
    pub state: UpdateState,
    /// What it is doing.
    pub phase: UpdatePhase,
    /// The library version the installed vectors are for; `None` when none are.
    pub current_version: Option<u32>,
    /// The host's library version, which the check brings the vectors to.
    pub latest_version: Option<u32>,
    /// Releases to install.
    pub packages_total: usize,
    /// Releases installed.
    pub packages_done: usize,
    /// Bytes to download: the model's missing files, the releases', and a key file or key
    /// extras the set lost.
    pub bytes_total: u64,
    /// Those of them on the device: downloaded, or left there by an interrupted check.
    pub bytes_done: u64,
    /// Why it failed, once it has.
    pub error: Option<String>,
}

/// A release installed (or planned) by a check.
#[derive(Debug, Clone, Serialize)]
pub struct PlannedRelease {
    /// Its release tag.
    pub release_tag: String,
    /// The library version a delta starts from; `None` for a base.
    pub from: Option<u32>,
    /// The library version it reaches.
    pub to: u32,
    /// The bytes of its files.
    pub bytes: u64,
    /// The id of the retrain installed after it (a delta's); `None` when it carried none.
    pub retrain: Option<String>,
}

/// What a check did: see [`Update::wait`].
#[derive(Debug, Clone, Serialize)]
pub struct UpdateOutcome {
    /// Whether the installed set changed: a release was installed, or a key file or key extras
    /// it had lost were fetched again (`packages` is then empty and `to` is `from`). An open
    /// engine reloads to use it.
    pub updated: bool,
    /// The library version the vectors were for before; `None` when none were installed.
    pub from: Option<u32>,
    /// The library version they are for after.
    pub to: Option<u32>,
    /// The releases installed, in order.
    pub packages: Vec<PlannedRelease>,
    /// Bytes downloaded; what an interrupted check left is not counted again.
    pub downloaded_bytes: u64,
    /// The host's version, when no vectors are published for it yet.
    pub unpublished_version: Option<u32>,
    /// The model the vectors are used with, when the check got that far.
    pub model: Option<ModelOutcome>,
    /// With [`UpdateRequest::check_only`]: what the update would download, when it would
    /// download anything; `None` when it is up to date or nothing is published for the host's
    /// version.
    pub plan: Option<UpdatePlan>,
}

/// What an update would download: see [`UpdateRequest::check_only`].
#[derive(Debug, Clone, Serialize)]
pub struct UpdatePlan {
    /// The releases it would install, in order (a base, or a chain of deltas).
    pub releases: Vec<PlannedRelease>,
    /// The bytes it would download: the model's missing files, the releases', and a key file
    /// or key extras the set lost.
    pub bytes: u64,
    /// Of those, the model's (0 when the model it needs is installed).
    pub model_bytes: u64,
    /// The catalogue profile's name of the model the vectors need, to show the user.
    pub model_label: String,
}

/// The query model a check left installed.
#[derive(Debug, Clone, Serialize)]
pub struct ModelOutcome {
    /// The catalogue profile's name for it, to show the user.
    pub label: String,
    /// The model family, as `<repository>@<revision>`.
    pub family_id: String,
    /// The package's precision (`"int8"`, `"fp32"`).
    pub quantization: String,
    /// The package checksum (`otzaria-onnx-package-v1`).
    pub checksum: String,
    /// Downloaded by this check: an open engine opens again to use it.
    pub downloaded: bool,
}

/// A file of this device that could not be read or written: the disk's, not the release's.
fn local(e: impl std::fmt::Display) -> Error {
    Error::Io(e.to_string())
}

/// A key file's or extras' error: the disk's when the file system raised it, else the
/// release's. A file that ends early or does not decode is the release's.
fn keys_error(what: &str, e: line_keys::Error) -> Error {
    let message = format!("{what}: {e}");
    match e.io_kind() {
        Some(std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::InvalidData) | None => {
            upd(message)
        }
        Some(_) => Error::Io(message),
    }
}

fn net(e: impl std::fmt::Display) -> Error {
    Error::Network(e.to_string())
}

/// Why a download stopped: cut off by the network (`isTransientNetworkError`) or failed by its
/// server, worth another try from where it got to, or failed for good.
enum Fetch {
    Interrupted(String),
    Failed(Error),
}

impl From<Error> for Fetch {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

/// A download under way: its file, how much of it is there, and the hash of that, taken as it
/// is written.
struct Part {
    path: PathBuf,
    len: u64,
    hasher: Sha256,
}

impl Part {
    /// The part at `path`, with what an earlier check left in it.
    fn open(path: PathBuf, cancel: &CancellationToken) -> Result<Self> {
        let (hasher, len) = if path.exists() {
            hash_of(&path, cancel)?
        } else {
            (Sha256::new(), 0)
        };
        Ok(Self { path, len, hasher })
    }

    fn sha256(&self) -> String {
        hex(&self.hasher.clone().finalize())
    }

    /// Forgets what it holds; the next write is from the start.
    fn restart(&mut self) {
        self.len = 0;
        self.hasher = Sha256::new();
    }
}

/// Appends `url`'s bytes from `part`'s length on (an HTTP range); `on_read` gets the bytes each
/// read brought, and the part's length after it.
fn fetch_into(
    client: &dyn HttpClient,
    url: &str,
    part: &mut Part,
    on_read: &mut dyn FnMut(u64, u64),
    cancel: &CancellationToken,
) -> std::result::Result<(), Fetch> {
    let mut request = HttpRequest::get(url);
    if part.len > 0 {
        request = request.header("Range", format!("bytes={}-", part.len));
    }
    let response = client
        .send(&request)
        .map_err(|e| Fetch::Interrupted(format!("GET {url}: {e}")))?;
    if !(200..300).contains(&response.status) {
        return Err(match status_error(&response, url) {
            Error::Network(message) => Fetch::Interrupted(message),
            refused => Fetch::Failed(refused),
        });
    }
    if part.len > 0 && response.status != 206 {
        // The server sent the whole file.
        part.restart();
        on_read(0, 0);
    }
    let mut reader = response.body;
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&part.path)
        .map_err(|e| local(format!("cannot write {}: {e}", part.path.display())))?;
    out.set_len(part.len).map_err(local)?;
    out.seek(SeekFrom::Start(part.len)).map_err(local)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled.into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| Fetch::Interrupted(format!("reading {url}: {e}")))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(local)?;
        part.hasher.update(&buf[..n]);
        part.len += n as u64;
        on_read(n as u64, part.len);
    }
    Ok(out.sync_all().map_err(local)?)
}

/// `_withNetworkRetry`: [`fetch_into`] again from where it got to after each wait in `delays`
/// while the network cuts it off or its server fails; then the network's error. A try that
/// brought the part further starts the waits over.
fn fetch_with_retries(
    client: &dyn HttpClient,
    url: &str,
    part: &mut Part,
    on_read: &mut dyn FnMut(u64, u64),
    cancel: &CancellationToken,
    delays: &[Duration],
) -> Result<()> {
    let delays = if client.is_local_source() {
        &[]
    } else {
        delays
    };
    let mut attempt = 0;
    let mut furthest = part.len;
    loop {
        match fetch_into(client, url, part, on_read, cancel) {
            Ok(()) => return Ok(()),
            Err(Fetch::Failed(error)) => return Err(error),
            Err(Fetch::Interrupted(message)) => {
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                if part.len > furthest {
                    furthest = part.len;
                    attempt = 0;
                }
                let Some(&delay) = delays.get(attempt) else {
                    return Err(net(message));
                };
                log::info!("{message}; trying again in {delay:?}");
                wait(delay, cancel)?;
                attempt += 1;
            }
        }
    }
}

/// Sleeps `delay` in short slices, so a cancel ends it early (`_waitBeforeRetry`).
fn wait(delay: Duration, cancel: &CancellationToken) -> Result<()> {
    const SLICE: Duration = Duration::from_millis(200);
    let mut left = delay;
    while !left.is_zero() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let step = left.min(SLICE);
        std::thread::sleep(step);
        left -= step;
    }
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// The hash of the file at `path` so far as it goes, and its length.
fn hash_of(path: &Path, cancel: &CancellationToken) -> Result<(Sha256, u64)> {
    let mut file = File::open(path).map_err(local)?;
    let mut hasher = Sha256::new();
    let mut len = 0;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let n = file.read(&mut buf).map_err(local)?;
        if n == 0 {
            return Ok((hasher, len));
        }
        hasher.update(&buf[..n]);
        len += n as u64;
    }
}

fn sha256_of(path: &Path, cancel: &CancellationToken) -> Result<String> {
    Ok(hex(&hash_of(path, cancel)?.0.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A file to fetch: where, how big, and its SHA-256.
struct Remote<'a> {
    url: &'a str,
    size: u64,
    sha256: &'a str,
}

impl<'a> From<&'a VectorsFile> for Remote<'a> {
    fn from(file: &'a VectorsFile) -> Self {
        Self {
            url: &file.download_url,
            size: file.size,
            sha256: &file.sha256,
        }
    }
}

struct Fetcher<'a> {
    client: &'a dyn HttpClient,
    incoming: &'a Path,
    progress: &'a Mutex<Progress>,
    /// The bytes that came over the network.
    downloaded: &'a AtomicU64,
    cancel: &'a CancellationToken,
    retry_delays: &'a [Duration],
}

impl Fetcher<'_> {
    fn add(&self, n: u64) {
        self.progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes_done += n;
    }

    /// A verified copy of `file` in `incoming`, downloaded or resumed as needed.
    fn verified(&self, file: Remote<'_>) -> Result<PathBuf> {
        let sha = file.sha256.to_ascii_lowercase();
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(upd(format!("{} has a bad SHA-256", file.url)));
        }
        let done = self.incoming.join(format!("dl-{sha}"));
        let part = self.incoming.join(format!("dl-{sha}.part"));
        if done.exists() && sha256_of(&done, self.cancel)? == sha {
            self.add(file.size);
            return Ok(done);
        }
        let mut part = Part::open(part, self.cancel)?;
        // A whole or overlong part (a check cut short, a server that sent too much): a range
        // from its end would be refused, so its hash settles it.
        if part.len > 0 && part.len >= file.size {
            if part.sha256() == sha {
                fs::rename(&part.path, &done).map_err(local)?;
                self.add(file.size);
                return Ok(done);
            }
            part.restart();
        }
        // What the file counts for in the progress: what is there of it.
        let mut counted = part.len;
        self.add(counted);
        fetch_with_retries(
            self.client,
            file.url,
            &mut part,
            &mut |read, len| {
                self.downloaded.fetch_add(read, Ordering::Relaxed);
                let len = len.min(file.size);
                let mut progress = self.progress.lock().unwrap_or_else(|e| e.into_inner());
                progress.bytes_done = progress.bytes_done.saturating_sub(counted) + len;
                counted = len;
            },
            self.cancel,
            self.retry_delays,
        )?;
        let actual = part.sha256();
        if actual != sha {
            let _ = fs::remove_file(&part.path);
            return Err(upd(format!(
                "{}: SHA-256 is {actual}, published {sha}",
                file.url
            )));
        }
        fs::rename(&part.path, &done).map_err(local)?;
        Ok(done)
    }

    /// The release's IVF index in `incoming`: its files downloaded each on its own, joined in
    /// the manifest's order, and decompressed when the manifest says `zstd`. The install
    /// checks it against the manifest's SHA-256.
    fn ivf_index(&self, release: &VectorsRelease, manifest: &ReleaseManifest) -> Result<PathBuf> {
        let compression = manifest
            .files
            .first()
            .map_or("", |f| f.compression.as_str());
        let zstd = match compression {
            "" | "none" => false,
            "zstd" => true,
            other => {
                return Err(upd(format!(
                    "{} is compressed with {other}, which this build does not read",
                    release.release_tag
                )))
            }
        };
        if manifest.files.iter().any(|f| f.compression != compression) {
            return Err(upd(format!(
                "{}: the manifest lists files compressed differently",
                release.release_tag
            )));
        }
        if release.files.len() == 1 && !zstd {
            return self.verified((&release.files[0]).into());
        }
        let out = self
            .incoming
            .join(format!("dl-{}.ivf", release.published_manifest_sha256));
        let expected = manifest
            .ivf
            .as_ref()
            .map(|ivf| ivf.index.sha256.to_lowercase());
        if out.exists() {
            if expected.is_some() && Some(sha256_of(&out, self.cancel)?) == expected {
                self.add(release.download_size());
                return Ok(out);
            }
            let _ = fs::remove_file(&out);
        }
        let pieces = release
            .files
            .iter()
            .map(|file| self.verified(file.into()))
            .collect::<Result<Vec<_>>>()?;
        join(&pieces, zstd, &out, self.cancel)?;
        for piece in pieces {
            let _ = fs::remove_file(piece);
        }
        Ok(out)
    }

    /// The retrain a delta to `library_version` carries, in `incoming`.
    fn retrain(&self, retrain: &Retrain, library_version: u32) -> Result<PendingRetrain> {
        let manifest = self.verified((&retrain.manifest).into())?;
        let bytes = fs::read(&manifest).map_err(local)?;
        let _ = fs::remove_file(&manifest);
        let manifest_json = String::from_utf8(bytes)
            .map_err(|_| upd(format!("{} is not UTF-8", retrain.manifest.name)))?;
        let name = |path: PathBuf| path.file_name().map(|n| n.to_string_lossy().into_owned());
        Ok(PendingRetrain {
            library_version,
            published_sha256: retrain.manifest.sha256.clone(),
            manifest_json,
            centroids: name(self.verified((&retrain.centroids).into())?).unwrap_or_default(),
            assignment: name(self.verified((&retrain.assignment).into())?).unwrap_or_default(),
        })
    }
}

/// A retrain downloaded into `incoming/`. Written there as [`PENDING_RETRAIN`] before its
/// delta installs, and removed once it is installed: one its delta left behind (a cancel, a
/// crash, the disk) installs at the next check.
#[derive(Serialize, Deserialize)]
struct PendingRetrain {
    /// The library version of the set it relists.
    library_version: u32,
    published_sha256: String,
    manifest_json: String,
    /// File names in `incoming/`.
    centroids: String,
    assignment: String,
}

const PENDING_RETRAIN: &str = "retrain-pending.json";

impl PendingRetrain {
    /// Refused before the delta installs when it is not for the set the delta makes: its key
    /// file `keys`, identity and version, or files other than those downloaded.
    fn check(&self, release: &VectorsRelease, keys: &Path) -> Result<()> {
        let manifest: RetrainManifest = serde_json::from_str(&self.manifest_json)
            .map_err(|e| upd(format!("the retrain of {}: {e}", release.release_tag)))?;
        let keys = line_keys::KeyFile::open(keys).map_err(|e| keys_error("the key file", e))?;
        let keys_sha256: String = keys.sha256().iter().map(|b| format!("{b:02x}")).collect();
        let fits = manifest.format == RETRAIN_FORMAT
            && manifest.format_version == RETRAIN_FORMAT_VERSION
            && manifest.identity_digest == release.identity_digest
            && manifest.library_version == release.to_library_version
            && format!("dl-{}", manifest.centroids.sha256) == self.centroids
            && format!("dl-{}", manifest.assignment.sha256) == self.assignment
            && manifest.keys_sha256 == keys_sha256
            && manifest.windows == keys.windows();
        if fits {
            Ok(())
        } else {
            Err(upd(format!(
                "the retrain of {} is not for the set it makes",
                release.release_tag
            )))
        }
    }

    fn pend(&self, incoming: &Path) -> Result<()> {
        let path = incoming.join(PENDING_RETRAIN);
        let partial = incoming.join(format!("{PENDING_RETRAIN}.part"));
        fs::write(&partial, serde_json::to_vec(self).expect("serializes")).map_err(local)?;
        fs::rename(&partial, &path).map_err(local)
    }

    /// Installed on the set; its files are removed once it is, the record too when it is
    /// broken. Without room for the indexes it writes again it stays pending.
    fn install(
        &self,
        vectors_dir: &Path,
        incoming: &Path,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let (centroids, assignment) = (
            incoming.join(&self.centroids),
            incoming.join(&self.assignment),
        );
        let installed = keyed_set::install_retrain(
            vectors_dir,
            &RetrainFiles {
                manifest_json: &self.manifest_json,
                centroids: &centroids,
                assignment: &assignment,
            },
            Some(&self.published_sha256),
            &line_keys::DirectorySource::new(),
            cancel,
        )
        .map_err(|error| match Error::from(error) {
            // The disk filled up under it: how much it lacks, when that can be told.
            Error::Io(message) => {
                let set = keyed_set::info(vectors_dir).ok().flatten();
                let needed = set.map_or(0, |info| info.bytes_on_disk);
                match free_space(vectors_dir) {
                    Some(available) if available < needed => {
                        Error::InsufficientSpace { needed, available }
                    }
                    _ => Error::Io(message),
                }
            }
            error => error,
        });
        match &installed {
            Ok(_) => {
                for path in [centroids, assignment, incoming.join(PENDING_RETRAIN)] {
                    let _ = fs::remove_file(path);
                }
            }
            Err(error) if is_broken_delta(error) => {
                let _ = fs::remove_file(incoming.join(PENDING_RETRAIN));
            }
            Err(_) => {}
        }
        installed.map(|report| report.retrain_id)
    }
}

/// The retrain a delta left pending, installed; `true` when it does not install for anything
/// but a cancel, the disk or another install, and the set is to be replaced by its base. One
/// for a version the set does not stand at (its delta did not install) is dropped.
fn resume_retrain(vectors_dir: &Path, incoming: &Path, cancel: &CancellationToken) -> Result<bool> {
    let path = incoming.join(PENDING_RETRAIN);
    let Ok(bytes) = fs::read(&path) else {
        return Ok(false);
    };
    let at = keyed_set::info(vectors_dir)
        .ok()
        .flatten()
        .map(|info| info.library_version);
    let pending = match serde_json::from_slice::<PendingRetrain>(&bytes) {
        Ok(pending) if Some(pending.library_version) == at => pending,
        read => {
            let _ = fs::remove_file(&path);
            return Ok(read.is_err() && at.is_some());
        }
    };
    log::info!(
        "Installing the retrain of library {}",
        pending.library_version
    );
    match pending.install(vectors_dir, incoming, cancel) {
        Ok(_) => {
            build_directory(vectors_dir);
            Ok(false)
        }
        Err(error) if is_broken_delta(&error) => {
            log::warn!("The set is replaced by a base: its retrain does not install: {error}");
            Ok(true)
        }
        Err(error) => Err(error),
    }
}

/// The new generation's key directory, built now rather than at the next open.
fn build_directory(vectors_dir: &Path) {
    if let Ok(set) = KeyedSet::open_without_recovery(vectors_dir) {
        if let Err(error) = line_keys::DirectorySource::new().directory(&set) {
            log::warn!("The key directory is built at the next open: {}", error.0);
        }
    }
}

/// `pieces` in order into `out`, decompressed when `zstd`.
fn join(pieces: &[PathBuf], zstd: bool, out: &Path, cancel: &CancellationToken) -> Result<()> {
    let mut chained: Box<dyn Read> = Box::new(std::io::empty());
    for piece in pieces {
        chained = Box::new(chained.chain(File::open(piece).map_err(local)?));
    }
    let partial = PathBuf::from(format!("{}.part", out.display()));
    let mut sink = File::create(&partial).map_err(local)?;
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
            to.write_all(&buf[..n]).map_err(local)?;
        }
    };
    let copied = if zstd {
        zstd::stream::read::Decoder::new(chained)
            .map_err(upd)
            .and_then(|mut decoder| copy(&mut decoder, &mut sink))
    } else {
        copy(&mut chained, &mut sink)
    };
    let kept = copied
        .and_then(|()| sink.sync_all().map_err(local))
        .and_then(|()| fs::rename(&partial, out).map_err(local));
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

/// Writes `keys/v<to>.olk` from a release's key asset: a base's key file as it is, checked
/// whole, or a delta's key delta applied to `keys/v<from>.olk`, the result checked against
/// the SHA-256 the delta names. The download itself was checked against its published digest.
fn stage_keys(vectors_dir: &Path, release: &VectorsRelease, keys: &Path) -> Result<Staged> {
    let dir = crate::resolver::keys_dir(vectors_dir);
    fs::create_dir_all(&dir).map_err(|e| local(format!("cannot create {}: {e}", dir.display())))?;
    let to = release.to_library_version;
    let path = crate::resolver::key_file_path(vectors_dir, to);
    let new = !path.exists();
    let bad = |e| keys_error("the release's key file", e);
    if release.is_delta() {
        let from = release.from_library_version;
        let old = crate::resolver::key_file_path(vectors_dir, from);
        if !old.exists() {
            return Err(upd(format!(
                "no key file for library {from} to apply the key delta to"
            )));
        }
        let applied = line_keys::delta::apply(&old, keys, &path).map_err(bad)?;
        if applied.library_version != to {
            let _ = fs::remove_file(&path);
            return Err(upd(format!(
                "the release's key delta reaches library {}, not {to}",
                applied.library_version
            )));
        }
    } else {
        let file = line_keys::KeyFile::open(keys).map_err(bad)?;
        file.verify().map_err(bad)?;
        if file.library_version() != to {
            return Err(upd(format!(
                "the release's key file is for library {}, not {to}",
                file.library_version()
            )));
        }
        drop(file);
        fs::rename(keys, &path)
            .or_else(|_| fs::copy(keys, &path).map(drop))
            .map_err(|e| local(format!("cannot write {}: {e}", path.display())))?;
    }
    Ok(Staged { path, new })
}

/// Writes `keys/v<to>.oka` from a release's key extras: a base's file as it is, checked, or
/// a delta applied to `keys/v<from>.oka`, the result checked against the SHA-256 it names.
fn stage_extras(vectors_dir: &Path, release: &VectorsRelease, extras: &Path) -> Result<Staged> {
    let to = release.to_library_version;
    let path = crate::resolver::extras_path(vectors_dir, to);
    let new = !path.exists();
    let bad = |e| keys_error("the release's key extras", e);
    let read = if release.is_delta() {
        let from = release.from_library_version;
        let old = crate::resolver::extras_path(vectors_dir, from);
        let old = line_keys::Extras::read(&old).map_err(|e| {
            upd(format!(
                "no key extras for library {from} to apply the delta to ({e})"
            ))
        })?;
        line_keys::extras::apply_delta(&old, extras).map_err(bad)?
    } else {
        line_keys::Extras::read(extras).map_err(bad)?
    };
    if read.library_version != to {
        return Err(upd(format!(
            "the release's key extras are for library {}, not {to}",
            read.library_version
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

/// The package of `family` the engine downloads.
fn default_package(family: &ModelIdentity) -> &ModelPackage {
    family
        .query_packages
        .iter()
        .find(|p| p.quantization == model::DEFAULT_PRECISION)
        .expect("a catalogue profile has an int8 package")
}

/// The files of the profile's model still to download (`_missingModelFiles`): those an earlier
/// check did not leave whole; `None` when the model is installed.
fn missing_model_files<'a>(
    vectors_dir: &Path,
    profile: &'a CatalogProfile,
    cancel: &CancellationToken,
) -> Result<Option<Vec<&'a CatalogFile>>> {
    if model::choose(&model::installed(vectors_dir), &profile.identity).is_some() {
        return Ok(None);
    }
    let staging = model::staging_dir(vectors_dir, &default_package(&profile.identity).checksum);
    let mut missing = Vec::new();
    for file in profile.files() {
        let there = staging.join(&file.name);
        let whole = fs::metadata(&there).is_ok_and(|m| m.len() == file.size)
            && sha256_of(&there, cancel)? == file.sha256;
        if !whole {
            missing.push(file);
        }
    }
    Ok(Some(missing))
}

/// The profile's model, its `missing` files ([`missing_model_files`]) downloaded and the model
/// installed when no installed one is the profile's (`_ensureModel`); the second value says
/// whether it was installed now.
fn ensure_model(
    vectors_dir: &Path,
    profile: &CatalogProfile,
    missing: Option<&[&CatalogFile]>,
    fetcher: &Fetcher<'_>,
) -> Result<(Installed, bool)> {
    let family = &profile.identity;
    if let Some(found) = model::choose(&model::installed(vectors_dir), family) {
        return Ok((found.clone(), false));
    }
    let package = default_package(family);
    let staging = model::staging(vectors_dir, &package.checksum)?;
    for file in missing.unwrap_or_default() {
        let url = profile.url_of(file);
        let path = fetcher.verified(Remote {
            url: &url,
            size: file.size,
            sha256: &file.sha256,
        })?;
        fs::rename(&path, staging.join(&file.name)).map_err(local)?;
    }
    if fetcher.cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let license: Vec<String> = profile
        .license_files()
        .iter()
        .map(|f: &&CatalogFile| f.name.clone())
        .collect();
    let installed = model::install(
        vectors_dir,
        &staging,
        family,
        package,
        &profile.graph.name,
        &license,
    )?;
    Ok((installed, true))
}

/// What a release downloads: its manifest's files and what it carries beside them.
fn release_bytes(release: &VectorsRelease) -> u64 {
    release.download_size() + release_assets::extras(release).map_or(0, |e| e.bytes())
}

/// Whether `chain` stays within the share of `base`'s bytes with the retrains its deltas
/// carry, which the locator, weighing only the indexes, does not see.
fn retrains_fit(chain: &[VectorsRelease], base: &VectorsRelease) -> bool {
    let retrains: u64 = chain
        .iter()
        .filter_map(|delta| release_assets::extras(delta).ok()?.retrain)
        .map(|retrain| retrain.bytes())
        .sum();
    let indexes: u64 = chain.iter().map(VectorsRelease::download_size).sum();
    (indexes + retrains) as f64 <= base.download_size() as f64 * DELTA_CHAIN_MAX_BASE_SIZE_RATIO
}

/// The candidate for `profile`: its family's releases, deltas by the pipeline's
/// `<prefix>delta-<tag>`.
fn candidate(profile: &CatalogProfile) -> Candidate {
    Candidate {
        family: VectorsFamily {
            release_tag_prefix: profile.vector_release_prefix.clone(),
            delta_release_tag_prefix: Some(format!("{}delta-", profile.vector_release_prefix)),
        },
        model_family_id: profile.identity.family_id.clone(),
        chunking_identity: profile.identity.chunking_identity,
    }
}

/// An error met while opening the set: `Ok` when its files are damaged or gone, which a
/// download mends; this device's (access denied, too many open files) otherwise.
fn damage(error: SemanticSearchError) -> Result<()> {
    if error.is_damage() {
        log::warn!("The vector set does not open: {error}");
        return Ok(());
    }
    Err(match Error::from(error) {
        Error::Engine(error) => local(format!("the vector set cannot be read: {error}")),
        error => error,
    })
}

/// An error when `path` is there and this device cannot open it.
fn readable(path: &Path) -> Result<()> {
    match File::open(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(local(format!("cannot read {}: {e}", path.display())))
        }
        _ => Ok(()),
    }
}

/// Whether this build opens the set `info` describes, as `Engine::open` checks before it
/// reads a vector: its line recipe and key function, a store it reads, and its indexes, each
/// there and whole. An error when this device cannot say, as when it may not read a file.
fn opens(vectors_dir: &Path, info: &SetInfo) -> Result<bool> {
    #[cfg(any(test, feature = "test-support"))]
    if NO_SET_OPENS.with(std::cell::Cell::get) {
        return Ok(false);
    }
    let identity = &info.identity;
    let expected = IndexVersion {
        text: TextIdentity::with_line_text_version(LINE_TEXT_VERSION),
        model: identity.model.clone(),
        store: readable_store_for(&identity.store),
    };
    if identity.validate_complete().is_err() || !identity.is_compatible(&expected) {
        return Ok(false);
    }
    match KeyedSet::open_without_recovery(vectors_dir) {
        Ok(set) if info.recovered_from_previous || !set.info().recovered_from_previous => Ok(true),
        // `PREVIOUS` served in place of the generation `info` describes.
        Ok(_) => {
            for segment in &info.segments {
                let index = vectors_dir
                    .join("segments")
                    .join(format!("{}.ivf.faiss", segment.id));
                readable(&index)?;
            }
            Ok(false)
        }
        Err(error) => damage(error).map(|()| false),
    }
}

/// Written in a set's folder when a base was installed over a set that did not open and the
/// set still does not: which base, and by which build. That build does not download that base
/// again; another build, or another base, is tried.
const UNOPENED_BASE: &str = "base-unopened.json";

fn unopened_base(base: &VectorsRelease) -> String {
    serde_json::json!({
        "manifest_sha256": base.published_manifest_sha256,
        "build": env!("CARGO_PKG_VERSION"),
    })
    .to_string()
}

fn does_not_open(base: &VectorsRelease) -> Error {
    upd(format!(
        "{} was installed and does not open; it is not downloaded again",
        base.release_tag
    ))
}

/// Whether the key file or key extras `read` are there, whole, and library `version`'s; an
/// error when this device cannot read them.
fn is_whole(
    what: &str,
    read: std::result::Result<u32, line_keys::Error>,
    version: u32,
) -> Result<bool> {
    use std::io::ErrorKind::{InvalidData, InvalidInput, NotFound, UnexpectedEof};
    match read {
        Ok(held) => Ok(held == version),
        Err(error) => match error.io_kind() {
            // An empty file cannot be mapped: invalid input.
            None | Some(NotFound | UnexpectedEof | InvalidData | InvalidInput) => {
                log::warn!("The {what} of library {version}: {error}");
                Ok(false)
            }
            Some(_) => Err(local(format!("{what}: {error}"))),
        },
    }
}

/// Writes a release's downloaded file into `keys/`: [`stage_keys`] or [`stage_extras`].
type Stage = fn(&Path, &VectorsRelease, &Path) -> Result<Staged>;

/// Which of the files that tie the set's vectors to lines are lost or damaged: the key file
/// (without which the engine opens no set), and the key extras (without which its short lines
/// are not found). `whole` reads the key file through, as a key delta over it needs.
struct Lost {
    keys: bool,
    extras: bool,
}

impl Lost {
    fn of(vectors_dir: &Path, version: u32, whole: bool) -> Result<Self> {
        let keys = line_keys::KeyFile::open(&crate::resolver::key_file_path(vectors_dir, version))
            .and_then(|file| {
                if whole {
                    file.verify()?;
                }
                Ok(file.library_version())
            });
        let extras = line_keys::Extras::read(&crate::resolver::extras_path(vectors_dir, version))
            .map(|extras| extras.library_version);
        Ok(Self {
            keys: !is_whole("key file", keys, version)?,
            extras: !is_whole("key extras", extras, version)?,
        })
    }

    fn any(&self) -> bool {
        self.keys || self.extras
    }

    /// The lost ones among `base`'s files, and what writes each.
    fn files(&self, base: Extras) -> Vec<(VectorsFile, Stage)> {
        let keys = self.keys.then_some((base.keys, stage_keys as Stage));
        let extras = self
            .extras
            .then_some((base.key_extras, stage_extras as Stage));
        keys.into_iter().chain(extras).collect()
    }
}

impl std::fmt::Display for Lost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match (self.keys, self.extras) {
            (true, true) => "key file and key extras",
            (true, false) => "key file",
            _ => "key extras",
        })
    }
}

/// The lost files of the installed version, to be fetched again from its base release.
struct Refetch {
    base: VectorsRelease,
    files: Vec<(VectorsFile, Stage)>,
    /// The key directory built over them.
    directory: u64,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FREE_SPACE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static NO_SET_OPENS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes checks on this thread find that no set opens.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn set_no_set_opens_for_tests(none: bool) {
    NO_SET_OPENS.with(|opens| opens.set(none));
}

/// Makes checks on this thread see `bytes` free (`None` is the disk's own answer).
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn set_free_space_for_tests(bytes: Option<u64>) {
    FREE_SPACE.with(|free| free.set(bytes));
}

fn free_space(dir: &Path) -> Option<u64> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(bytes) = FREE_SPACE.with(std::cell::Cell::get) {
        return Some(bytes);
    }
    otzaria_semantic_search::semantic::segment_set::space::available(dir)
}

/// The bytes still to download of `files` (each its SHA-256 and size): a whole download counts
/// as had, a partial one for what it holds.
fn still_to_download<'a>(incoming: &Path, files: impl Iterator<Item = (&'a str, u64)>) -> u64 {
    files
        .map(|(sha256, size)| {
            let sha = sha256.to_ascii_lowercase();
            let have = if incoming.join(format!("dl-{sha}")).exists() {
                size
            } else {
                fs::metadata(incoming.join(format!("dl-{sha}.part"))).map_or(0, |m| m.len())
            };
            size.saturating_sub(have)
        })
        .sum()
}

/// About what the key directory (`gen-N/keys.okd`, [`line_keys::directory`]) over a key file
/// and key extras of these sizes takes: its 2^20 buckets, 12 bytes a window (one is at least 9
/// of the key file's), a bit a code, and the pairs of the extras.
fn directory_bytes(keys: u64, extras: u64) -> u64 {
    (4 << 20) + keys.div_ceil(9) * 12 + keys / 64 + extras
}

/// What `plan` writes, beyond what is on disk: its downloads still to come (the manifest's
/// files, the key assets, the rotation and a retrain's files), each release's uncompressed
/// index, and the key file and key extras each writes into `keys/`. A key delta's result is
/// taken as the key file it applies to and the delta together; a base's key file is moved into
/// place, not copied. A retrain writes the set's indexes again beside the ones it relists:
/// `set_bytes`, the set's before the plan, and those the plan adds. Each generation builds its
/// key directory: the two largest count, as a flip collects all but it and the one before.
fn space_needed(
    vectors_dir: &Path,
    incoming: &Path,
    plan: &[(&VectorsRelease, Option<Extras>)],
    set_bytes: u64,
) -> u64 {
    let len = |path: PathBuf| fs::metadata(path).map_or(0, |m| m.len());
    let mut keys = None;
    let mut extras_len = None;
    let mut indexes = set_bytes;
    let mut directories = Vec::new();
    let mut needed = 0;
    for (release, extras) in plan {
        let assets = extras.iter().flat_map(Extras::files);
        let files = release.files.iter().chain(assets);
        needed += still_to_download(incoming, files.map(|f| (f.sha256.as_str(), f.size)));
        needed += release.segment_uncompressed_size;
        indexes = release.segment_uncompressed_size + if release.is_delta() { indexes } else { 0 };
        let Some(extras) = extras else {
            continue;
        };
        let (keys_asset, extras_asset) = (extras.keys.size, extras.key_extras.size);
        let from = release.from_library_version;
        let (k, x) = if release.is_delta() {
            let k = keys.unwrap_or_else(|| len(crate::resolver::key_file_path(vectors_dir, from)))
                + keys_asset;
            let x = extras_len
                .unwrap_or_else(|| len(crate::resolver::extras_path(vectors_dir, from)))
                + extras_asset;
            needed += k + x;
            (k, x)
        } else {
            needed += extras_asset;
            (keys_asset, extras_asset)
        };
        (keys, extras_len) = (Some(k), Some(x));
        directories.push(directory_bytes(k, x));
        if extras.retrain.is_some() {
            needed += indexes;
            directories.push(directory_bytes(k, x));
        }
    }
    directories.sort_unstable();
    needed + directories.iter().rev().take(2).sum::<u64>()
}

/// `_ensureDiskSpace`: all that the plan writes ([`space_needed`]), and `beside` it, must fit
/// before anything is fetched. Where the free space cannot be told, the install finds out.
fn ensure_disk_space(
    vectors_dir: &Path,
    incoming: &Path,
    plan: &[&VectorsRelease],
    beside: u64,
) -> Result<()> {
    let Some(available) = free_space(incoming) else {
        return Ok(());
    };
    let plan: Vec<(&VectorsRelease, Option<Extras>)> = plan
        .iter()
        .map(|release| (*release, release_assets::extras(release).ok()))
        .collect();
    let set_bytes = keyed_set::info(vectors_dir)
        .ok()
        .flatten()
        .map_or(0, |info| info.bytes_on_disk);
    let needed = beside + space_needed(vectors_dir, incoming, &plan, set_bytes);
    if available < needed {
        return Err(Error::InsufficientSpace { needed, available });
    }
    Ok(())
}

/// What `release` downloads into `incoming` begins so: its files, its key assets, rotation
/// and retrain, and the joined index and manifest named for its manifest.
fn download_stems(release: &VectorsRelease) -> Vec<String> {
    let extras = release_assets::extras(release).ok();
    let assets = extras.iter().flat_map(Extras::files);
    release
        .files
        .iter()
        .chain(assets)
        .map(|file| file.sha256.to_ascii_lowercase())
        .chain([release.published_manifest_sha256.to_ascii_lowercase()])
        .map(|sha| format!("dl-{sha}"))
        .collect()
}

/// `_removeForeignDownloads`: everything in `incoming` but `plan`'s downloads and those of the
/// SHA-256s `beside` it, partial ones kept for resuming.
fn remove_foreign_downloads(incoming: &Path, plan: &[&VectorsRelease], beside: &[&str]) {
    let beside = beside
        .iter()
        .map(|sha| format!("dl-{}", sha.to_ascii_lowercase()));
    let keep: Vec<String> = plan
        .iter()
        .flat_map(|r| download_stems(r))
        .chain(beside)
        .collect();
    let Ok(entries) = fs::read_dir(incoming) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if keep.iter().any(|stem| name.starts_with(stem.as_str())) {
            continue;
        }
        let path = entry.path();
        let removed = if path.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        if let Err(error) = removed {
            log::warn!("cleanup {}: {error}", path.display());
        }
    }
}

/// `_isBrokenDelta`: a delta is replaced by the base unless it failed for the network (offline,
/// throttled), a cancel, a file of this device, the disk's free space, or another install
/// holding the set.
fn is_broken_delta(error: &Error) -> bool {
    !matches!(
        error,
        Error::Cancelled
            | Error::Network(_)
            | Error::RateLimited { .. }
            | Error::Io(_)
            | Error::InsufficientSpace { .. }
            | Error::Busy(_)
    )
}

struct Job<'a> {
    request: &'a UpdateRequest,
    fetcher: Fetcher<'a>,
    spec: &'a ModelSpec,
}

impl Job<'_> {
    fn set(&self, f: impl FnOnce(&mut Progress)) {
        f(&mut self
            .fetcher
            .progress
            .lock()
            .unwrap_or_else(|e| e.into_inner()));
    }

    /// One release downloaded and installed, then the retrain it carries; the version it
    /// reached and the retrain's id.
    fn install_step(
        &self,
        release: &VectorsRelease,
        version: Option<u32>,
    ) -> Result<(u32, Option<String>)> {
        let vectors_dir = &self.request.vectors_dir;
        let extras: Extras = release_assets::extras(release)?;
        let manifest: ReleaseManifest = serde_json::from_str(&release.manifest_json)
            .map_err(|e| upd(format!("{}: {e}", release.release_tag)))?;
        self.set(|p| p.phase = UpdatePhase::Download);
        let ivf_index = self.fetcher.ivf_index(release, &manifest)?;
        let keys = self.fetcher.verified((&extras.keys).into())?;
        let key_extras = self.fetcher.verified((&extras.key_extras).into())?;
        let ivf_rotation = extras
            .ivf_rotation
            .as_ref()
            .map(|f| self.fetcher.verified(f.into()))
            .transpose()?;
        let retrain = extras
            .retrain
            .as_ref()
            .map(|r| self.fetcher.retrain(r, release.to_library_version))
            .transpose()?;
        let incoming = self.fetcher.incoming;
        if self.fetcher.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.set(|p| p.phase = UpdatePhase::Install);
        let manifest_path = self.fetcher.incoming.join(format!(
            "dl-{}.manifest.json",
            release.published_manifest_sha256
        ));
        fs::write(&manifest_path, &release.manifest_json).map_err(local)?;
        // The key file and extras of the version the release reaches, written before the
        // install flips `CURRENT`, and taken back if the install fails.
        let mut staged = Vec::new();
        let written = (|| {
            staged.push(stage_keys(vectors_dir, release, &keys)?);
            staged.push(stage_extras(vectors_dir, release, &key_extras)?);
            if let Some(retrain) = &retrain {
                retrain.check(release, &staged[0].path)?;
                retrain.pend(incoming)?;
            }
            install(&InstallFiles {
                vectors_dir,
                model: self.spec,
                line_text_version: LINE_TEXT_VERSION,
                manifest: &manifest_path,
                published_sha256: Some(release.published_manifest_sha256.clone()),
                ivf_index: &ivf_index,
                // Taken as downloaded, and the release's SHA-256 is the manifest's.
                ivf_index_verified: manifest.ivf.as_ref().is_some_and(|ivf| {
                    matches!(&release.files[..], [file] if file.sha256.eq_ignore_ascii_case(&ivf.index.sha256))
                }),
                ivf_rotation: ivf_rotation.as_deref(),
                cancel: self.fetcher.cancel,
            })
        })();
        let reached = match written {
            Ok(reached) => reached,
            Err(error) => {
                for Staged { path, new } in &staged {
                    if *new {
                        let _ = fs::remove_file(path);
                    }
                }
                let _ = fs::remove_file(incoming.join(PENDING_RETRAIN));
                return Err(error);
            }
        };
        prune_keys(vectors_dir, &[Some(release.to_library_version), version]);
        // The install took the IVF files; the rest is ours to remove.
        for leftover in [
            Some(manifest_path),
            Some(keys),
            Some(key_extras),
            Some(ivf_index),
            ivf_rotation,
        ]
        .into_iter()
        .flatten()
        {
            let _ = fs::remove_file(leftover);
        }
        let retrained = match &retrain {
            Some(retrain) => Some(retrain.install(vectors_dir, incoming, self.fetcher.cancel)?),
            None => None,
        };
        build_directory(vectors_dir);
        Ok((reached, retrained))
    }

    /// `base`, or the deltas of `chain` to it; a broken delta falls back to `base`, and the
    /// chain to `base` is not tried again in this process (`_deltaChainFailedFor`).
    fn install_release(
        &self,
        base: &VectorsRelease,
        chain: Option<&[VectorsRelease]>,
        mut version: Option<u32>,
        installed: &mut Vec<PlannedRelease>,
    ) -> Result<Option<u32>> {
        let plan: Vec<&VectorsRelease> = match chain {
            Some(chain) => chain.iter().collect(),
            None => vec![base],
        };
        let incoming = self.fetcher.incoming;
        remove_foreign_downloads(incoming, &plan, &[]);
        ensure_disk_space(&self.request.vectors_dir, incoming, &plan, 0)?;
        for (step, release) in plan.iter().enumerate() {
            match self.install_step(release, version) {
                Ok((reached, retrain)) => {
                    version = Some(reached);
                    installed.push(PlannedRelease {
                        release_tag: release.release_tag.clone(),
                        from: release.is_delta().then_some(release.from_library_version),
                        to: release.to_library_version,
                        bytes: release_bytes(release),
                        retrain,
                    });
                    self.set(|p| {
                        p.packages_done += 1;
                        p.current_version = version;
                    });
                    if plan.len() > 1 {
                        remove_foreign_downloads(incoming, &plan[step + 1..], &[]);
                    }
                }
                Err(error) if chain.is_some() && is_broken_delta(&error) => {
                    log::warn!("semantic delta {}: {error}", release.release_tag);
                    remember_failed_chain(&self.request.vectors_dir, &base.release_tag);
                    let base_bytes = release_bytes(base);
                    self.set(|p| {
                        p.packages_total = p.packages_done + 1;
                        p.bytes_total = p.bytes_done + base_bytes;
                    });
                    return self.install_release(base, None, version, installed);
                }
                Err(error) => return Err(error),
            }
        }
        remove_foreign_downloads(incoming, &[], &[]);
        Ok(version)
    }
}

/// Per set, the base whose chain of deltas failed, so later checks take the base (the app's
/// `_deltaChainFailedFor`, held as long as the process).
static FAILED_CHAINS: LazyLock<Mutex<HashMap<PathBuf, String>>> = LazyLock::new(Default::default);

fn remember_failed_chain(vectors_dir: &Path, base_tag: &str) {
    FAILED_CHAINS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(set_key(vectors_dir), base_tag.to_string());
}

fn chain_failed_for(vectors_dir: &Path, base_tag: &str) -> bool {
    FAILED_CHAINS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&set_key(vectors_dir))
        .is_some_and(|tag| tag == base_tag)
}

/// One name for a set however its path is spelt.
fn set_key(vectors_dir: &Path) -> PathBuf {
    fs::canonicalize(vectors_dir)
        .or_else(|_| std::path::absolute(vectors_dir))
        .unwrap_or_else(|_| vectors_dir.to_path_buf())
}

/// The sets a check is running on in this process.
static RUNNING: LazyLock<(Mutex<HashSet<PathBuf>>, Condvar)> = LazyLock::new(Default::default);

/// Held by a check for all it does to the set, beside the `.lock` each install takes for
/// itself: downloads, `incoming/` and the model are a check's alone.
const UPDATE_LOCK: &str = ".update.lock";

/// One check at a time on a set (the app's single `_job`): a second in this process waits for
/// the first to end, then runs, as the app runs a request that came in during a job once it is
/// over; one in another process is [`Error::Busy`] until it ends.
struct Exclusive {
    key: PathBuf,
    file: Option<FileLock>,
}

impl Exclusive {
    /// `read_only`: a check-only run on a folder that does not exist: the folder is not
    /// created and no lock file is written (one check at a time in this process still holds).
    fn take(vectors_dir: &Path, cancel: &CancellationToken, read_only: bool) -> Result<Self> {
        if !read_only {
            fs::create_dir_all(vectors_dir)
                .map_err(|e| local(format!("cannot create {}: {e}", vectors_dir.display())))?;
        }
        let key = set_key(vectors_dir);
        let (running, freed) = &*RUNNING;
        let mut sets = running.lock().unwrap_or_else(|e| e.into_inner());
        while sets.contains(&key) {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            sets = freed
                .wait_timeout(sets, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if read_only {
            sets.insert(key.clone());
            return Ok(Self { key, file: None });
        }
        let path = vectors_dir.join(UPDATE_LOCK);
        let file = FileLock::try_take(&path)
            .map_err(|e| local(format!("cannot lock {}: {e}", path.display())))?
            .ok_or_else(|| {
                Error::Busy(format!(
                    "locking {}: another install or update of this vector set is running",
                    path.display()
                ))
            })?;
        sets.insert(key.clone());
        Ok(Self {
            key,
            file: Some(file),
        })
    }
}

impl Drop for Exclusive {
    fn drop(&mut self) {
        // Before the next check here is woken to take it.
        drop(self.file.take());
        let (running, freed) = &*RUNNING;
        running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
        freed.notify_all();
    }
}

/// One whole check. Progress and cancel are shared with the caller.
pub fn check_for_updates(
    request: &UpdateRequest,
    progress: &Mutex<Progress>,
    cancel: &CancellationToken,
) -> Result<UpdateOutcome> {
    // A check-only run writes nothing into a folder that is not there yet: the host may
    // show a plan for a folder it never installs into.
    let read_only = request.check_only && !request.vectors_dir.exists();
    let _exclusive = Exclusive::take(&request.vectors_dir, cancel, read_only)?;
    let set =
        |f: &dyn Fn(&mut Progress)| f(&mut progress.lock().unwrap_or_else(|e| e.into_inner()));
    set(&|p| p.phase = UpdatePhase::Index);
    let vectors_dir = &request.vectors_dir;
    let client = request.client();
    let (store, catalog_error) = catalog::refreshed(
        vectors_dir,
        &request.catalog_url,
        client.as_ref(),
        !read_only,
    );
    let Some(profile) = store.preferred().cloned() else {
        return Err(match (&store.current, catalog_error) {
            (None, Some(offline @ (Error::Network(_) | Error::RateLimited { .. }))) => offline,
            (None, Some(error)) => upd(format!("no model catalogue could be read: {error}")),
            (None, None) => upd("no model catalogue could be read"),
            (Some(_), _) => upd("the model catalogue recommends no model"),
        });
    };
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let incoming = segment_set::incoming_dir(vectors_dir);
    let retrain_broken = resume_retrain(vectors_dir, &incoming, cancel)?;
    // `_needsRepair`: a set this build does not open is replaced by a base, never patched or
    // kept as up to date; a damaged one counts as absent.
    let (set_info, repair) = match keyed_set::info(vectors_dir) {
        Ok(info) => {
            let repair = match &info {
                Some(info) => !opens(vectors_dir, info)?,
                None => false,
            };
            (info, repair)
        }
        Err(SemanticSearchError::VectorStore(VectorStoreError::Corrupted { reason })) => {
            readable(&vectors_dir.join("CURRENT"))?;
            log::warn!("The vector set is replaced by a base: {reason}");
            (None, true)
        }
        Err(error) => return Err(error.into()),
    };
    let unopened = vectors_dir.join(UNOPENED_BASE);
    if !repair && !request.check_only {
        let _ = fs::remove_file(&unopened);
    }
    let repair = repair || retrain_broken;
    let current = set_info.as_ref().map(|info| info.library_version);
    let version = request.library_version;
    let installed_family = set_info
        .as_ref()
        .map(|info| info.identity.model.family_id.as_str());
    // `_hasCurrentModel`, and the installed family being the preferred one.
    let installed_model_matches = installed_family.is_some_and(|f| store.for_family(f).is_some());
    let installed_is_preferred = installed_family == Some(profile.identity.family_id.as_str());
    let up_to_date =
        current == Some(version) && installed_is_preferred && installed_model_matches && !repair;
    set(&|p| {
        p.current_version = current;
        p.latest_version = Some(version);
    });

    let locator = Locator::new(
        client.clone(),
        &request.releases.api_base,
        request.releases.web_base.clone(),
        request.releases.cached_releases.as_deref(),
    );
    let mut unpublished_version = None;
    let mut release = None;
    if !up_to_date {
        let found = locator.find_for_library_version(
            version,
            request.library_tag.as_deref(),
            &[candidate(&profile)],
        )?;
        match found {
            None => unpublished_version = Some(version),
            // A release of the earlier format, which holds no key file: none this library reads.
            Some(r) if !release_assets::has_keys(&r) => {
                log::warn!(
                    "{} has no key files: not a release this library reads",
                    r.release_tag
                );
                unpublished_version = Some(version);
            }
            // `_isInstalledRelease`.
            Some(r)
                if !repair
                    && set_info.as_ref().is_some_and(|info| {
                        info.library_version == r.to_library_version
                            && !info.identity_digest.is_empty()
                            && info.identity_digest == r.identity_digest
                    }) => {}
            Some(r) => release = Some(r),
        }
    }
    if let Some(base) = release.as_ref().filter(|_| repair) {
        if fs::read_to_string(&unopened).is_ok_and(|tried| tried == unopened_base(base)) {
            return Err(does_not_open(base));
        }
    }
    // The key file and key extras of the installed version, from its base release: what a
    // delta applies to too, and the same files however the set came to that version.
    let lost = match &set_info {
        Some(info) if !repair && installed_is_preferred => {
            let lost = Lost::of(vectors_dir, info.library_version, release.is_some())?;
            lost.any().then_some((info, lost))
        }
        _ => None,
    };
    let patchable = lost.is_none();
    let mut refetch = None;
    if let Some((info, lost)) = lost {
        let installed = info.library_version;
        log::warn!("The {lost} of library {installed} are fetched again");
        let found = match locator.find_for_library_version(
            installed,
            request.library_tag.as_deref(),
            &[candidate(&profile)],
        ) {
            Ok(found) => found,
            Err(error @ (Failure::Network(_) | Failure::RateLimited { .. })) => {
                return Err(error.into())
            }
            Err(error) => {
                log::warn!("the release of library {installed}: {error}");
                None
            }
        };
        if let Some(base) = found {
            let same = base.identity_digest == info.identity_digest;
            match release_assets::extras(&base) {
                Ok(extras) if same => {
                    refetch = Some(Refetch {
                        directory: directory_bytes(extras.keys.size, extras.key_extras.size),
                        files: lost.files(extras),
                        base,
                    });
                }
                // The host's version, published anew: its base brings its own.
                _ if installed == version && release.is_none() => release = Some(base),
                _ => {}
            }
        }
        if refetch.is_none() && release.is_none() {
            return Err(upd(format!(
                "the {lost} of library {installed}: missing or damaged, and no release holds them"
            )));
        }
    }
    let patchable = patchable || refetch.is_some();
    let downloaded = AtomicU64::new(0);
    let outcome = |model, packages: Vec<PlannedRelease>, to| UpdateOutcome {
        updated: !packages.is_empty(),
        from: current,
        to,
        packages,
        downloaded_bytes: downloaded.load(Ordering::Relaxed),
        unpublished_version,
        model,
        plan: None,
    };
    if release.is_none() && !(installed_model_matches && installed_is_preferred) {
        return Ok(outcome(None, Vec::new(), current));
    }
    let chain = match (&release, &set_info) {
        (Some(release), Some(info))
            if !repair
                && patchable
                && installed_is_preferred
                && info.identity_digest == release.identity_digest
                && !chain_failed_for(vectors_dir, &release.release_tag) =>
        {
            locator
                .find_delta_chain(release, info.library_version)?
                .filter(|chain| retrains_fit(chain, release))
        }
        _ => None,
    };
    // A base brings its own.
    let refetch = refetch.filter(|_| chain.is_some() || release.is_none());
    let lost_files: &[(VectorsFile, Stage)] = match &refetch {
        Some(lost) => &lost.files,
        None => &[],
    };
    let plan_bytes: u64 = match (&chain, &release) {
        (Some(chain), _) => chain.iter().map(release_bytes).sum(),
        (None, Some(release)) => release_bytes(release),
        (None, None) => 0,
    };
    let missing_model = missing_model_files(vectors_dir, &profile, cancel)?;
    let model_files = missing_model.as_deref().unwrap_or_default();
    let model_bytes: u64 = model_files.iter().map(|f| f.size).sum();
    let lost_bytes: u64 = lost_files.iter().map(|(file, _)| file.size).sum();
    let bytes = model_bytes + plan_bytes + lost_bytes;
    set(&|p| {
        p.bytes_total = bytes;
        p.packages_total = chain
            .as_ref()
            .map_or(usize::from(release.is_some()), Vec::len);
    });
    if request.check_only {
        let releases: Vec<PlannedRelease> = match (&chain, &release) {
            (Some(chain), _) => chain.iter().collect(),
            (None, Some(release)) => vec![release],
            (None, None) => Vec::new(),
        }
        .into_iter()
        .map(|r| PlannedRelease {
            release_tag: r.release_tag.clone(),
            from: r.is_delta().then_some(r.from_library_version),
            to: r.to_library_version,
            bytes: release_bytes(r),
            retrain: release_assets::extras(r)
                .ok()
                .and_then(|e| e.retrain)
                .map(|t| {
                    let name = t.manifest.name;
                    name.strip_suffix(release_assets::RETRAIN_MANIFEST_SUFFIX)
                        .map_or(name.clone(), str::to_owned)
                }),
        })
        .collect();
        let mut checked = outcome(None, Vec::new(), current);
        if bytes > 0 || !releases.is_empty() {
            checked.plan = Some(UpdatePlan {
                releases,
                bytes,
                model_bytes,
                model_label: profile.label.clone(),
            });
        }
        return Ok(checked);
    }

    fs::create_dir_all(&incoming)
        .map_err(|e| local(format!("cannot create {}: {e}", incoming.display())))?;
    let fetcher = Fetcher {
        client: client.as_ref(),
        incoming: &incoming,
        progress,
        downloaded: &downloaded,
        cancel,
        retry_delays: &request.network_retry_delays,
    };
    let plan: Vec<&VectorsRelease> = match &chain {
        Some(chain) => chain.iter().collect(),
        None => release.iter().collect(),
    };
    let beside: Vec<(&str, u64)> = model_files
        .iter()
        .map(|f| (f.sha256.as_str(), f.size))
        .chain(lost_files.iter().map(|(f, _)| (f.sha256.as_str(), f.size)))
        .collect();
    if !plan.is_empty() {
        let shas: Vec<&str> = beside.iter().map(|&(sha, _)| sha).collect();
        remove_foreign_downloads(&incoming, &plan, &shas);
    }
    // The lost files are downloaded, then written into `keys/`, and their directory built.
    let beside = still_to_download(&incoming, beside.into_iter())
        + lost_bytes
        + refetch.as_ref().map_or(0, |lost| lost.directory);
    ensure_disk_space(vectors_dir, &incoming, &plan, beside)?;
    set(&|p| p.phase = UpdatePhase::Download);
    if let Some(Refetch { base, files, .. }) = &refetch {
        for (file, stage) in files {
            let download = fetcher.verified(file.into())?;
            stage(vectors_dir, base, &download)?;
            let _ = fs::remove_file(download);
        }
        build_directory(vectors_dir);
    }
    let (installed, model_installed) =
        ensure_model(vectors_dir, &profile, missing_model.as_deref(), &fetcher)?;
    model::remove_leftovers(vectors_dir);
    let model_outcome = ModelOutcome {
        label: profile.label.clone(),
        family_id: profile.identity.family_id.clone(),
        quantization: installed.record.quantization.clone(),
        checksum: installed.record.checksum.clone(),
        downloaded: model_installed,
    };
    let Some(release) = release else {
        return Ok(UpdateOutcome {
            updated: refetch.is_some(),
            ..outcome(Some(model_outcome), Vec::new(), current)
        });
    };
    let spec = ModelSpec {
        graph: installed.graph(),
        package: installed.package(),
        family: profile.identity.clone(),
    };
    let job = Job {
        request,
        fetcher,
        spec: &spec,
    };
    let mut packages = Vec::new();
    let reached = job.install_release(&release, chain.as_deref(), current, &mut packages)?;
    if repair {
        let opened = match line_keys::info(vectors_dir)? {
            Some(info) => opens(vectors_dir, &info)?,
            None => false,
        };
        if !opened {
            if let Err(e) = fs::write(&unopened, unopened_base(&release)) {
                log::warn!("cannot write {}: {e}", unopened.display());
            }
            return Err(does_not_open(&release));
        }
        let _ = fs::remove_file(&unopened);
    }
    Ok(outcome(Some(model_outcome), packages, reached))
}

/// A check running on its own thread: poll [`Self::progress`], [`Self::cancel`], then
/// [`Self::wait`]. Dropping it cancels and waits.
pub struct Update {
    progress: Arc<Mutex<Progress>>,
    cancel: CancellationToken,
    thread: Mutex<Option<std::thread::JoinHandle<Result<UpdateOutcome>>>>,
}

impl Update {
    /// Starts the check of `request` on a new thread.
    pub fn start(request: UpdateRequest) -> Self {
        let progress = Arc::new(Mutex::new(Progress::default()));
        let cancel = CancellationToken::new();
        let thread = {
            let (progress, cancel) = (progress.clone(), cancel.clone());
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                    let result = check_for_updates(&request, &progress, &cancel);
                    // `_scheduleBusyRetry`: no failure, the check runs again later.
                    match (&result, request.busy_retry_delay) {
                        (Err(Error::Busy(reason)), Some(delay)) => {
                            log::info!("{reason}; checking again in {delay:?}");
                            *progress.lock().unwrap_or_else(|e| e.into_inner()) =
                                Progress::default();
                            wait(delay, &cancel)?;
                        }
                        _ => break result,
                    }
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

    /// The check's progress now.
    pub fn progress(&self) -> Progress {
        self.progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Asks the check to stop; one that stops for it ends [`UpdateState::Cancelled`].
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
    use super::*;
    use crate::http::{rate_limited, HttpResponse};
    use otzaria_semantic_search::errors::{ArtifactError, EmbeddingError};
    use std::time::SystemTime;

    /// As the engine's error reaches the updater.
    fn artifact(error: ArtifactError) -> Error {
        SemanticSearchError::Artifact(error).into()
    }

    /// `_isBrokenDelta`'s exclusions: the network, a cancel, the disk's free space and a set
    /// another install holds give no base; anything else does.
    #[test]
    fn a_delta_gives_way_to_the_base_as_the_app_s_does() {
        let io = |kind| ArtifactError::Io {
            context: "locking".into(),
            source: std::io::Error::from(kind),
        };
        for kept in [
            Error::Cancelled,
            Error::Network("offline".into()),
            rate_limited(None, "https://api.github.com/x"),
            artifact(ArtifactError::InsufficientSpace {
                needed: 10,
                available: 1,
            }),
            artifact(io(std::io::ErrorKind::WouldBlock)),
            local("cannot write incoming/dl-x.part"),
            artifact(io(std::io::ErrorKind::StorageFull)),
            // What a retrain's relisting reports of a full disk.
            SemanticSearchError::from(VectorStoreError::CommitFailed {
                reason: "staging/retrain-0.ivf.faiss.partial: No space left on device".into(),
            })
            .into(),
        ] {
            assert!(!is_broken_delta(&kept), "{kept}");
        }
        for broken in [
            upd("a key delta that does not apply"),
            artifact(io(std::io::ErrorKind::PermissionDenied)),
            artifact(ArtifactError::DeltaDoesNotApply {
                field: "delta.quantizer",
                reason: "another quantizer".into(),
            }),
            SemanticSearchError::from(EmbeddingError::OnnxRuntimeUnavailable {
                reason: "none".into(),
            })
            .into(),
            SemanticSearchError::from(EmbeddingError::ModelNotFound { path: "m".into() }).into(),
        ] {
            assert!(is_broken_delta(&broken), "{broken}");
        }
    }

    /// A key file's error is the disk's when the file system raised it, and the release's
    /// when the file ends early, does not decode, or says what it is not.
    #[test]
    fn a_key_file_s_error_is_the_disk_s_or_the_release_s() {
        let raised = |kind| line_keys::Error::from(std::io::Error::from(kind));
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::StorageFull,
        ] {
            assert!(matches!(keys_error("keys", raised(kind)), Error::Io(_)));
        }
        for release in [
            raised(std::io::ErrorKind::UnexpectedEof),
            raised(std::io::ErrorKind::InvalidData),
            line_keys::Error::new("not a key delta of this version"),
        ] {
            assert!(matches!(keys_error("keys", release), Error::Update(_)));
        }
    }

    /// `SemanticDownloadClient`: GitHub's rate limit says when it lifts; a timeout or a server
    /// error is the network's; anything else the file's.
    #[test]
    fn a_throttle_a_timeout_or_a_server_error_as_the_app_tells_them() {
        let response = |status, headers: &[(&str, &str)]| HttpResponse {
            status,
            headers: headers
                .iter()
                .map(|(n, v)| (n.to_string(), v.to_string()))
                .collect(),
            body: Box::new(std::io::empty()),
        };
        let reset = SystemTime::UNIX_EPOCH + Duration::from_secs(1_900_000_000);
        let before = SystemTime::now();
        for (limited, at) in [
            (response(429, &[]), None),
            (
                response(
                    403,
                    &[
                        ("X-RateLimit-Remaining", "0"),
                        ("X-RateLimit-Reset", "1900000000"),
                    ],
                ),
                Some(reset),
            ),
            (response(403, &[("X-RateLimit-Remaining", "0")]), None),
        ] {
            let error = status_error(&limited, "u");
            assert!(
                matches!(&error, Error::RateLimited { reset_at, .. } if *reset_at == at),
                "{} {error:?}",
                limited.status
            );
        }
        let after = status_error(&response(403, &[("Retry-After", "30")]), "u");
        let Error::RateLimited {
            reset_at: Some(at), ..
        } = after
        else {
            panic!("{after:?}");
        };
        assert!(at >= before + Duration::from_secs(30));
        assert!(at <= SystemTime::now() + Duration::from_secs(30));
        for transient in [response(408, &[]), response(500, &[]), response(503, &[])] {
            let error = status_error(&transient, "u");
            assert!(matches!(error, Error::Network(_)), "{error:?}");
        }
        for refused in [
            response(404, &[]),
            response(403, &[]),
            response(403, &[("X-RateLimit-Remaining", "12")]),
            response(410, &[]),
        ] {
            let error = status_error(&refused, "u");
            assert!(matches!(error, Error::Update(_)), "{error:?}");
        }
    }

    fn release(kind: &str, from: u32, files: &[(&str, u64)], segment: u64) -> VectorsRelease {
        VectorsRelease {
            library_tag: String::new(),
            release_tag: String::new(),
            to_library_version: from + 1,
            kind: kind.into(),
            from_library_version: from,
            manifest_json: String::new(),
            published_manifest_sha256: "f".repeat(64),
            files: files.iter().map(|&(sha, size)| file(sha, size)).collect(),
            segment_uncompressed_size: segment,
            identity_digest: String::new(),
            model_family_id: String::new(),
            chunking_identity: None,
            family: VectorsFamily {
                release_tag_prefix: String::new(),
                delta_release_tag_prefix: None,
            },
            assets: Vec::new(),
            notes: None,
        }
    }

    fn file(sha: &str, size: u64) -> VectorsFile {
        VectorsFile {
            name: sha.into(),
            download_url: String::new(),
            size,
            sha256: sha.repeat(64),
            asset_id: String::new(),
        }
    }

    fn extras(keys: u64, key_extras: u64) -> Option<Extras> {
        Some(Extras {
            keys: file("1", keys),
            key_extras: file("2", key_extras),
            ivf_rotation: None,
            retrain: None,
        })
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sem-update-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("incoming")).unwrap();
        dir
    }

    /// `_ensureDiskSpace`, and every file the plan writes: a base's key assets beside its
    /// index, its key extras written out; a delta's key file and key extras built beside the
    /// ones they patch; each generation's key directory, two at most.
    #[test]
    fn the_space_a_plan_needs_counts_its_key_files() {
        let dir = scratch("space");
        let incoming = dir.join("incoming");
        let base = release("base", 0, &[("a", 10)], 100);
        assert_eq!(
            space_needed(&dir, &incoming, &[(&base, extras(300, 7))], 0),
            10 + 100 + 300 + 7 + 7 + directory_bytes(300, 7)
        );
        // Half the index downloaded already.
        fs::write(incoming.join(format!("dl-{}.part", "a".repeat(64))), [0; 4]).unwrap();
        assert_eq!(
            space_needed(&dir, &incoming, &[(&base, extras(300, 7))], 0),
            6 + 100 + 300 + 7 + 7 + directory_bytes(300, 7)
        );

        fs::create_dir_all(dir.join("keys")).unwrap();
        fs::write(crate::resolver::key_file_path(&dir, 30), [0; 50]).unwrap();
        fs::write(crate::resolver::extras_path(&dir, 30), [0; 5]).unwrap();
        let first = release("delta", 30, &[("b", 4)], 20);
        let second = release("delta", 31, &[("c", 6)], 30);
        assert_eq!(
            space_needed(
                &dir,
                &incoming,
                &[(&first, extras(3, 2)), (&second, extras(1, 1))],
                0
            ),
            (4 + 3 + 2 + 20 + (50 + 3) + (5 + 2))
                + (6 + 1 + 1 + 30 + (53 + 1) + (7 + 1))
                + directory_bytes(53, 7)
                + directory_bytes(54, 8)
        );
        // A retrain's files, and the set's indexes written again: the set's and the plan's.
        let mut retrained = extras(1, 1);
        retrained.as_mut().unwrap().retrain = Some(Retrain {
            manifest: file("3", 5),
            centroids: file("4", 6),
            assignment: file("5", 7),
        });
        assert_eq!(
            space_needed(
                &dir,
                &incoming,
                &[(&first, extras(3, 2)), (&second, retrained)],
                1000
            ),
            (4 + 3 + 2 + 20 + (50 + 3) + (5 + 2))
                + (6 + 1 + 1 + (5 + 6 + 7) + 30 + (53 + 1) + (7 + 1) + (1000 + 20 + 30))
                + 2 * directory_bytes(54, 8)
        );
        // The real key file and extras of library 44: their directory is 164 MB.
        let real = directory_bytes(118_000_000, 8_690_000);
        assert!((164_000_000..190_000_000).contains(&real), "{real}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_plan_that_does_not_fit_is_insufficient_space() {
        let dir = scratch("no-space");
        let base = release("base", 0, &[("a", 10)], 100);
        set_free_space_for_tests(Some(5));
        let incoming = dir.join("incoming");
        let error = ensure_disk_space(&dir, &incoming, &[&base], 7).unwrap_err();
        set_free_space_for_tests(None);
        assert!(
            matches!(
                error,
                Error::InsufficientSpace {
                    needed: 117,
                    available: 5
                }
            ),
            "{error:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// `_removeForeignDownloads`: what neither a release of the plan nor the model downloads
    /// goes; their downloads, whole or partial, stay.
    #[test]
    fn abandoned_downloads_are_removed() {
        let dir = scratch("foreign");
        let incoming = dir.join("incoming");
        let plan = release("base", 0, &[("a", 10)], 100);
        let names = [
            format!("dl-{}.part", "a".repeat(64)),
            format!("dl-{}.ivf", "f".repeat(64)),
            format!("dl-{}", "9".repeat(64)),
            format!("dl-{}.part", "8".repeat(64)),
        ];
        for name in &names {
            fs::write(incoming.join(name), b"x").unwrap();
        }
        fs::create_dir_all(incoming.join("stale-dir")).unwrap();
        let model = "8".repeat(64);
        remove_foreign_downloads(&incoming, &[&plan], &[&model]);
        let mut left: Vec<String> = fs::read_dir(&incoming)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, [names[3].clone(), names[0].clone(), names[1].clone()]);
        remove_foreign_downloads(&incoming, &[], &[]);
        assert_eq!(fs::read_dir(&incoming).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A client whose first `busy` answers are HTTP 503, whose next `cuts` downloads drop after
    /// `step` bytes, and which then serves whole; `whole` ignores a range.
    #[derive(Default)]
    struct Flaky {
        body: Vec<u8>,
        busy: Mutex<usize>,
        cuts: Mutex<usize>,
        step: usize,
        whole: bool,
        local: bool,
        ranges: Mutex<Vec<Option<String>>>,
    }

    impl HttpClient for Flaky {
        fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
            let range = request
                .headers
                .iter()
                .find(|(n, _)| n == "Range")
                .map(|(_, v)| v.clone());
            self.ranges.lock().unwrap().push(range.clone());
            let mut busy = self.busy.lock().unwrap();
            if *busy > 0 {
                *busy -= 1;
                return Ok(HttpResponse {
                    status: 503,
                    headers: Vec::new(),
                    body: Box::new(std::io::empty()),
                });
            }
            let from = range
                .filter(|_| !self.whole)
                .and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse().ok())
                .unwrap_or(0usize);
            let rest = self.body[from..].to_vec();
            let mut cuts = self.cuts.lock().unwrap();
            let body: Box<dyn Read + Send> = if *cuts > 0 {
                *cuts -= 1;
                Box::new(std::io::Cursor::new(rest[..self.step].to_vec()).chain(Cut))
            } else {
                Box::new(std::io::Cursor::new(rest))
            };
            Ok(HttpResponse {
                status: if from > 0 { 206 } else { 200 },
                headers: Vec::new(),
                body,
            })
        }

        fn is_local_source(&self) -> bool {
            self.local
        }
    }

    struct Cut;

    impl Read for Cut {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
        }
    }

    /// `_withNetworkRetry`: a download the network cuts off is taken up again from where it
    /// got to after each wait, for as long as that brings it further, then given up as the
    /// network's; a local source never.
    #[test]
    fn a_cut_download_is_tried_again_from_where_it_stopped() {
        let dir = scratch("retry");
        let path = dir.join("incoming").join("x.part");
        let never = CancellationToken::new();
        let fetch = |client: &Flaky, on_read: &mut dyn FnMut(u64, u64)| {
            let mut part = Part::open(path.clone(), &never).unwrap();
            let delays = [Duration::from_millis(1); 3];
            fetch_with_retries(client, "u", &mut part, on_read, &never, &delays)
                .map(|()| part.sha256())
        };
        let body: Vec<u8> = (0u8..32).collect();
        let flaky = |cuts, step| Flaky {
            body: body.clone(),
            cuts: Mutex::new(cuts),
            step,
            ..Default::default()
        };
        let sent = |client: &Flaky| client.ranges.lock().unwrap().len();

        // More cuts than waits, each a little further.
        let client = flaky(6, 3);
        let (mut read, mut at) = (0, 0);
        let sha = fetch(&client, &mut |n, len| {
            read += n;
            at = len;
        })
        .unwrap();
        assert_eq!(fs::read(&path).unwrap(), body);
        assert_eq!(sha, sha256_of(&path, &never).unwrap());
        assert_eq!((read, at), (32, 32));
        assert_eq!(
            client.ranges.lock().unwrap()[..3],
            [None, Some("bytes=3-".into()), Some("bytes=6-".into())]
        );
        assert_eq!(sent(&client), 7);

        // Cuts that bring nothing: the waits run out.
        fs::remove_file(&path).unwrap();
        let client = flaky(9, 0);
        let error = fetch(&client, &mut |_, _| {}).unwrap_err();
        assert!(matches!(error, Error::Network(_)), "{error:?}");
        assert_eq!(sent(&client), 4);

        // Nor do the same bytes again from a server that ignores ranges.
        fs::remove_file(&path).unwrap();
        let client = Flaky {
            whole: true,
            ..flaky(9, 3)
        };
        let error = fetch(&client, &mut |_, _| {}).unwrap_err();
        assert!(matches!(error, Error::Network(_)), "{error:?}");
        assert_eq!(sent(&client), 4);

        fs::remove_file(&path).unwrap();
        let client = Flaky {
            local: true,
            ..flaky(1, 3)
        };
        let error = fetch(&client, &mut |_, _| {}).unwrap_err();
        assert!(matches!(error, Error::Network(_)), "{error:?}");
        assert_eq!(sent(&client), 1);

        // A server that fails for a while, over a part an earlier check left.
        let client = Flaky {
            busy: Mutex::new(2),
            ..flaky(0, 0)
        };
        let sha = fetch(&client, &mut |_, _| {}).unwrap();
        assert_eq!(fs::read(&path).unwrap(), body);
        assert_eq!(sha, sha256_of(&path, &never).unwrap());
        assert_eq!(sent(&client), 3);

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            wait(Duration::from_secs(60), &cancelled),
            Err(Error::Cancelled)
        ));
        assert!(matches!(
            sha256_of(&path, &cancelled),
            Err(Error::Cancelled)
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
