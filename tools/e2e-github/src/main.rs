//! A device against real GitHub, through the public API only: an empty vectors directory
//! updated to a library version's published keyed base, then to the next version, which must
//! arrive as its delta chain. Search is checked after each step against the text of a
//! `seforim.db` of the newer version (the device itself reads no text). A delta that carries a
//! retrain must have it applied in the same step; the step reports whether one was.
//!
//! The catalogue is a test copy of Otzaria's, served to the engine at a URL of its own: the
//! recommended profile as published (same model files and digests), with its
//! `vectorReleasePrefix` replaced. Everything else (model, releases, assets) comes from
//! github.com and api.github.com.
//!
//! ```text
//! E2E_DIR=<device dir> OTZARIA_ONNX_RUNTIME=<libonnxruntime> E2E_SEFORIM_DB=<seforim.db of the newer version> \
//!   cargo run --release -p e2e-github --features faiss-ivf -- base|delta|all
//! ```
//!
//! Optional: `E2E_CATALOG` (default the catalogue the API tests carry), `E2E_PREFIX`
//! (`vectors-daas-e2etest-`), `E2E_REPO` (`Otzaria/SeforimLibrary`), `E2E_BASE_TAG`
//! (`v43-20261212161059`), `E2E_DELTA_TAG` (`v44-20261218123905`), `E2E_QUERIES` (lines
//! queried per check, 24). `base` needs an empty `E2E_DIR`; `delta` continues the device
//! `base` left there. `faults` plays what can go wrong while the model downloads (no
//! network, a missing asset, a bad checksum, a dropped connection), each to fail cleanly,
//! then installs the base on the retry. `disk-full` expects the update to fail on a volume
//! the caller filled; `retry` then installs the base once room is made.

use line_keys::KeyFile;
use seforim_semantic::http::Method;
use seforim_semantic::resolver::key_file_path;
use seforim_semantic::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const CATALOG_URL: &str = "https://catalog.e2etest.invalid/semantic/catalog.json";
/// A line counts as found when it is among this many hits.
const TOP: usize = 10;
/// Lines shorter than this make vague queries.
const MIN_QUERY_CHARS: usize = 60;

type Res<T> = std::result::Result<T, String>;

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn required(name: &str) -> Res<String> {
    std::env::var(name).map_err(|_| format!("{name} is not set; see the module docs"))
}

/// One request the engine made, with the bytes its body gave.
#[derive(Debug, Clone)]
struct Logged {
    method: &'static str,
    url: String,
    status: u16,
    range: Option<String>,
    bytes: Arc<Mutex<u64>>,
}

/// A failure the client plays, on the URLs ending with `/<name>`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Every request, the catalogue's too, fails to connect.
    Offline,
    /// The asset answers 404, as GitHub does for a missing one.
    Missing(&'static str),
    /// One byte of the body flipped.
    Corrupt(&'static str),
    /// The connection drops after this many bytes of the body.
    Cut(&'static str, u64),
}

/// HTTPS on the network, but the test catalogue from memory; every request logged.
struct Client {
    catalog: Vec<u8>,
    log: Arc<Mutex<Vec<Logged>>>,
    fault: Mutex<Fault>,
}

struct Counting {
    inner: Box<dyn Read + Send>,
    bytes: Arc<Mutex<u64>>,
    /// Flip the byte at this offset.
    corrupt_at: Option<u64>,
    /// Fail once this many bytes have been given.
    cut_at: Option<u64>,
}

impl Read for Counting {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let at = *self.bytes.lock().unwrap();
        if self.cut_at.is_some_and(|cut| at >= cut) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "e2e: connection dropped",
            ));
        }
        let room = self
            .cut_at
            .map_or(buf.len(), |cut| buf.len().min((cut - at) as usize));
        let n = self.inner.read(&mut buf[..room])?;
        if let Some(c) = self.corrupt_at {
            if c >= at && c < at + n as u64 {
                buf[(c - at) as usize] ^= 0xff;
            }
        }
        *self.bytes.lock().unwrap() += n as u64;
        Ok(n)
    }
}

impl Client {
    /// With `E2E_GITHUB_TOKEN`, API calls carry it: a hosted runner shares its address, and
    /// with it GitHub's anonymous rate limit, with every other job. Downloads go as the app
    /// sends them.
    fn authorized(&self, request: &HttpRequest) -> HttpRequest {
        let mut request = request.clone();
        if let Ok(token) = std::env::var("E2E_GITHUB_TOKEN") {
            if request.url.starts_with("https://api.github.com/") && !token.is_empty() {
                request
                    .headers
                    .push(("Authorization".into(), format!("Bearer {token}")));
            }
        }
        request
    }
}

impl HttpClient for Client {
    fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
        let method = match request.method {
            Method::Get => "GET",
            Method::Head => "HEAD",
        };
        let fault = *self.fault.lock().unwrap();
        let hit = |name: &str| request.url.ends_with(&format!("/{name}"));
        let range = request
            .headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case("range"))
            .map(|(_, v)| v.clone());
        if fault == Fault::Offline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "e2e: offline",
            ));
        }
        let response = if matches!(fault, Fault::Missing(n) if hit(n)) {
            HttpResponse {
                status: 404,
                headers: vec![("x-github-request-id".into(), "E2E:1".into())],
                body: Box::new(std::io::empty()),
            }
        } else if request.url == CATALOG_URL {
            HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: Box::new(std::io::Cursor::new(self.catalog.clone())),
            }
        } else {
            HttpsClient.send(&self.authorized(request))?
        };
        let bytes = Arc::new(Mutex::new(0));
        self.log.lock().unwrap().push(Logged {
            method,
            url: request.url.clone(),
            status: response.status,
            range,
            bytes: bytes.clone(),
        });
        let corrupt_at = matches!(fault, Fault::Corrupt(n) if hit(n)).then_some(4096);
        let cut_at = match fault {
            Fault::Cut(n, after) if hit(n) => Some(after),
            _ => None,
        };
        Ok(HttpResponse {
            status: response.status,
            headers: response.headers,
            body: Box::new(Counting {
                inner: response.body,
                bytes,
                corrupt_at,
                cut_at,
            }),
        })
    }
}

struct Setup {
    dir: PathBuf,
    ort: PathBuf,
    db: String,
    prefix: String,
    repo: String,
    base_tag: String,
    delta_tag: String,
    queries: usize,
    /// The model graph's size, as the catalogue states it.
    graph_size: u64,
    client: Arc<Client>,
}

fn version_of(tag: &str) -> Res<u32> {
    tag.strip_prefix('v')
        .and_then(|t| t.split('-').next())
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("{tag} is not v<N>-<timestamp>"))
}

/// The catalogue at `path` with its recommended profile alone, under `prefix`.
fn test_catalogue(path: &str, prefix: &str) -> Res<(Vec<u8>, u64)> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut catalogue: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let recommended = catalogue["recommended"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let profiles = catalogue["profiles"]
        .as_array_mut()
        .ok_or("the catalogue has no profiles")?;
    profiles.retain(|p| p["id"] == recommended.as_str());
    let profile = profiles
        .first_mut()
        .ok_or_else(|| format!("no profile {recommended}"))?;
    println!(
        "catalogue: profile {recommended}, prefix {} -> {prefix}, model {}",
        profile["vectorReleasePrefix"], profile["baseUrl"]
    );
    profile["vectorReleasePrefix"] = prefix.into();
    let graph_size = profile["graph"]["size"]
        .as_u64()
        .ok_or("the profile's graph has no size")?;
    Ok((serde_json::to_vec(&catalogue).unwrap(), graph_size))
}

impl Setup {
    fn from_env() -> Res<Self> {
        let prefix = env_or("E2E_PREFIX", "vectors-daas-e2etest-");
        let catalog = env_or(
            "E2E_CATALOG",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../crates/api/tests/data/otzaria_catalog.json"
            ),
        );
        let (catalog, graph_size) = test_catalogue(&catalog, &prefix)?;
        Ok(Self {
            dir: required("E2E_DIR")?.into(),
            ort: required("OTZARIA_ONNX_RUNTIME")?.into(),
            db: required("E2E_SEFORIM_DB")?,
            repo: env_or("E2E_REPO", "Otzaria/SeforimLibrary"),
            base_tag: env_or("E2E_BASE_TAG", "v43-20261212161059"),
            delta_tag: env_or("E2E_DELTA_TAG", "v44-20261218123905"),
            graph_size,
            queries: env_or("E2E_QUERIES", "24")
                .parse()
                .map_err(|_| "E2E_QUERIES")?,
            client: Arc::new(Client {
                catalog,
                log: Default::default(),
                fault: Mutex::new(Fault::None),
            }),
            prefix,
        })
    }

    fn update(&self, tag: &str) -> Res<UpdateOutcome> {
        self.update_with(tag, true)
    }

    /// `retry`: the app's tries again of a download the network cut; without them it fails.
    fn update_with(&self, tag: &str, retry: bool) -> Res<UpdateOutcome> {
        self.client.log.lock().unwrap().clear();
        let mut request = UpdateRequest::new(
            &self.dir,
            version_of(tag)?,
            CATALOG_URL,
            ReleaseSource {
                api_base: format!("https://api.github.com/repos/{}", self.repo),
                web_base: Some(format!("https://github.com/{}", self.repo)),
                cached_releases: None,
            },
        );
        request.library_tag = Some(tag.to_string());
        request.client = Some(self.client.clone());
        if !retry {
            request.network_retry_delays.clear();
        }
        let started = Instant::now();
        let update = Engine::check_for_updates(request);
        let outcome = update.wait().map_err(|e| {
            self.report_requests();
            format!("update to {tag}: {e}")
        })?;
        println!(
            "update to {tag}: {:.1} s, {} B downloaded",
            started.elapsed().as_secs_f64(),
            outcome.downloaded_bytes
        );
        println!("{}", serde_json::to_string_pretty(&outcome).unwrap());
        Ok(outcome)
    }

    /// The bytes each request's body gave, by URL; the total.
    fn report_requests(&self) -> (Vec<(String, u64)>, u64) {
        let log = self.client.log.lock().unwrap();
        let mut total = 0;
        let mut rows = Vec::new();
        for entry in log.iter() {
            let bytes = *entry.bytes.lock().unwrap();
            total += bytes;
            let range = entry
                .range
                .as_deref()
                .map(|r| format!(" [Range {r}]"))
                .unwrap_or_default();
            println!(
                "  {} {} {}{range} {bytes} B",
                entry.method, entry.status, entry.url
            );
            rows.push((entry.url.clone(), bytes));
        }
        (rows, total)
    }

    fn open(&self) -> Res<Engine> {
        let mut request = OpenRequest::new(&self.dir);
        request.onnx_runtime = Some(self.ort.clone());
        Engine::open(request).map_err(|e| format!("open: {e}"))
    }

    /// The published sizes of `release_tag`'s assets.
    fn release_assets(&self, release_tag: &str) -> Res<BTreeMap<String, u64>> {
        let url = format!(
            "https://api.github.com/repos/{}/releases/tags/{release_tag}",
            self.repo
        );
        let mut request = HttpRequest {
            method: Method::Get,
            url: url.clone(),
            headers: vec![("User-Agent".into(), "otzaria".into())],
            follow_redirects: true,
            timeout: None,
        };
        request
            .headers
            .push(("Accept".into(), "application/vnd.github+json".into()));
        let response = HttpsClient
            .send(&self.client.authorized(&request))
            .map_err(|e| format!("{url}: {e}"))?;
        if response.status != 200 {
            return Err(format!("{url}: HTTP {}", response.status));
        }
        let mut body = String::new();
        let mut reader = response.body;
        reader
            .read_to_string(&mut body)
            .map_err(|e| e.to_string())?;
        let json: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        Ok(json["assets"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|a| {
                (
                    a["name"].as_str().unwrap_or_default().to_string(),
                    a["size"].as_u64().unwrap_or(0),
                )
            })
            .collect())
    }
}

/// A line to query: its book, line and window-0 text in the newer library.
#[derive(Debug, Clone)]
struct Probe {
    book: i64,
    line: usize,
    text: String,
}

/// Each line of `book` in `db`: its window-0 text and key.
fn book_lines(lib: &mut host_sim::Library, book: i64) -> Res<Vec<Option<(String, u64)>>> {
    let mut lines: Vec<Option<(String, u64)>> =
        vec![None; lib.line_count(book).map_err(|e| e.0)? as usize];
    lib.for_each_window(book, |w| {
        if w.window == 0 {
            let key = seforim_text::key(&w.text);
            if let Some(slot) = lines.get_mut(w.row as usize) {
                *slot = Some((w.text, key));
            }
        }
    })
    .map_err(|e| format!("book {book}: {}", e.0))?;
    Ok(lines)
}

/// Up to `per_book` probes of `book`: lines `want` accepts (by line and newer key), of
/// `min_chars` or more, spread through the book.
fn probes_of(
    lib: &mut host_sim::Library,
    book: i64,
    per_book: usize,
    min_chars: usize,
    want: &dyn Fn(usize, u64) -> bool,
) -> Res<Vec<Probe>> {
    let lines = book_lines(lib, book)?;
    let fit: Vec<Probe> = lines
        .into_iter()
        .enumerate()
        .filter_map(|(line, l)| {
            let (text, key) = l?;
            (text.chars().count() >= min_chars && want(line, key)).then_some(Probe {
                book,
                line,
                text,
            })
        })
        .collect();
    let step = (fit.len() / per_book.max(1)).max(1);
    Ok(fit.into_iter().step_by(step).take(per_book).collect())
}

/// Every hit names a window `keys` holds, best first, once.
fn check_hits(keys: &KeyFile, hits: &[SearchHit]) -> Res<()> {
    let mut seen = std::collections::HashSet::new();
    for pair in hits.windows(2) {
        if pair[0].score < pair[1].score {
            return Err(format!("hits out of order: {pair:?}"));
        }
    }
    for hit in hits {
        if !seen.insert((hit.book_id, hit.line_index)) {
            return Err(format!("{hit:?} twice"));
        }
        let book = keys
            .find(hit.book_id as i64)
            .ok_or_else(|| format!("{hit:?}: no such book in v{}", keys.library_version()))?;
        let block = keys.block(book);
        let line = hit.line_index as usize;
        if line >= block.lines() || usize::from(hit.window) >= block.windows(line).len() {
            return Err(format!("{hit:?}: no such line or window"));
        }
    }
    Ok(())
}

/// Each probe searched; how many came back among the top hits.
fn search_probes(engine: &Engine, keys: &KeyFile, what: &str, probes: &[Probe]) -> Res<usize> {
    let never = CancellationToken::new();
    let mut found = 0;
    let started = Instant::now();
    for p in probes {
        let mut request = SearchRequest::new(p.text.as_str());
        request.k = TOP;
        let result = engine
            .search(&request, &never)
            .map_err(|e| format!("search: {e}"))?;
        if !result.semantic_available {
            return Err(format!(
                "semantic unavailable: {:?}",
                result.fallback_reason
            ));
        }
        check_hits(keys, &result.hits)?;
        let rank = result
            .hits
            .iter()
            .position(|h| h.book_id as i64 == p.book && h.line_index as usize == p.line);
        if rank.is_some() {
            found += 1;
        } else {
            println!(
                "  {what}: {}:{} not in the top {TOP} (top {:?})",
                p.book,
                p.line,
                result.hits.first()
            );
        }
    }
    println!(
        "{what}: {found}/{} lines found among the top {TOP} ({:.0} ms a search)",
        probes.len(),
        started.elapsed().as_secs_f64() * 1000.0 / probes.len().max(1) as f64
    );
    Ok(found)
}

fn copy_of_keys(setup: &Setup, version: u32) -> PathBuf {
    setup.dir.with_file_name(format!(
        "{}-keys-v{version}.olk",
        setup.dir.file_name().unwrap().to_string_lossy()
    ))
}

/// Nothing installed at `dir`: no vector set, no model.
fn nothing_installed(setup: &Setup) -> Res<()> {
    if Engine::vectors_info(&setup.dir)
        .map_err(|e| format!("vectors_info: {e}"))?
        .is_some()
    {
        return Err("a vector set is installed".into());
    }
    let models = seforim_semantic::model::models_dir(&setup.dir);
    let installed: Vec<String> = std::fs::read_dir(&models)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !n.starts_with('.'))
        .collect();
    println!("  models/: {installed:?}");
    Ok(())
}

/// One update to the base, trying each download once, that must fail under `fault`; the
/// error, and nothing installed.
/// `expect` is what the error must say (any one of them): a failure for another reason, such
/// as GitHub's rate limit, is no pass.
fn must_fail(setup: &Setup, what: &str, fault: Fault, expect: &[&str]) -> Res<()> {
    *setup.client.fault.lock().unwrap() = fault;
    let result = setup.update_with(&setup.base_tag, false);
    *setup.client.fault.lock().unwrap() = Fault::None;
    match result {
        Ok(outcome) => Err(format!("FAIL {what}: the update succeeded: {outcome:?}")),
        Err(e) if !expect.iter().any(|x| e.contains(x)) => Err(format!(
            "FAIL {what}: failed for another reason than {expect:?}: {e}"
        )),
        Err(e) => {
            println!("PASS {what}: failed cleanly: {e}");
            nothing_installed(setup)
        }
    }
}

/// What can go wrong while the model downloads, each followed by the next attempt; then the
/// base installs on the retry, resuming the cut download.
fn faults(setup: &Setup) -> Res<()> {
    if std::fs::read_dir(&setup.dir).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!("{} is not empty", setup.dir.display()));
    }
    std::fs::create_dir_all(&setup.dir).map_err(|e| e.to_string())?;
    const CUT: u64 = 40 << 20;
    must_fail(setup, "no network", Fault::Offline, &["catalogue"])?;
    must_fail(
        setup,
        "interrupted download",
        Fault::Cut("model.onnx", CUT),
        &["connection dropped"],
    )?;
    // The next attempt resumes the cut file, then fails on another.
    must_fail(
        setup,
        "missing asset",
        Fault::Missing("tokenizer.json"),
        &["tokenizer.json: HTTP 404"],
    )?;
    let resumed = fetched(setup, "model.onnx");
    println!("model.onnx after the cut (Range, bytes): {resumed:?}");
    let expected = (Some(format!("bytes={CUT}-")), setup.graph_size - CUT);
    if resumed != [expected.clone()] {
        return Err(format!(
            "FAIL resume: model.onnx should resume at {CUT} for {} B, got {resumed:?}",
            expected.1
        ));
    }
    println!("PASS resume: the cut model.onnx resumed at {CUT} B");
    must_fail(
        setup,
        "bad checksum",
        Fault::Corrupt("tokenizer.json"),
        &["SHA-256 is"],
    )?;
    no_refetch(setup, "after the bad checksum")?;
    base(setup, false)?;
    no_refetch(setup, "on the retry that installed")?;
    Ok(())
}

/// The requests for `name` the last update made: their Range and the bytes they gave.
fn fetched(setup: &Setup, name: &str) -> Vec<(Option<String>, u64)> {
    let log = setup.client.log.lock().unwrap();
    log.iter()
        .filter(|e| e.method == "GET" && e.url.ends_with(&format!("/{name}")))
        .map(|e| (e.range.clone(), *e.bytes.lock().unwrap()))
        .collect()
}

/// The verified model graph is not downloaded again.
fn no_refetch(setup: &Setup, when: &str) -> Res<()> {
    let again = fetched(setup, "model.onnx");
    if !again.is_empty() {
        return Err(format!(
            "FAIL: model.onnx downloaded again {when}: {again:?}"
        ));
    }
    println!("PASS: model.onnx not downloaded again {when}");
    Ok(())
}

/// The update on a volume too full for the model: it must fail cleanly (the caller frees room
/// and runs `retry`).
fn disk_full(setup: &Setup) -> Res<()> {
    std::fs::create_dir_all(&setup.dir).map_err(|e| e.to_string())?;
    // ENOSPC (28) on Linux, ERROR_DISK_FULL (112) on Windows, or the engine's own space check
    must_fail(
        setup,
        "disk full",
        Fault::None,
        &["os error 28", "os error 112", "space", "disk"],
    )
}

fn base(setup: &Setup, fresh: bool) -> Res<()> {
    let version = version_of(&setup.base_tag)?;
    if !fresh {
        nothing_installed(setup)?;
    } else if std::fs::read_dir(&setup.dir).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!(
            "{} is not empty: base starts from an empty device",
            setup.dir.display()
        ));
    }
    std::fs::create_dir_all(&setup.dir).map_err(|e| e.to_string())?;
    let outcome = setup.update(&setup.base_tag)?;
    let (_, total) = setup.report_requests();
    let expected = format!("{}{}", setup.prefix, setup.base_tag);
    let tags: Vec<&str> = outcome
        .packages
        .iter()
        .map(|p| p.release_tag.as_str())
        .collect();
    if tags != [expected.as_str()] || outcome.to != Some(version) || outcome.from.is_some() {
        return Err(format!(
            "expected the base {expected} alone, from nothing to v{version}"
        ));
    }
    let model = outcome.model.as_ref().ok_or("no model in the outcome")?;
    println!(
        "PASS base: {expected} installed; model {} {} downloaded {}; {total} B over the wire",
        model.family_id, model.quantization, model.downloaded
    );
    let keys_path = key_file_path(&setup.dir, version);
    std::fs::copy(&keys_path, copy_of_keys(setup, version)).map_err(|e| e.to_string())?;
    let keys = KeyFile::open(&keys_path).map_err(|e| e.to_string())?;

    let started = Instant::now();
    let engine = setup.open()?;
    let info = engine.info().map_err(|e| e.to_string())?;
    println!("open: {:.2} s, {info:?}", started.elapsed().as_secs_f64());
    if engine.library_version().map_err(|e| e.to_string())? != version {
        return Err("the engine reports another library version".into());
    }

    // Lines whose text the newer library still has: their key in this key file is the newer text's.
    let mut lib = host_sim::Library::open(&setup.db).map_err(|e| e.0)?;
    let books: Vec<usize> = (0..keys.books().len())
        .filter(|&i| keys.books()[i].windows > 0)
        .collect();
    let mut probes = Vec::new();
    let step = (books.len() / setup.queries.max(1)).max(1);
    for &i in books.iter().step_by(step) {
        if probes.len() >= setup.queries {
            break;
        }
        let id = keys.books()[i].id;
        let block = keys.block(i);
        probes.extend(probes_of(
            &mut lib,
            id,
            1,
            MIN_QUERY_CHARS,
            &|line, key| line < block.lines() && block.first_key(line) == Some(key),
        )?);
    }
    let found = search_probes(&engine, &keys, "base search", &probes)?;
    if probes.is_empty() || found * 10 < probes.len() * 9 {
        return Err(format!("base search found {found}/{}", probes.len()));
    }
    println!("PASS base search");
    Ok(())
}

struct KeyDiff {
    added: Vec<i64>,
    removed: Vec<i64>,
    changed: Vec<i64>,
    unchanged: usize,
}

fn diff(old: &KeyFile, new: &KeyFile) -> KeyDiff {
    let mut d = KeyDiff {
        added: Vec::new(),
        removed: Vec::new(),
        changed: Vec::new(),
        unchanged: 0,
    };
    let block_eq = |a: line_keys::BookBlock<'_>, b: line_keys::BookBlock<'_>| {
        a.lines() == b.lines() && a.keys == b.keys && a.ordinals == b.ordinals
    };
    for (i, e) in old.books().iter().enumerate() {
        match new.find(e.id) {
            Some(j) if new.books()[j].windows > 0 || e.windows == 0 => {
                if block_eq(old.block(i), new.block(j)) {
                    d.unchanged += 1;
                } else {
                    d.changed.push(e.id);
                }
            }
            _ if e.windows > 0 => d.removed.push(e.id),
            _ => {}
        }
    }
    for e in new.books() {
        if e.windows > 0 && old.find(e.id).is_none_or(|i| old.books()[i].windows == 0) {
            d.added.push(e.id);
        }
    }
    d
}

fn delta(setup: &Setup) -> Res<()> {
    let from = version_of(&setup.base_tag)?;
    let version = version_of(&setup.delta_tag)?;
    let installed = Engine::vectors_info(&setup.dir)
        .map_err(|e| e.to_string())?
        .ok_or("nothing installed: run base first")?;
    if installed.library_version != from {
        return Err(format!(
            "the device holds v{}, not v{from}",
            installed.library_version
        ));
    }
    let base_tag = format!("{}{}", setup.prefix, setup.delta_tag);
    let delta_tag = format!("{}delta-{}", setup.prefix, setup.delta_tag);
    let base_assets = setup.release_assets(&base_tag)?;
    let delta_assets = setup.release_assets(&delta_tag)?;
    let sum = |m: &BTreeMap<String, u64>| m.values().sum::<u64>();
    println!(
        "published {base_tag}: {} B {base_assets:?}",
        sum(&base_assets)
    );
    println!(
        "published {delta_tag}: {} B {delta_assets:?}",
        sum(&delta_assets)
    );

    let outcome = setup.update(&setup.delta_tag)?;
    let (rows, total) = setup.report_requests();
    let tags: Vec<&str> = outcome
        .packages
        .iter()
        .map(|p| p.release_tag.as_str())
        .collect();
    if tags != [delta_tag.as_str()] || outcome.from != Some(from) || outcome.to != Some(version) {
        return Err(format!(
            "FAIL: expected the delta {delta_tag} alone, v{from} -> v{version}; got {tags:?}"
        ));
    }
    // The target's manifest is read to locate it (its identity, and what a delta must match);
    // any other file of the base is a fall back to it.
    let base_downloads: Vec<&(String, u64)> = rows
        .iter()
        .filter(|(url, _)| {
            url.contains(&format!("/releases/download/{base_tag}/"))
                && !url.ends_with(".manifest.json")
        })
        .collect();
    if !base_downloads.is_empty() {
        return Err(format!(
            "FAIL: the base was downloaded too: {base_downloads:?}"
        ));
    }
    let downloaded: u64 = rows
        .iter()
        .filter(|(url, _)| url.contains("/releases/download/"))
        .map(|(_, b)| b)
        .sum();
    for (url, bytes) in rows
        .iter()
        .filter(|(u, _)| u.contains("/releases/download/"))
    {
        println!(
            "  asset {} {bytes} B",
            url.rsplit('/').next().unwrap_or(url)
        );
    }
    println!(
        "PASS delta: {delta_tag} installed; release assets downloaded {downloaded} B ({total} B with API calls), \
         the base would be {} B ({:.2}%)",
        sum(&base_assets),
        100.0 * downloaded as f64 / sum(&base_assets).max(1) as f64
    );
    // A delta that carries a retrain installs it in the same step; search below runs on it.
    let carried = delta_assets
        .keys()
        .find(|name| name.ends_with(release_assets::RETRAIN_MANIFEST_SUFFIX));
    match (carried, &outcome.packages[0].retrain) {
        (Some(name), None) => {
            return Err(format!(
                "FAIL: {delta_tag} carries {name}, and no retrain was applied"
            ))
        }
        (None, Some(id)) => {
            return Err(format!(
                "FAIL: retrain {id} applied, and {delta_tag} carries none"
            ))
        }
        (_, Some(id)) => println!("PASS retrain: {id} applied after the delta"),
        (None, None) => println!("retrain: none in {delta_tag}"),
    }

    let old = KeyFile::open(&copy_of_keys(setup, from)).map_err(|e| e.to_string())?;
    let new = KeyFile::open(&key_file_path(&setup.dir, version)).map_err(|e| e.to_string())?;
    let d = diff(&old, &new);
    println!(
        "key files v{from} -> v{version}: {} unchanged, {} changed, {} added, {} removed",
        d.unchanged,
        d.changed.len(),
        d.added.len(),
        d.removed.len()
    );
    let engine = setup.open()?;
    if engine.library_version().map_err(|e| e.to_string())? != version {
        return Err("the engine reports another library version".into());
    }
    let mut lib = host_sim::Library::open(&setup.db).map_err(|e| e.0)?;

    // Changed lines, by their new text.
    let mut changed = Vec::new();
    let per = (setup.queries / d.changed.len().max(1)).max(1);
    for &id in &d.changed {
        if changed.len() >= setup.queries {
            break;
        }
        let i = old.find(id).expect("in the old file");
        let block = old.block(i);
        // Every changed line, however short: these are what the delta must get right.
        changed.extend(probes_of(&mut lib, id, per, 1, &|line, key| {
            line >= block.lines() || block.first_key(line) != Some(key)
        })?);
    }
    let found_changed = search_probes(&engine, &new, "changed lines", &changed)?;

    // Added books.
    let mut added = Vec::new();
    let per = (setup.queries / d.added.len().max(1)).max(1);
    for &id in &d.added {
        if added.len() >= setup.queries {
            break;
        }
        added.extend(probes_of(&mut lib, id, per, 1, &|_, _| true)?);
    }
    let found_added = search_probes(&engine, &new, "added books", &added)?;

    // Removed books: nothing of theirs comes back, filtered or not.
    let never = CancellationToken::new();
    let mut leaked = 0;
    if !d.removed.is_empty() {
        let mut request = SearchRequest::new("ויאמר משה אל העם");
        request.k = 50;
        request.books = Some(d.removed.iter().map(|&b| b as u64).collect());
        leaked += engine
            .search(&request, &never)
            .map_err(|e| e.to_string())?
            .hits
            .len();
        for p in changed.iter().chain(&added) {
            let mut request = SearchRequest::new(p.text.as_str());
            request.k = 50;
            let hits = engine
                .search(&request, &never)
                .map_err(|e| e.to_string())?
                .hits;
            leaked += hits
                .iter()
                .filter(|h| d.removed.contains(&(h.book_id as i64)))
                .count();
        }
    }
    println!(
        "removed books: {} hit(s) from {} removed book(s)",
        leaked,
        d.removed.len()
    );

    let mut failures = Vec::new();
    if !d.changed.is_empty() && changed.is_empty() {
        failures.push("changed books, but no changed line to query".into());
    }
    if !d.added.is_empty() && added.is_empty() {
        failures.push("added books, but no line of theirs to query".into());
    }
    if found_changed * 10 < changed.len() * 9 {
        failures.push(format!(
            "changed lines found {found_changed}/{}",
            changed.len()
        ));
    }
    if found_added * 10 < added.len() * 9 {
        failures.push(format!("added books found {found_added}/{}", added.len()));
    }
    if leaked > 0 {
        failures.push(format!("{leaked} hit(s) from removed books"));
    }
    if failures.is_empty() {
        println!("PASS delta search");
        Ok(())
    } else {
        Err(format!("FAIL delta search: {}", failures.join("; ")))
    }
}

fn main() {
    let step = std::env::args().nth(1).unwrap_or_default();
    let run = || -> Res<()> {
        let setup = Setup::from_env()?;
        match step.as_str() {
            "base" => base(&setup, true),
            "retry" => base(&setup, false),
            "faults" => faults(&setup),
            "disk-full" => disk_full(&setup),
            "delta" => delta(&setup),
            "all" => base(&setup, true).and_then(|()| delta(&setup)),
            _ => Err("usage: e2e-github base|retry|faults|disk-full|delta|all".into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
