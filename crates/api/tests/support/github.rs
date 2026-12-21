//! A stand-in for GitHub, the catalogue's host and the model's, on a local port: the client
//! sends every `https://<host>/<path>` it is asked for to `/<host>/<path>` here, as a mirror
//! answers the app's URLs from elsewhere.
#![allow(dead_code)]

use seforim_semantic::http::Method;
use seforim_semantic::{HttpClient, HttpRequest, HttpResponse};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

pub const OWNER_REPO: &str = "Otzaria/otzaria-semantic-search";
pub const API_BASE: &str = "https://api.github.com/repos/Otzaria/otzaria-semantic-search";
pub const WEB_BASE: &str = "https://github.com/Otzaria/otzaria-semantic-search";
pub const CATALOG_URL: &str = "https://catalog.test/semantic/catalog.json";

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Default)]
struct State {
    /// Newest first, as GitHub lists them.
    releases: Vec<Value>,
    /// `<host>/<path>` → bytes.
    files: HashMap<String, Vec<u8>>,
    /// Every request, as `METHOD <host>/<path>[?query]`.
    log: Vec<String>,
    api_down: bool,
}

#[derive(Clone)]
pub struct FakeGithub {
    state: Arc<Mutex<State>>,
    port: u16,
}

/// One asset to publish: its name and bytes; `digest` false leaves GitHub's `digest` out.
pub struct Asset {
    pub name: String,
    pub bytes: Vec<u8>,
    pub digest: bool,
}

impl Asset {
    pub fn new(name: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            bytes,
            digest: true,
        }
    }
}

impl FakeGithub {
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let state: Arc<Mutex<State>> = Default::default();
        let served = Arc::clone(&state);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let state = Arc::clone(&served);
                std::thread::spawn(move || {
                    let _ = handle(stream, &state);
                });
            }
        });
        Self { state, port }
    }

    pub fn client(&self) -> Arc<dyn HttpClient> {
        client_on(self.port)
    }

    /// The port it answers on, for another process's [`client_on`].
    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn put(&self, url: &str, bytes: Vec<u8>) {
        let key = url.strip_prefix("https://").unwrap().to_string();
        self.state.lock().unwrap().files.insert(key, bytes);
    }

    pub fn remove(&self, url: &str) {
        let key = url.strip_prefix("https://").unwrap();
        self.state.lock().unwrap().files.remove(key);
    }

    pub fn set_api_down(&self, down: bool) {
        self.state.lock().unwrap().api_down = down;
    }

    pub fn log(&self) -> Vec<String> {
        self.state.lock().unwrap().log.clone()
    }

    pub fn clear_log(&self) {
        self.state.lock().unwrap().log.clear();
    }

    /// A library release `tag` with no assets, as the library's own releases are listed.
    pub fn publish_library(&self, tag: &str) {
        self.publish(tag, None, Vec::new(), false);
    }

    /// Publishes `tag` with `assets` and `notes` as GitHub would answer for it; the newest
    /// first in the list. Returns its JSON.
    pub fn publish(
        &self,
        tag: &str,
        notes: Option<String>,
        assets: Vec<Asset>,
        prerelease: bool,
    ) -> Value {
        let mut state = self.state.lock().unwrap();
        let id = state.releases.len() as u64 + 1;
        let assets: Vec<Value> = assets
            .into_iter()
            .enumerate()
            .map(|(i, asset)| {
                let url = format!("{WEB_BASE}/releases/download/{tag}/{}", asset.name);
                let mut json = json!({
                    "id": id * 1000 + i as u64,
                    "name": asset.name,
                    "size": asset.bytes.len(),
                    "browser_download_url": url,
                });
                if asset.digest {
                    json["digest"] = format!("sha256:{}", sha256_hex(&asset.bytes)).into();
                }
                state.files.insert(
                    url.strip_prefix("https://").unwrap().to_string(),
                    asset.bytes,
                );
                json
            })
            .collect();
        let release = json!({
            "id": id,
            "tag_name": tag,
            "prerelease": prerelease,
            "body": notes,
            "assets": assets,
        });
        state.releases.retain(|r| r["tag_name"] != tag);
        state.releases.insert(0, release.clone());
        release
    }

    /// The release list GitHub would give, as JSON text: what a host caches.
    pub fn releases_json(&self) -> String {
        Value::Array(self.state.lock().unwrap().releases.clone()).to_string()
    }

    /// Edits the published release `tag` in place.
    pub fn edit_release(&self, tag: &str, edit: impl FnOnce(&mut Value)) {
        let mut state = self.state.lock().unwrap();
        let release = state
            .releases
            .iter_mut()
            .find(|r| r["tag_name"] == tag)
            .unwrap();
        edit(release);
    }

    /// Replaces the bytes of asset `name` of `tag`, keeping what the release says of it.
    pub fn corrupt_asset(&self, tag: &str, name: &str, bytes: Vec<u8>) {
        self.put(&format!("{WEB_BASE}/releases/download/{tag}/{name}"), bytes);
    }

    pub fn unpublish(&self, tag: &str) {
        self.state
            .lock()
            .unwrap()
            .releases
            .retain(|r| r["tag_name"] != tag);
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() + 1 {
            if let Ok(b) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap()
}

struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn not_found(github: bool) -> Answer {
    Answer {
        status: 404,
        headers: if github {
            vec![("x-github-request-id".into(), "TEST:1".into())]
        } else {
            Vec::new()
        },
        body: Vec::new(),
    }
}

fn answer(state: &State, target: &str, start: usize) -> Answer {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let api = "api.github.com/repos/Otzaria/otzaria-semantic-search/releases";
    if path.starts_with("api.github.com/") && state.api_down {
        return Answer {
            status: 503,
            headers: Vec::new(),
            body: Vec::new(),
        };
    }
    if path == api {
        let param = |name: &str| {
            query
                .split('&')
                .find_map(|kv| kv.strip_prefix(&format!("{name}=")))
                .and_then(|v| v.parse::<usize>().ok())
        };
        let (per_page, page) = (param("per_page").unwrap_or(30), param("page").unwrap_or(1));
        let list: Vec<Value> = state
            .releases
            .iter()
            .skip(per_page * (page - 1))
            .take(per_page)
            .cloned()
            .collect();
        return Answer {
            status: 200,
            headers: Vec::new(),
            body: Value::Array(list).to_string().into_bytes(),
        };
    }
    if let Some(tag) = path.strip_prefix(&format!("{api}/tags/")) {
        let tag = percent_decode(tag);
        return match state
            .releases
            .iter()
            .find(|r| r["tag_name"] == tag.as_str())
        {
            Some(release) => Answer {
                status: 200,
                headers: Vec::new(),
                body: release.to_string().into_bytes(),
            },
            None => not_found(true),
        };
    }
    if let Some(tag) = path.strip_prefix(&format!("github.com/{OWNER_REPO}/releases/tag/")) {
        let tag = percent_decode(tag);
        return if state.releases.iter().any(|r| r["tag_name"] == tag.as_str()) {
            Answer {
                status: 200,
                headers: Vec::new(),
                body: Vec::new(),
            }
        } else {
            not_found(true)
        };
    }
    match state.files.get(path) {
        Some(bytes) if start > 0 && start >= bytes.len() => Answer {
            status: 416,
            headers: Vec::new(),
            body: Vec::new(),
        },
        Some(bytes) => Answer {
            status: if start > 0 { 206 } else { 200 },
            headers: Vec::new(),
            body: bytes[start.min(bytes.len())..].to_vec(),
        },
        None => not_found(path.starts_with("github.com/")),
    }
}

fn handle(stream: TcpStream, state: &Mutex<State>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    reader.read_line(&mut first)?;
    let mut start = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" {
            break;
        }
        if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
            start = range.trim().trim_end_matches('-').parse().unwrap_or(0);
        }
    }
    let mut parts = first.split(' ');
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts
        .next()
        .unwrap_or_default()
        .trim_start_matches('/')
        .to_string();
    let found = {
        let mut state = state.lock().unwrap();
        state.log.push(format!("{method} {target}"));
        answer(&state, &target, start)
    };
    let mut stream = stream;
    let reason = match found.status {
        200 => "OK",
        206 => "Partial Content",
        416 => "Range Not Satisfiable",
        404 => "Not Found",
        _ => "Unavailable",
    };
    write!(stream, "HTTP/1.1 {} {reason}\r\n", found.status)?;
    for (name, value) in &found.headers {
        write!(stream, "{name}: {value}\r\n")?;
    }
    write!(
        stream,
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        found.body.len()
    )?;
    if method != "HEAD" {
        stream.write_all(&found.body)?;
    }
    Ok(())
}

/// Sends `https://<host>/<path>` to the fake at `/<host>/<path>`.
/// A client of the stand-in answering on `port`, perhaps in another process.
pub fn client_on(port: u16) -> Arc<dyn HttpClient> {
    Arc::new(Client { port })
}

struct Client {
    port: u16,
}

impl HttpClient for Client {
    fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
        let target = request
            .url
            .strip_prefix("https://")
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "https only"))?;
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))?;
        let method = match request.method {
            Method::Get => "GET",
            Method::Head => "HEAD",
        };
        write!(stream, "{method} /{target} HTTP/1.1\r\nHost: 127.0.0.1\r\n")?;
        for (name, value) in &request.headers {
            write!(stream, "{name}: {value}\r\n")?;
        }
        write!(stream, "Connection: close\r\n\r\n")?;
        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader.read_line(&mut status)?;
        let status: u16 = status
            .split(' ')
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| std::io::Error::other("bad status line"))?;
        let mut headers = Vec::new();
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.trim_end().split_once(": ") {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.parse().unwrap_or(0);
                }
                headers.push((name.to_string(), value.to_string()));
            }
        }
        let mut body = Vec::new();
        if request.method == Method::Get {
            reader.take(length as u64).read_to_end(&mut body)?;
        }
        Ok(HttpResponse {
            status,
            headers,
            body: Box::new(std::io::Cursor::new(body)),
        })
    }
}
