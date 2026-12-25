//! Finds the vector release of a library version, ported from Otzaria's
//! `SemanticVectorsReleaseLocator` (`semantic_release_locator.dart`) and the release it parses
//! (`semantic_vectors_release.dart`).
//!
//! A release is named by its family's prefix and the library tag `v<N>-…`, and is found by
//! tag: in the release list the host cached, else by its github.com page (outside the API's
//! hourly quota) and then the API. The manifest is held to a SHA-256 published outside it (the
//! release notes or the asset digest). A chain of deltas is taken over the base only within
//! [`DELTA_CHAIN_LIMITS`].

use crate::http::{caller_timeout, read_body, HttpClient, HttpRequest, Method};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::Duration;

/// `kSemanticDeltaChainLimits`: at most this many deltas, of at most this share of the base's
/// bytes.
pub const DELTA_CHAIN_MAX_STEPS: usize = 8;
/// The share of the base's bytes a chain of deltas may reach.
pub const DELTA_CHAIN_MAX_BASE_SIZE_RATIO: f64 = 0.5;

const TIMEOUT: Duration = Duration::from_secs(15);
const PAGE_SIZE: usize = 100;
const MAX_PAGES: usize = 3;
const MAX_MANIFEST_BYTES: u64 = 16 << 20;

/// Why a release could not be had (`SemanticFailureKind`, as far as the locator uses it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The release or its manifest is not what a release must be.
    ReleaseMalformed(String),
    /// The manifest is of another kind than the release's tag says.
    UnsupportedRelease(String),
    /// The manifest's SHA-256 is not the one published beside it.
    ArtifactNotPublished(String),
    /// No SHA-256 is published for the manifest.
    ReleaseUnverified(String),
    /// The vectors are of another model or chunking than the candidate's.
    ArtifactIncompatible(String),
    /// JSON or UTF-8 that does not decode (Dart's `FormatException`).
    Format(String),
    /// The network or GitHub failed; worth retrying, never replaced by a base.
    Network(String),
    /// GitHub's rate limit (`GithubRateLimitException`), lifting at `reset_at` when it said.
    RateLimited {
        /// When the limit lifts; `None` when GitHub did not say.
        reset_at: Option<std::time::SystemTime>,
        /// The URL refused.
        url: String,
    },
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, detail) = match self {
            Self::ReleaseMalformed(d) => ("release malformed", d),
            Self::UnsupportedRelease(d) => ("unsupported release", d),
            Self::ArtifactNotPublished(d) => ("not the published artifact", d),
            Self::ReleaseUnverified(d) => ("release unverified", d),
            Self::ArtifactIncompatible(d) => ("incompatible artifact", d),
            Self::Format(d) => ("format", d),
            Self::Network(d) => ("network", d),
            Self::RateLimited { url, .. } => ("GitHub's rate limit", url),
        };
        write!(f, "{kind}: {detail}")
    }
}

impl From<Failure> for crate::Error {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Network(detail) => Self::Network(detail),
            Failure::RateLimited { reset_at, url } => crate::http::rate_limited(reset_at, &url),
            other => Self::Update(other.to_string()),
        }
    }
}

type Found<T> = Result<T, Failure>;

/// Every request goes through the app's `GithubRateLimitAwareClient`.
fn throttled(response: &crate::http::HttpResponse, url: &str) -> Found<()> {
    match response.rate_limit(std::time::SystemTime::now()) {
        Some(reset_at) => Err(Failure::RateLimited {
            reset_at,
            url: url.to_string(),
        }),
        None => Ok(()),
    }
}

fn malformed(detail: impl Into<String>) -> Failure {
    Failure::ReleaseMalformed(detail.into())
}

/// Where a family's releases are: `<release_tag_prefix><library tag>`, and its deltas
/// `<delta_release_tag_prefix><library tag>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorsFamily {
    /// The prefix of the family's base releases' tags.
    pub release_tag_prefix: String,
    /// The prefix of its deltas' tags; `None` when it publishes none.
    pub delta_release_tag_prefix: Option<String>,
}

/// A release that may be installed: the family, and the model and chunking its vectors need.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Where its releases are.
    pub family: VectorsFamily,
    /// The model family the vectors must be of.
    pub model_family_id: String,
    /// The chunking identity the vectors must have.
    pub chunking_identity: u64,
}

/// A file to download, as the manifest describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorsFile {
    /// Its file name, as the release asset.
    pub name: String,
    /// The asset's download URL.
    pub download_url: String,
    /// Its size as downloaded.
    pub size: u64,
    /// Of the file as downloaded (compressed).
    pub sha256: String,
    /// The release asset's id; empty when GitHub gives none.
    pub asset_id: String,
}

/// A vectors release found and its manifest verified.
#[derive(Debug, Clone)]
pub struct VectorsRelease {
    /// The library tag it is for (`v<N>-<timestamp>`).
    pub library_tag: String,
    /// Its release tag.
    pub release_tag: String,
    /// The library version it brings the set to.
    pub to_library_version: u32,
    /// `base` or `delta`.
    pub kind: String,
    /// The library version a delta starts from; 0 for a base.
    pub from_library_version: u32,
    /// The manifest, as published.
    pub manifest_json: String,
    /// The manifest's SHA-256, as published outside it.
    pub published_manifest_sha256: String,
    /// In order: parts are joined so.
    pub files: Vec<VectorsFile>,
    /// The segment's size uncompressed, as the manifest states it.
    pub segment_uncompressed_size: u64,
    /// The set identity's digest the manifest states; empty when it states none.
    pub identity_digest: String,
    /// The model family the manifest states; empty when it states none.
    pub model_family_id: String,
    /// The chunking identity the manifest states; `None` when it states none.
    pub chunking_identity: Option<u64>,
    /// The family it was found under.
    pub family: VectorsFamily,
    /// The release's assets and notes, for what it carries beside the manifest's files
    /// ([`crate::release_assets`]).
    pub assets: Vec<(String, Map<String, Value>)>,
    /// The release notes.
    pub notes: Option<String>,
}

impl VectorsRelease {
    /// Whether it is a delta, not a base.
    pub fn is_delta(&self) -> bool {
        self.kind == "delta"
    }

    /// The bytes of the manifest's files, as downloaded.
    pub fn download_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// The library version of a tag like `v30-20260930165019`.
pub fn version_of_tag(tag: &str) -> Option<u32> {
    let digits = tag.strip_prefix('v')?;
    let end = digits.find(|c: char| !c.is_ascii_digit())?;
    (end > 0 && digits[end..].starts_with('-'))
        .then(|| digits[..end].parse().ok())
        .flatten()
}

/// The library tag of `version` in a release list (newest first).
pub fn library_tag_for(releases: &[Value], version: u32) -> Option<String> {
    releases
        .iter()
        .filter_map(|r| r.as_object()?.get("tag_name")?.as_str())
        .find(|tag| version_of_tag(tag) == Some(version))
        .map(str::to_string)
}

/// The maximal runs of ASCII word characters that are exactly 64 hex digits (`\b[0-9a-f]{64}\b`).
fn sha256_runs(text: &str) -> Vec<(usize, &str)> {
    let bytes = text.as_bytes();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut runs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if !word(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && word(bytes[i]) {
            i += 1;
        }
        let run = &text[start..i];
        if run.len() == 64 && run.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            runs.push((start, run));
        }
    }
    runs
}

/// The manifest's SHA-256 from the release notes: the value after its name, or the only one
/// in the notes; `None` when there is none, or several and no name to tell them apart.
pub fn parse_published_sha256(body: Option<&str>, name: &str) -> Option<String> {
    if let Some(sha) = published_after_name(body, name) {
        return Some(sha);
    }
    let text = body?.to_lowercase();
    let mut all: Vec<&str> = sha256_runs(&text).into_iter().map(|(_, s)| s).collect();
    all.sort_unstable();
    all.dedup();
    (all.len() == 1).then(|| all[0].to_string())
}

/// The first SHA-256 in the notes after `name`, the first half of
/// [`parse_published_sha256`].
pub fn published_after_name(body: Option<&str>, name: &str) -> Option<String> {
    let text = body?.to_lowercase();
    let at = text.find(&name.to_lowercase())?;
    sha256_runs(&text[at + name.len()..])
        .first()
        .map(|(_, sha)| sha.to_string())
}

/// An asset's `digest` when it is `sha256:<hex>`.
pub fn asset_sha256(asset: &Map<String, Value>) -> Option<String> {
    let digest = asset.get("digest")?.as_str()?.to_lowercase();
    digest.strip_prefix("sha256:").map(str::to_string)
}

/// Dart's `Uri.encodeComponent`.
fn encode_component(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'-'
            | b'_'
            | b'.'
            | b'!'
            | b'~'
            | b'*'
            | b'\''
            | b'('
            | b')' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && name == name.trim()
        && !name.ends_with('.')
        && !name.contains(['/', '\\', ':', '\0'])
}

/// `-v<from>-v<to>.manifest.json` at the end of a delta manifest's name.
fn delta_manifest_versions(name: &str) -> Option<(u32, u32)> {
    let stem = name.strip_suffix(".manifest.json")?;
    let (head, to) = stem.rsplit_once("-v")?;
    let (_, from) = head.rsplit_once("-v")?;
    let number = |s: &str| {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse().ok())
            .flatten()
    };
    Some((number(from)?, number(to)?))
}

fn json_int(value: Option<&Value>) -> Option<u64> {
    value.filter(|v| v.is_u64() || v.is_i64())?.as_u64()
}

fn int_field(value: Option<&Value>, field: &str) -> Found<u64> {
    json_int(value).ok_or_else(|| malformed(format!("{field} missing")))
}

fn string_field(value: Option<&Value>, field: &str) -> Found<String> {
    value
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| malformed(format!("{field} missing")))
}

fn version_field(value: Option<&Value>, field: &str) -> Found<u32> {
    u32::try_from(int_field(value, field)?).map_err(|_| malformed(format!("{field} out of range")))
}

/// Reads a release from GitHub's JSON for it.
type ParseRelease<'a> = dyn Fn(&Map<String, Value>) -> Found<Option<VectorsRelease>> + 'a;

/// Where the releases are, and the client to reach them through.
#[derive(Clone)]
pub struct Locator {
    client: Arc<dyn HttpClient>,
    api_base: String,
    web_base: Option<String>,
    cached_releases: Option<Vec<Value>>,
}

impl Locator {
    /// `api_base` is `https://api.github.com/repos/<owner>/<repo>`; `web_base`, the same
    /// repository on github.com, is probed before the API is asked for a release missing from
    /// `cached_releases` (the release list the host keeps, newest first, as JSON).
    pub fn new(
        client: Arc<dyn HttpClient>,
        api_base: impl Into<String>,
        web_base: Option<String>,
        cached_releases: Option<&str>,
    ) -> Self {
        Self {
            client,
            api_base: api_base.into(),
            web_base,
            cached_releases: cached_releases
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
                .and_then(|v| v.as_array().cloned()),
        }
    }

    fn cached(&self) -> Option<&[Value]> {
        if self.client.is_local_source() {
            None
        } else {
            self.cached_releases.as_deref()
        }
    }

    /// The release of `library_version` of the first of `candidates` found sound; `None` when
    /// none is published. A candidate that fails passes to the next; when none is found the
    /// last failure is returned.
    pub fn find_for_library_version(
        &self,
        library_version: u32,
        library_tag: Option<&str>,
        candidates: &[Candidate],
    ) -> Found<Option<VectorsRelease>> {
        let cached = self.cached();
        let hint = library_tag.filter(|tag| version_of_tag(tag) == Some(library_version));
        let tag = match hint {
            Some(tag) => Some(tag.to_string()),
            None => match cached.and_then(|c| library_tag_for(c, library_version)) {
                Some(tag) => Some(tag),
                None => self.find_library_tag(library_version)?,
            },
        };
        let Some(tag) = tag else {
            return Ok(None);
        };
        let mut failure = None;
        for candidate in candidates {
            match self.find_candidate(cached, candidate, &tag, library_version) {
                Ok(Some(release)) => return Ok(Some(release)),
                Ok(None) => {}
                Err(error) => failure = Some(error),
            }
        }
        failure.map_or(Ok(None), Err)
    }

    /// The deltas from `installed_version` to `target`, in install order; `None` when the base
    /// is the better download. A network failure is returned: a base of several GB is no
    /// substitute for a retry.
    pub fn find_delta_chain(
        &self,
        target: &VectorsRelease,
        installed_version: u32,
    ) -> Found<Option<Vec<VectorsRelease>>> {
        let Some(prefix) = target.family.delta_release_tag_prefix.as_deref() else {
            return Ok(None);
        };
        if target.identity_digest.is_empty() || installed_version >= target.to_library_version {
            return Ok(None);
        }
        match self.delta_chain(prefix, target, installed_version) {
            Err(failure @ (Failure::Network(_) | Failure::RateLimited { .. })) => Err(failure),
            Err(Failure::ArtifactIncompatible(detail)) => {
                Err(Failure::ArtifactIncompatible(detail))
            }
            Err(unusable) => {
                log::info!("semantic delta chain unusable: {unusable}");
                Ok(None)
            }
            Ok(chain) => Ok(chain),
        }
    }

    fn delta_chain(
        &self,
        prefix: &str,
        target: &VectorsRelease,
        installed_version: u32,
    ) -> Found<Option<Vec<VectorsRelease>>> {
        let max_bytes = target.download_size() as f64 * DELTA_CHAIN_MAX_BASE_SIZE_RATIO;
        let cached = self.cached();
        let mut chain: Vec<VectorsRelease> = Vec::new();
        let mut scanned: Vec<Value> = cached.map(<[Value]>::to_vec).unwrap_or_default();
        let mut scanned_pages = 0;
        let mut tag = Some(target.library_tag.clone());
        let mut to = target.to_library_version;
        let mut bytes = 0u64;
        while to > installed_version {
            let Some(current) = tag.clone().filter(|_| chain.len() < DELTA_CHAIN_MAX_STEPS) else {
                return Ok(None);
            };
            let delta =
                self.find_delta(cached, &format!("{prefix}{current}"), &current, to, target)?;
            let Some(delta) = delta.filter(|d| d.from_library_version >= installed_version) else {
                return Ok(None);
            };
            bytes += delta.download_size();
            if bytes as f64 > max_bytes {
                return Ok(None);
            }
            to = delta.from_library_version;
            chain.insert(0, delta);
            if to > installed_version {
                tag = library_tag_for(&scanned, to);
                while tag.is_none() && scanned_pages < MAX_PAGES {
                    scanned_pages += 1;
                    let list = self.releases_page(scanned_pages)?;
                    if list.is_empty() {
                        break;
                    }
                    tag = library_tag_for(&list, to);
                    scanned.extend(list);
                }
            }
        }
        Ok(Some(chain))
    }

    /// The delta in `release_tag` reaching `to`; `None` when unpublished or of another
    /// identity than `target`.
    fn find_delta(
        &self,
        cached: Option<&[Value]>,
        release_tag: &str,
        tag: &str,
        to: u32,
        target: &VectorsRelease,
    ) -> Found<Option<VectorsRelease>> {
        self.locate_release(cached, release_tag, &|release| {
            let delta =
                self.parse_release(release, tag, release_tag, to, &target.family, "delta")?;
            Ok((delta.identity_digest == target.identity_digest
                && delta.chunking_identity == target.chunking_identity)
                .then_some(delta))
        })
    }

    fn find_candidate(
        &self,
        cached: Option<&[Value]>,
        candidate: &Candidate,
        tag: &str,
        library_version: u32,
    ) -> Found<Option<VectorsRelease>> {
        let release_tag = format!("{}{tag}", candidate.family.release_tag_prefix);
        self.locate_release(cached, &release_tag, &|release| {
            let parsed = self.parse_release(
                release,
                tag,
                &release_tag,
                library_version,
                &candidate.family,
                "base",
            )?;
            // The same chunking does not mean the vectors came from the same model.
            if parsed.model_family_id != candidate.model_family_id {
                return Err(Failure::ArtifactIncompatible(format!(
                    "{release_tag} is model {}, expected {}",
                    parsed.model_family_id, candidate.model_family_id
                )));
            }
            if parsed.chunking_identity != Some(candidate.chunking_identity) {
                return Err(Failure::ArtifactIncompatible(format!(
                    "{release_tag} is chunking {:?}, expected {}",
                    parsed.chunking_identity, candidate.chunking_identity
                )));
            }
            Ok(Some(parsed))
        })
    }

    /// `release_tag` parsed by `parse`; `None` when unpublished. From the cached list first; an
    /// entry there that does not parse (an upload half done) is asked of the API again. One
    /// missing from it is asked of the API only when its github.com page did not answer 404.
    fn locate_release(
        &self,
        cached: Option<&[Value]>,
        release_tag: &str,
        parse: &ParseRelease<'_>,
    ) -> Found<Option<VectorsRelease>> {
        let hit = cached.and_then(|c| {
            c.iter()
                .filter_map(Value::as_object)
                .find(|r| r.get("tag_name").and_then(Value::as_str) == Some(release_tag))
        });
        match hit {
            Some(hit) => match parse(hit) {
                Ok(Some(parsed)) => return Ok(Some(parsed)),
                Ok(None) => {}
                Err(error) => log::info!("semantic cached {release_tag} unusable: {error}"),
            },
            None if !self.may_be_published(release_tag) => return Ok(None),
            None => {}
        }
        let url = format!(
            "{}/releases/tags/{}",
            self.api_base,
            encode_component(release_tag)
        );
        match self.get_json(&url)? {
            None => Ok(None),
            Some(Value::Object(release)) => parse(&release),
            Some(_) => Err(malformed("release JSON is not an object")),
        }
    }

    /// `false` only when the release's github.com page answered 404 with GitHub's signature: a
    /// filter's block page, a network failure or any other answer decides nothing.
    fn may_be_published(&self, release_tag: &str) -> bool {
        let Some(web_base) = &self.web_base else {
            return true;
        };
        if self.client.is_local_source() {
            return true;
        }
        let request = HttpRequest {
            method: Method::Head,
            url: format!("{web_base}/releases/tag/{}", encode_component(release_tag)),
            headers: vec![("User-Agent".into(), "otzaria".into())],
            follow_redirects: false,
            timeout: Some(TIMEOUT),
        };
        match self.client.send(&request) {
            Ok(response) => response.status != 404 || !response.has_header("x-github-request-id"),
            Err(_) => true,
        }
    }

    fn releases_page(&self, page: usize) -> Found<Vec<Value>> {
        let url = format!(
            "{}/releases?per_page={PAGE_SIZE}&page={page}",
            self.api_base
        );
        Ok(match self.get_json(&url)? {
            Some(Value::Array(list)) => list,
            _ => Vec::new(),
        })
    }

    fn find_library_tag(&self, version: u32) -> Found<Option<String>> {
        for page in 1..=MAX_PAGES {
            let list = self.releases_page(page)?;
            if list.is_empty() {
                return Ok(None);
            }
            if let Some(tag) = library_tag_for(&list, version) {
                return Ok(Some(tag));
            }
        }
        Ok(None)
    }

    /// JSON from the GitHub API; `None` on 404.
    fn get_json(&self, url: &str) -> Found<Option<Value>> {
        let mut request = HttpRequest::get(url).header("Accept", "application/vnd.github+json");
        request.timeout = caller_timeout(self.client.as_ref(), TIMEOUT);
        let response = self
            .client
            .send(&request)
            .map_err(|e| Failure::Network(format!("GET {url}: {e}")))?;
        throttled(&response, url)?;
        if response.status == 404 {
            // Read to its end, its connection serves the next request.
            let _ = read_body(response, url, MAX_MANIFEST_BYTES);
            return Ok(None);
        }
        if !(200..300).contains(&response.status) {
            return Err(Failure::Network(format!(
                "GitHub API returned {} for {url}",
                response.status
            )));
        }
        let body = read_body(response, url, MAX_MANIFEST_BYTES)
            .map_err(|e| Failure::Network(e.to_string()))?;
        serde_json::from_slice(&body)
            .map(Some)
            .map_err(|e| Failure::Format(format!("{url}: {e}")))
    }

    fn get_bytes(&self, url: &str) -> Found<Vec<u8>> {
        let mut request = HttpRequest::get(url);
        request.timeout = caller_timeout(self.client.as_ref(), TIMEOUT);
        let response = self
            .client
            .send(&request)
            .map_err(|e| Failure::Network(format!("GET {url}: {e}")))?;
        throttled(&response, url)?;
        if !(200..300).contains(&response.status) {
            return Err(Failure::Network(format!(
                "manifest download returned {} for {url}",
                response.status
            )));
        }
        read_body(response, url, MAX_MANIFEST_BYTES).map_err(|e| Failure::Network(e.to_string()))
    }

    fn parse_release(
        &self,
        release: &Map<String, Value>,
        library_tag: &str,
        release_tag: &str,
        library_version: u32,
        family: &VectorsFamily,
        kind: &str,
    ) -> Found<VectorsRelease> {
        let Some(Value::Array(release_assets)) = release.get("assets") else {
            return Err(malformed("release assets"));
        };
        let mut assets: Vec<(String, Map<String, Value>)> = Vec::new();
        for asset in release_assets.iter().filter_map(Value::as_object) {
            let Some(name) = asset.get("name").and_then(Value::as_str) else {
                continue;
            };
            match assets.iter_mut().find(|(n, _)| n == name) {
                Some(entry) => entry.1 = asset.clone(),
                None => assets.push((name.to_string(), asset.clone())),
            }
        }
        let manifests: Vec<&(String, Map<String, Value>)> = assets
            .iter()
            .filter(|(name, _)| {
                name.starts_with("otzaria-vectors-") && name.ends_with(".manifest.json")
            })
            .collect();
        let manifest_asset = if kind == "delta" {
            manifests
                .iter()
                .find(|(name, _)| delta_manifest_versions(name).is_some())
        } else {
            manifests
                .iter()
                .find(|(name, _)| name.ends_with("-base.manifest.json"))
                .or(manifests.first())
        };
        let Some((manifest_name, manifest_asset)) = manifest_asset.copied() else {
            return Err(malformed("manifest asset missing"));
        };
        let manifest_bytes = self.get_bytes(&string_field(
            manifest_asset.get("browser_download_url"),
            "manifest download URL",
        )?)?;
        let manifest_sha: String = Sha256::digest(&manifest_bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let asset_digest = asset_sha256(manifest_asset);
        let notes = match release.get("body") {
            None | Some(Value::Null) => None,
            Some(Value::String(body)) => Some(body.clone()),
            Some(_) => return Err(malformed("release body")),
        };
        let notes_digest = parse_published_sha256(notes.as_deref(), manifest_name);
        // Without a digest published outside the manifest the official one cannot be told
        // from one built again.
        let Some(published) = notes_digest.clone().or(asset_digest.clone()) else {
            return Err(Failure::ReleaseUnverified(format!(
                "no published SHA-256 for {manifest_name}"
            )));
        };
        for expected in [asset_digest, notes_digest].into_iter().flatten() {
            if expected != manifest_sha {
                return Err(Failure::ArtifactNotPublished(format!(
                    "manifest {manifest_name} is {manifest_sha}, published {expected}"
                )));
            }
        }
        let manifest_json = String::from_utf8(manifest_bytes)
            .map_err(|_| Failure::Format(format!("{manifest_name} is not UTF-8")))?;
        let manifest: Value = serde_json::from_str(&manifest_json)
            .map_err(|e| malformed(format!("manifest is not JSON: {e}")))?;
        let Some(manifest) = manifest.as_object() else {
            return Err(malformed("manifest shape"));
        };
        let files = match manifest.get("files") {
            Some(Value::Array(files)) if !files.is_empty() => files,
            _ => return Err(malformed("manifest files")),
        };
        let manifest_kind = manifest.get("kind");
        if manifest_kind.and_then(Value::as_str) != Some(kind) {
            return Err(Failure::UnsupportedRelease(format!(
                "{release_tag} holds a {} manifest, expected {kind}",
                manifest_kind.map_or("null".to_string(), Value::to_string)
            )));
        }
        let to_version = version_field(manifest.get("toLibraryVersion"), "toLibraryVersion")?;
        let from_version = match json_int(manifest.get("fromLibraryVersion")) {
            Some(version) => {
                u32::try_from(version).map_err(|_| malformed("fromLibraryVersion out of range"))?
            }
            None if kind == "base" => 0,
            None => return Err(malformed("fromLibraryVersion missing")),
        };
        if kind == "delta" {
            let named = delta_manifest_versions(manifest_name).expect("matched above");
            if from_version >= to_version || named != (from_version, to_version) {
                return Err(malformed(format!(
                    "{manifest_name} holds v{from_version}-v{to_version}"
                )));
            }
        }
        if to_version != library_version
            || manifest.get("libraryReleaseTag").and_then(Value::as_str) != Some(library_tag)
        {
            return Err(malformed(format!(
                "manifest is for {} (v{to_version}), requested {library_tag} (v{library_version})",
                manifest
                    .get("libraryReleaseTag")
                    .map_or("null".to_string(), Value::to_string)
            )));
        }
        let Some(segment) = manifest.get("segment").and_then(Value::as_object) else {
            return Err(malformed("manifest segment"));
        };
        let (identity_digest, model_family_id, chunking_identity) = identity_of(manifest)?;
        let files = files
            .iter()
            .map(|entry| file_of(entry, &assets))
            .collect::<Found<Vec<_>>>()?;
        Ok(VectorsRelease {
            library_tag: library_tag.to_string(),
            release_tag: release_tag.to_string(),
            to_library_version: to_version,
            kind: kind.to_string(),
            from_library_version: from_version,
            manifest_json: manifest_json.clone(),
            published_manifest_sha256: published,
            files,
            segment_uncompressed_size: int_field(segment.get("size"), "segment.size")?,
            identity_digest,
            model_family_id,
            chunking_identity,
            family: family.clone(),
            assets,
            notes,
        })
    }
}

/// `SemanticVectorsRelease.identityOf`: the digest, model family and chunking the manifest
/// states, empty or `None` where it states none.
fn identity_of(manifest: &Map<String, Value>) -> Found<(String, String, Option<u64>)> {
    let digest = manifest
        .get("identityDigest")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let model = manifest
        .get("identity")
        .and_then(|i| i.get("model"))
        .and_then(Value::as_object);
    let family = model
        .and_then(|m| m.get("family_id"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let chunking = match model.and_then(|m| m.get("chunking_identity")) {
        Some(Value::Number(n)) => Some(
            n.as_u64()
                .ok_or_else(|| Failure::Format("chunking_identity is not a UInt64".into()))?,
        ),
        _ => None,
    };
    Ok((digest, family, chunking))
}

fn file_of(entry: &Value, assets: &[(String, Map<String, Value>)]) -> Found<VectorsFile> {
    let entry = entry.as_object().ok_or_else(|| malformed("file entry"))?;
    let (Some(name), Some(sha)) = (
        entry.get("file").and_then(Value::as_str),
        entry.get("sha256").and_then(Value::as_str),
    ) else {
        return Err(malformed("file entry"));
    };
    // The name becomes a path in the downloads directory, and a mirror can choose it.
    if !is_plain_file_name(name) {
        return Err(malformed(format!("file name {name}")));
    }
    let asset = assets
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, a)| a)
        .ok_or_else(|| malformed(format!("asset {name} missing from release")))?;
    Ok(VectorsFile {
        name: name.to_string(),
        download_url: string_field(
            asset.get("browser_download_url"),
            &format!("{name} download URL"),
        )?,
        size: int_field(entry.get("size"), &format!("{name}.size"))?,
        sha256: sha.to_lowercase(),
        asset_id: asset
            .get("id")
            .map(|id| match id {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_and_published_digests_read_as_the_app_reads_them() {
        assert_eq!(version_of_tag("v30-20260930165019"), Some(30));
        assert_eq!(version_of_tag("v30"), None);
        assert_eq!(version_of_tag("vectors-x-v30-1"), None);
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let notes = format!("Manifest: `X.manifest.json`, SHA-256 `{a}`; other {b}");
        assert_eq!(
            parse_published_sha256(Some(&notes), "x.MANIFEST.json"),
            Some(a.clone())
        );
        assert_eq!(
            parse_published_sha256(Some(&notes), "y.manifest.json"),
            None
        );
        assert_eq!(
            parse_published_sha256(Some(&format!("only {b}.")), "y"),
            Some(b.clone())
        );
        assert_eq!(parse_published_sha256(Some(&format!("{a}0")), "y"), None);
        assert_eq!(
            delta_manifest_versions("otzaria-vectors-ab-v30-v31.manifest.json"),
            Some((30, 31))
        );
        assert_eq!(
            delta_manifest_versions("otzaria-vectors-ab-v31-base.manifest.json"),
            None
        );
        assert_eq!(encode_component("vectors-a+b-v1"), "vectors-a%2Bb-v1");
    }
}
