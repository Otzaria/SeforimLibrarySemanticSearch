//! Finds the vector release of a library version, ported from Otzaria's
//! `SemanticVectorsReleaseLocator` (`semantic_release_locator.dart`) and the release it parses
//! (`semantic_vectors_release.dart`).
//!
//! A release is named by its family's prefix and the library tag `v<N>-…`, and is found by
//! tag: in the release list the host cached, else by its github.com page (outside the API's
//! hourly quota) and then the API. The manifest is held to a SHA-256 published outside it (the
//! release notes or the asset digest). A chain of deltas is taken over the base only within
//! [`DELTA_CHAIN_LIMITS`].
//!
//! The API allows an address 60 calls an hour, which many users behind one address share. When
//! it answers that its rate limit is used up, the same release is read from the repository's
//! github.com pages, which have no such quota: its tag from the release list, its files and
//! their SHA-256s from the release's list of assets, and the exact size of each file the
//! manifest does not size from its download address. A page that does not say all of it leaves
//! the rate limit as the answer; nothing is installed on less.

use crate::http::{caller_timeout, read_body, HttpClient, HttpRequest, HttpResponse, Method};
use crate::release_assets;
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
/// How many github.com pages of the release list, of 10 releases each, are read.
const MAX_WEB_PAGES: usize = 10;
/// The header GitHub signs its answers with: a filter's block page has none.
const GITHUB_SIGNATURE: &str = "x-github-request-id";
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

/// Every request goes through the app's `GithubRateLimitAwareClient`. A bare 429 is a rate
/// limit too, with no word of when it lifts.
fn throttled(response: &HttpResponse, url: &str) -> Found<()> {
    let bare = (response.status == 429).then_some(None);
    match response.rate_limit(std::time::SystemTime::now()).or(bare) {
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

/// The files a release's github.com list of assets (`expanded_assets/<tag>`) names: each one's
/// name, link and SHA-256, as far as the page gives one. `prefix` begins their links. `None` for
/// a page that does not read as such a list, row by row: one file and one SHA-256 to a row.
fn assets_of_page(html: &str, prefix: &str) -> Option<Vec<(String, String, Option<String>)>> {
    let mut assets: Vec<(String, String, Option<String>)> = Vec::new();
    for row in html.split("<li").skip(1) {
        let (row, _) = row.split_once("</li>")?;
        let mut links = links_of(row).filter(|(link, _)| link.starts_with(prefix));
        let Some((link, _)) = links.next() else {
            // The source archives.
            continue;
        };
        let name = &link[prefix.len()..];
        let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.');
        if links.next().is_some()
            || !is_plain_file_name(name)
            || !name.bytes().all(plain)
            || assets.iter().any(|(held, _, _)| held == name)
        {
            return None;
        }
        let mut digest: Option<&str> = None;
        for after in row.split("sha256:").skip(1) {
            let (sha, rest) = after.split_at_checked(64)?;
            let whole = sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                && !rest.starts_with(|c: char| c.is_ascii_alphanumeric());
            if !whole || digest.is_some_and(|held| held != sha) {
                return None;
            }
            digest = Some(sha);
        }
        assets.push((
            name.to_string(),
            link.to_string(),
            digest.map(str::to_string),
        ));
    }
    (!assets.is_empty()).then_some(assets)
}

/// The links of `html`: each `href`, and the rest of its tag.
fn links_of(html: &str) -> impl Iterator<Item = (&str, &str)> {
    html.split("href=\"").skip(1).filter_map(|after| {
        let (link, rest) = after.split_once('"')?;
        Some((link, rest.split('>').next().unwrap_or_default()))
    })
}

/// The tags a github.com page of releases heads its entries with, in its order; `prefix` begins
/// their links. `None` when it links to releases and none is a heading.
fn tags_of_page(html: &str, prefix: &str) -> Option<Vec<String>> {
    let mut linked = false;
    let mut tags = Vec::new();
    for (link, rest) in links_of(html) {
        let Some(tag) = link.strip_prefix(prefix) else {
            continue;
        };
        linked = true;
        // Not one the notes of a release link to.
        if rest.contains("Link--primary") {
            tags.push(tag.to_string());
        }
    }
    (!linked || !tags.is_empty()).then_some(tags)
}

/// The size of the whole file a response is about: a range's total, or all of it.
fn whole_size(response: &HttpResponse) -> Option<u64> {
    let size = match response.status {
        206 => response.header("content-range")?.rsplit_once('/')?.1,
        200 => response.header("content-length")?,
        _ => return None,
    };
    size.trim().parse().ok().filter(|&size| size > 0)
}

/// The repository's release list, as far as it was read: the host's cached one, the API's pages,
/// then github.com's once the API's rate limit is used up.
#[derive(Default)]
struct Listing {
    releases: Vec<Value>,
    /// Pages read of the source in use.
    pages: usize,
    /// The last page was read.
    ended: bool,
    /// The API's refusal, once it refused.
    limited: Option<Failure>,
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
    /// `cached_releases` (the release list the host keeps, newest first, as JSON), and its
    /// pages are read when the API's rate limit is used up.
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
                None => self.library_tag(&mut Listing::default(), library_version)?,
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
        let mut listing = Listing {
            releases: cached.map(<[Value]>::to_vec).unwrap_or_default(),
            ..Default::default()
        };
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
                tag = self.library_tag(&mut listing, to)?;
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
        match self.get_json(&url) {
            Ok(None) => Ok(None),
            Ok(Some(Value::Object(release))) => parse(&release),
            Ok(Some(_)) => Err(malformed("release JSON is not an object")),
            Err(limited @ Failure::RateLimited { .. }) => {
                let Some(release) = self.web_release(release_tag, &limited)? else {
                    return Ok(None);
                };
                parse(&release).map_err(|error| match error {
                    Failure::ReleaseUnverified(detail) => {
                        log::info!("the page of {release_tag}: {detail}");
                        limited
                    }
                    error => error,
                })
            }
            Err(error) => Err(error),
        }
    }

    /// `web_base` as its origin and the repository's path; `None` when its pages are not read.
    fn web_repository(&self) -> Option<(String, String)> {
        let base = self.web_base.as_deref()?.trim_end_matches('/');
        let path = base.find("://").and_then(|at| {
            let host = at + "://".len();
            base[host..].find('/').map(|slash| host + slash)
        })?;
        (!self.client.is_local_source())
            .then(|| (base[..path].to_string(), base[path..].to_string()))
    }

    /// The github.com page at `url`, and whether GitHub signed it; `None` for GitHub's 404. The
    /// API's refusal, `limited`, when it cannot be had.
    fn web_page(&self, url: &str, limited: &Failure) -> Found<Option<(String, bool)>> {
        let mut request = HttpRequest::get(url);
        request.timeout = caller_timeout(self.client.as_ref(), TIMEOUT);
        let refused = |detail: String| {
            log::info!("the API's rate limit is used up, and {url}: {detail}");
            limited.clone()
        };
        let response = self
            .client
            .send(&request)
            .map_err(|e| refused(e.to_string()))?;
        let signed = response.has_header(GITHUB_SIGNATURE);
        match response.status {
            404 if signed => return Ok(None),
            200 => {}
            status => return Err(refused(format!("HTTP {status}"))),
        }
        let body =
            read_body(response, url, MAX_MANIFEST_BYTES).map_err(|e| refused(e.to_string()))?;
        let html = String::from_utf8(body).map_err(|e| refused(e.to_string()))?;
        Ok(Some((html, signed)))
    }

    /// `release_tag` as the API would give it, from its github.com list of assets; `None` when
    /// it is unpublished. `limited`, the API's refusal, when the page does not give the SHA-256
    /// or the size of a file the update holds to them.
    fn web_release(
        &self,
        release_tag: &str,
        limited: &Failure,
    ) -> Found<Option<Map<String, Value>>> {
        let (origin, repository) = self.web_repository().ok_or_else(|| limited.clone())?;
        let encoded = encode_component(release_tag);
        let url = format!("{origin}{repository}/releases/expanded_assets/{encoded}");
        let Some((html, _)) = self.web_page(&url, limited)? else {
            return Ok(None);
        };
        let prefix = format!("{repository}/releases/download/{encoded}/");
        let refused = |detail: String| {
            log::info!("{url}: {detail}");
            limited.clone()
        };
        let listed = assets_of_page(&html, &prefix)
            .ok_or_else(|| refused("not a list of assets this build reads".into()))?;
        let mut assets = Vec::new();
        for (name, link, sha256) in listed {
            let mut asset = Map::new();
            let link = format!("{origin}{link}");
            if release_assets::held_to_the_listing(&name) {
                if sha256.is_none() {
                    return Err(refused(format!("no SHA-256 for {name}")));
                }
                let size = self
                    .asset_size(&link)
                    .ok_or_else(|| refused(format!("no size for {name}")))?;
                asset.insert("size".into(), size.into());
            }
            if let Some(sha256) = sha256 {
                asset.insert("digest".into(), format!("sha256:{sha256}").into());
            }
            asset.insert("name".into(), name.into());
            asset.insert("browser_download_url".into(), link.into());
            assets.push(Value::Object(asset));
        }
        let mut release = Map::new();
        release.insert("tag_name".into(), release_tag.into());
        release.insert("assets".into(), assets.into());
        Ok(Some(release))
    }

    /// The exact size of the file at `url`, asked with its first byte (the page rounds sizes, and
    /// where GitHub sends downloads to answers no `HEAD`).
    fn asset_size(&self, url: &str) -> Option<u64> {
        let mut request = HttpRequest::get(url).header("Range", "bytes=0-0");
        request.timeout = caller_timeout(self.client.as_ref(), TIMEOUT);
        whole_size(&self.client.send(&request).ok()?)
    }

    /// Page `page` of the release list on github.com, newest first; empty past the last.
    fn web_releases_page(&self, page: usize, limited: &Failure) -> Found<Vec<Value>> {
        let (origin, repository) = self.web_repository().ok_or_else(|| limited.clone())?;
        let url = format!("{origin}{repository}/releases?page={page}");
        let (html, signed) = self
            .web_page(&url, limited)?
            .ok_or_else(|| limited.clone())?;
        match tags_of_page(&html, &format!("{repository}/releases/tag/")) {
            // Only GitHub can say the list ends here, and it does not end before it begins.
            Some(tags) if !tags.is_empty() || (signed && page > 1) => Ok(tags
                .into_iter()
                .map(|tag| serde_json::json!({ "tag_name": tag }))
                .collect()),
            _ => {
                log::info!("{url}: not a list of releases this build reads");
                Err(limited.clone())
            }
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
            Ok(response) => response.status != 404 || !response.has_header(GITHUB_SIGNATURE),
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

    /// The library tag of `version`, `listing` read on until it names one; `None` when it does
    /// not. Where github.com's pages were read in the API's place and the list goes on past
    /// [`MAX_WEB_PAGES`], the API's refusal: the tag may stand further on.
    fn library_tag(&self, listing: &mut Listing, version: u32) -> Found<Option<String>> {
        loop {
            if let Some(tag) = library_tag_for(&listing.releases, version) {
                return Ok(Some(tag));
            }
            if listing.ended {
                return Ok(None);
            }
            let next = listing.pages + 1;
            let page = match &listing.limited {
                None if next > MAX_PAGES => return Ok(None),
                None => match self.releases_page(next) {
                    Err(limited @ Failure::RateLimited { .. }) => {
                        listing.limited = Some(limited);
                        listing.pages = 0;
                        continue;
                    }
                    page => page?,
                },
                Some(limited) if next > MAX_WEB_PAGES => return Err(limited.clone()),
                Some(limited) => self.web_releases_page(next, limited)?,
            };
            listing.pages = next;
            listing.ended = page.is_empty();
            listing.releases.extend(page);
        }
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

    /// A row of GitHub's list of assets, as its page has it (its icons and styles left out).
    fn row(name: &str, digest: &str) -> String {
        format!(
            r#"<li data-view-component="true" class="Box-row d-flex flex-column flex-md-row">
          <a href="/o/r/releases/download/v1-2/{name}" rel="nofollow" data-turbo="false" class="wb-break-all">
            <span class="text-bold">{name}</span>
          </a>
    <span data-view-component="true" class="Truncate-text">{digest}</span>
  <clipboard-copy id="clipboard-button-{digest}" aria-label="Copy to clipboard digest for {name}" type="button" value="{digest}" class="Button">
</clipboard-copy>
          <span style="white-space: nowrap;" class="color-fg-muted">73.3 MB</span>
</div></li>"#
        )
    }

    /// Each asset with its own row's SHA-256; a row that says it otherwise than once and whole
    /// spoils the page.
    #[test]
    fn a_page_of_assets_is_read_strictly() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let source = r#"<li><a href="/o/r/archive/refs/tags/v1-2.zip">Source code</a></li>"#;
        let read = |rows: &[String]| {
            let page = format!("<div><ul>{}{source}</ul></div>", rows.concat());
            assets_of_page(&page, "/o/r/releases/download/v1-2/")
        };
        let link = |name: &str| format!("/o/r/releases/download/v1-2/{name}");
        assert_eq!(
            read(&[
                row("x.json", &format!("sha256:{a}")),
                row("z", ""),
                row("y.olk", &format!("sha256:{b}")),
            ]),
            Some(vec![
                ("x.json".into(), link("x.json"), Some(a.clone())),
                ("z".into(), link("z"), None),
                ("y.olk".into(), link("y.olk"), Some(b.clone())),
            ])
        );
        let whole = format!("sha256:{a}");
        for bad in [
            row("x", &format!("sha256:{}", &a[1..])),
            row("x", &format!("sha256:{a}0")),
            row("x", &format!("sha256:{}", a.to_uppercase())),
            row("x", &format!("sha256:{a} sha256:{b}")),
            row("x%2Fy", &whole),
            row("x", &whole) + &row("x", &whole),
            row("x", &whole).replace("</li>", &link("y")),
            row("x", &whole).replace("</div>", &format!(r#"<a href="{}">"#, link("y"))),
        ] {
            assert_eq!(read(std::slice::from_ref(&bad)), None, "{bad}");
        }
        assert_eq!(read(&[]), None);
        assert_eq!(assets_of_page("<html>Blocked</html>", "/o/r/"), None);
    }

    #[test]
    fn a_page_of_releases_gives_its_headings() {
        let heading = |tag: &str| {
            format!(r#"<a href="/o/r/releases/tag/{tag}" class="Link--primary Link">{tag}</a>"#)
        };
        let note = r#"<a href="/o/r/releases/tag/v7-7">as before</a>"#;
        let page = format!("{}{note}{}", heading("v9-9"), heading("v8-8"));
        let read = |html: &str| tags_of_page(html, "/o/r/releases/tag/");
        assert_eq!(read(&page), Some(vec!["v9-9".into(), "v8-8".into()]));
        assert_eq!(read(note), None);
        assert_eq!(read("no releases"), Some(Vec::new()));
    }
}
