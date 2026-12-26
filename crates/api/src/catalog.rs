//! Otzaria's model catalogue, ported from the app: the profile and catalogue checks
//! (`semantic_model_catalog.dart`), the store that keeps the last good one with every profile
//! it ever named (`semantic_catalog_store.dart`), and its fetch (`SemanticCatalogClient`). The
//! catalogue's location is the host's input; the current model is its `recommended` profile.

use crate::error::{Error, Result};
use crate::http::{caller_timeout, read_body, status_error, HttpClient, HttpRequest};
use otzaria_semantic_search::semantic::versioning::ModelIdentity;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The largest catalogue read, in bytes.
pub const MAX_CATALOG_BYTES: usize = 262_144;
const MAX_CACHE_BYTES: u64 = 1_048_576;
const MAX_HISTORY: usize = 64;
/// The cache file in the set directory (`kSemanticCatalogCacheFileName`'s role).
pub const CACHE_FILE: &str = "semantic-catalog.json";
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

const BUNDLED_FAMILIES: [&str; 3] = [
    "otzaria/Meivin-Embed-QA491-native256",
    "otzaria/Pardes-QA491-int8-384",
    "ArieLLL123/judaic-semantic-round2-onnx-zayit@1ec8dc68888bcea774ae9f735b2fe7cd9dc7f3ca",
];

/// `knownRecipes`: chunking identity → (normalization, embedding text). The app keys them as
/// Dart's signed 64-bit view of the identity.
const KNOWN_RECIPES: [(i64, (u32, u32)); 5] = [
    (320260894818558297, (1, 2)),
    (2685558872390372738, (1, 2)),
    (-5112591541559345004, (2, 3)),
    (-5976147488481617769, (1, 4)),
    (5649720201833056504, (4, 3)),
];

/// One file of a profile's model release, its SHA-256 pinned by the catalogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogFile {
    /// Its file name.
    pub name: String,
    /// Its size in bytes.
    pub size: u64,
    /// Its SHA-256, as hex.
    pub sha256: String,
}

/// One model of the catalogue: its identity, its files, and where its vectors are published.
#[derive(Debug, Clone)]
pub struct CatalogProfile {
    /// The profile's id.
    pub id: String,
    /// Its name, to show the user.
    pub label: String,
    /// The model family and its query packages, parsed from `identity_json`.
    pub identity: ModelIdentity,
    /// The model's `model.json`, as the catalogue gives it.
    pub identity_json: String,
    /// `<baseUrl>/<name>` is a file's URL.
    pub base_url: String,
    /// The prefix of the tags of the vectors releases built with this model.
    pub vector_release_prefix: String,
    /// The ONNX graph.
    pub graph: CatalogFile,
    /// The `tokenizer.json`.
    pub tokenizer: CatalogFile,
    /// The `model.json`.
    pub identity_file: CatalogFile,
    /// The licence file.
    pub license: CatalogFile,
    /// The notice file, when there is one.
    pub notice: Option<CatalogFile>,
}

/// A catalogue that passed its checks.
#[derive(Debug, Clone)]
pub struct Catalog {
    /// Its revision; a newer catalogue has a higher one.
    pub revision: i64,
    /// The id of the profile it recommends; `None` when none.
    pub recommended: Option<String>,
    /// Its `replaceLegacySelection`; `false` when absent.
    pub replace_legacy_selection: bool,
    /// Its profiles.
    pub profiles: Vec<CatalogProfile>,
    /// Its JSON, as read.
    pub raw: String,
}

fn bad(what: &str) -> Error {
    Error::Update(format!("the model catalogue: {what}"))
}

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// `^[a-z0-9][a-z0-9-]{0,63}$`.
fn is_slug(s: &str) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && s.len() <= 64
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// `^vectors-[a-z0-9][a-z0-9-]*-$`.
fn is_vectors_prefix(s: &str) -> bool {
    s.strip_prefix("vectors-")
        .and_then(|p| p.strip_suffix('-'))
        .is_some_and(|middle| {
            let mut chars = middle.chars();
            chars
                .next()
                .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        })
}

/// `^[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}$`, no `..`, not `latest`.
fn is_release_tag(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && s.len() <= 128
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-'))
        && !s.contains("..")
        && s != "latest"
}

/// `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`, no `..`.
pub(crate) fn is_file_name(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && s.len() <= 128
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && !s.contains("..")
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Dart's `value == n` for a JSON number: `4.0 == 4`.
fn num_eq(value: Option<&Value>, n: u32) -> bool {
    value.and_then(Value::as_f64) == Some(f64::from(n))
}

/// A Dart `int` from JSON: an integer within 64 signed bits.
fn dart_int(value: Option<&Value>) -> Option<i64> {
    value.filter(|v| v.is_i64() || v.is_u64())?.as_i64()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `baseUrl` as the app trusts it: `https://github.com/Otzaria/otzaria-semantic-search/
/// releases/download/<tag>`.
fn trusted_base(base: &str) -> bool {
    let Ok(uri) = url::Url::parse(base) else {
        return false;
    };
    let segments: Vec<String> = uri
        .path_segments()
        .into_iter()
        .flatten()
        .map(|s| percent_decode(s).unwrap_or_else(|| "\0".to_string()))
        .collect();
    uri.scheme() == "https"
        && uri.host_str() == Some("github.com")
        && uri.port_or_known_default() == Some(443)
        && uri.query().is_none()
        && uri.fragment().is_none()
        && uri.username().is_empty()
        && uri.password().is_none()
        && segments.len() == 5
        && segments[..4].join("/") == "Otzaria/otzaria-semantic-search/releases/download"
        && is_release_tag(&segments[4])
}

fn percent_decode(segment: &str) -> Option<String> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn file(value: Option<&Value>) -> Result<CatalogFile> {
    let value = value
        .and_then(Value::as_object)
        .ok_or_else(|| bad("a model file is missing"))?;
    let name = value.get("name").and_then(Value::as_str);
    let size = dart_int(value.get("size"));
    let sha256 = value.get("sha256").and_then(Value::as_str);
    match (name, size, sha256) {
        (Some(name), Some(size), Some(sha256))
            if is_file_name(name) && (1..=2_000_000_000).contains(&size) && is_sha256(sha256) =>
        {
            Ok(CatalogFile {
                name: name.to_string(),
                size: size as u64,
                sha256: sha256.to_string(),
            })
        }
        _ => Err(bad("a model file is not valid")),
    }
}

/// `SemanticModelIdentity.parse`'s checks on `model.json`, then the engine's reading of it.
fn identity(raw: &str) -> Result<(Map<String, Value>, ModelIdentity)> {
    let invalid = || bad("a profile's model.json is not valid");
    let decoded: Value = serde_json::from_str(raw).map_err(|_| invalid())?;
    let object = decoded.as_object().ok_or_else(invalid)?;
    let non_empty = |v: Option<&Value>| v.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    let packages = object.get("query_packages").and_then(Value::as_array);
    if packages.is_none_or(Vec::is_empty)
        || !non_empty(object.get("family_id"))
        || !non_empty(object.get("tokenizer_checksum"))
        || dart_int(object.get("embedding_dim")).is_none()
        || object
            .get("chunking_identity")
            .and_then(Value::as_u64)
            .is_none()
        || packages.into_iter().flatten().any(|p| {
            p.as_object()
                .is_some_and(|p| !non_empty(p.get("checksum")) || !non_empty(p.get("quantization")))
        })
    {
        return Err(invalid());
    }
    let parsed: ModelIdentity = serde_json::from_str(raw).map_err(|_| invalid())?;
    Ok((object.clone(), parsed))
}

impl CatalogProfile {
    /// A profile from the catalogue's JSON for it; refused when it fails a check.
    pub fn parse(json: &Value) -> Result<Self> {
        let json = json
            .as_object()
            .ok_or_else(|| bad("a profile is not an object"))?;
        let id = json.get("id").and_then(Value::as_str).unwrap_or_default();
        if !is_slug(id) {
            return Err(bad("a profile ID is not valid"));
        }
        let label = json.get("label").and_then(Value::as_str);
        let raw = json.get("identityJson").and_then(Value::as_str);
        let (Some(label), Some(raw)) = (label, raw) else {
            return Err(bad(&format!("the profile {id} is not valid")));
        };
        if label.is_empty() || utf16_len(label) > 120 || utf16_len(raw) > 16384 {
            return Err(bad(&format!("the profile {id} is not valid")));
        }
        let (parsed, identity) = identity(raw)?;
        if BUNDLED_FAMILIES.contains(&identity.family_id.as_str()) {
            return Err(bad(&format!(
                "the profile {id} must use a new model family"
            )));
        }
        // A new text algorithm still needs a software update. Never reinterpret it.
        let recipe = KNOWN_RECIPES
            .iter()
            .find(|(chunking, _)| *chunking as u64 == identity.chunking_identity)
            .map(|(_, recipe)| *recipe);
        let query_package = identity
            .query_packages
            .iter()
            .find(|p| p.quantization == "int8");
        let supported = recipe.is_some_and(|(normalization, text)| {
            num_eq(parsed.get("normalization_version"), normalization)
                && num_eq(parsed.get("embedding_text_version"), text)
        }) && (1..=4096).contains(&identity.embedding_dim)
            && num_eq(parsed.get("max_tokens"), 512)
            && num_eq(parsed.get("query_max_tokens"), 128)
            && parsed.get("pooling").and_then(Value::as_str) == Some("in-graph");
        let Some(query_package) = query_package.filter(|_| supported) else {
            return Err(bad(&format!(
                "the profile {id}'s model contract is not one this build supports"
            )));
        };
        let prefix = json
            .get("vectorReleasePrefix")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !is_vectors_prefix(prefix) {
            return Err(bad(&format!("the profile {id}'s vectors release prefix")));
        }
        let base_url = json
            .get("baseUrl")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !trusted_base(base_url) {
            return Err(bad(&format!(
                "the profile {id}'s model is not at a trusted origin"
            )));
        }
        let graph = file(json.get("graph"))?;
        let tokenizer = file(json.get("tokenizer"))?;
        let identity_file = file(json.get("identity"))?;
        let license = file(json.get("license"))?;
        let notice = match json.get("notice") {
            None | Some(Value::Null) => None,
            value => Some(file(value)?),
        };
        let mut model_files = [&graph, &tokenizer];
        model_files.sort_by(|a, b| a.name.cmp(&b.name));
        let package_manifest: String = std::iter::once("otzaria-onnx-package-v1\n".to_string())
            .chain(
                model_files
                    .iter()
                    .map(|f| format!("{}\t{}\t{}\n", f.name, f.size, f.sha256)),
            )
            .collect();
        let names: BTreeSet<&str> = [&graph, &tokenizer, &identity_file, &license]
            .into_iter()
            .chain(notice.as_ref())
            .map(|f| f.name.as_str())
            .collect();
        if !graph.name.ends_with(".onnx")
            || sha256_hex(package_manifest.as_bytes()) != query_package.checksum
            || tokenizer.name != "tokenizer.json"
            || identity_file.name != "model.json"
            || identity_file.size != raw.len() as u64
            || identity_file.sha256 != sha256_hex(raw.as_bytes())
            || tokenizer.sha256 != identity.tokenizer_checksum
            || names.len() != 4 + usize::from(notice.is_some())
        {
            return Err(bad(&format!(
                "the profile {id}'s files disagree with its model identity"
            )));
        }
        Ok(Self {
            id: id.to_string(),
            label: label.to_string(),
            identity,
            identity_json: raw.to_string(),
            base_url: base_url.to_string(),
            vector_release_prefix: prefix.to_string(),
            graph,
            tokenizer,
            identity_file,
            license,
            notice,
        })
    }

    /// The URL of `file`: `<base_url>/<name>`.
    pub fn url_of(&self, file: &CatalogFile) -> String {
        format!("{}/{}", self.base_url, file.name)
    }

    /// The files of the model's first install (`SemanticModelRelease.downloadSize`'s).
    pub fn files(&self) -> Vec<&CatalogFile> {
        [
            &self.graph,
            &self.tokenizer,
            &self.identity_file,
            &self.license,
        ]
        .into_iter()
        .chain(self.notice.as_ref())
        .collect()
    }

    /// The licence and notice files, to show the user.
    pub fn license_files(&self) -> Vec<&CatalogFile> {
        std::iter::once(&self.license)
            .chain(self.notice.as_ref())
            .collect()
    }
}

impl Catalog {
    /// The catalogue `raw`; refused when it fails a check.
    pub fn parse(raw: &str) -> Result<Self> {
        if raw.len() > MAX_CATALOG_BYTES {
            return Err(bad("it is too large"));
        }
        let json: Value = serde_json::from_str(raw).map_err(|e| bad(&e.to_string()))?;
        let revision = dart_int(json.get("revision"));
        let profiles = json.get("profiles").and_then(Value::as_array);
        let replace = json.get("replaceLegacySelection");
        let Some(revision) = revision else {
            return Err(bad("it is not a catalogue this build reads"));
        };
        if !json.is_object()
            || !num_eq(json.get("schemaVersion"), 1)
            || revision < 1
            || profiles.is_none_or(|p| p.len() > 16)
            || replace.is_some_and(|r| !r.is_null() && !r.is_boolean())
        {
            return Err(bad("it is not a catalogue this build reads"));
        }
        let mut parsed: Vec<CatalogProfile> = Vec::new();
        for item in profiles.into_iter().flatten() {
            let profile = CatalogProfile::parse(item)?;
            if parsed
                .iter()
                .any(|p| p.id == profile.id || p.identity.family_id == profile.identity.family_id)
            {
                return Err(bad(&format!("the profile {} is there twice", profile.id)));
            }
            parsed.push(profile);
        }
        let recommended = match json.get("recommended") {
            None | Some(Value::Null) => None,
            Some(Value::String(id)) if parsed.iter().any(|p| p.id == *id) => Some(id.clone()),
            Some(_) => return Err(bad("the recommended profile is not one of its profiles")),
        };
        Ok(Self {
            revision,
            recommended,
            replace_legacy_selection: replace == Some(&Value::Bool(true)),
            profiles: parsed,
            raw: raw.to_string(),
        })
    }

    /// The recommended profile; `None` when there is none.
    pub fn preferred(&self) -> Option<&CatalogProfile> {
        let id = self.recommended.as_deref()?;
        self.profiles.iter().find(|p| p.id == id)
    }
}

/// The last verified catalogue and every profile any catalogue named, kept so an installed
/// set can be reopened; a network failure never removes them (`SemanticCatalogStore`).
pub struct CatalogStore {
    path: PathBuf,
    /// The catalogue's source, as the app's build revision: a cache from another source is
    /// not held against a rollback.
    source: String,
    /// The last verified catalogue.
    pub current: Option<Catalog>,
    source_revision: Option<String>,
    migration_revision: i64,
    history: Vec<(String, Value)>,
    profiles: Vec<CatalogProfile>,
    /// False: a refresh is kept in memory only (a check-only run on a folder that does not
    /// exist yet writes nothing).
    persist: bool,
}

impl CatalogStore {
    /// An empty store for the set at `vectors_dir` and the catalogue at `source`.
    pub fn new(vectors_dir: &Path, source: &str) -> Self {
        Self {
            path: vectors_dir.join(CACHE_FILE),
            source: source.to_string(),
            current: None,
            source_revision: None,
            migration_revision: 0,
            history: Vec::new(),
            profiles: Vec::new(),
            persist: true,
        }
    }

    /// Every profile any catalogue named.
    pub fn profiles(&self) -> &[CatalogProfile] {
        &self.profiles
    }

    /// The current catalogue's recommended profile.
    pub fn preferred(&self) -> Option<&CatalogProfile> {
        self.current.as_ref()?.preferred()
    }

    /// The profile of model family `family_id`, from any catalogue.
    pub fn for_family(&self, family_id: &str) -> Option<&CatalogProfile> {
        self.profiles
            .iter()
            .find(|p| p.identity.family_id == family_id)
    }

    fn has_current_source(&self) -> bool {
        self.current.is_some() && self.source_revision.as_deref() == Some(self.source.as_str())
    }

    /// Reads the cache file in the set directory, when there is one; refused when it is too
    /// large or not valid.
    pub fn load(&mut self) -> Result<()> {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return Ok(());
        };
        if meta.len() > MAX_CACHE_BYTES {
            return Err(bad("the cache is too large"));
        }
        let invalid = || bad("the cache is not valid");
        let text = std::fs::read_to_string(&self.path).map_err(|_| invalid())?;
        let json: Value = serde_json::from_str(&text).map_err(|_| invalid())?;
        let catalogue = json.get("catalogue").and_then(Value::as_str);
        let history = json.get("history").and_then(Value::as_array);
        let migration = dart_int(json.get("migrationRevision"));
        let source = json.get("sourceRevision");
        let (Some(catalogue), Some(history), Some(migration)) = (catalogue, history, migration)
        else {
            return Err(invalid());
        };
        if history.len() > MAX_HISTORY || source.is_some_and(|s| !s.is_null() && !s.is_string()) {
            return Err(invalid());
        }
        let catalog = Catalog::parse(catalogue)?;
        let mut entries: Vec<(String, Value)> = Vec::new();
        for raw in history {
            let profile = CatalogProfile::parse(raw)?;
            if entries.iter().any(|(id, _)| *id == profile.id) {
                return Err(bad("the cache's history names a profile twice"));
            }
            entries.push((profile.id, raw.clone()));
        }
        check_history(&catalog, &mut entries)?;
        if catalog.revision < self.current.as_ref().map_or(0, |c| c.revision) {
            return Ok(());
        }
        self.current = Some(catalog);
        self.source_revision = source.and_then(Value::as_str).map(str::to_string);
        self.migration_revision = migration;
        for (id, raw) in entries {
            upsert(&mut self.history, id, raw);
        }
        self.index()
    }

    /// `raw` as the newest catalogue: refused when its revision goes back, or repeats with
    /// other content, against the last one from the same source, or when it changes a
    /// profile any catalogue named before.
    pub fn refresh(&mut self, raw: &str) -> Result<()> {
        let catalog = Catalog::parse(raw)?;
        let _lock = self.persist.then(|| CacheLock::take(&self.path));
        // A valid trusted response can repair a corrupt cache; keep in-memory history.
        let _ = self.load();
        if let Some(previous) = self.current.as_ref().filter(|_| self.has_current_source()) {
            let same = serde_json::from_str::<Value>(raw).ok()
                == serde_json::from_str::<Value>(&previous.raw).ok();
            if catalog.revision < previous.revision
                || (catalog.revision == previous.revision && !same)
            {
                return Err(bad(
                    "its revision went back, or was reused for other content",
                ));
            }
        }
        let mut history = self.history.clone();
        check_history(&catalog, &mut history)?;
        if history.len() > MAX_HISTORY {
            return Err(bad("its history is past capacity"));
        }
        let migration = if self.has_current_source() {
            self.migration_revision
        } else {
            0
        };
        if self.persist {
            self.write(&catalog, &history, migration)?;
        }
        self.current = Some(catalog);
        self.source_revision = Some(self.source.clone());
        self.migration_revision = migration;
        self.history = history;
        self.index()
    }

    fn index(&mut self) -> Result<()> {
        self.profiles = self
            .history
            .iter()
            .map(|(_, raw)| CatalogProfile::parse(raw))
            .collect::<Result<_>>()?;
        Ok(())
    }

    fn write(&self, catalog: &Catalog, history: &[(String, Value)], migration: i64) -> Result<()> {
        let encoded = serde_json::to_vec(&serde_json::json!({
            "catalogue": catalog.raw,
            "history": history.iter().map(|(_, raw)| raw.clone()).collect::<Vec<_>>(),
            "migrationRevision": migration,
            "sourceRevision": self.source,
        }))
        .map_err(|e| bad(&e.to_string()))?;
        if encoded.len() as u64 > MAX_CACHE_BYTES {
            return Err(bad("the cache is too large"));
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| bad(&format!("cannot keep it: {e}")))?;
        }
        let partial = PathBuf::from(format!("{}.part", self.path.display()));
        std::fs::write(&partial, encoded)
            .and_then(|()| std::fs::rename(&partial, &self.path))
            .map_err(|e| bad(&format!("cannot keep it: {e}")))
    }
}

fn upsert(history: &mut Vec<(String, Value)>, id: String, raw: Value) {
    match history.iter_mut().find(|(i, _)| *i == id) {
        Some(entry) => entry.1 = raw,
        None => history.push((id, raw)),
    }
}

/// Whether two catalogue entries describe the same profile: all of it but where its vector
/// releases are found (`vectorReleasePrefix`), which a later revision may change.
fn same_profile(a: &Value, b: &Value) -> bool {
    let without_prefix = |entry: &Value| {
        let mut entry = entry.clone();
        if let Some(fields) = entry.as_object_mut() {
            fields.remove("vectorReleasePrefix");
        }
        entry
    };
    without_prefix(a) == without_prefix(b)
}

/// Every profile of `catalog` into `history`, refused when it changes one already there
/// ([`same_profile`]) or when two profiles of the history share a model family.
fn check_history(catalog: &Catalog, history: &mut Vec<(String, Value)>) -> Result<()> {
    let raw: Value = serde_json::from_str(&catalog.raw).map_err(|e| bad(&e.to_string()))?;
    for entry in raw["profiles"].as_array().into_iter().flatten() {
        let id = entry["id"].as_str().unwrap_or_default().to_string();
        if let Some((_, existing)) = history.iter().find(|(i, _)| *i == id) {
            if !same_profile(existing, entry) {
                return Err(bad("a catalogue profile ID is immutable"));
            }
        }
        upsert(history, id, entry.clone());
    }
    let mut families = BTreeSet::new();
    for (_, raw) in history.iter() {
        if !families.insert(CatalogProfile::parse(raw)?.identity.family_id) {
            return Err(bad("a model family needs one immutable profile"));
        }
    }
    Ok(())
}

/// The writers' lock beside the cache (`<cache>.lock`); none where the platform has none.
struct CacheLock(Option<std::fs::File>);

impl CacheLock {
    fn take(cache: &Path) -> Self {
        if let Some(dir) = cache.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}.lock", cache.display()))
            .ok()
            .filter(|f| f.lock().is_ok());
        Self(file)
    }
}

impl Drop for CacheLock {
    fn drop(&mut self) {
        if let Some(file) = &self.0 {
            let _ = file.unlock();
        }
    }
}

/// The catalogue at `url`, through `client` (`SemanticCatalogClient.fetch`: 10 s, 256 KiB). A
/// server not reached, or that throttles, is that error; anything else is the catalogue's.
pub(crate) fn fetch(client: &dyn HttpClient, url: &str) -> Result<String> {
    let mut request = HttpRequest::get(url);
    request.timeout = caller_timeout(client, FETCH_TIMEOUT);
    let response = client.send(&request).map_err(|e| {
        let detail = format!("GET {url}: {e}");
        match e.kind() {
            std::io::ErrorKind::InvalidInput => bad(&detail),
            _ => Error::Network(format!("the model catalogue: {detail}")),
        }
    })?;
    if response.status != 200 {
        return Err(status_error(&response, url));
    }
    let bytes = read_body(response, url, MAX_CATALOG_BYTES as u64)?;
    String::from_utf8(bytes).map_err(|_| bad("it is not UTF-8"))
}

/// The store for `vectors_dir`, loaded, then refreshed from `url`; a failed or refused
/// refresh is logged and returned, and the last good catalogue stays (`_refreshCatalog`).
/// `persist` false: nothing is written (the cache stays as it was, or absent).
pub(crate) fn refreshed(
    vectors_dir: &Path,
    url: &str,
    client: &dyn HttpClient,
    persist: bool,
) -> (CatalogStore, Option<Error>) {
    let mut store = CatalogStore::new(vectors_dir, url);
    store.persist = persist;
    if let Err(error) = store.load() {
        log::warn!("semantic catalogue cache: {error}");
    }
    let failed = fetch(client, url).and_then(|raw| store.refresh(&raw)).err();
    if let Some(error) = &failed {
        log::warn!("semantic catalogue refresh: {error}");
    }
    (store, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OTZARIA: &str = include_str!("../tests/data/otzaria_catalog.json");

    fn refused(json: &Value) -> bool {
        Catalog::parse(&serde_json::to_string(json).unwrap()).is_err()
    }

    #[test]
    fn otzaria_s_catalogue_reads() {
        let catalog = Catalog::parse(OTZARIA).unwrap();
        assert!(catalog.revision >= 1);
        let current = catalog.preferred().unwrap();
        assert_eq!(current.identity.family_id, "otzaria/Daas-P256-v1");
        assert_eq!(current.license_files()[0].name, "LICENSE");
        assert!(current
            .url_of(&current.graph)
            .starts_with("https://github.com/Otzaria/otzaria-semantic-search/releases/download/"));
    }

    #[test]
    fn what_the_app_refuses_is_refused() {
        let json: Value = serde_json::from_str(OTZARIA).unwrap();
        assert!(!refused(&json));
        let with = |edit: &dyn Fn(&mut Value)| {
            let mut json = json.clone();
            edit(&mut json);
            json
        };
        let profile = |edit: &'static dyn Fn(&mut Value)| {
            with(&move |json: &mut Value| edit(&mut json["profiles"][0]))
        };
        for base in [
            "https://example.com/model",
            "file:///mirror/model",
            "http://github.com/Otzaria/otzaria-semantic-search/releases/download/m",
            "https://github.com/Otzaria/otzaria-semantic-search/releases/download/latest",
            "https://github.com/Otzaria/otzaria-semantic-search/releases/download/m/",
            "https://github.com/Otzaria/otzaria-semantic-search/releases/download/m?x=1",
        ] {
            let mut json = json.clone();
            json["profiles"][0]["baseUrl"] = base.into();
            assert!(refused(&json), "{base}");
        }
        let mut encoded = json.clone();
        encoded["profiles"][0]["baseUrl"] =
            "https://github.com/Otzaria/otzaria-semantic-search/releases/download/model-%61".into();
        assert!(
            !refused(&encoded),
            "a percent-encoded tag reads as the app reads it"
        );
        assert!(refused(&profile(&|p| p["graph"]["size"] = 1.into())));
        assert!(refused(&profile(&|p| p["graph"]["size"] = 12.0.into())));
        assert!(refused(&with(&|j| j["recommended"] = "nothing".into())));
        assert!(refused(&with(&|j| j["revision"] = 0.into())));
        assert!(refused(&with(&|j| j["revision"] = 2.0.into())));
        assert!(!refused(&with(&|j| j["schemaVersion"] = 1.0.into())));
        assert!(refused(&with(
            &|j| j["replaceLegacySelection"] = "yes".into()
        )));
        assert!(!refused(&with(&|j| j["recommended"] = Value::Null)));
    }

    /// The identity's contract fields, each changed, are refused (the app's `knownRecipes`,
    /// recipe pair, token caps and pooling).
    #[test]
    fn the_model_contract_is_the_app_s() {
        let json: Value = serde_json::from_str(OTZARIA).unwrap();
        let raw = json["profiles"][0]["identityJson"].as_str().unwrap();
        for (from, to) in [
            ("\"max_tokens\": 512", "\"max_tokens\": 256"),
            ("\"query_max_tokens\": 128", "\"query_max_tokens\": 64"),
            ("\"pooling\": \"in-graph\"", "\"pooling\": \"mean\""),
            (
                "\"normalization_version\": 4",
                "\"normalization_version\": 1",
            ),
            (
                "\"embedding_text_version\": 3",
                "\"embedding_text_version\": 2",
            ),
            ("5649720201833056504", "5649720201833056505"),
        ] {
            assert!(raw.contains(from), "{from}");
            let changed = raw.replace(from, to);
            let mut json = json.clone();
            let profile = &mut json["profiles"][0];
            profile["identityJson"] = changed.clone().into();
            profile["identity"]["size"] = changed.len().into();
            profile["identity"]["sha256"] = sha256_hex(changed.as_bytes()).into();
            let error = Catalog::parse(&serde_json::to_string(&json).unwrap()).unwrap_err();
            assert!(error.to_string().contains("contract"), "{from}: {error}");
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sem-catalog-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn revised(revision: i64, edit: impl Fn(&mut Value)) -> String {
        let mut json: Value = serde_json::from_str(OTZARIA).unwrap();
        json["revision"] = revision.into();
        edit(&mut json);
        serde_json::to_string(&json).unwrap()
    }

    #[test]
    fn a_rollback_is_refused_and_the_last_good_catalogue_stays() {
        let dir = scratch("rollback");
        let mut store = CatalogStore::new(&dir, "u");
        store.refresh(&revised(5, |_| {})).unwrap();
        assert!(store.refresh(&revised(4, |_| {})).is_err());
        assert!(store
            .refresh(&revised(5, |j| j["recommended"] = Value::Null))
            .is_err());
        assert_eq!(store.current.as_ref().unwrap().revision, 5);

        // Read again from disk, the same holds; another source starts over.
        let mut again = CatalogStore::new(&dir, "u");
        again.load().unwrap();
        assert_eq!(again.preferred().unwrap().id, "daas-p256-e4l8-v2");
        assert!(again.refresh(&revised(4, |_| {})).is_err());
        let mut elsewhere = CatalogStore::new(&dir, "elsewhere");
        elsewhere.refresh(&revised(4, |_| {})).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_profile_is_immutable_and_one_per_family() {
        let dir = scratch("immutable");
        let mut store = CatalogStore::new(&dir, "u");
        store.refresh(&revised(1, |_| {})).unwrap();
        // The same ID with another label.
        assert!(store
            .refresh(&revised(2, |j| j["profiles"][0]["label"] = "other".into()))
            .unwrap_err()
            .to_string()
            .contains("immutable"));
        // Only its releases' prefix: taken, and kept for the next read from disk.
        store
            .refresh(&revised(2, |j| {
                j["profiles"][0]["vectorReleasePrefix"] = "vectors-moved-".into()
            }))
            .unwrap();
        let mut again = CatalogStore::new(&dir, "u");
        again.load().unwrap();
        assert_eq!(
            again.preferred().unwrap().vector_release_prefix,
            "vectors-moved-"
        );
        // A new ID for the same family.
        assert!(store
            .refresh(&revised(3, |j| j["profiles"][0]["id"] = "daas-again".into()))
            .is_err());
        // A catalogue that drops the profile keeps it in the history.
        store
            .refresh(&revised(3, |j| {
                j["profiles"] = Value::Array(Vec::new());
                j["recommended"] = Value::Null;
            }))
            .unwrap();
        assert!(store.preferred().is_none());
        assert!(store.for_family("otzaria/Daas-P256-v1").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_fetch_keeps_the_last_good_catalogue() {
        struct Offline;
        impl HttpClient for Offline {
            fn send(&self, _: &HttpRequest) -> std::io::Result<crate::http::HttpResponse> {
                Err(std::io::Error::other("offline"))
            }
        }
        let dir = scratch("offline");
        CatalogStore::new(&dir, "https://x/c.json")
            .refresh(&revised(7, |_| {}))
            .unwrap();
        let (store, failed) = refreshed(&dir, "https://x/c.json", &Offline, true);
        assert_eq!(store.current.as_ref().unwrap().revision, 7);
        assert!(matches!(failed, Some(Error::Network(_))), "{failed:?}");
        let (never, failed) = refreshed(&scratch("never"), "https://x/c.json", &Offline, true);
        assert!(never.current.is_none());
        assert!(matches!(failed, Some(Error::Network(_))), "{failed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
