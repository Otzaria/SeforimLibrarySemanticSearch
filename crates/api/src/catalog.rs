//! Otzaria's model catalogue, ported from the app (`semantic_model_catalog.dart`,
//! `semantic_catalog_store.dart`, the catalogue part of `semantic_search_repository.dart`):
//! which model family is current, and where each family's model files are. The catalogue's
//! location is the host's input, as the release index's is.
//!
//! The current model is the `recommended` profile; with none, the installed vectors' family
//! stays. A catalogue older than the last one read from the same URL, or the same revision
//! with other content, is refused; when the catalogue cannot be fetched, the last one read
//! is used.

use crate::error::{Error, Result};
use crate::model::safe_name;
use crate::update::{IndexFile, IndexModel, IndexModelPackage};
use otzaria_semantic_search::semantic::backend::Pooling;
use otzaria_semantic_search::semantic::model_package::{onnx_package_checksum, PackageFile};
use otzaria_semantic_search::semantic::recipe::{EmbeddingTextRecipe, TextNormalizationRecipe};
use otzaria_semantic_search::semantic::versioning::ModelIdentity;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

pub const MAX_CATALOG_BYTES: usize = 262_144;
const CACHE: &str = "catalog.json";
/// Families the app bundles; a catalogue profile must bring a new one.
const BUNDLED_FAMILIES: [&str; 3] = [
    "otzaria/Meivin-Embed-QA491-native256",
    "otzaria/Pardes-QA491-int8-384",
    "ArieLLL123/judaic-semantic-round2-onnx-zayit@1ec8dc68888bcea774ae9f735b2fe7cd9dc7f3ca",
];
const OFFICIAL_ORIGIN: &str =
    "https://github.com/Otzaria/otzaria-semantic-search/releases/download/";

/// One file of a profile's model release, its SHA-256 pinned by the catalogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogFile {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct CatalogProfile {
    pub id: String,
    pub label: String,
    pub identity: ModelIdentity,
    pub identity_json: String,
    pub base_url: String,
    pub vector_release_prefix: String,
    /// The family's release index, absolute or relative to the catalogue; `None` leaves the
    /// host's.
    pub vectors_index: Option<String>,
    pub graph: CatalogFile,
    pub tokenizer: CatalogFile,
    pub identity_file: CatalogFile,
    pub license: CatalogFile,
    pub notice: Option<CatalogFile>,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub revision: u64,
    pub recommended: Option<String>,
    pub replace_legacy_selection: bool,
    pub profiles: Vec<CatalogProfile>,
    pub raw: String,
}

fn bad(what: &str) -> Error {
    Error::Update(format!("the model catalogue: {what}"))
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_slug(s: &str) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && s.len() <= 64
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// `^[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}$`, no `..`, not `latest`: a release tag.
fn is_tag(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && s.len() <= 128
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-'))
        && !s.contains("..")
        && s != "latest"
}

/// The model release's location: the official releases, or, for a catalogue read from a
/// local folder (a mirror, a test), a folder there.
fn trusted_base(base: &str, local: bool) -> bool {
    if let Some(tag) = base.strip_prefix(OFFICIAL_ORIGIN) {
        return is_tag(tag);
    }
    local
        && url::Url::parse(base)
            .is_ok_and(|u| u.scheme() == "file" && u.query().is_none() && u.fragment().is_none())
}

fn file(value: Option<&Value>) -> Result<CatalogFile> {
    let value = value
        .and_then(Value::as_object)
        .ok_or_else(|| bad("a model file is missing"))?;
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let size = value.get("size").and_then(Value::as_u64).unwrap_or(0);
    let sha256 = value
        .get("sha256")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !safe_name(name) || !(1..=2_000_000_000).contains(&size) || !is_sha256(sha256) {
        return Err(bad(&format!("the model file {name:?} is not valid")));
    }
    Ok(CatalogFile {
        name: name.to_string(),
        size,
        sha256: sha256.to_string(),
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl CatalogProfile {
    fn parse(json: &Value, local: bool) -> Result<Self> {
        let id = json.get("id").and_then(Value::as_str).unwrap_or_default();
        if !is_slug(id) {
            return Err(bad(&format!("the profile ID {id:?} is not valid")));
        }
        let label = json
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let raw = json
            .get("identityJson")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if label.is_empty() || label.chars().count() > 120 || raw.is_empty() || raw.len() > 16384 {
            return Err(bad(&format!("the profile {id} is not valid")));
        }
        let identity: ModelIdentity = serde_json::from_str(raw)
            .map_err(|e| bad(&format!("the profile {id}'s identity: {e}")))?;
        if identity.query_packages.is_empty() {
            return Err(bad(&format!("the profile {id} declares no query package")));
        }
        if BUNDLED_FAMILIES.contains(&identity.family_id.as_str()) {
            return Err(bad(&format!(
                "the profile {id} must use a new model family"
            )));
        }
        // A new text algorithm still needs a software update: never reinterpret one.
        let query_package = identity
            .query_packages
            .iter()
            .find(|p| p.quantization == "int8");
        let supported = EmbeddingTextRecipe::from_version(identity.embedding_text_version).is_ok()
            && TextNormalizationRecipe::from_version(identity.normalization_version).is_ok()
            && Pooling::parse(&identity.pooling).is_ok()
            && (1..=4096).contains(&identity.embedding_dim);
        let Some(query_package) = query_package.filter(|_| supported) else {
            return Err(bad(&format!(
                "the profile {id}'s model contract is not one this build supports"
            )));
        };
        let prefix = json
            .get("vectorReleasePrefix")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let middle = prefix
            .strip_prefix("vectors-")
            .and_then(|p| p.strip_suffix('-'))
            .unwrap_or_default();
        if !is_slug(middle) {
            return Err(bad(&format!("the profile {id}'s vectors release prefix")));
        }
        let base_url = json
            .get("baseUrl")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !trusted_base(base_url, local) {
            return Err(bad(&format!(
                "the profile {id}'s model is not at a trusted origin"
            )));
        }
        let vectors_index = match json.get("vectorsIndex") {
            None | Some(Value::Null) => None,
            Some(Value::String(url)) => Some(url.clone()),
            Some(_) => return Err(bad(&format!("the profile {id}'s vectorsIndex"))),
        };
        let graph = file(json.get("graph"))?;
        let tokenizer = file(json.get("tokenizer"))?;
        let identity_file = file(json.get("identity"))?;
        let license = file(json.get("license"))?;
        let notice = match json.get("notice") {
            None | Some(Value::Null) => None,
            value => Some(file(value)?),
        };
        let checksum = onnx_package_checksum(&[&graph, &tokenizer].map(|f| PackageFile {
            relpath: f.name.clone(),
            path: Default::default(),
            size: f.size,
            sha256: f.sha256.clone(),
        }));
        let names: BTreeSet<&str> = [&graph, &tokenizer, &identity_file, &license]
            .into_iter()
            .chain(notice.as_ref())
            .map(|f| f.name.as_str())
            .collect();
        if !graph.name.ends_with(".onnx")
            || checksum != query_package.checksum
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
            base_url: base_url.trim_end_matches('/').to_string(),
            vector_release_prefix: prefix.to_string(),
            vectors_index,
            graph,
            tokenizer,
            identity_file,
            license,
            notice,
        })
    }

    /// The profile's model as a release index lists one: its int8 package, every file at
    /// `<baseUrl>/<name>`, the notice before the licence.
    pub fn model(&self) -> IndexModel {
        let files = [
            &self.graph,
            &self.tokenizer,
            &self.identity_file,
            &self.license,
        ]
        .into_iter()
        .chain(self.notice.as_ref())
        .map(|f| {
            let file = IndexFile {
                url: format!("{}/{}", self.base_url, f.name),
                size: f.size,
                sha256: f.sha256.clone(),
                ..IndexFile::default()
            };
            (f.name.clone(), file)
        })
        .collect();
        let package = self
            .identity
            .query_packages
            .iter()
            .find(|p| p.quantization == "int8")
            .expect("checked when parsed");
        IndexModel {
            family_id: self.identity.family_id.clone(),
            tokenizer_checksum: self.identity.tokenizer_checksum.clone(),
            packages: vec![IndexModelPackage {
                checksum: package.checksum.clone(),
                quantization: package.quantization.clone(),
                graph: self.graph.name.clone(),
            }],
            files,
            license: self
                .notice
                .iter()
                .chain([&self.license])
                .map(|f| f.name.clone())
                .collect(),
        }
    }
}

impl Catalog {
    /// `raw` checked as the app checks it; `local` for a catalogue read from a local folder.
    pub fn parse(raw: &str, local: bool) -> Result<Self> {
        if raw.len() > MAX_CATALOG_BYTES {
            return Err(bad("it is too large"));
        }
        let json: Value = serde_json::from_str(raw).map_err(|e| bad(&e.to_string()))?;
        let revision = json.get("revision").and_then(Value::as_u64).unwrap_or(0);
        let profiles = json.get("profiles").and_then(Value::as_array);
        let replace = json.get("replaceLegacySelection");
        if json.get("schemaVersion").and_then(Value::as_u64) != Some(1)
            || revision < 1
            || profiles.is_none_or(|p| p.len() > 16)
            || replace.is_some_and(|r| !r.is_null() && !r.is_boolean())
        {
            return Err(bad("it is not a catalogue this build reads"));
        }
        let mut parsed: Vec<CatalogProfile> = Vec::new();
        for item in profiles.into_iter().flatten() {
            let profile = CatalogProfile::parse(item, local)?;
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
            replace_legacy_selection: replace.and_then(Value::as_bool).unwrap_or(false),
            profiles: parsed,
            raw: raw.to_string(),
        })
    }

    pub fn preferred(&self) -> Option<&CatalogProfile> {
        let id = self.recommended.as_deref()?;
        self.profiles.iter().find(|p| p.id == id)
    }

    pub fn for_family(&self, family_id: &str) -> Option<&CatalogProfile> {
        self.profiles
            .iter()
            .find(|p| p.identity.family_id == family_id)
    }

    /// The model to update to: the recommended one, else the installed family's.
    pub fn current(&self, installed_family: Option<&str>) -> Option<&CatalogProfile> {
        self.preferred()
            .or_else(|| installed_family.and_then(|f| self.for_family(f)))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Cached {
    url: String,
    catalogue: String,
}

/// The catalogue at `url`, held against the last one read from it (kept in `vectors_dir`);
/// that one when `url` cannot be fetched.
pub(crate) fn load(
    vectors_dir: &Path,
    url: &str,
    fetch: impl Fn(&str) -> Result<Vec<u8>>,
) -> Result<Catalog> {
    let local = url.starts_with("file:");
    let path = vectors_dir.join(CACHE);
    let cached: Option<Cached> = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let previous = cached
        .as_ref()
        .filter(|c| c.url == url)
        .and_then(|c| Catalog::parse(&c.catalogue, local).ok());
    let raw = match fetch(url) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|_| bad("it is not UTF-8"))?,
        Err(error) => return previous.ok_or(error),
    };
    let catalog = Catalog::parse(&raw, local)?;
    if let Some(previous) = &previous {
        let same = serde_json::from_str::<Value>(&raw).ok()
            == serde_json::from_str::<Value>(&previous.raw).ok();
        if catalog.revision < previous.revision || (catalog.revision == previous.revision && !same)
        {
            return Err(bad(
                "its revision went back, or was reused for other content",
            ));
        }
    }
    std::fs::create_dir_all(vectors_dir).map_err(|e| bad(&e.to_string()))?;
    let encoded = serde_json::to_vec(&Cached {
        url: url.to_string(),
        catalogue: raw,
    })
    .map_err(|e| bad(&e.to_string()))?;
    let partial = path.with_extension("json.part");
    std::fs::write(&partial, encoded)
        .and_then(|()| std::fs::rename(&partial, &path))
        .map_err(|e| bad(&format!("cannot keep it: {e}")))?;
    Ok(catalog)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OTZARIA: &str = include_str!("../tests/data/otzaria_catalog.json");

    #[test]
    fn otzaria_s_catalogue_reads() {
        let catalog = Catalog::parse(OTZARIA, false).unwrap();
        assert!(catalog.revision >= 1);
        let current = catalog.current(None).unwrap();
        assert_eq!(current.identity.family_id, "otzaria/Daas-P256-v1");
        let model = current.model();
        assert_eq!(model.packages[0].quantization, "int8");
        assert_eq!(model.license.last().unwrap(), "LICENSE");
        assert!(model.files["model.onnx"].url.starts_with(OFFICIAL_ORIGIN));
        assert_eq!(
            catalog.current(Some("otzaria/Daas-P256-v1")).unwrap().id,
            current.id
        );
    }

    #[test]
    fn what_the_app_refuses_is_refused() {
        let mut json: Value = serde_json::from_str(OTZARIA).unwrap();
        let refused = |json: &Value, local: bool| {
            Catalog::parse(&serde_json::to_string(json).unwrap(), local).is_err()
        };
        assert!(!refused(&json, false));
        fn profile(json: &mut Value) -> &mut Value {
            &mut json["profiles"][0]
        }
        let base = profile(&mut json)["baseUrl"].clone();
        profile(&mut json)["baseUrl"] = "https://example.com/model".into();
        assert!(refused(&json, false));
        profile(&mut json)["baseUrl"] = "file:///mirror/model".into();
        assert!(refused(&json, false) && !refused(&json, true));
        profile(&mut json)["baseUrl"] = base;
        profile(&mut json)["graph"]["size"] = 1.into();
        assert!(refused(&json, false));
        let mut json: Value = serde_json::from_str(OTZARIA).unwrap();
        json["recommended"] = "nothing".into();
        assert!(refused(&json, false));
        json["recommended"] = Value::Null;
        json["revision"] = 0.into();
        assert!(refused(&json, false));
    }

    #[test]
    fn a_catalogue_that_goes_back_is_refused_and_a_lost_one_is_remembered() {
        let dir = std::env::temp_dir().join(format!("sem-catalog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let serve = |raw: String| move |_: &str| Ok(raw.clone().into_bytes());
        let mut json: Value = serde_json::from_str(OTZARIA).unwrap();
        json["revision"] = 5.into();
        let newer = serde_json::to_string(&json).unwrap();
        assert_eq!(load(&dir, "u", serve(newer.clone())).unwrap().revision, 5);
        let lost = |_: &str| Err(Error::Update("offline".into()));
        assert_eq!(load(&dir, "u", lost).unwrap().revision, 5);
        json["revision"] = 4.into();
        let older = serde_json::to_string(&json).unwrap();
        assert!(load(&dir, "u", serve(older.clone())).is_err());
        json["revision"] = 5.into();
        json["recommended"] = Value::Null;
        assert!(load(&dir, "u", serve(serde_json::to_string(&json).unwrap())).is_err());
        assert!(load(&dir, "elsewhere", serve(older)).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
