//! The query model the engine keeps beside its set (S2a): one directory per model package,
//! `<vectors_dir>/models/<package checksum>/`, assembled and verified under a staging name
//! and renamed into place whole, never changed after. A set's identity names the packages
//! its vectors accept, so the set itself says which installed model to open: installing a
//! new model before the vectors that need it, and removing the old one only after, leaves no
//! moment in which the two disagree.

use crate::error::{Error, Result};
use otzaria_semantic_search::semantic::model_package::{validate_model, ONNX_TOKENIZER_FILE};
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const MODELS_DIR: &str = "models";
/// What the engine verified a directory to hold, written last.
const RECORD: &str = "package.json";
const STAGING: &str = ".staging-";
const TRASH: &str = ".trash-";
pub const DEFAULT_PRECISION: &str = "int8";

/// A licence or notice file of the model, as the model's authors wrote it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseText {
    pub file: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Record {
    pub family_id: String,
    pub tokenizer_checksum: String,
    pub checksum: String,
    pub quantization: String,
    pub graph: String,
    #[serde(default)]
    pub license: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct Installed {
    pub dir: PathBuf,
    pub record: Record,
}

impl Installed {
    pub fn graph(&self) -> PathBuf {
        self.dir.join(&self.record.graph)
    }

    pub fn package(&self) -> ModelPackage {
        ModelPackage {
            checksum: self.record.checksum.clone(),
            quantization: self.record.quantization.clone(),
        }
    }
}

pub fn models_dir(vectors_dir: &Path) -> PathBuf {
    vectors_dir.join(MODELS_DIR)
}

/// A file name a release may give a model file: one plain name, nothing that climbs.
pub(crate) fn safe_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && name.len() <= 128
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && !name.contains("..")
}

/// Whether `name` is a licence or notice file a model directory carries.
pub(crate) fn is_license_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    ["LICENSE", "LICENCE", "NOTICE", "COPYING"]
        .iter()
        .any(|p| upper.starts_with(p))
}

/// Every model installed under `vectors_dir`, as its record says.
pub(crate) fn installed(vectors_dir: &Path) -> Vec<Installed> {
    let Ok(entries) = fs::read_dir(models_dir(vectors_dir)) else {
        return Vec::new();
    };
    let mut found: Vec<Installed> = entries
        .flatten()
        .filter_map(|entry| {
            let dir = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let record: Record = serde_json::from_slice(&fs::read(dir.join(RECORD)).ok()?).ok()?;
            (record.checksum == name && safe_name(&record.graph))
                .then_some(Installed { dir, record })
        })
        .collect();
    found.sort_by(|a, b| a.record.checksum.cmp(&b.record.checksum));
    found
}

fn accepts(family: &ModelIdentity, record: &Record) -> bool {
    record.family_id == family.family_id
        && record.tokenizer_checksum == family.tokenizer_checksum
        && family
            .query_packages
            .iter()
            .any(|p| p.checksum == record.checksum && p.quantization == record.quantization)
}

/// The installed model `family` accepts: of `precision` when asked, else int8, else any.
pub(crate) fn choose<'a>(
    installed: &'a [Installed],
    family: &ModelIdentity,
    precision: Option<&str>,
) -> Option<&'a Installed> {
    let accepted = || installed.iter().filter(|m| accepts(family, &m.record));
    match precision {
        Some(precision) => accepted().find(|m| m.record.quantization == precision),
        None => accepted()
            .find(|m| m.record.quantization == DEFAULT_PRECISION)
            .or_else(|| accepted().next()),
    }
}

/// The precisions of the installed models `family` accepts.
pub(crate) fn precisions(vectors_dir: &Path, family: &ModelIdentity) -> Vec<String> {
    let mut found: Vec<String> = installed(vectors_dir)
        .into_iter()
        .filter(|m| accepts(family, &m.record))
        .map(|m| m.record.quantization)
        .collect();
    found.sort();
    found.dedup();
    found
}

/// A fresh directory to assemble the model `checksum` in.
pub(crate) fn staging(vectors_dir: &Path, checksum: &str) -> Result<PathBuf> {
    let dir = models_dir(vectors_dir).join(format!("{STAGING}{checksum}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| upd(format!("cannot create {}: {e}", dir.display())))?;
    Ok(dir)
}

fn upd(e: impl std::fmt::Display) -> Error {
    Error::Update(e.to_string())
}

/// Checks the files in `staging` as the package `package` (its graph `graph`) of the family
/// the vectors declare, then moves them into place. The package checksum is computed from
/// the files (the graph, its external data, `tokenizer.json`), so this holds the model to the
/// vectors' identity, not to what an index says of it.
pub(crate) fn install(
    vectors_dir: &Path,
    staging: &Path,
    family: &ModelIdentity,
    package: &ModelPackage,
    graph: &str,
    license: &[String],
) -> Result<Installed> {
    if !family.query_packages.contains(package) {
        return Err(upd(format!(
            "the vectors of model family {} do not accept the {} package {}",
            family.family_id, package.quantization, package.checksum
        )));
    }
    let validated = validate_model(&staging.join(graph))
        .map_err(|e| upd(format!("the downloaded model: {e}")))?;
    if validated.checksum() != package.checksum {
        return Err(upd(format!(
            "the downloaded model's package checksum is {}, and the vectors need {} ({})",
            validated.checksum(),
            package.checksum,
            package.quantization
        )));
    }
    let tokenizer = validated
        .files()
        .iter()
        .find(|f| f.relpath == ONNX_TOKENIZER_FILE)
        .map(|f| f.sha256.as_str());
    if tokenizer != Some(family.tokenizer_checksum.as_str()) {
        return Err(upd(format!(
            "the downloaded model's tokenizer is not the one the vectors were built with ({})",
            family.tokenizer_checksum
        )));
    }
    let model_json = staging.join("model.json");
    if model_json.exists() {
        let declared: ModelIdentity = fs::read(&model_json)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .ok_or_else(|| upd("the downloaded model.json is not a model identity"))?;
        if declared.family_id != family.family_id
            || declared.tokenizer_checksum != family.tokenizer_checksum
        {
            return Err(upd(format!(
                "the downloaded model.json declares family {}, and the vectors {}",
                declared.family_id, family.family_id
            )));
        }
    }
    let record = Record {
        family_id: family.family_id.clone(),
        tokenizer_checksum: family.tokenizer_checksum.clone(),
        checksum: package.checksum.clone(),
        quantization: package.quantization.clone(),
        graph: graph.to_string(),
        license: license.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&record).map_err(upd)?;
    fs::write(staging.join(RECORD), bytes).map_err(upd)?;
    let dir = models_dir(vectors_dir).join(&package.checksum);
    if dir.join(RECORD).exists() {
        let _ = fs::remove_dir_all(staging);
    } else {
        let _ = fs::remove_dir_all(&dir);
        fs::rename(staging, &dir)
            .map_err(|e| upd(format!("cannot move the model into {}: {e}", dir.display())))?;
    }
    Ok(Installed { dir, record })
}

/// Removes every model but `keep`, and what an interrupted install or removal left. Each is
/// renamed aside first, so none is ever seen half removed; one still in use (Windows) stays
/// until a later call.
pub(crate) fn prune(vectors_dir: &Path, keep: &[&str]) {
    let root = models_dir(vectors_dir);
    let Ok(entries) = fs::read_dir(&root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if name.starts_with(STAGING) || name.starts_with(TRASH) {
            let _ = fs::remove_dir_all(&path);
        } else if !keep.contains(&name.as_str()) {
            let trash = root.join(format!("{TRASH}{name}"));
            if fs::rename(&path, &trash).is_ok() {
                let _ = fs::remove_dir_all(&trash);
            }
        }
    }
}

/// The licence and notice files named, read from `dir`.
pub(crate) fn license_texts(dir: &Path, names: &[String]) -> Vec<LicenseText> {
    names
        .iter()
        .filter_map(|name| {
            Some(LicenseText {
                file: name.clone(),
                text: fs::read_to_string(dir.join(name)).ok()?,
            })
        })
        .collect()
}

/// The licence and notice files beside a graph the host named.
pub(crate) fn license_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| is_license_name(n) && !n.ends_with(".lock") && !n.ends_with(".part"))
        .collect();
    names.sort();
    names
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_that_climb_are_refused() {
        for name in [
            "model.onnx",
            "tokenizer.json",
            "LICENSE",
            "NOTICE.md",
            "a-b_c.d",
        ] {
            assert!(super::safe_name(name), "{name}");
        }
        for name in ["", "../x", "a/b", "a\\b", ".hidden", "a..b", "x y", "/abs"] {
            assert!(!super::safe_name(name), "{name}");
        }
    }
}
