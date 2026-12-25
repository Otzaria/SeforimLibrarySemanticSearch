//! Where a keyed set finds each generation's catalog: the key directory of the generation,
//! over the key file and key extras of its library version, opened or built.

use crate::directory::{binding, dead_of, is_built_from, set_aside, KeyDirectory, Source};
use crate::extras::Extras;
use crate::file::{Error, KeyFile};
use otzaria_semantic_search::errors::SemanticSearchError;
use otzaria_semantic_search::semantic::keyed_set::{
    self, KeyCatalog, KeyCatalogSource, KeyedSet, DIRECTORY_FILE,
};
use otzaria_semantic_search::semantic::segment_set::SetInfo;
use std::borrow::Cow;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

/// Where the set at `vectors_dir` keeps the key file of library version `version`.
pub fn key_file_path(vectors_dir: &Path, version: u32) -> PathBuf {
    vectors_dir.join("keys").join(format!("v{version}.olk"))
}

/// Where the set at `vectors_dir` keeps the key extras of library version `version`.
pub fn extras_path(vectors_dir: &Path, version: u32) -> PathBuf {
    vectors_dir.join("keys").join(format!("v{version}.oka"))
}

/// The key file of `version` in the set at `vectors_dir`.
pub(crate) fn open_keys(vectors_dir: &Path, version: u32) -> Result<KeyFile, Error> {
    let path = key_file_path(vectors_dir, version);
    let keys = KeyFile::open(&path).map_err(|e| e.context(path.display()))?;
    if keys.library_version() != version {
        return Err(Error::new(format!(
            "{} holds library version {}, not {version}",
            path.display(),
            keys.library_version()
        )));
    }
    Ok(keys)
}

/// Whether the set at `vectors_dir` has the key file and the key extras of library version
/// `version`, as far as their headers and lengths say. An installer asks: a set without its
/// extras opens, and leaves its short lines out of every search.
pub fn check_installed(vectors_dir: &Path, version: u32) -> Result<(), Error> {
    open_keys(vectors_dir, version)?;
    let path = extras_path(vectors_dir, version);
    let (held, _) = Extras::declared(&path).map_err(|e| e.context(path.display()))?;
    if held != version {
        return Err(Error::new(format!(
            "{} holds library version {held}, not {version}",
            path.display()
        )));
    }
    Ok(())
}

/// What is installed at `vectors_dir`, without opening an index ([`keyed_set::info`]), its
/// dead codes as its generation's key directory counts them; none before one is built.
pub fn info(vectors_dir: &Path) -> Result<Option<SetInfo>, SemanticSearchError> {
    keyed_set::info_counting(vectors_dir, &|generation, vectors| {
        dead_of(&generation.join(DIRECTORY_FILE), vectors)
    })
}

/// The indexes of `set` as a directory takes them.
pub(crate) fn sources(set: &KeyedSet) -> Vec<Source<'_>> {
    set.segment_ids()
        .enumerate()
        .map(|(seg, id)| Source {
            id,
            layout: set.layout(seg),
        })
        .collect()
}

/// How many directories a source keeps: while a compaction prepares its new generation's,
/// the one being searched stays.
const KEPT: usize = 2;

/// Opens — or builds — the key directory of each generation a keyed set opens, and keeps
/// the last [`KEPT`] for the resolver.
#[derive(Default)]
pub struct DirectorySource {
    /// The last one last.
    last: Mutex<Vec<(PathBuf, Arc<KeyDirectory>)>>,
}

impl DirectorySource {
    pub fn new() -> Self {
        Self::default()
    }

    /// The key directory of `set`'s generation: the one kept, while its key file, its extras
    /// and its own file are those it was opened with.
    pub fn directory(&self, set: &KeyedSet) -> Result<Arc<KeyDirectory>, Error> {
        let path = set.generation_dir().join(DIRECTORY_FILE);
        let version = set.library_version();
        let keys = Arc::new(open_keys(set.dir(), version)?);
        let extras_file = extras_path(set.dir(), version);
        // Their digest alone: a directory already built needs no more.
        let (extras_sha256, missing) = match Extras::declared(&extras_file) {
            Ok((_, sha256)) => (sha256, None),
            Err(e) if e.io_kind() == Some(ErrorKind::NotFound) => {
                log::warn!(
                    "{} is missing: short lines resolve to no vector",
                    extras_file.display()
                );
                let none = Extras::new(version, Vec::new(), Vec::new());
                (none.sha256(), Some(none))
            }
            Err(e) => return Err(e.context(extras_file.display())),
        };
        let extras = || match missing {
            Some(none) => Ok(Cow::Owned(none)),
            None => Extras::read(&extras_file)
                .map(Cow::Owned)
                .map_err(|e| e.context(extras_file.display())),
        };
        let sources = sources(set);
        if let Some(directory) = self.kept(&path, &binding(&keys, &extras_sha256, &sources)) {
            return Ok(directory);
        }
        let directory = Arc::new(KeyDirectory::open_or_build_with(
            &path,
            keys,
            &extras_sha256,
            extras,
            &sources,
        )?);
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        last.retain(|(kept, _)| *kept != path);
        last.push((path, Arc::clone(&directory)));
        if last.len() > KEPT {
            last.remove(0);
        }
        Ok(directory)
    }

    /// [`Self::directory`], every byte of the key file and of the directory checked, the
    /// directory against what a build writes now: one that differs is built again.
    pub fn checked(&self, set: &KeyedSet) -> Result<Arc<KeyDirectory>, Error> {
        let path = set.generation_dir().join(DIRECTORY_FILE);
        let version = set.library_version();
        for _ in 0..2 {
            let directory = self.directory(set)?;
            let keys = directory.key_file();
            keys.verify()
                .map_err(|e| e.context(key_file_path(set.dir(), version).display()))?;
            if directory.in_memory() {
                return Ok(directory);
            }
            let extras_file = extras_path(set.dir(), version);
            let extras = match Extras::read(&extras_file) {
                Err(e) if e.io_kind() == Some(ErrorKind::NotFound) => {
                    Extras::new(version, Vec::new(), Vec::new())
                }
                read => read.map_err(|e| e.context(extras_file.display()))?,
            };
            if is_built_from(&path, keys, &extras, &sources(set))
                .map_err(|e| e.context(path.display()))?
            {
                return Ok(directory);
            }
            log::error!("{} is damaged; it is built again", path.display());
            set_aside(&path);
            let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
            last.retain(|(kept, _)| *kept != path);
        }
        Err(Error::new(format!(
            "{} is damaged, and could not be replaced",
            path.display()
        )))
    }

    /// The directory kept for `path`, now the last; one no longer that of `binding` is dropped.
    fn kept(&self, path: &Path, binding: &[u8; 32]) -> Option<Arc<KeyDirectory>> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        let at = last.iter().position(|(kept, _)| kept == path)?;
        let held = last.remove(at);
        if !held.1.is_current(binding) {
            return None;
        }
        let directory = Arc::clone(&held.1);
        last.push(held);
        Some(directory)
    }

    /// The directory of the generation at `generation_dir`, when it is one of those kept.
    pub fn cached(&self, generation_dir: &Path) -> Option<Arc<KeyDirectory>> {
        let last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        last.iter()
            .find(|(path, _)| path.parent() == Some(generation_dir))
            .map(|(_, directory)| Arc::clone(directory))
    }
}

impl KeyCatalogSource for DirectorySource {
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        self.directory(set)
            .map(|directory| directory as Arc<dyn KeyCatalog>)
            .map_err(|e| e.0)
    }

    fn checked_catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        self.checked(set)
            .map(|directory| directory as Arc<dyn KeyCatalog>)
            .map_err(|e| e.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KeyFileResolver, KeyFileWriter};
    use otzaria_semantic_search::cancellation::CancellationToken;
    use otzaria_semantic_search::semantic::ivf::fixture::Quantizer;
    use otzaria_semantic_search::semantic::resolve::CandidateResolver;
    use otzaria_semantic_search::semantic::segment_set::CompactionPolicy;
    use otzaria_semantic_search::semantic::versioning::{
        IndexVersion, ModelIdentity, ModelPackage, StoreIdentity, TextIdentity,
    };
    use sha2::{Digest, Sha256};

    /// A line shorter than an embedded one, which no code is keyed by.
    const SHORT: u64 = 9001;

    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Library 3 — a book of the lines keyed 1..=70 and one of [`SHORT`] — and generation 1 of
    /// a set of codes for 1..=70, at `dir`. No key extras.
    fn a_set(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
        for folder in ["keys", "segments", "gen-000001"] {
            std::fs::create_dir_all(dir.join(folder)).unwrap();
        }
        let mut writer = KeyFileWriter::create(&key_file_path(dir, 3), 3).unwrap();
        let keys: Vec<u64> = (1..=70).chain([SHORT]).collect();
        let n = keys.len();
        writer
            .add_book(1, 3, &vec![1; n], &keys, &vec![0; n])
            .unwrap();
        writer.finish().unwrap();

        let id = format!("{:032x}", 1);
        let file = format!("segments/{id}.ivf.faiss");
        let items: Vec<(i64, Vec<f32>)> = (1..=70)
            .map(|key| {
                let angle = key as f32 / 50.0;
                (key, vec![angle.cos(), angle.sin()])
            })
            .collect();
        let vectors: Vec<Vec<f32>> = items.iter().map(|(_, v)| v.clone()).collect();
        Quantizer::fit(&vectors, 2)
            .write(&items, &dir.join(&file))
            .unwrap();
        let index = std::fs::read(dir.join(&file)).unwrap();

        let sum = "a".repeat(64);
        let identity = IndexVersion {
            text: TextIdentity::with_line_text_version(1),
            model: ModelIdentity {
                family_id: "test@1".into(),
                tokenizer_checksum: sum.clone(),
                embedding_dim: 2,
                pooling: "mean".into(),
                max_tokens: 512,
                query_max_tokens: None,
                embedding_text_version: 1,
                normalization_version: 1,
                chunking_identity: 1,
                query_packages: vec![ModelPackage {
                    checksum: sum.clone(),
                    quantization: "int8".into(),
                }],
            },
            store: StoreIdentity {
                backend_id: "otzaria-oxv".into(),
                store_format_version: 2,
                vector_precision: "i8-sym-vec".into(),
                vector_normalization: None,
            },
        };
        let set = format!(
            r#"{{"format":"{format}","format_version":{version},"generation":1,
            "identity":{{
              "text":{{"line_text_version":1,"key_version":{key_version}}},
              "model":{{"family_id":"test@1","tokenizer_checksum":"{sum}","embedding_dim":2,
                "pooling":"mean","max_tokens":512,"embedding_text_version":1,
                "normalization_version":1,"chunking_identity":1,
                "query_packages":[{{"checksum":"{sum}","quantization":"int8"}}]}},
              "store":{{"backend_id":"otzaria-oxv","store_format_version":2,
                "vector_precision":"i8-sym-vec"}}}},
            "identity_digest":"{digest}","codec_params_sha256":"{sum}","library_version":3,
            "library_release_tag":"v3","created_at":"2026-10-01T00:00:00Z",
            "segments":[{{"id":"{id}","kind":"base","from":0,"to":3,
              "index":{{"file":"{file}","sha256":"{sha256}","size":{size}}},"vectors":70,
              "provenance":{{"passage_package":{{"checksum":"{sum}","quantization":"fp32"}},
                "worker":{{"backend":"test","device":"cpu"}}}}}}]}}"#,
            format = keyed_set::FORMAT,
            version = keyed_set::FORMAT_VERSION,
            key_version = identity.text.key_version,
            digest = identity.identity_digest_hex(),
            sha256 = hex(&index),
            size = index.len(),
        );
        std::fs::write(dir.join("gen-000001/set.json"), &set).unwrap();
        std::fs::write(
            dir.join("CURRENT"),
            format!(
                r#"{{"generation":1,"set":"gen-000001/set.json","set_sha256":"{}"}}"#,
                hex(set.as_bytes())
            ),
        )
        .unwrap();
    }

    fn test_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("line-keys-{name}-{}", std::process::id()))
    }

    /// The code the first window of `key`'s line uses.
    fn code(directory: &KeyDirectory, key: u64) -> u32 {
        let window = directory.windows_of(key).next().unwrap();
        directory.codes()[window as usize]
    }

    /// A bit flipped in the directory's dead codes, which no open sees, costs no line its
    /// code: the compaction builds the directory again first.
    #[test]
    fn a_compaction_over_a_damaged_directory_keeps_every_line() {
        let dir = test_dir("flipped-dead");
        a_set(&dir);
        let set = KeyedSet::open(&dir).unwrap();
        let directory = DirectorySource::new().directory(&set).unwrap();
        let position = code(&directory, 7);
        drop(directory);
        let okd = set.generation_dir().join(DIRECTORY_FILE);
        let mut bytes = std::fs::read(&okd).unwrap();
        let dead = u64::from_le_bytes(bytes[112..120].try_into().unwrap()) as usize;
        bytes[dead + position as usize / 8] ^= 1 << (position % 8);
        std::fs::write(&okd, &bytes).unwrap();
        let source = DirectorySource::new();
        assert!(!source.directory(&set).unwrap().is_live(position));
        drop(set);

        let force = CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        };
        let report = keyed_set::compact(&dir, &force, &source, &CancellationToken::new()).unwrap();
        assert_eq!((report.compacted, report.vectors_after), (true, 70));
        let set = KeyedSet::open(&dir).unwrap();
        assert_eq!(set.generation(), 2);
        let directory = source.directory(&set).unwrap();
        assert!((1..=70).all(|key| code(&directory, key) != crate::directory::NONE));
        drop((directory, set));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One generation's directory is kept while its inputs and its file are the same: key
    /// extras that come back, or the file taken away, give another.
    #[test]
    fn a_directory_is_opened_again_when_its_inputs_or_its_file_change() {
        let dir = test_dir("restored-extras");
        a_set(&dir);
        let set = KeyedSet::open(&dir).unwrap();
        let source = DirectorySource::new();
        let without = source.directory(&set).unwrap();
        assert_eq!(code(&without, SHORT), crate::directory::NONE);
        assert!(Arc::ptr_eq(&without, &source.directory(&set).unwrap()));

        let extras = Extras::new(3, vec![(SHORT, 70)], Vec::new());
        extras.write(&extras_path(&dir, 3)).unwrap();
        let with = source.directory(&set).unwrap();
        assert_eq!(
            code(&with, SHORT),
            code(&with, 70) | crate::directory::ALIAS
        );
        // The one being searched goes on answering, though its file was replaced.
        assert_eq!(code(&without, 70), code(&with, 70));
        assert!(!with.in_memory(), "written over the one still open");
        let generation = |d: &Arc<KeyDirectory>| KeyFileResolver::new(d.clone(), 1).generation();
        assert_ne!(generation(&without), generation(&with));
        assert!(Arc::ptr_eq(&with, &source.directory(&set).unwrap()));
        assert!(Arc::ptr_eq(&with, &source.checked(&set).unwrap()));
        assert!(Arc::ptr_eq(
            &with,
            &source.cached(&set.generation_dir()).unwrap()
        ));

        set_aside(&set.generation_dir().join(DIRECTORY_FILE));
        let again = source.directory(&set).unwrap();
        assert!(!Arc::ptr_eq(&with, &again) && !again.in_memory());
        drop((without, with, again, source, set));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A set without its key extras opens; an installer is told they are missing.
    #[test]
    fn a_set_without_its_extras_is_not_installed_whole() {
        let dir = std::env::temp_dir().join(format!("line-keys-installed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("keys")).unwrap();
        assert!(check_installed(&dir, 3).is_err());
        let mut writer = KeyFileWriter::create(&key_file_path(&dir, 3), 3).unwrap();
        writer.add_book(1, 3, &[1], &[7], &[0]).unwrap();
        writer.finish().unwrap();
        let path = extras_path(&dir, 3);
        let missing = check_installed(&dir, 3).unwrap_err();
        assert_eq!(missing.io_kind(), Some(ErrorKind::NotFound));
        let extras = Extras::new(3, vec![(1, 7)], vec![(1, 9)]);
        extras.write(&path).unwrap();
        check_installed(&dir, 3).unwrap();
        assert_eq!(Extras::declared(&path).unwrap(), (3, extras.sha256()));
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(check_installed(&dir, 3).is_err(), "cut short");
        Extras::new(2, Vec::new(), Vec::new()).write(&path).unwrap();
        assert!(check_installed(&dir, 3).is_err(), "another version's");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
