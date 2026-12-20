//! Where a keyed set finds each generation's catalog: the key directory of the generation,
//! over the key file and key extras of its library version, opened or built.

use crate::directory::{KeyDirectory, Source};
use crate::extras::Extras;
use crate::file::{Error, KeyFile};
use otzaria_semantic_search::semantic::keyed_set::{
    KeyCatalog, KeyCatalogSource, KeyedSet, DIRECTORY_FILE,
};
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

/// Opens — or builds — the key directory of each generation a keyed set opens, and keeps
/// the last one for the resolver.
#[derive(Default)]
pub struct DirectorySource {
    last: Mutex<Option<(PathBuf, Arc<KeyDirectory>)>>,
}

impl DirectorySource {
    pub fn new() -> Self {
        Self::default()
    }

    /// The key directory of `set`'s generation.
    pub fn directory(&self, set: &KeyedSet) -> Result<Arc<KeyDirectory>, Error> {
        let path = set.generation_dir().join(DIRECTORY_FILE);
        if let Some((cached, directory)) =
            &*self.last.lock().unwrap_or_else(PoisonError::into_inner)
        {
            if *cached == path {
                return Ok(Arc::clone(directory));
            }
        }
        let version = set.library_version();
        let keys_path = key_file_path(set.dir(), version);
        let keys = Arc::new(
            KeyFile::open(&keys_path)
                .map_err(|e| Error(format!("{}: {}", keys_path.display(), e.0)))?,
        );
        if keys.library_version() != version {
            return Err(Error(format!(
                "{} holds library version {}, not {version}",
                keys_path.display(),
                keys.library_version()
            )));
        }
        let extras_file = extras_path(set.dir(), version);
        let extras = if extras_file.exists() {
            Extras::read(&extras_file)
                .map_err(|e| Error(format!("{}: {}", extras_file.display(), e.0)))?
        } else {
            log::warn!(
                "{} is missing: short lines resolve to no vector",
                extras_file.display()
            );
            Extras::new(version, Vec::new(), Vec::new())
        };
        let sources: Vec<Source<'_>> = set
            .segment_ids()
            .enumerate()
            .map(|(seg, id)| Source {
                id,
                layout: set.layout(seg),
            })
            .collect();
        let directory = Arc::new(KeyDirectory::open_or_build(&path, keys, &extras, &sources)?);
        *self.last.lock().unwrap_or_else(PoisonError::into_inner) =
            Some((path, Arc::clone(&directory)));
        Ok(directory)
    }

    /// The directory last opened, when it is the one of the generation at `generation_dir`.
    pub fn cached(&self, generation_dir: &Path) -> Option<Arc<KeyDirectory>> {
        let last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        last.as_ref()
            .filter(|(path, _)| path.parent() == Some(generation_dir))
            .map(|(_, directory)| Arc::clone(directory))
    }
}

impl KeyCatalogSource for DirectorySource {
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        self.directory(set)
            .map(|directory| directory as Arc<dyn KeyCatalog>)
            .map_err(|e| e.0)
    }
}
