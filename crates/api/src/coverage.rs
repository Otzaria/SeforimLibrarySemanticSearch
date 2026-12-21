//! How much of the library a vector set covers, ported from the engine the app uses today
//! (`semantic_coverage`, `semantic_covered_books`, `LiveResolver::coverage`) and the app's
//! `coveredBooksStamp`. The library's lines are the key file's: a line is keyed when it has a
//! window 0 (the old `chunkKey` column), and covered when the generation the set serves holds
//! a code for that window, its key's own or, for a short line, the live neighbour's it
//! shares; the key directory of the generation says which.

use crate::engine::{cancel_check, CancellationToken, Engine};
use crate::error::{Error, Result};
use line_keys::directory::NONE;
use line_keys::DirectorySource;
use otzaria_semantic_search::semantic::keyed_set::{self, KeyedSet};
use otzaria_semantic_search::semantic::segment_set::SetInfo;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// As [`Engine::coverage`] counts it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Coverage {
    /// Lines the recipe embeds: the lines a vector could exist for.
    pub live_keyed_lines: u64,
    /// Those whose text the set holds a vector for.
    pub covered_lines: u64,
    /// Books with a keyed line.
    pub books_live: u32,
    /// Books with a covered line.
    pub books_covered: u32,
    /// The library version the set stands at.
    pub vectors_library_version: u32,
    /// `covered_lines / live_keyed_lines`, or 0 when no line is keyed.
    pub ratio: f64,
}

/// The books a set covers, and the state of the set the answer is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoveredBooks {
    /// The `book.id` of every book with a covered line, sorted.
    pub book_ids: Vec<u64>,
    /// What the answer depends on in the set: its identity digest, the checksum of each index
    /// of the generation it serves, and the library version whose key file says which of
    /// their codes lines use. Compare it for equality only.
    pub set_key: String,
    /// The generation the answer is for.
    pub generation: u64,
    /// The library version that generation stands at.
    pub vectors_library_version: u32,
    /// The answer is for the generation before `CURRENT`, which did not open.
    pub recovered_from_previous: bool,
}

struct Counted {
    keyed_lines: u64,
    covered_lines: u64,
    books_live: u32,
    covered_books: Vec<u64>,
}

fn coverage_of_set(vectors_dir: &Path, cancel: &CancellationToken) -> Result<(SetInfo, Counted)> {
    if keyed_set::info(vectors_dir)?.is_none() {
        return Err(Error::NotFound(format!(
            "no semantic vectors are installed at {}",
            vectors_dir.display()
        )));
    }
    // A reader: no lock or recovery. An install's garbage collection can remove the
    // generation mid-open: open once more.
    let set = KeyedSet::open_without_recovery(vectors_dir)
        .or_else(|_| KeyedSet::open_without_recovery(vectors_dir))?;
    let info = set.info().clone();
    let directory = DirectorySource::new().directory(&set).map_err(|e| {
        Error::NotFound(format!(
            "the vectors at {} have no key directory for library version {}: {}",
            vectors_dir.display(),
            info.library_version,
            e.0
        ))
    })?;
    drop(set);
    let file = directory.key_file();
    let codes = directory.codes();
    let mut counted = Counted {
        keyed_lines: 0,
        covered_lines: 0,
        books_live: 0,
        covered_books: Vec::new(),
    };
    for (index, book) in file.books().iter().enumerate() {
        if index % 4096 == 0 {
            cancel_check(cancel)?;
        }
        let block = file.block(index);
        let base = directory.base(index) as usize;
        let (mut keyed, mut covered) = (false, false);
        for line in 0..block.lines() {
            let first = block.windows(line).start;
            if block.first_key(line).filter(|&k| k != 0).is_none() {
                continue;
            }
            counted.keyed_lines += 1;
            keyed = true;
            if codes[base + first] != NONE {
                counted.covered_lines += 1;
                covered = true;
            }
        }
        counted.books_live += u32::from(keyed);
        if covered {
            counted.covered_books.push(book.id as u64);
        }
    }
    counted.covered_books.sort_unstable();
    Ok((info, counted))
}

impl Engine {
    /// How much of the library the set at `vectors_dir` covers. Reads every key of the set
    /// and the key file; cancellable.
    pub fn coverage(vectors_dir: &Path, cancel: &CancellationToken) -> Result<Coverage> {
        let (info, counted) = coverage_of_set(vectors_dir, cancel)?;
        Ok(Coverage {
            live_keyed_lines: counted.keyed_lines,
            covered_lines: counted.covered_lines,
            books_live: counted.books_live,
            books_covered: counted.covered_books.len() as u32,
            vectors_library_version: info.library_version,
            ratio: if counted.keyed_lines == 0 {
                0.0
            } else {
                counted.covered_lines as f64 / counted.keyed_lines as f64
            },
        })
    }

    /// The books the set at `vectors_dir` covers, at [`Self::coverage`]'s cost; cache it by
    /// [`CoveredBooks::set_key`].
    pub fn covered_books(vectors_dir: &Path, cancel: &CancellationToken) -> Result<CoveredBooks> {
        let (info, counted) = coverage_of_set(vectors_dir, cancel)?;
        let mut set_key = info.identity_digest.clone();
        for segment in &info.segments {
            set_key.push_str(&format!(":{}", segment.sha256));
        }
        set_key.push_str(&format!("@{}", info.library_version));
        Ok(CoveredBooks {
            book_ids: counted.covered_books,
            set_key,
            generation: info.generation,
            vectors_library_version: info.library_version,
            recovered_from_previous: info.recovered_from_previous,
        })
    }

    /// A cheap stamp of a sound generation: `CURRENT`'s content, which names the generation's
    /// description by SHA even when it is installed again under the same number; `None` when
    /// nothing is installed, the set fell back to `PREVIOUS`, or there is no `CURRENT`.
    pub fn covered_books_stamp(vectors_dir: &Path) -> Result<Option<String>> {
        let Some(info) = keyed_set::info(vectors_dir)? else {
            return Ok(None);
        };
        if info.recovered_from_previous {
            return Ok(None);
        }
        Ok(std::fs::read_to_string(vectors_dir.join("CURRENT")).ok())
    }
}
