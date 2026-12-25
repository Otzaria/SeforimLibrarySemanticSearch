//! What the server ships beside the key file that a device cannot work out from it: which
//! short lines borrow a neighbour's vector (alias pairs: the short line's window-0 key and
//! the key of the vector it uses), and each book's source text hash.
//!
//! One file per library version (`keys/v<N>.oka`), little-endian:
//!
//! | part | contents |
//! |---|---|
//! | header, 32 B | magic `OTZKEXT\0`, format version, library version, alias pairs `u64`, books `u64` |
//! | alias pairs | `(short u64, owner u64)`, sorted, each once |
//! | book hashes | `(book.id i64, textHash u64)`, sorted by id |
//! | trailer | SHA-256 of every byte before it |
//!
//! A package carries the whole file (a base) or a delta against the previous version's
//! ([`build_delta`], [`apply_delta`]): the pairs and books removed and added, with the
//! SHA-256 of both files, so a device keeps the result only when it is the server's file.

use crate::file::{bad, Error};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: [u8; 8] = *b"OTZKEXT\0";
pub const DELTA_MAGIC: [u8; 8] = *b"OTZKXDL\0";
pub const VERSION: u32 = 1;
/// The file's name in a base release package.
pub const FILE_NAME: &str = "keys.oka";
/// The delta's name in a release package.
pub const DELTA_FILE_NAME: &str = "keys.okadelta";
const HEADER: usize = 32;
const TRAILER: usize = 32;

/// A version's alias pairs and book hashes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Extras {
    pub library_version: u32,
    /// `(short line's key, owner's key)`, sorted, each once.
    pub aliases: Vec<(u64, u64)>,
    /// `(book.id, textHash)`, sorted by id, each id once.
    pub book_hashes: Vec<(i64, u64)>,
    sha256: [u8; 32],
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Whether `b` starts with the header of a key extras file of `len` bytes.
fn check_header(b: &[u8], len: u64) -> Result<(), Error> {
    if b.len() < HEADER || b[..8] != MAGIC {
        return Err(bad("no key extras header"));
    }
    if u32_at(b, 8) != VERSION {
        return Err(bad(format!("key extras version {}", u32_at(b, 8))));
    }
    let whole = u64_at(b, 16)
        .checked_add(u64_at(b, 24))
        .and_then(|entries| entries.checked_mul(16))
        .and_then(|bytes| bytes.checked_add((HEADER + TRAILER) as u64));
    if whole != Some(len) {
        return Err(bad("the key extras are not as long as their counts"));
    }
    Ok(())
}

impl Extras {
    /// From pairs and hashes in any order; repeats dropped.
    pub fn new(
        library_version: u32,
        mut aliases: Vec<(u64, u64)>,
        mut book_hashes: Vec<(i64, u64)>,
    ) -> Self {
        aliases.sort_unstable();
        aliases.dedup();
        book_hashes.sort_unstable();
        book_hashes.dedup_by_key(|entry| entry.0);
        let mut extras = Self {
            library_version,
            aliases,
            book_hashes,
            sha256: [0; 32],
        };
        extras.sha256 = Sha256::digest(extras.body()).into();
        extras
    }

    fn body(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(HEADER + 16 * (self.aliases.len() + self.book_hashes.len()));
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.library_version.to_le_bytes());
        out.extend_from_slice(&(self.aliases.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.book_hashes.len() as u64).to_le_bytes());
        for &(short, owner) in &self.aliases {
            out.extend_from_slice(&short.to_le_bytes());
            out.extend_from_slice(&owner.to_le_bytes());
        }
        for &(id, hash) in &self.book_hashes {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&hash.to_le_bytes());
        }
        out
    }

    /// The file's SHA-256: its trailer.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// Write the file at `path`, through a temporary file beside it.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let mut bytes = self.body();
        bytes.extend_from_slice(&self.sha256);
        let partial = path.with_extension("oka.partial");
        {
            let mut file = BufWriter::new(File::create(&partial)?);
            file.write_all(&bytes)?;
            file.into_inner()
                .map_err(|e| Error::from(e.into_error()))?
                .sync_all()?;
        }
        std::fs::rename(&partial, path)?;
        Ok(())
    }

    /// Read and check the file at `path`.
    pub fn read(path: &Path) -> Result<Self, Error> {
        Self::parse(&std::fs::read(path)?)
    }

    /// The library version and the SHA-256 the file at `path` declares: its length checked,
    /// its bytes not, which [`Self::read`] does.
    pub fn declared(path: &Path) -> Result<(u32, [u8; 32]), Error> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut header = Vec::with_capacity(HEADER);
        (&mut file).take(HEADER as u64).read_to_end(&mut header)?;
        check_header(&header, len)?;
        file.seek(SeekFrom::End(-(TRAILER as i64)))?;
        let mut sha256 = [0u8; TRAILER];
        file.read_exact(&mut sha256)?;
        Ok((u32_at(&header, 12), sha256))
    }

    fn parse(b: &[u8]) -> Result<Self, Error> {
        check_header(b, b.len() as u64)?;
        let (aliases, books) = (u64_at(b, 16) as usize, u64_at(b, 24) as usize);
        let body = &b[..b.len() - TRAILER];
        let sha256: [u8; 32] = Sha256::digest(body).into();
        if sha256[..] != b[body.len()..] {
            return Err(bad("the key extras' SHA-256 does not match their trailer"));
        }
        let pair = |at: usize| (u64_at(b, at), u64_at(b, at + 8));
        let aliases: Vec<(u64, u64)> = (0..aliases).map(|i| pair(HEADER + 16 * i)).collect();
        let base = HEADER + 16 * aliases.len();
        let book_hashes: Vec<(i64, u64)> = (0..books)
            .map(|i| {
                let (id, hash) = pair(base + 16 * i);
                (id as i64, hash)
            })
            .collect();
        if aliases.windows(2).any(|w| w[0] >= w[1])
            || book_hashes.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(bad("the key extras are not sorted"));
        }
        Ok(Self {
            library_version: u32_at(b, 12),
            aliases,
            book_hashes,
            sha256,
        })
    }

    /// The owners of short line key `short`'s vector.
    pub fn owners(&self, short: u64) -> &[(u64, u64)] {
        let start = self.aliases.partition_point(|&(s, _)| s < short);
        let end = start + self.aliases[start..].partition_point(|&(s, _)| s == short);
        &self.aliases[start..end]
    }
}

/// What a delta changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaSummary {
    pub bytes: u64,
    pub aliases_removed: u64,
    pub aliases_added: u64,
    pub books_removed: u64,
    pub books_set: u64,
}

/// Sorted `old` and `new`: what `old` has and `new` not, and the reverse.
fn diff<T: Ord + Copy>(old: &[T], new: &[T]) -> (Vec<T>, Vec<T>) {
    let (mut removed, mut added) = (Vec::new(), Vec::new());
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        match (old.get(i), new.get(j)) {
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            (Some(a), Some(b)) if a < b => {
                removed.push(*a);
                i += 1;
            }
            (Some(_), Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (Some(a), None) => {
                removed.push(*a);
                i += 1;
            }
            (None, Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (None, None) => break,
        }
    }
    (removed, added)
}

/// Write the delta from `old` to `new` at `out`.
pub fn build_delta(old: &Extras, new: &Extras, out: &Path) -> Result<DeltaSummary, Error> {
    let (aliases_removed, aliases_added) = diff(&old.aliases, &new.aliases);
    let old_ids: Vec<i64> = old.book_hashes.iter().map(|e| e.0).collect();
    let new_ids: Vec<i64> = new.book_hashes.iter().map(|e| e.0).collect();
    let (books_removed, _) = diff(&old_ids, &new_ids);
    let (_, books_set) = diff(&old.book_hashes, &new.book_hashes);
    let mut b = Vec::new();
    b.extend_from_slice(&DELTA_MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&old.library_version.to_le_bytes());
    b.extend_from_slice(&new.library_version.to_le_bytes());
    b.extend_from_slice(&[0u8; 4]);
    b.extend_from_slice(&old.sha256);
    b.extend_from_slice(&new.sha256);
    let pairs = |b: &mut Vec<u8>, list: &[(u64, u64)]| {
        b.extend_from_slice(&(list.len() as u64).to_le_bytes());
        for &(x, y) in list {
            b.extend_from_slice(&x.to_le_bytes());
            b.extend_from_slice(&y.to_le_bytes());
        }
    };
    pairs(&mut b, &aliases_removed);
    pairs(&mut b, &aliases_added);
    b.extend_from_slice(&(books_removed.len() as u64).to_le_bytes());
    for id in &books_removed {
        b.extend_from_slice(&id.to_le_bytes());
    }
    let set: Vec<(u64, u64)> = books_set.iter().map(|&(id, h)| (id as u64, h)).collect();
    pairs(&mut b, &set);
    let sha: [u8; 32] = Sha256::digest(&b).into();
    b.extend_from_slice(&sha);
    std::fs::write(out, &b)?;
    Ok(DeltaSummary {
        bytes: b.len() as u64,
        aliases_removed: aliases_removed.len() as u64,
        aliases_added: aliases_added.len() as u64,
        books_removed: books_removed.len() as u64,
        books_set: books_set.len() as u64,
    })
}

/// The library versions a delta's header names: from, to.
pub fn delta_versions(path: &Path) -> Result<(u32, u32), Error> {
    let mut header = [0u8; 20];
    std::io::Read::read_exact(&mut File::open(path)?, &mut header)?;
    if header[..8] != DELTA_MAGIC {
        return Err(bad("not a key extras delta"));
    }
    Ok((u32_at(&header, 12), u32_at(&header, 16)))
}

/// Apply the delta at `delta` to `old`; the result only when the delta was made from `old`
/// and leads to exactly the file it names.
pub fn apply_delta(old: &Extras, delta: &Path) -> Result<Extras, Error> {
    let b = std::fs::read(delta)?;
    if b.len() < 88 + TRAILER || b[..8] != DELTA_MAGIC || u32_at(&b, 8) != VERSION {
        return Err(bad("not a key extras delta"));
    }
    let body = &b[..b.len() - TRAILER];
    if Sha256::digest(body)[..] != b[body.len()..] {
        return Err(bad(
            "the key extras delta's SHA-256 does not match its trailer",
        ));
    }
    if u32_at(&b, 12) != old.library_version || b[24..56] != old.sha256 {
        return Err(bad("the key extras delta was not made from this file"));
    }
    let mut at = 88;
    let mut take_u64 = || -> Result<u64, Error> {
        if at + 8 > body.len() {
            return Err(bad("the key extras delta ends early"));
        }
        let value = u64_at(body, at);
        at += 8;
        Ok(value)
    };
    let pairs = |take: &mut dyn FnMut() -> Result<u64, Error>| -> Result<Vec<(u64, u64)>, Error> {
        let n = take()? as usize;
        if n > body.len() / 16 {
            return Err(bad("a key extras delta count runs past its end"));
        }
        (0..n).map(|_| Ok((take()?, take()?))).collect()
    };
    let removed = pairs(&mut take_u64)?;
    let added = pairs(&mut take_u64)?;
    let n = take_u64()? as usize;
    if n > body.len() / 8 {
        return Err(bad("a key extras delta count runs past its end"));
    }
    let books_removed: Vec<i64> = (0..n)
        .map(|_| take_u64().map(|v| v as i64))
        .collect::<Result<_, _>>()?;
    let set = pairs(&mut take_u64)?;
    let mut aliases: Vec<(u64, u64)> = old
        .aliases
        .iter()
        .copied()
        .filter(|pair| removed.binary_search(pair).is_err())
        .collect();
    aliases.extend(added);
    let mut hashes: Vec<(i64, u64)> = old
        .book_hashes
        .iter()
        .copied()
        .filter(|(id, _)| books_removed.binary_search(id).is_err())
        .collect();
    for (id, hash) in set {
        let id = id as i64;
        match hashes.binary_search_by_key(&id, |e| e.0) {
            Ok(i) => hashes[i].1 = hash,
            Err(i) => hashes.insert(i, (id, hash)),
        }
    }
    let new = Extras::new(u32_at(&b, 16), aliases, hashes);
    if new.sha256[..] != b[56..88] {
        return Err(bad(
            "the key extras delta does not lead to the file it names",
        ));
    }
    Ok(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_delta_leads_from_one_version_to_the_next_and_only_from_its_own() {
        let dir = std::env::temp_dir().join(format!("key-extras-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = Extras::new(
            42,
            vec![(5, 1), (3, 2), (9, 4)],
            vec![(7, 70), (1, 10), (2, 20)],
        );
        let new = Extras::new(
            44,
            vec![(3, 2), (9, 8), (11, 1)],
            vec![(1, 10), (2, 21), (8, 80)],
        );
        let path = dir.join("v42.oka");
        old.write(&path).unwrap();
        assert_eq!(Extras::read(&path).unwrap(), old);
        assert_eq!(new.owners(9), &[(9, 8)]);
        let delta = dir.join("d.okadelta");
        let summary = build_delta(&old, &new, &delta).unwrap();
        assert_eq!((summary.aliases_removed, summary.aliases_added), (2, 2));
        assert_eq!((summary.books_removed, summary.books_set), (1, 2));
        assert_eq!(delta_versions(&delta).unwrap(), (42, 44));
        assert_eq!(apply_delta(&old, &delta).unwrap(), new);
        assert!(apply_delta(&new, &delta).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
