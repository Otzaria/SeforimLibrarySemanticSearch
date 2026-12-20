//! Delivery by suffix: the server publishes each library version's key file with its blocks
//! ordered by the release that last changed each book ([`publish`]), so a device whose file is
//! for any older version downloads one suffix of the new file, from the first block it lacks to
//! the end, and rebuilds the whole file from its own unchanged blocks and that suffix in one
//! streaming pass ([`rebuild`]), checked by the manifest's per-chunk SHA-256 ([`chunk_hashes`])
//! and the file's own trailer.

use crate::file::{
    bad, block_len, parse_table, BookEntry, Error, Footer, KeyFile, KeyFileSummary, KeyFileWriter,
    FOOTER, HEADER, MAGIC, TRAILER, VERSION,
};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The size of the chunks a manifest hashes.
pub const CHUNK: u64 = 8 << 20;

/// What [`publish`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    pub file: KeyFileSummary,
    pub unchanged: u32,
    pub changed: u32,
    pub added: u32,
    pub removed: u32,
    /// Where the blocks of this release start: a device one version behind downloads from here.
    pub release_start: u64,
}

/// The published file for `fresh`'s library version: a book whose block `previous` (the last
/// published file) holds unchanged keeps its release there, any other book takes `fresh`'s
/// version; blocks in (release, id) order.
pub fn publish(
    previous: Option<&KeyFile>,
    fresh: &KeyFile,
    out: &Path,
) -> Result<Published, Error> {
    let version = fresh.library_version();
    let (mut unchanged, mut changed, mut added) = (0u32, 0u32, 0u32);
    let mut order: Vec<(u32, usize)> = Vec::with_capacity(fresh.books().len());
    for (i, e) in fresh.books().iter().enumerate() {
        let release = match previous.and_then(|p| p.find(e.id).map(|j| (p, j))) {
            Some((p, j)) if p.block_bytes(j) == fresh.block_bytes(i) => {
                unchanged += 1;
                p.books()[j].release
            }
            Some(_) => {
                changed += 1;
                version
            }
            None => {
                added += 1;
                version
            }
        };
        order.push((release, i));
    }
    let removed = previous.map_or(0, |p| {
        p.books()
            .iter()
            .filter(|b| fresh.find(b.id).is_none())
            .count() as u32
    });
    order.sort_unstable_by_key(|&(release, i)| (release, fresh.books()[i].id));
    let mut w = KeyFileWriter::create(out, version)?;
    let mut release_start = None;
    for (release, i) in order {
        let e = &fresh.books()[i];
        if release == version && release_start.is_none() {
            release_start = Some(w.offset());
        }
        w.add_block(e.id, release, e, fresh.block_bytes(i))?;
    }
    let table = w.offset();
    let file = w.finish()?;
    Ok(Published {
        file,
        unchanged,
        changed,
        added,
        removed,
        release_start: release_start.unwrap_or(table),
    })
}

/// The SHA-256 of each [`CHUNK`] of the file at `path`, the last one short.
pub fn chunk_hashes(path: &Path) -> Result<Vec<[u8; 32]>, Error> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut buf = vec![0u8; 1 << 20];
    let (mut hashes, mut h, mut filled) = (Vec::new(), Sha256::new(), 0u64);
    loop {
        let want = (CHUNK - filled).min(buf.len() as u64) as usize;
        let n = r.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        filled += n as u64;
        if filled == CHUNK {
            hashes.push(std::mem::take(&mut h).finalize().into());
            filled = 0;
        }
    }
    if filled > 0 {
        hashes.push(h.finalize().into());
    }
    Ok(hashes)
}

/// What [`rebuild`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rebuilt {
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub library_version: u32,
    pub kept_books: u32,
    pub kept_bytes: u64,
    pub downloaded_bytes: u64,
}

/// The output of a rebuild: hashed whole and by chunk as it is written.
struct Out {
    w: BufWriter<File>,
    tmp: PathBuf,
    sha: Sha256,
    chunk: Sha256,
    filled: u64,
    chunks: Vec<[u8; 32]>,
    pos: u64,
}

impl Out {
    fn put(&mut self, mut b: &[u8], whole: bool) -> Result<(), Error> {
        self.w.write_all(b)?;
        if whole {
            self.sha.update(b);
        }
        self.pos += b.len() as u64;
        while !b.is_empty() {
            let n = ((CHUNK - self.filled) as usize).min(b.len());
            self.chunk.update(&b[..n]);
            self.filled += n as u64;
            b = &b[n..];
            if self.filled == CHUNK {
                self.chunks
                    .push(std::mem::take(&mut self.chunk).finalize().into());
                self.filled = 0;
            }
        }
        Ok(())
    }
}

fn read_at(r: &mut BufReader<File>, at: u64, out: &mut [u8]) -> Result<(), Error> {
    r.seek(SeekFrom::Start(at))?;
    r.read_exact(out).map_err(|_| bad("it ends early"))
}

/// The header, footer and table of a key file read from `r`, whose bytes start at `start` of
/// the file and run to `len` bytes: the whole file, or the suffix of one.
fn tail(r: &mut BufReader<File>, start: u64, len: u64) -> Result<(Footer, Vec<BookEntry>), Error> {
    if len < (FOOTER + TRAILER) as u64 {
        return Err(bad("too short"));
    }
    let mut footer = [0u8; FOOTER];
    read_at(r, len - (FOOTER + TRAILER) as u64, &mut footer)?;
    let footer = Footer::parse(&footer);
    let table_end = start + len - (FOOTER + TRAILER) as u64;
    if footer.table < start.max(HEADER) || footer.table > table_end {
        return Err(bad("its table is not in the bytes given"));
    }
    let mut table = vec![0u8; (table_end - footer.table) as usize];
    read_at(r, footer.table - start, &mut table)?;
    let books = parse_table(&table, &footer)?;
    Ok((footer, books))
}

/// Rebuilds the key file a release published, at `out`, from the device's current file `old`
/// and `suffix`: that file's bytes from `suffix_start` to its end. Every book before
/// `suffix_start` is copied from `old` (it must hold it, unchanged since the release the new
/// table names); the suffix follows as it is. Kept only when the file's trailer and, if given,
/// the manifest's chunk hashes match. Memory: one book and the tables.
pub fn rebuild(
    old: &Path,
    suffix: &Path,
    suffix_start: u64,
    chunks: Option<&[[u8; 32]]>,
    out: &Path,
) -> Result<Rebuilt, Error> {
    let mut s = BufReader::with_capacity(1 << 20, File::open(suffix)?);
    let s_len = s.seek(SeekFrom::End(0))?;
    let (footer, books) = tail(&mut s, suffix_start, s_len)?;
    let mut o = BufReader::with_capacity(1 << 20, File::open(old)?);
    let o_len = o.seek(SeekFrom::End(0))?;
    let mut header = [0u8; HEADER as usize];
    read_at(&mut o, 0, &mut header)?;
    if header[..8] != MAGIC || header[8..12] != VERSION.to_le_bytes() {
        return Err(bad("the old file has no key file header"));
    }
    let (old_footer, old_books) = tail(&mut o, 0, o_len)?;

    let mut tmp = out.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let mut w = Out {
        w: BufWriter::with_capacity(1 << 20, File::create(&tmp)?),
        tmp,
        sha: Sha256::new(),
        chunk: Sha256::new(),
        filled: 0,
        chunks: Vec::new(),
        pos: 0,
    };
    let result = (|| {
        let mut head = [0u8; HEADER as usize];
        head[..8].copy_from_slice(&MAGIC);
        head[8..12].copy_from_slice(&VERSION.to_le_bytes());
        head[12..16].copy_from_slice(&footer.library_version.to_le_bytes());
        w.put(&head, true)?;
        let mut kept: Vec<&BookEntry> = books.iter().filter(|b| b.offset < suffix_start).collect();
        kept.sort_unstable_by_key(|b| (b.offset, b.release, b.id));
        let mut buf = Vec::new();
        for e in &kept {
            let j = old_books
                .binary_search_by_key(&e.id, |b| b.id)
                .map_err(|_| {
                    Error(format!(
                        "book {} is in neither the old file nor the suffix",
                        e.id
                    ))
                })?;
            let ob = old_books[j];
            if ob.release != e.release
                || e.release > old_footer.library_version
                || (ob.lines, ob.windows) != (e.lines, e.windows)
                || e.offset != w.pos
            {
                return Err(Error(format!(
                    "book {} of the old file is not the one the new file keeps",
                    e.id
                )));
            }
            buf.resize(block_len(e.lines, e.windows) as usize, 0);
            read_at(&mut o, ob.offset, &mut buf)?;
            w.put(&buf, true)?;
        }
        if w.pos != suffix_start {
            return Err(Error(
                "the kept books do not end where the suffix starts".into(),
            ));
        }
        let kept_bytes = w.pos - HEADER;
        s.seek(SeekFrom::Start(0))?;
        let body = s_len - TRAILER as u64;
        let mut left = body;
        buf.resize(1 << 20, 0);
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            s.read_exact(&mut buf[..n])?;
            w.put(&buf[..n], true)?;
            left -= n as u64;
        }
        let mut trailer = [0u8; TRAILER];
        s.read_exact(&mut trailer)?;
        let sha: [u8; 32] = w.sha.clone().finalize().into();
        if sha != trailer {
            return Err(Error("the rebuilt file does not match its SHA-256".into()));
        }
        w.put(&trailer, false)?;
        if w.filled > 0 {
            let last = std::mem::take(&mut w.chunk).finalize().into();
            w.chunks.push(last);
        }
        if chunks.is_some_and(|c| c != w.chunks.as_slice()) {
            return Err(Error(
                "the rebuilt file does not match the manifest's chunk hashes".into(),
            ));
        }
        w.w.flush()?;
        w.w.get_ref().sync_all()?;
        Ok(Rebuilt {
            bytes: w.pos,
            sha256: sha,
            library_version: footer.library_version,
            kept_books: kept.len() as u32,
            kept_bytes,
            downloaded_bytes: s_len,
        })
    })();
    let tmp = w.tmp.clone();
    drop(w);
    match result {
        Ok(r) => {
            std::fs::rename(&tmp, out)?;
            Ok(r)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}
