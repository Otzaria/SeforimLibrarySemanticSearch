//! Per-version key deltas, shipped in the release package for library version N-1 -> N.
//!
//! The server publishes each version's key file against the last one ([`publish`]): a book
//! whose block is unchanged keeps its release, changed and new books take the new version, and
//! blocks are ordered by (release, id). The delta ([`build`]) then names only what changed:
//!
//! ```text
//! header   88 B   magic "OTZKDLT\0", version u32, from library u32, to library u32,
//!                 entries u32, SHA-256 trailer of the old file, of the new file
//! entries         in ascending book.id order; ids as zigzag varints of the step from the last
//!   0 id                    the book is removed
//!   1 id lines windows ops...
//!                           the book is added or changed: its line and window counts and op
//!                           count (varints), then its edit script:
//!     0 from count          copy `count` lines of the old book from line `from`, a zigzag
//!                           varint of its step from where the last copy ended
//!     1 count lines...      `count` new lines, each a varint `windows << 1 | irregular`, its
//!                           ordinals (u8 each) when they are not 0, 1, 2, ..., then its keys
//!                           (u64 each)
//! trailer  32 B   SHA-256 of every byte before it
//! ```
//!
//! A book the delta does not name is copied whole, with its release. An unchanged line inside
//! a changed book costs only its share of a copied run, wherever it moved in its book; only new
//! or edited lines carry keys. [`apply`] streams the old file and the delta into the new file
//! in one pass, a book at a time, and keeps it only when every SHA-256 matches.

use crate::file::{
    bad, block_len, parse_table, BookBlock, BookEntry, Error, Footer, KeyFile, KeyFileSummary,
    KeyFileWriter, FOOTER, HEADER, TRAILER,
};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: [u8; 8] = *b"OTZKDLT\0";
pub const VERSION: u32 = 1;

const REMOVE: u8 = 0;
const PUT: u8 = 1;
const COPY: u8 = 0;
const NEW: u8 = 1;
/// How many earlier places of a line a copied run may start from.
const CANDIDATES: usize = 8;

/// What [`publish`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    pub file: KeyFileSummary,
    pub unchanged: u32,
    pub changed: u32,
    pub added: u32,
    pub removed: u32,
}

/// The published file for `fresh`'s library version: a book whose block `previous` (the last
/// published file) holds unchanged keeps its release there, any other book takes `fresh`'s
/// version; blocks in (release, id) order. A base is published with no previous file.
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
    for (release, i) in order {
        let e = &fresh.books()[i];
        w.add_block(e.id, release, e, fresh.block_bytes(i))?;
    }
    Ok(Published {
        file: w.finish()?,
        unchanged,
        changed,
        added,
        removed,
    })
}

/// What a delta holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeltaSummary {
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub removed: u32,
    pub added: u32,
    pub changed: u32,
    pub copied_lines: u64,
    pub new_lines: u64,
    pub new_windows: u64,
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

fn varint_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

struct Out<W: Write> {
    w: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W: Write> Out<W> {
    fn put(&mut self, b: &[u8]) -> Result<(), Error> {
        self.w.write_all(b)?;
        self.hasher.update(b);
        self.bytes += b.len() as u64;
        Ok(())
    }

    fn varint(&mut self, mut v: u64) -> Result<(), Error> {
        let mut buf = [0u8; 10];
        let mut n = 0;
        while v >= 0x80 {
            buf[n] = v as u8 | 0x80;
            v >>= 7;
            n += 1;
        }
        buf[n] = v as u8;
        self.put(&buf[..=n])
    }
}

/// One step of an edit script.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    Copy { from: u32, count: u32 },
    New { first: u32, count: u32 },
}

fn same_line(a: &BookBlock<'_>, i: usize, b: &BookBlock<'_>, j: usize) -> bool {
    let (ra, rb) = (a.windows(i), b.windows(j));
    a.keys[ra.clone()] == b.keys[rb.clone()] && a.ordinals[ra] == b.ordinals[rb]
}

fn signature(block: &BookBlock<'_>, line: usize) -> u64 {
    let range = block.windows(line);
    let mut h = range.len() as u64;
    for w in range {
        h = (h ^ block.keys[w] ^ (u64::from(block.ordinals[w]) << 56))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29);
    }
    h
}

fn regular(ordinals: &[u8]) -> bool {
    ordinals.iter().enumerate().all(|(i, &o)| o as usize == i)
}

fn new_line_cost(block: &BookBlock<'_>, line: usize) -> usize {
    let range = block.windows(line);
    let w = range.len();
    let irregular = !regular(&block.ordinals[range]);
    varint_len((w as u64) << 1) + 8 * w + if irregular { w } else { 0 }
}

fn run_len(old: &BookBlock<'_>, from: usize, new: &BookBlock<'_>, at: usize) -> usize {
    let mut n = 0;
    while from + n < old.lines() && at + n < new.lines() && same_line(old, from + n, new, at + n) {
        n += 1;
    }
    n
}

/// The edit script that turns `old`'s lines into `new`'s: runs copied from the old lines,
/// found by each line's windows, and the lines that are new.
fn edit_script(old: &BookBlock<'_>, new: &BookBlock<'_>) -> Vec<Op> {
    let mut places: HashMap<u64, Vec<u32>> = HashMap::new();
    for line in 0..old.lines() {
        places
            .entry(signature(old, line))
            .or_default()
            .push(line as u32);
    }
    let mut ops: Vec<Op> = Vec::new();
    let (mut expected, mut at) = (0usize, 0usize);
    while at < new.lines() {
        let mut best = (0usize, 0usize);
        if expected < old.lines() {
            let n = run_len(old, expected, new, at);
            if n > 0 {
                best = (expected, n);
            }
        }
        if best.1 == 0 {
            if let Some(list) = places.get(&signature(new, at)) {
                let mid = list.partition_point(|&l| (l as usize) < expected);
                let lo = mid.saturating_sub(CANDIDATES / 2);
                for &from in &list[lo..(lo + CANDIDATES).min(list.len())] {
                    let n = run_len(old, from as usize, new, at);
                    if n > best.1 {
                        best = (from as usize, n);
                    }
                }
            }
        }
        let (from, n) = best;
        let copy_cost =
            1 + varint_len(zigzag(from as i64 - expected as i64)) + varint_len(n as u64);
        if n > 0 && copy_cost < (at..at + n).map(|l| new_line_cost(new, l)).sum::<usize>() {
            ops.push(Op::Copy {
                from: from as u32,
                count: n as u32,
            });
            expected = from + n;
            at += n;
        } else {
            match ops.last_mut() {
                Some(Op::New { count, .. }) => *count += 1,
                _ => ops.push(Op::New {
                    first: at as u32,
                    count: 1,
                }),
            }
            at += 1;
        }
    }
    ops
}

/// Writes the delta from `old` to `new` at `out`. `new` must be published against `old`
/// ([`publish`]): every book of an earlier release than `new`'s is `old`'s, unchanged.
pub fn build(old: &KeyFile, new: &KeyFile, out: &Path) -> Result<DeltaSummary, Error> {
    let (from, to) = (old.library_version(), new.library_version());
    if from >= to {
        return Err(Error::new(format!(
            "a delta goes forward, not from {from} to {to}"
        )));
    }
    enum Entry {
        Remove(i64),
        Put(usize, Option<usize>),
    }
    let mut entries = Vec::new();
    for (j, e) in new.books().iter().enumerate() {
        let i = old.find(e.id);
        if e.release < to {
            let kept = i.is_some_and(|i| {
                old.books()[i].release == e.release && old.block_bytes(i) == new.block_bytes(j)
            });
            if !kept {
                return Err(Error::new(format!(
                    "book {} of the new file is not the old file's: publish it against the old one",
                    e.id
                )));
            }
        } else {
            entries.push((e.id, Entry::Put(j, i)));
        }
    }
    for b in old.books() {
        if new.find(b.id).is_none() {
            entries.push((b.id, Entry::Remove(b.id)));
        }
    }
    entries.sort_unstable_by_key(|(id, _)| *id);

    let mut tmp = out.as_os_str().to_owned();
    tmp.push(".tmp");
    let mut w = Out {
        w: BufWriter::new(File::create(&tmp)?),
        hasher: Sha256::new(),
        bytes: 0,
    };
    let mut header = Vec::with_capacity(88);
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&from.to_le_bytes());
    header.extend_from_slice(&to.to_le_bytes());
    header.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    header.extend_from_slice(&old.sha256());
    header.extend_from_slice(&new.sha256());
    w.put(&header)?;

    let mut summary = DeltaSummary::default();
    let mut last = 0i64;
    for (_, entry) in &entries {
        match *entry {
            Entry::Remove(id) => {
                w.put(&[REMOVE])?;
                w.varint(zigzag(id.wrapping_sub(last)))?;
                last = id;
                summary.removed += 1;
            }
            Entry::Put(j, i) => {
                let e = &new.books()[j];
                let nblock = new.block(j);
                let ops = match i {
                    Some(i) => {
                        summary.changed += 1;
                        edit_script(&old.block(i), &nblock)
                    }
                    None => {
                        summary.added += 1;
                        if e.lines == 0 {
                            Vec::new()
                        } else {
                            vec![Op::New {
                                first: 0,
                                count: e.lines,
                            }]
                        }
                    }
                };
                w.put(&[PUT])?;
                w.varint(zigzag(e.id.wrapping_sub(last)))?;
                last = e.id;
                w.varint(u64::from(e.lines))?;
                w.varint(u64::from(e.windows))?;
                w.varint(ops.len() as u64)?;
                let mut expected = 0i64;
                for op in &ops {
                    match *op {
                        Op::Copy { from, count } => {
                            w.put(&[COPY])?;
                            w.varint(zigzag(i64::from(from) - expected))?;
                            w.varint(u64::from(count))?;
                            expected = i64::from(from) + i64::from(count);
                            summary.copied_lines += u64::from(count);
                        }
                        Op::New { first, count } => {
                            w.put(&[NEW])?;
                            w.varint(u64::from(count))?;
                            for line in first as usize..(first + count) as usize {
                                let range = nblock.windows(line);
                                let ordinals = &nblock.ordinals[range.clone()];
                                let irregular = !regular(ordinals);
                                w.varint((range.len() as u64) << 1 | u64::from(irregular))?;
                                if irregular {
                                    w.put(ordinals)?;
                                }
                                for &key in &nblock.keys[range.clone()] {
                                    w.put(&key.to_le_bytes())?;
                                }
                                summary.new_windows += range.len() as u64;
                            }
                            summary.new_lines += u64::from(count);
                        }
                    }
                }
            }
        }
    }
    let sha: [u8; 32] = w.hasher.clone().finalize().into();
    w.w.write_all(&sha)?;
    summary.bytes = w.bytes + 32;
    let file = w.w.into_inner().map_err(|e| Error::from(e.into_error()))?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, out)?;
    summary.sha256 = sha256_of(out)?;
    Ok(summary)
}

/// The SHA-256 of a whole file: what a package's index records for it.
pub fn sha256_of(path: &Path) -> Result<[u8; 32], Error> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Ok(h.finalize().into());
        }
        h.update(&buf[..n]);
    }
}

struct In<R: Read> {
    r: R,
    hasher: Sha256,
}

impl<R: Read> In<R> {
    fn take(&mut self, buf: &mut [u8]) -> Result<(), Error> {
        self.r
            .read_exact(buf)
            .map_err(|_| Error::new("the delta ends early"))?;
        self.hasher.update(&*buf);
        Ok(())
    }

    fn byte(&mut self) -> Result<u8, Error> {
        let mut b = [0u8; 1];
        self.take(&mut b)?;
        Ok(b[0])
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let mut b = [0u8; 4];
        self.take(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        let mut b = [0u8; 8];
        self.take(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            v |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Ok(v);
            }
        }
        Err(Error::new("a varint in the delta is too long"))
    }

    fn u32_varint(&mut self) -> Result<u32, Error> {
        u32::try_from(self.varint()?).map_err(|_| Error::new("a count in the delta is too large"))
    }
}

/// The old key file as the applier reads it: its table, and its blocks one at a time,
/// without mapping it.
struct OldFile {
    r: BufReader<File>,
    /// By id.
    books: Vec<BookEntry>,
    library_version: u32,
    sha256: [u8; 32],
}

impl OldFile {
    fn open(path: &Path) -> Result<Self, Error> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let len = r.seek(SeekFrom::End(0))?;
        if len < HEADER + (FOOTER + TRAILER) as u64 {
            return Err(bad("too short"));
        }
        let mut tail = [0u8; FOOTER + TRAILER];
        r.seek(SeekFrom::Start(len - tail.len() as u64))?;
        r.read_exact(&mut tail)?;
        let footer = Footer::parse(&tail[..FOOTER]);
        let table_end = len - tail.len() as u64;
        if footer.table < HEADER || footer.table > table_end {
            return Err(bad("the table is out of place"));
        }
        let mut table = vec![0u8; (table_end - footer.table) as usize];
        r.seek(SeekFrom::Start(footer.table))?;
        r.read_exact(&mut table)?;
        Ok(Self {
            books: parse_table(&table, &footer)?,
            r,
            library_version: footer.library_version,
            sha256: tail[FOOTER..].try_into().expect("32"),
        })
    }

    /// Reads a book's block into `buf` (8-aligned storage) and returns its bytes.
    fn read<'b>(&mut self, e: &BookEntry, buf: &'b mut Vec<u64>) -> Result<&'b [u8], Error> {
        let len = block_len(e.lines, e.windows) as usize;
        buf.clear();
        buf.resize(len / 8, 0);
        // SAFETY: a u64 buffer viewed as its bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), len) };
        self.r.seek(SeekFrom::Start(e.offset))?;
        self.r.read_exact(bytes)?;
        Ok(bytes)
    }
}

/// What applying a delta wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub file: KeyFileSummary,
    pub library_version: u32,
    pub copied_books: u32,
    pub rebuilt_books: u32,
}

/// One added or changed book, as the delta gives it.
struct Put {
    id: i64,
    lines: u32,
    windows: u32,
    ops: Vec<(u8, i64, u64)>,
    new_lines: Vec<(u8, Vec<u8>, Vec<u64>)>,
}

/// Turns the key file `old` into the next library version's at `out` with the delta at
/// `delta`: the books it does not name are copied as they are, in the old file's order, then
/// the added and changed books are built, by id. The result is kept only when the delta's own
/// SHA-256, its old file's and the new file's all match. Memory: the delta's own keys and one
/// block.
pub fn apply(old: &Path, delta: &Path, out: &Path) -> Result<Applied, Error> {
    let mut old = OldFile::open(old)?;
    let mut d = In {
        r: BufReader::with_capacity(1 << 20, File::open(delta)?),
        hasher: Sha256::new(),
    };
    let mut magic = [0u8; 8];
    d.take(&mut magic)?;
    if magic != MAGIC || d.u32()? != VERSION {
        return Err(Error::new("not a key delta of this version"));
    }
    let from = d.u32()?;
    let to = d.u32()?;
    let entries = d.u32()?;
    let mut old_sha = [0u8; 32];
    let mut new_sha = [0u8; 32];
    d.take(&mut old_sha)?;
    d.take(&mut new_sha)?;
    if from != old.library_version || old_sha != old.sha256 || from >= to {
        return Err(Error::new(format!(
            "the delta is from library {from} and another key file; this one is library {}",
            old.library_version
        )));
    }

    // The removed ids and the puts' scripts, read first: the puts are written after every
    // book kept, which come in the old file's order. A put's script is the delta's own bytes.
    let mut removed: HashSet<i64> = HashSet::new();
    let mut puts: Vec<Put> = Vec::new();
    let mut last = 0i64;
    for _ in 0..entries {
        let tag = d.byte()?;
        let id = last.wrapping_add(unzigzag(d.varint()?));
        if (!puts.is_empty() || !removed.is_empty()) && id <= last {
            return Err(Error::new("the delta's books are not in id order"));
        }
        last = id;
        match tag {
            REMOVE => {
                removed.insert(id);
            }
            PUT => {
                let lines = d.u32_varint()?;
                let windows = d.u32_varint()?;
                let count = d.varint()?;
                let mut put = Put {
                    id,
                    lines,
                    windows,
                    ops: Vec::new(),
                    new_lines: Vec::new(),
                };
                for _ in 0..count {
                    match d.byte()? {
                        COPY => {
                            let step = unzigzag(d.varint()?);
                            let n = d.varint()?;
                            put.ops.push((COPY, step, n));
                        }
                        NEW => {
                            let n = d.varint()?;
                            let first = put.new_lines.len() as u64;
                            for _ in 0..n {
                                let head = d.varint()?;
                                let w = u8::try_from(head >> 1).map_err(|_| {
                                    Error::new(format!("book {id}: too many windows"))
                                })?;
                                let ordinals = if head & 1 == 1 {
                                    let mut o = vec![0u8; w as usize];
                                    d.take(&mut o)?;
                                    o
                                } else {
                                    (0..w).collect()
                                };
                                let keys = (0..w).map(|_| d.u64()).collect::<Result<_, _>>()?;
                                put.new_lines.push((w, ordinals, keys));
                            }
                            put.ops.push((NEW, first as i64, n));
                        }
                        other => return Err(Error::new(format!("book {id}: op {other}"))),
                    }
                }
                puts.push(put);
            }
            other => return Err(Error::new(format!("entry kind {other}"))),
        }
    }
    let sha: [u8; 32] = d.hasher.clone().finalize().into();
    let mut trailer = [0u8; 32];
    d.r.read_exact(&mut trailer)
        .map_err(|_| Error::new("the delta has no trailer"))?;
    if trailer != sha {
        return Err(Error::new("the delta's SHA-256 does not match its trailer"));
    }

    let mut writer = KeyFileWriter::create(out, to)?;
    let result = (|| {
        let replaced: HashSet<i64> = puts.iter().map(|p| p.id).collect();
        let mut kept: Vec<BookEntry> = old
            .books
            .iter()
            .filter(|b| !removed.contains(&b.id) && !replaced.contains(&b.id))
            .copied()
            .collect();
        kept.sort_unstable_by_key(|b| (b.offset, b.release, b.id));
        let mut buf: Vec<u64> = Vec::new();
        for e in &kept {
            let bytes = old.read(e, &mut buf)?;
            writer.add_block(e.id, e.release, e, bytes)?;
        }
        let (mut counts, mut keys, mut ordinals) = (Vec::new(), Vec::new(), Vec::new());
        for put in &puts {
            let oldblock = match old.books.binary_search_by_key(&put.id, |b| b.id) {
                Ok(i) => {
                    let e = old.books[i];
                    let block = BookBlock::at(old.read(&e, &mut buf)?, e.lines, e.windows)?;
                    block.check()?;
                    Some(block)
                }
                Err(_) => None,
            };
            counts.clear();
            keys.clear();
            ordinals.clear();
            let mut expected = 0i64;
            for &(op, a, n) in &put.ops {
                if op == COPY {
                    let b = oldblock.as_ref().ok_or_else(|| {
                        Error::new(format!("book {} copies from no book", put.id))
                    })?;
                    let (start, n) = (expected + a, n as i64);
                    if start < 0 || start + n > b.lines() as i64 {
                        return Err(Error::new(format!(
                            "book {} copies past its old lines",
                            put.id
                        )));
                    }
                    if n > 0 {
                        let first = b.windows(start as usize).start;
                        let end = b.windows((start + n - 1) as usize).end;
                        counts.extend_from_slice(&b.counts[start as usize..(start + n) as usize]);
                        keys.extend_from_slice(&b.keys[first..end]);
                        ordinals.extend_from_slice(&b.ordinals[first..end]);
                    }
                    expected = start + n;
                } else {
                    for (w, o, k) in &put.new_lines[a as usize..(a as u64 + n) as usize] {
                        counts.push(*w);
                        ordinals.extend_from_slice(o);
                        keys.extend_from_slice(k);
                    }
                }
            }
            if counts.len() != put.lines as usize || keys.len() != put.windows as usize {
                return Err(Error::new(format!(
                    "book {} does not come out at its counts",
                    put.id
                )));
            }
            writer.add_book(put.id, to, &counts, &keys, &ordinals)?;
        }
        Ok((kept.len() as u32, puts.len() as u32))
    })();
    let (copied_books, rebuilt_books) = match result {
        Ok(counts) => counts,
        Err(e) => {
            writer.abandon();
            return Err(e);
        }
    };
    let file = writer.finish()?;
    if file.sha256 != new_sha {
        let _ = std::fs::remove_file(out);
        return Err(Error::new(
            "the key file the delta built does not have the SHA-256 it names",
        ));
    }
    Ok(Applied {
        file,
        library_version: to,
        copied_books,
        rebuilt_books,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_round_trips() {
        for v in [0i64, 1, -1, 63, -64, i64::MAX, i64::MIN] {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
    }
}
