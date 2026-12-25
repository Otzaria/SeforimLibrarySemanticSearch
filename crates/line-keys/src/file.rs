//! The key file's format, its reader and its writer.
//!
//! ```text
//! header   16 B   magic "OTZKEYS\0", version u32, library version u32
//! blocks          one per book, each self-contained and 8-aligned, ordered by the release
//!                 that last changed the book, then by book.id:
//!                   keys      u64 x windows    the window's key (ChunkKey::column_value)
//!                   marks     u32 x ceil(lines / 64)   window index of lines 0, 64, 128, ...
//!                   counts    u8  x lines      the line's window count
//!                   ordinals  u8  x windows    the window's ordinal in its line
//!                   zero padding to 8
//! table    32 B x books, by id: id i64, block offset u64, lines u32, windows u32,
//!                 release u32 (the library version that last changed the book), 0 u32
//! footer   32 B   table offset u64, lines u64, windows u64, books u32, library version u32
//! trailer  32 B   SHA-256 of every byte before it
//! ```
//!
//! Little-endian, written in one forward pass, so the writer hashes as it goes and needs memory
//! for one book only. Blocks are ordered by release so that a key delta ([`crate::delta`]) can
//! copy every book it does not name in the old file's order and append the rest.

use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const MAGIC: [u8; 8] = *b"OTZKEYS\0";
pub const VERSION: u32 = 1;
pub(crate) const HEADER: u64 = 16;
const ENTRY: usize = 32;
pub(crate) const FOOTER: usize = 32;
pub(crate) const TRAILER: usize = 32;
pub(crate) const LINES_PER_MARK: usize = 64;

/// The message, and the kind of the I/O error behind it when the file system raised it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String, Option<std::io::ErrorKind>);

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into(), None)
    }

    /// The kind of the I/O error behind this one, when the file system raised it.
    pub fn io_kind(&self) -> Option<std::io::ErrorKind> {
        self.1
    }

    /// This error, its message after `context`.
    pub fn context(self, context: impl std::fmt::Display) -> Self {
        Self(format!("{context}: {}", self.0), self.1)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string(), Some(e.kind()))
    }
}

pub(crate) fn bad(what: impl std::fmt::Display) -> Error {
    Error::new(format!("not a valid key file: {what}"))
}

/// One book of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BookEntry {
    pub id: i64,
    pub offset: u64,
    pub lines: u32,
    pub windows: u32,
    /// The library version that last changed the book.
    pub release: u32,
}

/// The footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Footer {
    pub table: u64,
    pub lines: u64,
    pub windows: u64,
    pub books: u32,
    pub library_version: u32,
}

impl Footer {
    pub(crate) fn parse(b: &[u8]) -> Self {
        Self {
            table: u64_at(b, 0),
            lines: u64_at(b, 8),
            windows: u64_at(b, 16),
            books: u32_at(b, 24),
            library_version: u32_at(b, 28),
        }
    }
}

/// The table's entries, checked: ids unique and ascending, blocks contiguous from the header
/// to the table in (release, id) order, totals as the footer says.
pub(crate) fn parse_table(table: &[u8], footer: &Footer) -> Result<Vec<BookEntry>, Error> {
    if table.len() != footer.books as usize * ENTRY {
        return Err(bad("the table does not end at the footer"));
    }
    let books: Vec<BookEntry> = table
        .as_chunks::<ENTRY>()
        .0
        .iter()
        .map(|e| BookEntry {
            id: u64_at(e, 0) as i64,
            offset: u64_at(e, 8),
            lines: u32_at(e, 16),
            windows: u32_at(e, 20),
            release: u32_at(e, 24),
        })
        .collect();
    if books.windows(2).any(|p| p[0].id >= p[1].id) {
        return Err(bad("book ids are not ascending"));
    }
    let mut order: Vec<&BookEntry> = books.iter().collect();
    order.sort_unstable_by_key(|e| (e.offset, e.release, e.id));
    let mut end = HEADER;
    let mut last = (0u32, i64::MIN);
    let (mut lines, mut windows) = (0u64, 0u64);
    for e in order {
        if e.offset != end || (e.release, e.id) < last {
            return Err(bad("the blocks are not contiguous in release order"));
        }
        last = (e.release, e.id);
        end += block_len(e.lines, e.windows);
        lines += u64::from(e.lines);
        windows += u64::from(e.windows);
    }
    if end != footer.table || lines != footer.lines || windows != footer.windows {
        return Err(bad("the totals disagree with the table"));
    }
    Ok(books)
}

pub(crate) fn block_len(lines: u32, windows: u32) -> u64 {
    let (l, w) = (u64::from(lines), u64::from(windows));
    (8 * w + 4 * l.div_ceil(LINES_PER_MARK as u64) + l + w).next_multiple_of(8)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// One book's windows.
#[derive(Clone, Copy)]
pub struct BookBlock<'a> {
    pub keys: &'a [u64],
    pub marks: &'a [u32],
    pub counts: &'a [u8],
    pub ordinals: &'a [u8],
}

impl<'a> BookBlock<'a> {
    /// The block of a book with `lines` lines and `windows` windows at the start of `bytes`
    /// (8-aligned), not checked against its counts.
    pub(crate) fn at(bytes: &'a [u8], lines: u32, windows: u32) -> Result<Self, Error> {
        let (l, w) = (lines as usize, windows as usize);
        let m = l.div_ceil(LINES_PER_MARK);
        if (bytes.len() as u64) < block_len(lines, windows) {
            return Err(bad("a block runs past its end"));
        }
        if bytes.as_ptr().align_offset(8) != 0 {
            return Err(bad("a block is not 8-aligned"));
        }
        // SAFETY: in bounds (checked above), aligned for u64 and u32, and every bit pattern
        // is a valid integer; the target is little-endian (lib.rs).
        let keys = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u64>(), w) };
        let marks =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(8 * w).cast::<u32>(), m) };
        let counts = &bytes[8 * w + 4 * m..][..l];
        let ordinals = &bytes[8 * w + 4 * m + l..][..w];
        Ok(Self {
            keys,
            marks,
            counts,
            ordinals,
        })
    }

    /// Whether the marks agree with the counts and the counts with the windows.
    pub(crate) fn check(&self) -> Result<(), Error> {
        let mut at = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            if i % LINES_PER_MARK == 0 && u64::from(self.marks[i / LINES_PER_MARK]) != at {
                return Err(bad("a line mark disagrees with the window counts"));
            }
            at += u64::from(c);
        }
        if at != self.keys.len() as u64 {
            return Err(bad("the window counts do not add up to the windows"));
        }
        Ok(())
    }

    pub fn lines(&self) -> usize {
        self.counts.len()
    }

    /// The indices of `line`'s windows in [`Self::keys`] and [`Self::ordinals`]; none for a
    /// line past the last.
    pub fn windows(&self, line: usize) -> Range<usize> {
        if line >= self.lines() {
            return 0..0;
        }
        let block = line / LINES_PER_MARK * LINES_PER_MARK;
        let start = self.marks[line / LINES_PER_MARK] as usize
            + self.counts[block..line]
                .iter()
                .map(|&c| c as usize)
                .sum::<usize>();
        start..start + self.counts[line] as usize
    }

    /// The ordinal of the first window of `line` that holds `key`.
    pub fn window_of(&self, line: usize, key: u64) -> Option<u8> {
        let range = self.windows(line);
        let at = self.keys[range.clone()].iter().position(|&k| k == key)?;
        Some(self.ordinals[range.start + at])
    }

    /// The key of `line`'s window 0: the lexical index's old `chunkKey` column value.
    pub fn first_key(&self, line: usize) -> Option<u64> {
        let range = self.windows(line);
        (range.start < range.end && self.ordinals[range.start] == 0).then(|| self.keys[range.start])
    }

    /// Every window as `(line, ordinal, key)`, in order.
    pub fn for_each(&self, mut f: impl FnMut(u32, u8, u64)) {
        let mut at = 0usize;
        for (line, &c) in self.counts.iter().enumerate() {
            for w in at..at + c as usize {
                f(line as u32, self.ordinals[w], self.keys[w]);
            }
            at += c as usize;
        }
    }
}

/// A key file, mapped.
pub struct KeyFile {
    map: Mmap,
    path: PathBuf,
    /// Whether each block's counts agree with its marks and windows, once read.
    valid: Vec<OnceLock<bool>>,
    books: Vec<BookEntry>,
    library_version: u32,
    lines: u64,
    windows: u64,
}

impl KeyFile {
    /// Maps the file and checks its header and table; each block is checked when first read,
    /// and the SHA-256 by [`Self::verify`].
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        // SAFETY: the file is one immutable generation file; nothing writes it once renamed.
        let map = unsafe { Mmap::map(&file)? };
        Self::from_map(map, path.to_path_buf())
    }

    fn from_map(map: Mmap, path: PathBuf) -> Result<Self, Error> {
        let b = &map[..];
        if b.len() < HEADER as usize + FOOTER + TRAILER || b[..8] != MAGIC {
            return Err(bad("no key file header"));
        }
        if u32_at(b, 8) != VERSION {
            return Err(bad(format!(
                "version {} (this reads {VERSION})",
                u32_at(b, 8)
            )));
        }
        let at = b.len() - TRAILER - FOOTER;
        let footer = Footer::parse(&b[at..at + FOOTER]);
        if footer.library_version != u32_at(b, 12) {
            return Err(bad("the header and footer name different library versions"));
        }
        if footer.table < HEADER || footer.table > at as u64 {
            return Err(bad("the table is out of place"));
        }
        let books = parse_table(&b[footer.table as usize..at], &footer)?;
        let (library_version, lines, windows) =
            (footer.library_version, footer.lines, footer.windows);
        Ok(Self {
            valid: books.iter().map(|_| OnceLock::new()).collect(),
            map,
            path,
            books,
            library_version,
            lines,
            windows,
        })
    }

    /// Whether the trailer is the SHA-256 of the rest, and every block agrees with its counts.
    pub fn verify(&self) -> Result<(), Error> {
        self.verify_while(|| true).map(|_| ())
    }

    /// [`Self::verify`], stopped — `false` — as soon as `go` is.
    pub(crate) fn verify_while(&self, mut go: impl FnMut() -> bool) -> Result<bool, Error> {
        for i in 0..self.books.len() {
            if !go() {
                return Ok(false);
            }
            self.try_block(i)?.check()?;
        }
        let body = &self.map[..self.map.len() - TRAILER];
        let mut hasher = Sha256::new();
        for chunk in body.chunks(1 << 20) {
            if !go() {
                return Ok(false);
            }
            hasher.update(chunk);
        }
        if hasher.finalize()[..] != self.map[body.len()..] {
            return Err(bad("its SHA-256 does not match its trailer"));
        }
        Ok(true)
    }

    /// The trailer: the SHA-256 of everything before it.
    pub fn sha256(&self) -> [u8; 32] {
        self.map[self.map.len() - TRAILER..]
            .try_into()
            .expect("32 bytes")
    }

    pub fn library_version(&self) -> u32 {
        self.library_version
    }

    /// Where the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn lines(&self) -> u64 {
        self.lines
    }

    pub fn windows(&self) -> u64 {
        self.windows
    }

    pub fn len_bytes(&self) -> u64 {
        self.map.len() as u64
    }

    pub fn books(&self) -> &[BookEntry] {
        &self.books
    }

    /// The table index of book `id`.
    pub fn find(&self, id: i64) -> Option<usize> {
        self.books.binary_search_by_key(&id, |b| b.id).ok()
    }

    fn try_block(&self, index: usize) -> Result<BookBlock<'_>, Error> {
        let e = &self.books[index];
        BookBlock::at(&self.map[e.offset as usize..], e.lines, e.windows)
    }

    /// The windows of the book at table `index`; none for a block that disagrees with its
    /// counts, which [`Self::verify`] reports.
    pub fn block(&self, index: usize) -> BookBlock<'_> {
        let block = self.try_block(index).ok();
        let valid = *self.valid[index].get_or_init(|| block.is_some_and(|b| b.check().is_ok()));
        match block {
            Some(block) if valid => block,
            _ => BookBlock {
                keys: &[],
                marks: &[],
                counts: &[],
                ordinals: &[],
            },
        }
    }

    /// The raw block of the book at table `index`.
    pub fn block_bytes(&self, index: usize) -> &[u8] {
        let e = &self.books[index];
        &self.map[e.offset as usize..][..block_len(e.lines, e.windows) as usize]
    }
}

/// What a writer wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyFileSummary {
    pub sha256: [u8; 32],
    pub bytes: u64,
    pub books: u32,
    pub lines: u64,
    pub windows: u64,
}

/// Writes a key file in one forward pass: books in ascending (release, id) order, then
/// [`Self::finish`]. Written beside `path` and renamed onto it when finished.
pub struct KeyFileWriter {
    out: BufWriter<File>,
    hasher: Sha256,
    tmp: PathBuf,
    path: PathBuf,
    books: Vec<BookEntry>,
    offset: u64,
    lines: u64,
    windows: u64,
    library_version: u32,
    marks: Vec<u32>,
}

fn as_bytes<T>(words: &[T]) -> &[u8] {
    // SAFETY: plain integers, read as their little-endian bytes (lib.rs).
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

impl KeyFileWriter {
    pub fn create(path: &Path, library_version: u32) -> Result<Self, Error> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let mut writer = Self {
            out: BufWriter::with_capacity(1 << 20, File::create(&tmp)?),
            hasher: Sha256::new(),
            tmp,
            path: path.to_path_buf(),
            books: Vec::new(),
            offset: 0,
            lines: 0,
            windows: 0,
            library_version,
            marks: Vec::new(),
        };
        let mut header = [0u8; HEADER as usize];
        header[..8].copy_from_slice(&MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&library_version.to_le_bytes());
        writer.write(&header)?;
        Ok(writer)
    }

    /// Where the next block goes.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.out.write_all(bytes)?;
        self.hasher.update(bytes);
        self.offset += bytes.len() as u64;
        Ok(())
    }

    fn entry(&mut self, id: i64, release: u32, lines: usize, windows: usize) -> Result<(), Error> {
        if release > self.library_version {
            return Err(Error::new(format!("book {id} is from a later release")));
        }
        if self
            .books
            .last()
            .is_some_and(|b| (b.release, b.id) >= (release, id))
        {
            return Err(Error::new(format!(
                "book {id} is not after the book before it"
            )));
        }
        let (Ok(lines), Ok(windows)) = (u32::try_from(lines), u32::try_from(windows)) else {
            return Err(Error::new(format!("book {id} is too large")));
        };
        self.books.push(BookEntry {
            id,
            offset: self.offset,
            lines,
            windows,
            release,
        });
        self.lines += u64::from(lines);
        self.windows += u64::from(windows);
        Ok(())
    }

    /// One book, last changed by library version `release`: each line's window count, and
    /// each window's key and ordinal.
    pub fn add_book(
        &mut self,
        id: i64,
        release: u32,
        counts: &[u8],
        keys: &[u64],
        ordinals: &[u8],
    ) -> Result<(), Error> {
        let windows: usize = counts.iter().map(|&c| c as usize).sum();
        if windows != keys.len() || windows != ordinals.len() {
            return Err(Error::new(format!(
                "book {id}: {windows} windows counted, {} keys, {} ordinals",
                keys.len(),
                ordinals.len()
            )));
        }
        self.entry(id, release, counts.len(), windows)?;
        let mut marks = std::mem::take(&mut self.marks);
        marks.clear();
        let mut at = 0u32;
        for (i, &c) in counts.iter().enumerate() {
            if i % LINES_PER_MARK == 0 {
                marks.push(at);
            }
            at += u32::from(c);
        }
        let start = self.offset;
        self.write(as_bytes(keys))?;
        self.write(as_bytes(&marks))?;
        self.write(counts)?;
        self.write(ordinals)?;
        self.marks = marks;
        self.pad(start)
    }

    /// One book's block as another key file holds it.
    pub fn add_block(
        &mut self,
        id: i64,
        release: u32,
        entry: &BookEntry,
        block: &[u8],
    ) -> Result<(), Error> {
        if block.len() as u64 != block_len(entry.lines, entry.windows) {
            return Err(Error::new(format!(
                "book {}: a block of the wrong size",
                entry.id
            )));
        }
        self.entry(id, release, entry.lines as usize, entry.windows as usize)?;
        self.write(block)
    }

    fn pad(&mut self, start: u64) -> Result<(), Error> {
        let pad = (self.offset - start).next_multiple_of(8) - (self.offset - start);
        self.write(&[0u8; 8][..pad as usize])
    }

    /// Removes what was written.
    pub fn abandon(mut self) {
        self.abandon_tmp();
    }

    fn abandon_tmp(&mut self) {
        let _ = self.out.flush();
        let _ = std::fs::remove_file(&self.tmp);
    }

    /// Writes the table, the footer and the SHA-256, flushes, and renames the file onto its
    /// path.
    pub fn finish(mut self) -> Result<KeyFileSummary, Error> {
        let table = self.offset;
        let mut books = std::mem::take(&mut self.books);
        books.sort_unstable_by_key(|b| b.id);
        if books.windows(2).any(|p| p[0].id == p[1].id) {
            self.abandon_tmp();
            return Err(Error::new("a book was written twice"));
        }
        for b in &books {
            let mut e = [0u8; ENTRY];
            e[..8].copy_from_slice(&b.id.to_le_bytes());
            e[8..16].copy_from_slice(&b.offset.to_le_bytes());
            e[16..20].copy_from_slice(&b.lines.to_le_bytes());
            e[20..24].copy_from_slice(&b.windows.to_le_bytes());
            e[24..28].copy_from_slice(&b.release.to_le_bytes());
            self.write(&e)?;
        }
        let mut footer = [0u8; FOOTER];
        footer[..8].copy_from_slice(&table.to_le_bytes());
        footer[8..16].copy_from_slice(&self.lines.to_le_bytes());
        footer[16..24].copy_from_slice(&self.windows.to_le_bytes());
        footer[24..28].copy_from_slice(&(books.len() as u32).to_le_bytes());
        footer[28..32].copy_from_slice(&self.library_version.to_le_bytes());
        self.write(&footer)?;
        let sha256: [u8; 32] = self.hasher.clone().finalize().into();
        self.out.write_all(&sha256)?;
        let file = self
            .out
            .into_inner()
            .map_err(|e| Error::from(e.into_error()))?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&self.tmp, &self.path)?;
        Ok(KeyFileSummary {
            sha256,
            bytes: self.offset + TRAILER as u64,
            books: books.len() as u32,
            lines: self.lines,
            windows: self.windows,
        })
    }
}
