//! The key directory: what a device derives from the key file, the key extras and its
//! generation's IVF indexes, to find a key's lines and a line's code without reading text.
//!
//! Built on the device after every install, compaction or retrain (`gen-N/keys.okd`), in
//! bounded memory, and mapped. Windows are numbered by their **ordinal**: their place in the
//! key file, books in table order. Little-endian, every section 8-aligned:
//!
//! | part | contents |
//! |---|---|
//! | header, 256 B | magic `OTZKDIR\0`, version, bucket bits (20), the binding (SHA-256 of the key file's and the extras' SHA-256 and every index's id and count), counts, section offsets, CRC-32 |
//! | buckets | `u32` × (2^20 + 1): where each key prefix's entries start |
//! | entries | `u64` per window, sorted by key: bits 12–43 of its key above its ordinal |
//! | codes | `u32` per window: the position of the code its line uses — its key's newest, or for a short line its alias owner's (bit 31 set) — or `u32::MAX` |
//! | dead | a bit per position: no line uses the code, or a newer one holds its key |
//! | alias owners, alias ordinals | the short lines that borrow each owner's code, sorted by owner key |
//!
//! An entry matches a key by 52 bits (its bucket and its 32); the key file's own key at the
//! entry's ordinal settles it, so no other key is ever taken for one. Full keys in the entries
//! would cost 51 MB more on the real library and save that one read, which a resolution
//! makes anyway to name the line.

use crate::book_id;
use crate::extras::Extras;
use crate::file::{bad, Error, KeyFile};
use memmap2::Mmap;
use otzaria_semantic_search::file_lock::try_lock;
use otzaria_semantic_search::semantic::ivf::layout::{IvfLayout, Run};
use otzaria_semantic_search::semantic::keyed_set::{Admitted, KeyCatalog};
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::resolve::BookSet;
use otzaria_semantic_search::semantic::segment_set::retry;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

pub const MAGIC: [u8; 8] = *b"OTZKDIR\0";
pub const VERSION: u32 = 1;
const BUCKET_BITS: u32 = 20;
const HEADER: usize = 256;
/// A window whose line uses no code.
pub const NONE: u32 = u32::MAX;
/// Set in a window's code when it is a short line's borrowed one.
pub const ALIAS: u32 = 1 << 31;
/// Memory a build holds for one pass's keys, by default.
pub const DEFAULT_BUDGET: usize = 32 << 20;
/// Filters kept for reuse, least recently used dropped first.
const ADMITTED_CACHE: usize = 8;
/// Bytes those may hold beyond the newest, which is kept whatever its size.
const ADMITTED_BUDGET: usize = 64 << 20;
/// Positions whose first windows are worked out at once, for a compaction or a retrain that
/// asks in position order.
const ORDINAL_CHUNK: u32 = 1 << 20;

/// One index of the generation a directory is built for.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub id: &'a str,
    pub layout: &'a IvfLayout,
}

/// What ties a directory to its inputs.
pub(crate) fn binding(
    keys: &KeyFile,
    extras_sha256: &[u8; 32],
    sources: &[Source<'_>],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"okd-binding\n");
    hasher.update(keys.sha256());
    hasher.update(extras_sha256);
    for source in sources {
        hasher.update(source.id.as_bytes());
        hasher.update(source.layout.ntotal().to_le_bytes());
    }
    hasher.finalize().into()
}

/// What a build wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectorySummary {
    pub bytes: u64,
    pub windows: u64,
    pub positions: u64,
    /// Windows whose line uses a code, their own or an owner's.
    pub with_code: u64,
    pub aliases: u64,
    pub dead: u64,
    pub passes: u32,
}

/// The window bases of `keys`' books in table order, the total last.
fn window_bases(keys: &KeyFile) -> Vec<u32> {
    let mut bases = Vec::with_capacity(keys.books().len() + 1);
    let mut at = 0u32;
    for book in keys.books() {
        bases.push(at);
        at += book.windows;
    }
    bases.push(at);
    bases
}

/// The line of window index `window` in a block, `None` past its windows.
fn line_of(block: &crate::file::BookBlock<'_>, window: usize) -> Option<usize> {
    if window >= block.keys.len() {
        return None;
    }
    let mark = block
        .marks
        .partition_point(|&m| m as usize <= window)
        .checked_sub(1)?;
    let mut line = mark * 64;
    let mut end = block.marks[mark] as usize + *block.counts.get(line)? as usize;
    while end <= window {
        line += 1;
        end += *block.counts.get(line)? as usize;
    }
    Some(line)
}

/// Every id of `layout`, in position order, through `f(position, id)`.
fn for_each_id(layout: &IvfLayout, mut f: impl FnMut(u32, u64)) -> Result<(), Error> {
    let mut file = File::open(layout.path())?;
    let mut buffer = vec![0u8; 8 << 16];
    let mut position = 0u32;
    for list in 0..layout.nlist() {
        let range = layout.ids_range(list);
        let mut at = range.start;
        while at < range.end {
            let take = (range.end - at).min(buffer.len());
            file.seek(SeekFrom::Start(at as u64))?;
            file.read_exact(&mut buffer[..take])?;
            for chunk in buffer[..take].as_chunks::<8>().0 {
                f(position, u64::from_le_bytes(*chunk));
                position += 1;
            }
            at += take;
        }
    }
    Ok(())
}

/// Owner keys and their newest positions: open addressing, the key as its own hash.
struct OwnerTable {
    keys: Vec<u64>,
    positions: Vec<u32>,
    mask: usize,
}

impl OwnerTable {
    fn new(owners: &[u64]) -> Self {
        let capacity = (owners.len() * 2).next_power_of_two().max(16);
        let mut table = Self {
            keys: vec![u64::MAX; capacity],
            positions: vec![NONE; capacity],
            mask: capacity - 1,
        };
        for &owner in owners {
            let slot = table.slot(owner);
            table.keys[slot] = owner;
        }
        table
    }

    fn slot(&self, key: u64) -> usize {
        let mut slot = (key ^ (key >> 29)) as usize & self.mask;
        while self.keys[slot] != u64::MAX && self.keys[slot] != key {
            slot = (slot + 1) & self.mask;
        }
        slot
    }

    fn offer(&mut self, key: u64, position: u32) {
        let slot = self.slot(key);
        if self.keys[slot] == key {
            self.positions[slot] = position;
        }
    }

    fn position(&self, key: u64) -> u32 {
        let slot = self.slot(key);
        if self.keys[slot] == key {
            self.positions[slot]
        } else {
            NONE
        }
    }
}

/// `out`'s name for a file being written, or set aside, beside it: no other's, in this process
/// or another.
fn partial_path(out: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    out.with_extension(format!("okd.{}-{next}.partial", std::process::id()))
}

/// A file to write `out` in, locked for as long as it is open, so [`remove_partials`] takes
/// no file that is still being written.
fn create_partial(out: &Path) -> Result<(PathBuf, File), Error> {
    loop {
        let path = partial_path(out);
        let file = File::create(&path)?;
        match try_lock(&file) {
            Ok(()) if path.exists() => return Ok((path, file)),
            // Met, before its lock, by another process's `remove_partials`.
            Ok(()) | Err(TryLockError::WouldBlock) => {}
            // No locks here: nothing is removed here either.
            Err(TryLockError::Error(_)) => return Ok((path, file)),
        }
    }
}

/// Remove the files beside `out` that a build killed while writing left, or that were set
/// aside as damaged: those no process holds the lock of.
fn remove_partials(out: &Path) {
    let (Some(dir), Some(name)) = (out.parent(), out.file_name().and_then(|n| n.to_str())) else {
        return;
    };
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let found = entry.file_name();
        let left = found
            .to_str()
            .and_then(|found| found.strip_prefix(name))
            .is_some_and(|rest| rest.starts_with('.') && rest.ends_with(".partial"));
        if !left {
            continue;
        }
        let Ok(file) = OpenOptions::new().write(true).open(entry.path()) else {
            continue;
        };
        if try_lock(&file).is_ok() {
            // One still mapped by a reader on Windows stays until a later open.
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// The binding the directory at `path` declares; `None` when there is none.
fn binding_of(path: &Path) -> Option<[u8; 32]> {
    let mut header = [0u8; HEADER];
    File::open(path).ok()?.read_exact(&mut header).ok()?;
    check_header(&header).ok()?;
    header[24..56].try_into().ok()
}

/// Take the damaged or outdated directory at `path` out of the way, so the next open builds
/// it again.
pub(crate) fn set_aside(path: &Path) {
    let aside = partial_path(path);
    match retry::rename(path, &aside) {
        Ok(()) => {
            let _ = std::fs::remove_file(&aside);
        }
        Err(error) => log::warn!("{} could not be set aside: {error}", path.display()),
    }
}

/// Build the directory of `sources` over `keys` and `extras` at `out` (through a temporary
/// file beside it), holding about `budget` bytes of keys at once.
///
/// The temporary file is this writer's alone: two apps opening one new generation may build
/// its directory at once, and both write the same bytes.
pub fn build(
    keys: &KeyFile,
    extras: &Extras,
    sources: &[Source<'_>],
    out: &Path,
    budget: usize,
) -> Result<DirectorySummary, Error> {
    let (partial, file) = create_partial(out)?;
    let built = write(keys, extras, sources, file, budget).and_then(|(summary, file)| {
        // An engine may still search the directory of other inputs here: Windows renames a
        // mapped file away, and nothing over it.
        let ours = binding(keys, &extras.sha256(), sources);
        if binding_of(out).is_some_and(|held| held != ours) {
            set_aside(out);
        }
        let renamed = retry::rename(&partial, out);
        // Closed, and its lock with it, only once it has its name.
        drop(file);
        renamed.map(|()| summary).map_err(Error::from)
    });
    if built.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    built
}

fn write(
    keys: &KeyFile,
    extras: &Extras,
    sources: &[Source<'_>],
    file: File,
    budget: usize,
) -> Result<(DirectorySummary, File), Error> {
    let file = BufWriter::with_capacity(1 << 20, file);
    let (summary, file) = write_to(keys, extras, sources, file, budget)?;
    let file = file.into_inner().map_err(|e| Error::from(e.into_error()))?;
    file.set_len(summary.bytes)?;
    file.sync_all()?;
    Ok((summary, file))
}

/// A writer that compares what it is given with a file, and fails where they differ.
struct Compare<'a> {
    file: File,
    held: Vec<u8>,
    differs: &'a std::cell::Cell<bool>,
}

impl Write for Compare<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.held.resize(bytes.len(), 0);
        let same = match self.file.read_exact(&mut self.held) {
            Ok(()) => self.held == bytes,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => false,
            Err(e) => return Err(e),
        };
        if !same {
            self.differs.set(true);
            return Err(std::io::Error::other("the directory differs"));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Compare<'_> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.file.seek(to)
    }
}

/// Whether the file at `path` holds the directory a build of these inputs writes.
pub(crate) fn is_built_from(
    path: &Path,
    keys: &KeyFile,
    extras: &Extras,
    sources: &[Source<'_>],
) -> Result<bool, Error> {
    let differs = std::cell::Cell::new(false);
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let sink = Compare {
        file,
        held: Vec::new(),
        differs: &differs,
    };
    let sink = BufWriter::with_capacity(1 << 20, sink);
    let written = write_to(keys, extras, sources, sink, DEFAULT_BUDGET)
        .and_then(|(summary, mut sink)| sink.flush().map(|()| summary).map_err(Error::from));
    match written {
        Ok(summary) => Ok(summary.bytes == len),
        Err(_) if differs.get() => Ok(false),
        Err(error) => Err(error),
    }
}

/// How many of a generation's `vectors` codes no line uses, as the directory at `path` counts
/// them; `None` when there is none, or it is damaged or of another generation.
pub(crate) fn dead_of(path: &Path, vectors: u64) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header).ok()?;
    check_header(&header).ok()?;
    if word(&header, 64) != vectors {
        return None;
    }
    file.seek(SeekFrom::Start(word(&header, 88 + 8 * 3))).ok()?;
    let mut bits = vec![0u8; 8 * usize::try_from(vectors.div_ceil(64)).ok()?];
    file.read_exact(&mut bits).ok()?;
    Some(bits.iter().map(|byte| u64::from(byte.count_ones())).sum())
}

/// Whether `b` starts with the header of a directory this build reads.
fn check_header(b: &[u8]) -> Result<(), Error> {
    if b.len() < HEADER || b[..8] != MAGIC {
        return Err(bad("no key directory header"));
    }
    let crc = u32::from_le_bytes(b[HEADER - 4..HEADER].try_into().expect("4 bytes"));
    if crc32fast::hash(&b[..HEADER - 4]) != crc
        || u32::from_le_bytes(b[8..12].try_into().expect("4")) != VERSION
        || u32::from_le_bytes(b[12..16].try_into().expect("4")) != BUCKET_BITS
    {
        return Err(bad("a key directory of another version, or damaged"));
    }
    Ok(())
}

/// The directory of these inputs written into `file` from its start; returns `file` after
/// the last byte, which is at [`DirectorySummary::bytes`].
fn write_to<W: Write + Seek>(
    keys: &KeyFile,
    extras: &Extras,
    sources: &[Source<'_>],
    mut file: W,
    budget: usize,
) -> Result<(DirectorySummary, W), Error> {
    let bases = window_bases(keys);
    let windows = u64::from(bases[bases.len() - 1]);
    if windows != keys.windows() || windows >= u64::from(NONE) {
        return Err(bad("the key file's windows do not fit the directory"));
    }
    let mut segment_bases = Vec::with_capacity(sources.len());
    let mut positions = 0u64;
    for source in sources {
        segment_bases.push(positions as u32);
        positions += source.layout.ntotal();
    }
    if positions >= u64::from(ALIAS) {
        return Err(bad(
            "the generation holds more codes than a directory numbers",
        ));
    }

    // Each alias owner's newest code.
    let mut owners: Vec<u64> = extras.aliases.iter().map(|&(_, owner)| owner).collect();
    owners.sort_unstable();
    owners.dedup();
    let mut table = OwnerTable::new(&owners);
    for (source, &base) in sources.iter().zip(&segment_bases) {
        for_each_id(source.layout, |position, id| {
            table.offer(id, base + position)
        })?;
    }
    // (short, owner, owner's position), sorted by short.
    let resolved: Vec<(u64, u64, u32)> = extras
        .aliases
        .iter()
        .map(|&(short, owner)| (short, owner, table.position(owner)))
        .filter(|&(_, _, position)| position != NONE)
        .collect();
    drop(table);

    let per_record = 16 + 12;
    let total = (windows + positions) as usize * per_record / 2;
    let group_bits = (total
        .div_ceil(budget.max(1))
        .next_power_of_two()
        .trailing_zeros())
    .min(8);
    let groups = 1u64 << group_bits;
    let group_of = |key: u64| {
        if group_bits == 0 {
            0
        } else {
            key >> (64 - group_bits)
        }
    };

    let buckets_at = HEADER as u64;
    let buckets_len = 4 * ((1u64 << BUCKET_BITS) + 1);
    let entries_at = (buckets_at + buckets_len).div_ceil(8) * 8;
    file.seek(SeekFrom::Start(entries_at))?;

    let mut codes = vec![NONE; windows as usize];
    let mut live = vec![0u64; (positions as usize).div_ceil(64)];
    let mut counts = vec![0u32; 1 << BUCKET_BITS];
    let mut alias_inverse: Vec<(u64, u32)> = Vec::new();
    let mut ids_buffer: Vec<(u64, u32)> = Vec::new();
    let mut wins: Vec<(u64, u32)> = Vec::new();
    // The key file read, not mapped: its pages stay out of the build's resident set.
    let mut key_file = File::open(keys.path())?;
    let mut block = Vec::new();
    for group in 0..groups {
        wins.clear();
        for (entry, &base) in keys.books().iter().zip(&bases[..bases.len() - 1]) {
            block.resize(8 * entry.windows as usize, 0);
            key_file.seek(SeekFrom::Start(entry.offset))?;
            key_file.read_exact(&mut block)?;
            for (j, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
                let key = u64::from_le_bytes(*chunk);
                if group_of(key) == group {
                    wins.push((key, base + j as u32));
                }
            }
        }
        wins.sort_unstable();
        ids_buffer.clear();
        for (source, &base) in sources.iter().zip(&segment_bases) {
            for_each_id(source.layout, |position, id| {
                if group_of(id) == group {
                    ids_buffer.push((id, base + position));
                }
            })?;
        }
        ids_buffer.sort_unstable();
        let start = resolved.partition_point(|r| group_of(r.0) < group);
        let end = start + resolved[start..].partition_point(|r| group_of(r.0) == group);
        let aliases = &resolved[start..end];
        let (mut j, mut a, mut i) = (0usize, 0usize, 0usize);
        while i < wins.len() {
            let key = wins[i].0;
            let run_end = i + wins[i..].partition_point(|w| w.0 == key);
            while j < ids_buffer.len() && ids_buffer[j].0 < key {
                j += 1;
            }
            let mut newest = None;
            while j < ids_buffer.len() && ids_buffer[j].0 == key {
                newest = Some(ids_buffer[j].1);
                j += 1;
            }
            while a < aliases.len() && aliases[a].0 < key {
                a += 1;
            }
            let owners_end = a + aliases[a..].partition_point(|r| r.0 == key);
            let owners = &aliases[a..owners_end];
            for &(_, ordinal) in &wins[i..run_end] {
                let code = match (newest, owners) {
                    (Some(position), _) => position,
                    (None, []) => NONE,
                    (None, [(_, owner, position)]) => {
                        alias_inverse.push((*owner, ordinal));
                        position | ALIAS
                    }
                    (None, owners) => {
                        let (owner, position) = nearest_owner(keys, &bases, ordinal, owners);
                        alias_inverse.push((owner, ordinal));
                        position | ALIAS
                    }
                };
                codes[ordinal as usize] = code;
                if code != NONE {
                    let position = (code & !ALIAS) as usize;
                    live[position / 64] |= 1 << (position % 64);
                }
                let fp = (key >> 12) as u32;
                file.write_all(&((u64::from(fp) << 32) | u64::from(ordinal)).to_le_bytes())?;
                counts[(key >> (64 - BUCKET_BITS)) as usize] += 1;
            }
            i = run_end;
        }
    }
    drop(wins);
    drop(ids_buffer);

    let codes_at = entries_at + 8 * windows;
    for code in &codes {
        file.write_all(&code.to_le_bytes())?;
    }
    let dead_at = (codes_at + 4 * windows).div_ceil(8) * 8;
    file.seek(SeekFrom::Start(dead_at))?;
    let mut dead = 0u64;
    for (word, bits) in live.iter().enumerate() {
        let valid = (positions - 64 * word as u64).min(64);
        let mask = if valid == 64 {
            u64::MAX
        } else {
            (1u64 << valid) - 1
        };
        let gone = !bits & mask;
        dead += u64::from(gone.count_ones());
        file.write_all(&gone.to_le_bytes())?;
    }
    let with_code = codes.iter().filter(|&&code| code != NONE).count() as u64;
    drop(codes);
    alias_inverse.sort_unstable();
    let owners_at = dead_at + 8 * live.len() as u64;
    for &(owner, _) in &alias_inverse {
        file.write_all(&owner.to_le_bytes())?;
    }
    let ordinals_at = owners_at + 8 * alias_inverse.len() as u64;
    for &(_, ordinal) in &alias_inverse {
        file.write_all(&ordinal.to_le_bytes())?;
    }
    let end = ordinals_at + 4 * alias_inverse.len() as u64;
    file.seek(SeekFrom::Start(buckets_at))?;
    let mut at = 0u32;
    for count in &counts {
        file.write_all(&at.to_le_bytes())?;
        at += count;
    }
    file.write_all(&at.to_le_bytes())?;

    let mut header = vec![0u8; HEADER];
    header[..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&BUCKET_BITS.to_le_bytes());
    header[24..56].copy_from_slice(&binding(keys, &extras.sha256(), sources));
    header[56..64].copy_from_slice(&windows.to_le_bytes());
    header[64..72].copy_from_slice(&positions.to_le_bytes());
    header[72..80].copy_from_slice(&(alias_inverse.len() as u64).to_le_bytes());
    header[80..84].copy_from_slice(&(keys.books().len() as u32).to_le_bytes());
    for (k, offset) in [
        buckets_at,
        entries_at,
        codes_at,
        dead_at,
        owners_at,
        ordinals_at,
        end,
    ]
    .into_iter()
    .enumerate()
    {
        header[88 + 8 * k..96 + 8 * k].copy_from_slice(&offset.to_le_bytes());
    }
    let crc = crc32fast::hash(&header[..HEADER - 4]);
    header[HEADER - 4..].copy_from_slice(&crc.to_le_bytes());
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header)?;
    file.seek(SeekFrom::Start(end))?;
    let summary = DirectorySummary {
        bytes: end,
        windows,
        positions,
        with_code,
        aliases: alias_inverse.len() as u64,
        dead,
        passes: groups as u32,
    };
    Ok((summary, file))
}

/// Of a short line's `owners`, the one held in window 0 by its nearest neighbour line —
/// −1, +1, −2, +2 in its book — as the server chose it; the first when none is.
fn nearest_owner(
    keys: &KeyFile,
    bases: &[u32],
    ordinal: u32,
    owners: &[(u64, u64, u32)],
) -> (u64, u32) {
    let book = bases.partition_point(|&base| base <= ordinal) - 1;
    let block = keys.block(book);
    let Some(line) = line_of(&block, (ordinal - bases[book]) as usize) else {
        return (owners[0].1, owners[0].2);
    };
    let line = line as i64;
    for d in [-1i64, 1, -2, 2] {
        let near = line + d;
        if near < 0 || near as usize >= block.lines() {
            continue;
        }
        if let Some(first) = block.first_key(near as usize) {
            if let Some(&(_, owner, position)) = owners.iter().find(|r| r.1 == first) {
                return (owner, position);
            }
        }
    }
    (owners[0].1, owners[0].2)
}

enum Data {
    Mapped(Mmap),
    /// The directory's bytes in whole words (aligned for the views), and its length: the
    /// words round it up.
    Owned(Vec<u64>, usize),
}

impl Data {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(map) => map,
            // SAFETY: a `u64` buffer viewed as its bytes.
            Self::Owned(words, len) => unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), (*len).min(words.len() * 8))
            },
        }
    }
}

/// A key directory, open: lookups by key, by window and by position.
pub struct KeyDirectory {
    data: Data,
    /// The file, when the directory is one: what a scan reads instead of the mapping.
    path: Option<PathBuf>,
    /// When that file was written: another's by its name was built since.
    written: Option<SystemTime>,
    keys: Arc<KeyFile>,
    bases: Vec<u32>,
    windows: usize,
    positions: usize,
    aliases: usize,
    /// Section offsets: buckets, entries, codes, dead, alias owners, alias ordinals.
    at: [usize; 6],
    /// The first windows of one chunk of positions: its first position, and theirs.
    ordinals: Mutex<(u32, Vec<u32>)>,
    /// Recent filters, least recently used first.
    admitted: Mutex<Vec<(Vec<u32>, Arc<Admitted>)>>,
    admitted_budget: usize,
    /// Whether a lookup met a value no directory holds.
    damaged: AtomicBool,
}

impl std::fmt::Debug for KeyDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyDirectory")
            .field("windows", &self.windows)
            .field("positions", &self.positions)
            .field("aliases", &self.aliases)
            .finish_non_exhaustive()
    }
}

/// What a cached filter may hold: its books, each position's code and role, and at most
/// one run and one list per position, which a search derives into it.
fn weight(books: &[u32], admitted: &Admitted) -> usize {
    4 * books.len()
        + admitted.positions().len()
            * (4 + 1 + std::mem::size_of::<(Run, u32)>() + std::mem::size_of::<(u32, u32)>())
}

fn word(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

impl KeyDirectory {
    /// The directory at `path`, when it is the one of `keys`, `extras` and `sources`.
    pub fn open(
        path: &Path,
        keys: Arc<KeyFile>,
        extras: &Extras,
        sources: &[Source<'_>],
    ) -> Result<Self, Error> {
        Self::open_bound(path, keys, &extras.sha256(), sources)
    }

    fn open_bound(
        path: &Path,
        keys: Arc<KeyFile>,
        extras_sha256: &[u8; 32],
        sources: &[Source<'_>],
    ) -> Result<Self, Error> {
        let file = File::open(path)?;
        // SAFETY: a directory is written once, under a temporary name, and renamed.
        let map = unsafe { Mmap::map(&file)? };
        let written = file.metadata()?.modified().ok();
        let mut directory = Self::from_data(Data::Mapped(map), keys, extras_sha256, sources)?;
        directory.path = Some(path.to_path_buf());
        directory.written = written;
        Ok(directory)
    }

    /// The directory at `path` if it is the one of these inputs, else one built there; in
    /// memory when it cannot be written.
    pub fn open_or_build(
        path: &Path,
        keys: Arc<KeyFile>,
        extras: &Extras,
        sources: &[Source<'_>],
    ) -> Result<Self, Error> {
        let read = || Ok(Cow::Borrowed(extras));
        Self::open_or_build_with(path, keys, &extras.sha256(), read, sources)
    }

    /// [`Self::open_or_build`] over the extras whose SHA-256 is `extras_sha256`, which `extras`
    /// reads: only a build needs them whole.
    pub(crate) fn open_or_build_with<'e>(
        path: &Path,
        keys: Arc<KeyFile>,
        extras_sha256: &[u8; 32],
        extras: impl FnOnce() -> Result<Cow<'e, Extras>, Error>,
        sources: &[Source<'_>],
    ) -> Result<Self, Error> {
        remove_partials(path);
        if let Ok(directory) = Self::open_bound(path, Arc::clone(&keys), extras_sha256, sources) {
            return Ok(directory);
        }
        let extras = extras()?;
        let extras = extras.as_ref();
        let built = build(&keys, extras, sources, path, DEFAULT_BUDGET);
        // Another app's build of the same directory may have landed first, or be the one
        // this build could not replace.
        if let Ok(directory) = Self::open_bound(path, Arc::clone(&keys), extras_sha256, sources) {
            return Ok(directory);
        }
        match built {
            Ok(_) => Self::open_bound(path, keys, extras_sha256, sources),
            Err(error) => {
                log::warn!("{}: built in memory ({error})", path.display());
                // In memory, not in a scratch file: the host chooses every folder the
                // engine writes to, and the one it chose for this directory refused it.
                let (summary, written) = write_to(
                    &keys,
                    extras,
                    sources,
                    std::io::Cursor::new(Vec::new()),
                    DEFAULT_BUDGET,
                )?;
                // A gap the writer seeked over at the end reads as zeros, as in the file.
                let mut bytes = written.into_inner();
                bytes.resize(summary.bytes as usize, 0);
                let mut words = vec![0u64; bytes.len().div_ceil(8)];
                for (word, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
                    let mut eight = [0u8; 8];
                    eight[..chunk.len()].copy_from_slice(chunk);
                    *word = u64::from_le_bytes(eight);
                }
                let len = bytes.len();
                drop(bytes);
                Self::from_data(Data::Owned(words, len), keys, extras_sha256, sources)
            }
        }
    }

    fn from_data(
        data: Data,
        keys: Arc<KeyFile>,
        extras_sha256: &[u8; 32],
        sources: &[Source<'_>],
    ) -> Result<Self, Error> {
        let b = data.bytes();
        check_header(b)?;
        if b[24..56] != binding(&keys, extras_sha256, sources) {
            return Err(bad("a key directory of other inputs"));
        }
        let (windows, positions, aliases) = (
            word(b, 56) as usize,
            word(b, 64) as usize,
            word(b, 72) as usize,
        );
        let at: Vec<usize> = (0..7).map(|k| word(b, 88 + 8 * k) as usize).collect();
        let fits = at[0] == HEADER
            && at[1] >= at[0] + 4 * ((1 << BUCKET_BITS) + 1)
            && at[2] == at[1] + 8 * windows
            && at[3] >= at[2] + 4 * windows
            && at[4] == at[3] + 8 * positions.div_ceil(64)
            && at[5] == at[4] + 8 * aliases
            && at[6] == at[5] + 4 * aliases
            && at[6] == b.len()
            && at.iter().take(5).all(|offset| offset % 8 == 0)
            && windows as u64 == keys.windows();
        if !fits {
            return Err(bad(
                "the key directory's sections are not where its header says",
            ));
        }
        let bases = window_bases(&keys);
        let directory = Self {
            data,
            path: None,
            written: None,
            keys,
            bases,
            windows,
            positions,
            aliases,
            at: at[..6].try_into().expect("6 offsets"),
            ordinals: Mutex::new((0, Vec::new())),
            admitted: Mutex::default(),
            admitted_budget: ADMITTED_BUDGET,
            damaged: AtomicBool::new(false),
        };
        if directory.buckets()[1 << BUCKET_BITS] as usize != windows {
            return Err(bad("the key directory's buckets do not count its entries"));
        }
        Ok(directory)
    }

    /// A lookup met `what`, which no directory holds: this one is damaged. It answers with
    /// what it can still read, and its file is set aside, so the next open builds it again.
    fn found_damaged(&self, what: &str) {
        if self.damaged.swap(true, Ordering::Relaxed) {
            return;
        }
        match &self.path {
            Some(path) => {
                log::error!(
                    "{} is damaged ({what}); it is built again at the next open",
                    path.display()
                );
                set_aside(path);
            }
            None => log::error!("a key directory in memory is damaged ({what})"),
        }
    }

    /// What ties this directory to its key file, extras and indexes.
    pub(crate) fn binding(&self) -> [u8; 32] {
        self.data.bytes()[24..56].try_into().expect("32 bytes")
    }

    /// Whether it was built in memory, its file refused.
    pub(crate) fn in_memory(&self) -> bool {
        self.path.is_none()
    }

    /// Whether this is still the directory of the inputs `binding` names: undamaged, and its
    /// file the one opened, not taken away or built again since.
    pub(crate) fn is_current(&self, binding: &[u8; 32]) -> bool {
        self.binding() == *binding
            && !self.is_damaged()
            && self
                .path
                .as_ref()
                .is_none_or(|path| match std::fs::metadata(path) {
                    Ok(file) => file.modified().ok() == self.written,
                    Err(error) => error.kind() != std::io::ErrorKind::NotFound,
                })
    }

    /// Whether a lookup found this directory damaged.
    pub fn is_damaged(&self) -> bool {
        self.damaged.load(Ordering::Relaxed)
    }

    /// Whether window `ordinal` is one of the key file's.
    fn is_window(&self, ordinal: u32) -> bool {
        let held = (ordinal as usize) < self.windows;
        if !held {
            self.found_damaged("a window past the last");
        }
        held
    }

    /// Whether `position` is one of the generation's.
    fn is_position(&self, position: u32) -> bool {
        let held = (position as usize) < self.positions;
        if !held {
            self.found_damaged("a code past the last");
        }
        held
    }

    fn slice<T>(&self, section: usize, len: usize) -> &[T] {
        let b = self.data.bytes();
        // SAFETY: checked at open: in bounds, 8-aligned for 8-byte sections and 4-aligned for
        // the rest; every bit pattern is an integer; the target is little-endian.
        unsafe { std::slice::from_raw_parts(b.as_ptr().add(self.at[section]).cast::<T>(), len) }
    }

    fn buckets(&self) -> &[u32] {
        self.slice(0, (1 << BUCKET_BITS) + 1)
    }

    fn entries(&self) -> &[u64] {
        self.slice(1, self.windows)
    }

    /// Each window's code: a position, [`ALIAS`] set for a borrowed one, or [`NONE`].
    pub fn codes(&self) -> &[u32] {
        self.slice(2, self.windows)
    }

    fn dead_bits(&self) -> &[u64] {
        self.slice(3, self.positions.div_ceil(64))
    }

    fn alias_owners(&self) -> &[u64] {
        self.slice(4, self.aliases)
    }

    fn alias_ordinals(&self) -> &[u32] {
        self.slice(5, self.aliases)
    }

    pub fn key_file(&self) -> &Arc<KeyFile> {
        &self.keys
    }

    /// The table index of the book window `ordinal` is in, and its index in the book.
    pub fn book_of(&self, ordinal: u32) -> (usize, usize) {
        let book = self.bases.partition_point(|&base| base <= ordinal) - 1;
        (book, (ordinal - self.bases[book]) as usize)
    }

    /// Book `book`'s first window ordinal.
    pub fn base(&self, book: usize) -> u32 {
        self.bases[book]
    }

    /// `(book, line, window)` of window `ordinal`; `None` for one the key file does not hold,
    /// or whose book's block is damaged.
    pub fn place(&self, ordinal: u32) -> Option<(usize, u32, u8)> {
        if !self.is_window(ordinal) {
            return None;
        }
        let (book, at) = self.book_of(ordinal);
        let block = self.keys.block(book);
        Some((book, line_of(&block, at)? as u32, block.ordinals[at]))
    }

    /// The windows that hold `key`, by ordinal, ascending.
    pub fn windows_of(&self, key: u64) -> impl Iterator<Item = u32> + '_ {
        let bucket = (key >> (64 - BUCKET_BITS)) as usize;
        let buckets = self.buckets();
        let entries = self
            .entries()
            .get(buckets[bucket] as usize..buckets[bucket + 1] as usize)
            .unwrap_or_else(|| {
                self.found_damaged("a bucket out of place");
                &[]
            });
        let fp = u64::from((key >> 12) as u32);
        let start = entries.partition_point(|&entry| entry >> 32 < fp);
        entries[start..]
            .iter()
            .take_while(move |&&entry| entry >> 32 == fp)
            .map(|&entry| entry as u32)
            .filter(move |&ordinal| {
                if !self.is_window(ordinal) {
                    return false;
                }
                let (book, at) = self.book_of(ordinal);
                self.keys.block(book).keys.get(at) == Some(&key)
            })
    }

    /// The short lines' windows that borrow `owner`'s code, by ordinal, ascending.
    pub fn aliases_of(&self, owner: u64) -> &[u32] {
        let owners = self.alias_owners();
        let start = owners.partition_point(|&o| o < owner);
        let end = start + owners[start..].partition_point(|&o| o == owner);
        &self.alias_ordinals()[start..end]
    }

    /// The code line `line` of book table index `book` uses: its first window's that has
    /// one, as a position of the generation.
    pub fn line_code(&self, book: usize, line: usize) -> Option<u32> {
        let block = self.keys.block(book);
        if line >= block.lines() {
            return None;
        }
        let base = self.bases[book] as usize;
        block
            .windows(line)
            .map(|at| self.codes()[base + at])
            .find(|&code| code != NONE)
            .map(|code| code & !ALIAS)
            .filter(|&position| self.is_position(position))
    }

    /// The first window of each position from `start` on, [`ORDINAL_CHUNK`] of them: one
    /// pass over the codes, read from the file rather than the mapping, so a compaction or a
    /// retrain asking for every position holds one chunk at a time.
    fn first_windows(&self, start: u32) -> Vec<u32> {
        let end = (start as usize + ORDINAL_CHUNK as usize).min(self.positions) as u32;
        let mut first = vec![NONE; (end - start) as usize];
        let take = |first: &mut [u32], ordinal: u32, code: u32| {
            if code != NONE {
                let position = code & !ALIAS;
                if (start..end).contains(&position) {
                    let slot = &mut first[(position - start) as usize];
                    if *slot == NONE {
                        *slot = ordinal;
                    }
                }
            }
        };
        let read = self.path.as_ref().and_then(|path| {
            let mut file = File::open(path).ok()?;
            file.seek(SeekFrom::Start(self.at[2] as u64)).ok()?;
            let mut buffer = vec![0u8; 4 << 16];
            let mut ordinal = 0u32;
            while (ordinal as usize) < self.windows {
                let n = (self.windows - ordinal as usize).min(buffer.len() / 4);
                file.read_exact(&mut buffer[..4 * n]).ok()?;
                for chunk in buffer[..4 * n].as_chunks::<4>().0 {
                    let code = u32::from_le_bytes(*chunk);
                    take(&mut first, ordinal, code);
                    ordinal += 1;
                }
            }
            Some(())
        });
        if read.is_none() {
            first.fill(NONE);
            for (ordinal, &code) in self.codes().iter().enumerate() {
                take(&mut first, ordinal as u32, code);
            }
        }
        first
    }

    /// The table indices of the books `books` names, sorted.
    pub fn books_of(&self, books: &BookSet) -> Vec<u32> {
        let mut out: Vec<u32> = books
            .0
            .iter()
            .filter_map(|key| book_id(key))
            .filter_map(|id| self.keys.find(id))
            .map(|index| index as u32)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn admitted_of(&self, books: Vec<u32>) -> Arc<Admitted> {
        {
            let mut cache = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(at) = cache.iter().position(|(b, _)| *b == books) {
                cache[at..].rotate_left(1);
                return Arc::clone(&cache[cache.len() - 1].1);
            }
        }
        let codes = self.codes();
        let windows: usize = books
            .iter()
            .map(|&book| self.keys.books()[book as usize].windows as usize)
            .sum();
        let each = |f: &mut dyn FnMut(u32, u8)| {
            for &book in &books {
                let block = self.keys.block(book as usize);
                let base = self.bases[book as usize] as usize;
                for (at, &window) in block.ordinals.iter().enumerate() {
                    let code = codes[base + at];
                    if code != NONE && self.is_position(code & !ALIAS) {
                        let role = if code & ALIAS != 0 {
                            ALIAS_WINDOW
                        } else {
                            window
                        };
                        f(code & !ALIAS, role);
                    }
                }
            }
        };
        // Many books: a role per position, gathered in position order; few: their codes,
        // sorted.
        let admitted = if windows > self.positions / 32 {
            let mut held = vec![0u64; self.positions.div_ceil(64)];
            let mut roles = vec![0u8; self.positions];
            each(&mut |position, role| {
                let (word, bit) = (position as usize / 64, 1u64 << (position % 64));
                let at = &mut roles[position as usize];
                if held[word] & bit == 0 || role < *at {
                    *at = role;
                }
                held[word] |= bit;
            });
            let mut positions = Vec::new();
            let mut kept = Vec::new();
            for (word, &bits) in held.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let position = word * 64 + bits.trailing_zeros() as usize;
                    positions.push(position as u32);
                    kept.push(roles[position]);
                    bits &= bits - 1;
                }
            }
            Admitted::from_sorted(positions, kept)
        } else {
            let mut pairs = Vec::with_capacity(windows);
            each(&mut |position, role| pairs.push((position, role)));
            Admitted::new(pairs)
        };
        let admitted = Arc::new(admitted);
        let mut cache = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
        cache.retain(|(b, _)| *b != books);
        cache.push((books, Arc::clone(&admitted)));
        let mut held: usize = cache.iter().map(|(b, a)| weight(b, a)).sum();
        while cache.len() > ADMITTED_CACHE || cache.len() > 1 && held > self.admitted_budget {
            let (b, a) = cache.remove(0);
            held -= weight(&b, &a);
        }
        admitted
    }
}

impl KeyCatalog for KeyDirectory {
    fn role(&self, key: u64) -> Option<u8> {
        let mut role: Option<u8> = None;
        for ordinal in self.windows_of(key) {
            let (book, at) = self.book_of(ordinal);
            let window = self.keys.block(book).ordinals[at];
            role = Some(role.map_or(window, |r| r.min(window)));
            if window == 0 {
                return role;
            }
        }
        role.or_else(|| (!self.aliases_of(key).is_empty()).then_some(ALIAS_WINDOW))
    }

    fn admit(&self, books: &BookSet) -> Arc<Admitted> {
        self.admitted_of(self.books_of(books))
    }

    fn is_live(&self, position: u32) -> bool {
        let position = position as usize;
        position < self.positions && self.dead_bits()[position / 64] & (1 << (position % 64)) == 0
    }

    fn dead(&self) -> u64 {
        self.dead_bits()
            .iter()
            .map(|word| u64::from(word.count_ones()))
            .sum()
    }

    fn ordinal(&self, position: u32) -> Option<u32> {
        if position as usize >= self.positions {
            return None;
        }
        let mut chunk = self.ordinals.lock().unwrap_or_else(PoisonError::into_inner);
        let start = position / ORDINAL_CHUNK * ORDINAL_CHUNK;
        if chunk.1.is_empty() || chunk.0 != start {
            *chunk = (start, self.first_windows(start));
        }
        Some(chunk.1[(position - start) as usize]).filter(|&o| o != NONE)
    }

    fn windows(&self) -> u64 {
        self.windows as u64
    }

    fn key_file_sha256(&self) -> [u8; 32] {
        self.keys.sha256()
    }

    fn books(&self) -> u32 {
        self.keys.books().len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KeyFileWriter;
    use otzaria_semantic_search::semantic::ivf::fixture::Quantizer;

    /// Books 1..=6, book `b` of `100 * b` one-window lines, and the directory over them.
    fn fixture(dir: &Path) -> KeyDirectory {
        let path = dir.join("keys.olk");
        let mut writer = KeyFileWriter::create(&path, 1).unwrap();
        let mut ids = Vec::new();
        for book in 1..=6u64 {
            let keys: Vec<u64> = (0..100 * book).map(|i| book << 32 | i).collect();
            let n = keys.len();
            writer
                .add_book(book as i64, 1, &vec![1; n], &keys, &vec![0; n])
                .unwrap();
            ids.extend(keys);
        }
        writer.finish().unwrap();
        let items: Vec<(i64, Vec<f32>)> = ids
            .iter()
            .map(|&id| {
                let x = (id % 89) as f32 / 89.0;
                (id as i64, vec![x, 1.0 - x])
            })
            .collect();
        let vectors: Vec<Vec<f32>> = items.iter().map(|(_, v)| v.clone()).collect();
        let index = dir.join("base.ivf.faiss");
        Quantizer::fit(&vectors, 4).write(&items, &index).unwrap();
        let layout = IvfLayout::open(&index).unwrap();
        let id = format!("{:032x}", 1);
        let sources = [Source {
            id: &id,
            layout: &layout,
        }];
        let keys = Arc::new(KeyFile::open(&path).unwrap());
        let extras = Extras::new(1, Vec::new(), Vec::new());
        KeyDirectory::open_or_build(&dir.join("keys.okd"), keys, &extras, &sources).unwrap()
    }

    /// Two apps opening one new generation build its directory at once: each through a
    /// file of its own, to the same bytes, and nothing is left beside it.
    #[test]
    fn builds_of_one_directory_at_once_do_not_meet() {
        let dir = std::env::temp_dir().join(format!("line-keys-builds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        drop(fixture(&dir));
        let keys = Arc::new(KeyFile::open(&dir.join("keys.olk")).unwrap());
        let layout = IvfLayout::open(&dir.join("base.ivf.faiss")).unwrap();
        let extras = Extras::new(1, Vec::new(), Vec::new());
        let id = format!("{:032x}", 1);
        let sources = [Source {
            id: &id,
            layout: &layout,
        }];
        let out = dir.join("gen").join("keys.okd");
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::thread::scope(|scope| {
            let builds: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        KeyDirectory::open_or_build(&out, Arc::clone(&keys), &extras, &sources)
                    })
                })
                .collect();
            for built in builds {
                assert!(built.join().unwrap().unwrap().path.is_some(), "mapped");
            }
        });
        assert_eq!(
            std::fs::read(&out).unwrap(),
            std::fs::read(dir.join("keys.okd")).unwrap()
        );
        let left: Vec<_> = std::fs::read_dir(out.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name())
            .collect();
        assert_eq!(left, ["keys.okd"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn books(ids: &[u32]) -> BookSet {
        ids.iter().map(|id| format!("id:{id}")).collect()
    }

    fn cached(d: &KeyDirectory) -> Vec<Vec<u32>> {
        d.admitted
            .lock()
            .unwrap()
            .iter()
            .map(|(b, _)| b.clone())
            .collect()
    }

    #[test]
    fn the_filter_cache_keeps_to_its_budget_and_its_answers_stay_the_same() {
        let dir = std::env::temp_dir().join(format!("line-keys-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut d = fixture(&dir);
        let filters: Vec<BookSet> = (1..=6).map(|b| books(&[b])).collect();
        let fresh: Vec<(Vec<u32>, Vec<u8>)> = filters
            .iter()
            .map(|f| {
                let a = d.admit(f);
                (a.positions().to_vec(), a.roles().to_vec())
            })
            .collect();
        assert_eq!(cached(&d).len(), 6);

        // Room for books 1 and 2, not for 3 and 6.
        let weights: Vec<usize> = (0..6)
            .map(|b| weight(&[b], &d.admit(&filters[b as usize])))
            .collect();
        d.admitted_budget = weights[0] + weights[1];
        d.admitted.lock().unwrap().clear();
        d.admit(&filters[0]);
        d.admit(&filters[1]);
        assert_eq!(cached(&d), [vec![0], vec![1]]);
        d.admit(&filters[0]);
        assert_eq!(cached(&d), [vec![1], vec![0]], "a hit is the most recent");
        d.admit(&filters[5]);
        assert_eq!(cached(&d), [vec![5]], "the newest stays, whatever its size");
        d.admit(&filters[2]);
        assert_eq!(cached(&d), [vec![2]], "book 3 and book 6 exceed the budget");

        for (b, (positions, roles)) in fresh.iter().enumerate().rev() {
            let a = d.admit(&filters[b]);
            assert_eq!((a.positions(), a.roles()), (&positions[..], &roles[..]));
            let held: usize = d
                .admitted
                .lock()
                .unwrap()
                .iter()
                .map(|(b, a)| weight(b, a))
                .sum();
            assert!(held <= d.admitted_budget.max(weights[b]));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The fixture's directory at `<dir>/keys.okd` again, over the same files.
    fn reopened(dir: &Path) -> KeyDirectory {
        let keys = Arc::new(KeyFile::open(&dir.join("keys.olk")).unwrap());
        let layout = IvfLayout::open(&dir.join("base.ivf.faiss")).unwrap();
        let id = format!("{:032x}", 1);
        let sources = [Source {
            id: &id,
            layout: &layout,
        }];
        let extras = Extras::new(1, Vec::new(), Vec::new());
        KeyDirectory::open_or_build(&dir.join("keys.okd"), keys, &extras, &sources).unwrap()
    }

    /// Damage the open does not see — it checks the header — costs the lookups that meet it
    /// their answer, not the process, and the file is built again at the next open.
    #[test]
    fn a_damaged_directory_answers_without_a_panic_and_is_built_again() {
        let dir = std::env::temp_dir().join(format!("line-keys-damaged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let key = 3u64 << 32 | 7;
        let sound = fixture(&dir);
        let windows: Vec<u32> = sound.windows_of(key).collect();
        assert_eq!(windows.len(), 1);
        assert!(!sound.is_damaged());
        let entry = sound
            .entries()
            .iter()
            .position(|&e| e as u32 == windows[0])
            .unwrap();
        let [buckets_at, entries_at, codes_at, ..] = sound.at;
        drop(sound);
        let okd = dir.join("keys.okd");
        let whole = std::fs::read(&okd).unwrap();
        let bucket = (key >> (64 - BUCKET_BITS)) as usize;
        let past = 0x7FFF_FFF0u32.to_le_bytes();
        for (what, at) in [
            ("an entry's window", entries_at + 8 * entry),
            ("a bucket", buckets_at + 4 * (bucket + 1)),
            ("a code", codes_at + 4 * windows[0] as usize),
        ] {
            let mut bytes = whole.clone();
            bytes[at..at + 4].copy_from_slice(&past);
            std::fs::write(&okd, &bytes).unwrap();
            let damaged = reopened(&dir);
            assert!(!damaged.is_damaged(), "{what}: the open sees nothing");
            let _ = damaged.windows_of(key).count();
            let _ = damaged.role(key);
            let _ = damaged.admit(&books(&[1, 2, 3, 4, 5, 6]));
            let _ = damaged.admit(&books(&[3]));
            assert!(damaged.is_damaged(), "{what}");
            drop(damaged);
            let again = reopened(&dir);
            assert_eq!(again.windows_of(key).collect::<Vec<_>>(), windows, "{what}");
            drop(again);
            assert_eq!(std::fs::read(&okd).unwrap(), whole, "{what}");
        }
        assert!(reopened(&dir).place(u32::MAX - 1).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A build killed while it wrote leaves a file nobody holds the lock of: the next open
    /// removes it, and not one that is still being written.
    #[test]
    fn an_open_removes_what_a_killed_build_left() {
        let dir = std::env::temp_dir().join(format!("line-keys-partial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        drop(fixture(&dir));
        let killed = dir.join("keys.okd.1-0.partial");
        std::fs::write(&killed, b"half").unwrap();
        let (writing, held) = create_partial(&dir.join("keys.okd")).unwrap();
        drop(reopened(&dir));
        assert!(!killed.exists() && writing.exists());
        drop(held);
        drop(reopened(&dir));
        assert!(!writing.exists() && dir.join("keys.okd").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a scrub and an installer ask of the files without opening a set.
    #[test]
    fn a_directory_is_told_from_a_damaged_one_and_counts_its_dead_codes() {
        let dir = std::env::temp_dir().join(format!("line-keys-scrub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        drop(fixture(&dir));
        let keys = KeyFile::open(&dir.join("keys.olk")).unwrap();
        let layout = IvfLayout::open(&dir.join("base.ivf.faiss")).unwrap();
        let id = format!("{:032x}", 1);
        let sources = [Source {
            id: &id,
            layout: &layout,
        }];
        let extras = Extras::new(1, Vec::new(), Vec::new());
        let okd = dir.join("keys.okd");
        let same = || is_built_from(&okd, &keys, &extras, &sources).unwrap();
        assert!(same());
        let whole = std::fs::read(&okd).unwrap();
        for at in [HEADER + 5, whole.len() / 2, whole.len() - 9] {
            let mut bytes = whole.clone();
            bytes[at] ^= 0x10;
            std::fs::write(&okd, &bytes).unwrap();
            assert!(!same(), "byte {at}");
        }
        std::fs::write(&okd, &whole[..whole.len() - 8]).unwrap();
        assert!(!same(), "cut short");
        std::fs::write(&okd, &whole).unwrap();

        // Every code is a line's; then the key file of book 6 alone.
        assert_eq!(dead_of(&okd, layout.ntotal()), Some(0));
        assert_eq!(dead_of(&okd, layout.ntotal() + 1), None);
        let fewer = dir.join("fewer.olk");
        let mut writer = KeyFileWriter::create(&fewer, 1).unwrap();
        let held: Vec<u64> = (0..600).map(|i| 6 << 32 | i).collect();
        writer.add_book(6, 1, &[1; 600], &held, &[0; 600]).unwrap();
        writer.finish().unwrap();
        let fewer = Arc::new(KeyFile::open(&fewer).unwrap());
        let directory = KeyDirectory::open_or_build(&okd, fewer, &extras, &sources).unwrap();
        let dead = layout.ntotal() - 600;
        assert_eq!(KeyCatalog::dead(&directory), dead);
        assert_eq!(dead_of(&okd, layout.ntotal()), Some(dead));
        drop(directory);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
