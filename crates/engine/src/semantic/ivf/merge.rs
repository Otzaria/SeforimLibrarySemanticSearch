//! An index made of other indexes' codes — a compaction's — without FAISS and without
//! training: when every source index is on one quantizer (the same code, centroids and
//! scalar ranges, as a delta built with `--base-index` is on its base's —
//! [`IvfLayout::same_quantizer`]), a code is the same in any of them, so each kept code is
//! copied from the list it was in, with its id (its text's key).
//!
//! The file is what FAISS writes for the index: the sources' bytes up to their inverted
//! lists with the vector count changed, then the lists (sizes `full`), each list's codes in
//! the order the caller gives them.
//!
//! A retrain ([`write_relisted`]) is the same copy into other lists: non-residual codes
//! are of each vector itself, so a code moved to a new centroid's list is still the code a
//! build on that centroid writes.
//!
//! The copy is an external distribution sort in the output file itself, in a fixed amount
//! of memory (`budget`): every list's size is counted first, so each list's bytes have a
//! known place. Consecutive lists are grouped into ranges that fit the budget. Pass 1 reads
//! the sources in file order and appends each `(order, list, id, code)` record to its range's
//! buffer, flushed when full into the next free bytes of the range's own region — exactly the
//! size of its records. Pass 2 reads each region back, orders its records by list and order,
//! and writes it in FAISS's layout in place. Nothing is mapped: all I/O is positioned reads
//! and writes in large blocks, the written pages flushed and dropped as it goes.

use super::fileio::{self, Pacer, ReadBehind, Scratch};
use super::layout::IvfLayout;
use crate::cancellation::CancellationToken;
use crate::errors::VectorStoreError;
use crate::semantic::segment_set::install::is_storage_full;
use crate::semantic::segment_set::space;
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Memory a merge or relist holds for its records at once, by default.
pub const DEFAULT_BUDGET: usize = 64 << 20;

/// Entries of a source list read at once.
const CHUNK: usize = 4096;

/// Where a kept code goes: its list, and its order among the list's codes.
pub type Placement = Option<(u32, usize)>;

/// Write to `out` the index of the codes `place(source, position, list, id)` keeps, from
/// the sources' indexes, holding about `budget` bytes of records at once. A position is a
/// code's place in its source, counted over the lists in order. Returns how many vectors
/// it holds.
///
/// # Errors
///
/// [`VectorStoreError::OpenFailed`] when the sources are not on one quantizer, store a
/// direct map, or hold FAISS's empty id; [`VectorStoreError::StorageFull`] when the disk
/// fills up; [`VectorStoreError::CommitFailed`] when `out` cannot be written otherwise;
/// [`VectorStoreError::Cancelled`]. What was written of `out` stays, for the caller to remove.
pub fn write_merged_within(
    sources: &[&IvfLayout],
    place: impl Fn(usize, u32, usize, i64) -> Result<Placement, String> + Sync,
    out: &Path,
    budget: usize,
    cancel: &CancellationToken,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be merged: {reason}"),
    };
    let Some(first) = sources.first() else {
        return Err(refuse("there are none".to_string()));
    };
    let nlist = first.nlist();
    for source in &sources[1..] {
        if source.nlist() != nlist || !source.same_quantizer(first) {
            return Err(refuse(format!(
                "{} and {} are not on one quantizer",
                first.path().display(),
                source.path().display()
            )));
        }
    }
    let head = |total| {
        first
            .head_bytes(total)
            .ok_or_else(|| refuse(format!("{} stores a direct map", first.path().display())))
    };
    write_lists(sources, head, place, out, budget, cancel)
}

/// [`write_merged_within`] in the default budget.
pub fn write_merged(
    sources: &[&IvfLayout],
    place: impl Fn(usize, u32, usize, i64) -> Result<Placement, String> + Sync,
    out: &Path,
    cancel: &CancellationToken,
) -> Result<u64, VectorStoreError> {
    write_merged_within(sources, place, out, DEFAULT_BUDGET, cancel)
}

/// The index of the codes of `source` `place(position, list, id)` keeps, each copied
/// unchanged into the list it names, under `centroids` (`nlist × dim` little-endian `f32`s)
/// in place of the source's, holding about `budget` bytes of records at once. The source
/// must code non-residually. Returns how many vectors it holds.
///
/// # Errors
///
/// As [`write_merged_within`]'s, and [`VectorStoreError::OpenFailed`] for residual codes,
/// centroids of another size or a list past the last.
pub fn write_relisted(
    source: &IvfLayout,
    centroids: &[u8],
    place: impl Fn(u32, usize, i64) -> Result<Placement, String> + Sync,
    out: &Path,
    budget: usize,
    cancel: &CancellationToken,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the index cannot be relisted: {reason}"),
    };
    if !source.same_codes(source) {
        return Err(refuse(format!(
            "{} does not code non-residually",
            source.path().display()
        )));
    }
    let nlist = source.nlist();
    let range = source.centroids_range();
    if centroids.len() != range.len() {
        return Err(refuse(format!(
            "{} bytes of centroids, and the index holds {}",
            centroids.len(),
            range.len()
        )));
    }
    let head = |total| {
        let mut head = source
            .head_bytes(total)
            .ok_or_else(|| refuse(format!("{} stores a direct map", source.path().display())))?;
        head[range.clone()].copy_from_slice(centroids);
        Ok(head)
    };
    write_lists(
        &[source],
        head,
        |_, position, own, id| match place(position, own, id)? {
            Some((_, list)) if list >= nlist => Err(format!(
                "position {position}'s list {list} is past the last, {nlist}"
            )),
            placed => Ok(placed),
        },
        out,
        budget,
        cancel,
    )
    .map_err(|error| match error {
        VectorStoreError::OpenFailed { reason } => refuse(reason),
        other => other,
    })
}

#[cfg(test)]
thread_local! {
    /// Set: the next file this thread sizes meets a full disk.
    pub(crate) static DISK_FULL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Give `file` its size.
fn reserve(file: &File, len: u64) -> std::io::Result<()> {
    #[cfg(test)]
    if DISK_FULL.with(|full| full.replace(false)) {
        return Err(std::io::ErrorKind::StorageFull.into());
    }
    file.set_len(len)
}

/// Consecutive lists whose records are sorted in memory together, and their bytes' place.
struct Range {
    lists: std::ops::Range<usize>,
    start: u64,
    end: u64,
}

/// The file: `head(total)`, then every source code `place(source, position, list, id)`
/// keeps — as `(order, list)` — in its list, each list by order.
fn write_lists(
    sources: &[&IvfLayout],
    head: impl FnOnce(u64) -> Result<Vec<u8>, VectorStoreError>,
    place: impl Fn(usize, u32, usize, i64) -> Result<Placement, String> + Sync,
    out: &Path,
    budget: usize,
    cancel: &CancellationToken,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be merged: {reason}"),
    };
    let needed = std::cell::Cell::new(0u64);
    let failed = |error: std::io::Error| {
        if is_storage_full(&error) {
            VectorStoreError::StorageFull {
                needed: needed.get(),
                available: out.parent().and_then(space::available).unwrap_or(0),
            }
        } else {
            VectorStoreError::CommitFailed {
                reason: format!("{}: {error}", out.display()),
            }
        }
    };
    let first = sources[0];
    let nlist = first.nlist();
    let size = first.code_size();
    let record = size + 16;
    let files: Vec<File> = sources
        .iter()
        .map(|source| {
            File::open(source.path())
                .map_err(|error| refuse(format!("{}: {error}", source.path().display())))
        })
        .collect::<Result<_, _>>()?;

    // Pass 0: the ids, checked, and every list's size.
    let mut counts = vec![0u64; nlist];
    let mut ids = vec![0u8; CHUNK * 8];
    let mut total = 0u64;
    for (seg, source) in sources.iter().enumerate() {
        let what = |reason: String| refuse(format!("{}: {reason}", source.path().display()));
        if source.ntotal() > u64::from(u32::MAX) {
            return Err(what(format!("{} vectors", source.ntotal())));
        }
        let mut position = 0u32;
        for list in 0..nlist {
            let at = source.ids_range(list).start as u64;
            let len = source.list_len(list);
            for chunk in (0..len).step_by(CHUNK) {
                cancel.check_scan_cancelled()?;
                let n = CHUNK.min(len - chunk);
                let bytes = &mut ids[..n * 8];
                fileio::read_exact_at(&files[seg], bytes, at + chunk as u64 * 8)
                    .map_err(|error| what(error.to_string()))?;
                for id in bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| i64::from_le_bytes(*b))
                {
                    if id == -1 {
                        return Err(what(format!("list {list} holds FAISS's empty id")));
                    }
                    if let Some((_, to)) = place(seg, position, list, id).map_err(refuse)? {
                        if to >= nlist {
                            return Err(refuse(format!("a code is placed in list {to}")));
                        }
                        counts[to] += 1;
                        total += 1;
                    }
                    position += 1;
                }
            }
        }
        fileio::drop_cached(&files[seg], 0, 0);
    }

    // The layout, and the ranges sorted together.
    let mut prefix = head(total)?;
    prefix.extend_from_slice(b"ilar");
    prefix.extend_from_slice(&(nlist as u64).to_le_bytes());
    prefix.extend_from_slice(&(size as u64).to_le_bytes());
    prefix.extend_from_slice(b"full");
    prefix.extend_from_slice(&(nlist as u64).to_le_bytes());
    for count in &counts {
        prefix.extend_from_slice(&count.to_le_bytes());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(2);
    // Pass 2 holds a range twice, and a sort key per record.
    let per_range = (budget / workers / (2 * record + 16)).max(1) as u64;
    let mut ranges: Vec<Range> = Vec::new();
    let mut range_of = vec![0u32; nlist];
    let mut at = prefix.len() as u64;
    for (list, &count) in counts.iter().enumerate() {
        match ranges.last_mut() {
            Some(range) if (range.end - range.start) / record as u64 + count <= per_range => {
                range.lists.end = list + 1;
                range.end += count * record as u64;
            }
            _ => ranges.push(Range {
                lists: list..list + 1,
                start: at,
                end: at + count * record as u64,
            }),
        }
        range_of[list] = ranges.len() as u32 - 1;
        at += count * record as u64;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(out)
        .map_err(failed)?;
    needed.set(at);
    reserve(&file, at).map_err(failed)?;
    fileio::write_all_at(&file, &prefix, 0).map_err(failed)?;
    let pacer = Pacer::new(&file);

    // Pass 1: every record into its range's region, each range's buffer a share of one
    // scratch area.
    let buffer = (budget / ranges.len().max(1) / record).max(1) * record;
    let mut arena = Scratch::new(buffer * ranges.len()).map_err(failed)?;
    let mut filled = vec![0usize; ranges.len()];
    let mut next: Vec<u64> = ranges.iter().map(|range| range.start).collect();
    let mut codes = vec![0u8; CHUNK * size];
    let mut flush = |arena: &[u8], r: usize, filled: &mut [usize]| {
        let bytes = &arena[r * buffer..r * buffer + filled[r]];
        fileio::write_all_at(&file, bytes, next[r])?;
        next[r] += bytes.len() as u64;
        pacer.wrote(bytes.len() as u64)?;
        filled[r] = 0;
        Ok::<_, std::io::Error>(())
    };
    for (seg, source) in sources.iter().enumerate() {
        let input = &files[seg];
        let mut behind = ReadBehind::new(input, 0);
        let mut position = 0u32;
        for list in 0..nlist {
            let len = source.list_len(list);
            let (codes_at, ids_at) = (
                source.codes_range(list).start as u64,
                source.ids_range(list).start as u64,
            );
            for chunk in (0..len).step_by(CHUNK) {
                cancel.check_scan_cancelled()?;
                let n = CHUNK.min(len - chunk);
                let read = |bytes: &mut [u8], at: u64| {
                    fileio::read_exact_at(input, bytes, at)
                        .map_err(|error| refuse(format!("{}: {error}", source.path().display())))
                };
                read(&mut codes[..n * size], codes_at + (chunk * size) as u64)?;
                read(&mut ids[..n * 8], ids_at + chunk as u64 * 8)?;
                for (code, id) in codes[..n * size]
                    .chunks_exact(size)
                    .zip(ids[..n * 8].as_chunks::<8>().0)
                {
                    let placed =
                        place(seg, position, list, i64::from_le_bytes(*id)).map_err(refuse)?;
                    position += 1;
                    let Some((order, to)) = placed else {
                        continue;
                    };
                    let r = range_of[to] as usize;
                    let at = r * buffer + filled[r];
                    arena[at..at + 4].copy_from_slice(&order.to_le_bytes());
                    arena[at + 4..at + 8].copy_from_slice(&(to as u32).to_le_bytes());
                    arena[at + 8..at + 16].copy_from_slice(id);
                    arena[at + 16..at + record].copy_from_slice(code);
                    filled[r] += record;
                    if filled[r] + record > buffer {
                        flush(&arena, r, &mut filled).map_err(failed)?;
                    }
                }
            }
            behind.read_to(source.ids_range(list).end as u64);
        }
        fileio::drop_cached(input, 0, 0);
    }
    for r in 0..ranges.len() {
        flush(&arena, r, &mut filled).map_err(failed)?;
    }
    drop(arena);
    if let Some(r) = (0..ranges.len()).find(|&r| next[r] != ranges[r].end) {
        return Err(refuse(format!("range {r}'s records do not fill its bytes")));
    }

    // Pass 2: each range ordered and written at its place in FAISS's layout, which is
    // smaller than its region: a record carries its order, list and id besides its code. A
    // range's place ends before the next range's region starts, but overlaps earlier ranges'
    // regions, so it is written only once every earlier range is read.
    let entry = size + 8;
    let mut places = Vec::with_capacity(ranges.len());
    let mut at = prefix.len() as u64;
    for range in &ranges {
        places.push(at);
        at += (range.end - range.start) / record as u64 * entry as u64;
    }
    let final_len = at;
    let largest = ranges
        .iter()
        .map(|range| (range.end - range.start) as usize)
        .max()
        .unwrap_or(0);
    let taken = AtomicUsize::new(0);
    let read: Vec<std::sync::atomic::AtomicBool> = ranges
        .iter()
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let fault: Mutex<Option<std::io::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut scratch = match Scratch::new(2 * largest) {
                    Ok(scratch) => scratch,
                    Err(error) => {
                        fault.lock().expect("unpoisoned").get_or_insert(error);
                        return;
                    }
                };
                let mut keys = Vec::new();
                loop {
                    let r = taken.fetch_add(1, Ordering::Relaxed);
                    if r >= ranges.len() || fault.lock().expect("unpoisoned").is_some() {
                        // A range nobody takes is never read; mark it so no writer waits.
                        if r < ranges.len() {
                            read[r].store(true, Ordering::Release);
                        }
                        return;
                    }
                    if cancel.is_cancelled() {
                        read[r].store(true, Ordering::Release);
                        fault
                            .lock()
                            .expect("unpoisoned")
                            .get_or_insert_with(|| std::io::Error::other("cancelled"));
                        return;
                    }
                    let range = &ranges[r];
                    let (held, sorted) = scratch.split_at_mut(largest);
                    let done = sort_range(
                        &file,
                        range,
                        record,
                        held,
                        sorted,
                        &mut keys,
                        || {
                            read[r].store(true, Ordering::Release);
                            while !read[..r].iter().all(|done| done.load(Ordering::Acquire)) {
                                if fault.lock().expect("unpoisoned").is_some() {
                                    return false;
                                }
                                std::thread::yield_now();
                            }
                            true
                        },
                        places[r],
                    )
                    .and_then(|bytes| pacer.wrote(bytes));
                    if let Err(error) = done {
                        read[r].store(true, Ordering::Release);
                        fault.lock().expect("unpoisoned").get_or_insert(error);
                        return;
                    }
                }
            });
        }
    });
    if let Some(error) = fault.into_inner().expect("unpoisoned") {
        cancel.check_scan_cancelled()?;
        return Err(failed(error));
    }
    file.set_len(final_len).map_err(failed)?;
    pacer.finish().map_err(failed)?;
    Ok(total)
}

/// Read `range`'s records, then — once `may_write` says so — write them at `place` as its
/// lists: each list's codes, then its ids, by order. The bytes written.
#[allow(clippy::too_many_arguments)]
fn sort_range(
    file: &File,
    range: &Range,
    record: usize,
    held: &mut [u8],
    sorted: &mut [u8],
    keys: &mut Vec<(u64, u32)>,
    may_write: impl FnOnce() -> bool,
    place: u64,
) -> std::io::Result<u64> {
    let len = (range.end - range.start) as usize;
    let size = record - 16;
    let out_len = len / record * (size + 8);
    if len == 0 {
        may_write();
        return Ok(0);
    }
    let (held, sorted) = (&mut held[..len], &mut sorted[..out_len]);
    fileio::read_exact_at(file, held, range.start)?;
    keys.clear();
    keys.extend(held.chunks_exact(record).enumerate().map(|(index, bytes)| {
        let order = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
        let list = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes"));
        ((u64::from(list) << 32) | u64::from(order), index as u32)
    }));
    keys.sort_unstable();
    let (mut start, mut at) = (0, 0);
    while start < keys.len() {
        let list = keys[start].0 >> 32;
        let end = start + keys[start..].partition_point(|key| key.0 >> 32 == list);
        for &(_, index) in &keys[start..end] {
            let from = index as usize * record + 16;
            sorted[at..at + size].copy_from_slice(&held[from..from + size]);
            at += size;
        }
        for &(_, index) in &keys[start..end] {
            let from = index as usize * record + 8;
            sorted[at..at + 8].copy_from_slice(&held[from..from + 8]);
            at += 8;
        }
        start = end;
    }
    if !may_write() {
        return Err(std::io::Error::other("an earlier range failed"));
    }
    fileio::write_all_at(file, sorted, place)?;
    Ok(out_len as u64)
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
