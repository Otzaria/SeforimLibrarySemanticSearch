//! Spike: the device's key -> line map, on the real library's windows.
//!
//! `build <records.bin> <dir>` writes every variant from `recipe-identity --out` records and
//! prints size and build time; `probe <variant> <dir>` opens one variant in a fresh process and
//! prints lookup latency (present and absent keys) and RSS.
//!
//! Variants (key = first 8 bytes of SHA-256 of the window's text; a key can name many lines):
//!   sqlite    table (key, book, line) WITHOUT ROWID, clustered on key, + per-book key blobs
//!   sorted16  mmapped array {key u64, book u32, line u32} sorted by key; binary search
//!   sorted12  mmapped array {key u64, global line u32} sorted by key + book start table
//!   bucket10  2^20-bucket offset table on the key's top 20 bits + {key low 48 bits, line u32}
//!   mphf      boomphf minimal perfect hash over distinct keys + u32 fingerprint + u32 value
//!             (a line, or an index into a list for keys several lines share)
//!   scan      per-book key lists only; a query scans all of them for its batch of keys

use std::collections::HashSet;
use std::time::Instant;

const BUCKET_BITS: u32 = 20;

type Lookup<'a> = Box<dyn Fn(u64, &mut Vec<(u32, u32)>) + 'a>;

fn rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / 1048576.0
    } else {
        ru.ru_maxrss as f64 / 1024.0
    }
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / 1048576.0
}

struct Rec {
    key: u64,
    book: u32,
    line: u32,
}

fn read_records(path: &str) -> Vec<Rec> {
    let raw = std::fs::read(path).unwrap();
    raw.as_chunks::<45>()
        .0
        .iter()
        .map(|r| Rec {
            key: u64::from_be_bytes(r[13..21].try_into().unwrap()),
            book: u32::from_le_bytes(r[0..4].try_into().unwrap()),
            line: u32::from_le_bytes(r[9..13].try_into().unwrap()),
        })
        .collect()
}

fn write(path: &std::path::Path, bytes: &[u8]) {
    std::fs::write(path, bytes).unwrap();
}

fn build(records: &str, dir: &str) {
    let dir = std::path::Path::new(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut recs = read_records(records);
    // One entry per (key, line): two windows of one line with one text are one entry.
    recs.sort_unstable_by_key(|r| (r.key, r.book, r.line));
    recs.dedup_by_key(|r| (r.key, r.book, r.line));
    // Book starts in id order, for global line numbers.
    let mut books: Vec<(u32, u32)> = Vec::new(); // (book id, line count)
    {
        let mut max_line: std::collections::BTreeMap<u32, u32> = Default::default();
        for r in &recs {
            let e = max_line.entry(r.book).or_default();
            *e = (*e).max(r.line + 1);
        }
        books.extend(max_line);
    }
    let mut starts = Vec::with_capacity(books.len());
    let mut acc = 0u32;
    for (id, n) in &books {
        starts.push((*id, acc));
        acc += n;
    }
    let global = |book: u32, line: u32| -> u32 {
        let i = starts.partition_point(|(id, _)| *id <= book) - 1;
        starts[i].1 + line
    };
    let mut table = Vec::with_capacity(starts.len() * 8);
    for (id, s) in &starts {
        table.extend_from_slice(&id.to_le_bytes());
        table.extend_from_slice(&s.to_le_bytes());
    }
    write(&dir.join("books.bin"), &table);
    let distinct = {
        let mut d = 0;
        for i in 0..recs.len() {
            if i == 0 || recs[i].key != recs[i - 1].key {
                d += 1;
            }
        }
        d
    };
    println!(
        "entries={} distinct_keys={distinct} books={}",
        recs.len(),
        books.len()
    );

    // sorted16
    let t = Instant::now();
    let mut buf = Vec::with_capacity(recs.len() * 16);
    for r in &recs {
        buf.extend_from_slice(&r.key.to_le_bytes());
        buf.extend_from_slice(&r.book.to_le_bytes());
        buf.extend_from_slice(&r.line.to_le_bytes());
    }
    write(&dir.join("sorted16.bin"), &buf);
    println!(
        "sorted16 bytes_mb={:.1} build_s={:.2} (plus the sort below)",
        mb(buf.len() as u64),
        t.elapsed().as_secs_f64()
    );

    // the sort itself, timed on a shuffled copy, since every variant but sqlite starts from it
    let mut copy: Vec<(u64, u32)> = recs
        .iter()
        .rev()
        .map(|r| (r.key ^ 0x9E37_79B9_7F4A_7C15, global(r.book, r.line)))
        .collect();
    let t = Instant::now();
    copy.sort_unstable();
    println!("sort_of_all_entries_s={:.2}", t.elapsed().as_secs_f64());
    drop(copy);

    // sorted12
    let t = Instant::now();
    let mut buf = Vec::with_capacity(recs.len() * 12);
    for r in &recs {
        buf.extend_from_slice(&r.key.to_le_bytes());
        buf.extend_from_slice(&global(r.book, r.line).to_le_bytes());
    }
    write(&dir.join("sorted12.bin"), &buf);
    println!(
        "sorted12 bytes_mb={:.1} build_s={:.2}",
        mb(buf.len() as u64 + table.len() as u64),
        t.elapsed().as_secs_f64()
    );

    // bucket10
    let t = Instant::now();
    let nb = 1usize << BUCKET_BITS;
    let mut offsets = vec![0u32; nb + 1];
    for r in &recs {
        offsets[(r.key >> (64 - BUCKET_BITS)) as usize + 1] += 1;
    }
    for i in 0..nb {
        offsets[i + 1] += offsets[i];
    }
    let mut buf = Vec::with_capacity((nb + 1) * 4 + recs.len() * 10);
    for o in &offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    for r in &recs {
        buf.extend_from_slice(&r.key.to_le_bytes()[..6]);
        buf.extend_from_slice(&global(r.book, r.line).to_le_bytes());
    }
    write(&dir.join("bucket10.bin"), &buf);
    println!(
        "bucket10 bytes_mb={:.1} build_s={:.2}",
        mb(buf.len() as u64 + table.len() as u64),
        t.elapsed().as_secs_f64()
    );

    // mphf
    let t = Instant::now();
    let mut keys: Vec<u64> = Vec::with_capacity(distinct);
    let mut groups: Vec<(usize, usize)> = Vec::with_capacity(distinct);
    let mut i = 0;
    while i < recs.len() {
        let mut j = i + 1;
        while j < recs.len() && recs[j].key == recs[i].key {
            j += 1;
        }
        keys.push(recs[i].key);
        groups.push((i, j));
        i = j;
    }
    let phf = boomphf::Mphf::new_parallel(1.7, &keys, None);
    let mut fp = vec![0u32; keys.len()];
    let mut val = vec![0u32; keys.len()];
    let mut shared: Vec<u32> = Vec::new(); // [count, line, line, ...]
    for (k, &(a, b)) in keys.iter().zip(&groups) {
        let h = phf.hash(k) as usize;
        fp[h] = *k as u32;
        val[h] = if b - a == 1 {
            global(recs[a].book, recs[a].line)
        } else {
            let at = shared.len() as u32;
            shared.push((b - a) as u32);
            for r in &recs[a..b] {
                shared.push(global(r.book, r.line));
            }
            0x8000_0000 | at
        };
    }
    let phf_bytes = bincode::serialize(&phf).unwrap();
    write(&dir.join("mphf.phf"), &phf_bytes);
    let mut arr = Vec::with_capacity(keys.len() * 8 + shared.len() * 4);
    for x in fp.iter().chain(&val).chain(&shared) {
        arr.extend_from_slice(&x.to_le_bytes());
    }
    write(&dir.join("mphf.arr"), &arr);
    let meta = format!("{} {}", keys.len(), shared.len());
    write(&dir.join("mphf.meta"), meta.as_bytes());
    println!(
        "mphf bytes_mb={:.1} (phf {:.1}, fingerprints {:.1}, values {:.1}, shared {:.1}) build_s={:.2}",
        mb(phf_bytes.len() as u64 + arr.len() as u64 + table.len() as u64),
        mb(phf_bytes.len() as u64),
        mb(fp.len() as u64 * 4),
        mb(val.len() as u64 * 4),
        mb(shared.len() as u64 * 4),
        t.elapsed().as_secs_f64()
    );

    // scan: per-book key lists, book-major
    let t = Instant::now();
    let mut by_book: Vec<(u32, u32, u64)> = recs.iter().map(|r| (r.book, r.line, r.key)).collect();
    by_book.sort_unstable();
    let mut buf = Vec::with_capacity(by_book.len() * 8);
    for (_, _, k) in &by_book {
        buf.extend_from_slice(&k.to_le_bytes());
    }
    write(&dir.join("scan.bin"), &buf);
    println!(
        "scan bytes_mb={:.1} build_s={:.2}",
        mb(buf.len() as u64 + table.len() as u64),
        t.elapsed().as_secs_f64()
    );

    // sqlite, clustered on key, plus per-book key blobs for delete-by-book
    let t = Instant::now();
    let path = dir.join("keymap.sqlite");
    let _ = std::fs::remove_file(&path);
    let mut c = rusqlite::Connection::open(&path).unwrap();
    c.execute_batch(
        "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-262144;
         CREATE TABLE key_line(key INTEGER NOT NULL, book INTEGER NOT NULL, line INTEGER NOT NULL,
                               PRIMARY KEY(key, book, line)) WITHOUT ROWID;
         CREATE TABLE book_keys(book INTEGER PRIMARY KEY, keys BLOB NOT NULL);",
    )
    .unwrap();
    let tx = c.transaction().unwrap();
    {
        let mut ins = tx
            .prepare("INSERT INTO key_line VALUES (?1, ?2, ?3)")
            .unwrap();
        for r in &recs {
            ins.execute(rusqlite::params![r.key as i64, r.book, r.line])
                .unwrap();
        }
        let mut bk = tx.prepare("INSERT INTO book_keys VALUES (?1, ?2)").unwrap();
        let mut i = 0;
        while i < by_book.len() {
            let mut j = i;
            let mut blob = Vec::new();
            while j < by_book.len() && by_book[j].0 == by_book[i].0 {
                blob.extend_from_slice(&by_book[j].2.to_le_bytes());
                j += 1;
            }
            bk.execute(rusqlite::params![by_book[i].0, blob]).unwrap();
            i = j;
        }
    }
    tx.commit().unwrap();
    drop(c);
    println!(
        "sqlite bytes_mb={:.1} build_s={:.2}",
        mb(std::fs::metadata(&path).unwrap().len()),
        t.elapsed().as_secs_f64()
    );

    // probes: 100k present keys (spread over the map), 100k random absent keys
    let mut probes = Vec::new();
    let step = keys.len() / 100_000;
    for i in 0..100_000 {
        probes.extend_from_slice(&keys[i * step].to_le_bytes());
    }
    let present: HashSet<u64> = keys.iter().copied().collect();
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut n = 0;
    while n < 100_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if !present.contains(&x) {
            probes.extend_from_slice(&x.to_le_bytes());
            n += 1;
        }
    }
    write(&dir.join("probes.bin"), &probes);
    println!("build_peak_rss_mb={:.0}", rss_mb());
}

fn probe(variant: &str, dir: &str) {
    let dir = std::path::Path::new(dir);
    let probes: Vec<u64> = std::fs::read(dir.join("probes.bin"))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    let (present, absent) = probes.split_at(100_000);
    let table: Vec<(u32, u32)> = std::fs::read(dir.join("books.bin"))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            (
                u32::from_le_bytes(c[..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..].try_into().unwrap()),
            )
        })
        .collect();
    let locate = |g: u32| -> (u32, u32) {
        let i = table.partition_point(|(_, s)| *s <= g) - 1;
        (table[i].0, g - table[i].1)
    };
    let rss0 = rss_mb();
    let map = |name: &str| unsafe {
        memmap2::Mmap::map(&std::fs::File::open(dir.join(name)).unwrap()).unwrap()
    };
    let mut found = 0u64;
    let mut sink = 0u64;
    let t_open = Instant::now();
    let run: Lookup<'_> = match variant {
        "sorted16" => {
            let m = map("sorted16.bin");
            Box::new(move |k, out| {
                let e = |i: usize| u64::from_le_bytes(m[i * 16..i * 16 + 8].try_into().unwrap());
                let n = m.len() / 16;
                let (mut lo, mut hi) = (0, n);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if e(mid) < k {
                        lo = mid + 1
                    } else {
                        hi = mid
                    }
                }
                while lo < n && e(lo) == k {
                    let b = u32::from_le_bytes(m[lo * 16 + 8..lo * 16 + 12].try_into().unwrap());
                    let l = u32::from_le_bytes(m[lo * 16 + 12..lo * 16 + 16].try_into().unwrap());
                    out.push((b, l));
                    lo += 1;
                }
            })
        }
        "sorted12" => {
            let m = map("sorted12.bin");
            Box::new(move |k, out| {
                let e = |i: usize| u64::from_le_bytes(m[i * 12..i * 12 + 8].try_into().unwrap());
                let n = m.len() / 12;
                let (mut lo, mut hi) = (0, n);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if e(mid) < k {
                        lo = mid + 1
                    } else {
                        hi = mid
                    }
                }
                while lo < n && e(lo) == k {
                    out.push(locate(u32::from_le_bytes(
                        m[lo * 12 + 8..lo * 12 + 12].try_into().unwrap(),
                    )));
                    lo += 1;
                }
            })
        }
        "bucket10" => {
            let m = map("bucket10.bin");
            let base = ((1usize << BUCKET_BITS) + 1) * 4;
            Box::new(move |k, out| {
                let b = (k >> (64 - BUCKET_BITS)) as usize;
                let off =
                    |i: usize| u32::from_le_bytes(m[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                let (a, z) = (off(b), off(b + 1));
                let low = k & 0xFFFF_FFFF_FFFF;
                for i in a..z {
                    let p = base + i * 10;
                    let mut kb = [0u8; 8];
                    kb[..6].copy_from_slice(&m[p..p + 6]);
                    if u64::from_le_bytes(kb) == low {
                        out.push(locate(u32::from_le_bytes(
                            m[p + 6..p + 10].try_into().unwrap(),
                        )));
                    }
                }
            })
        }
        "mphf" => {
            let phf: boomphf::Mphf<u64> =
                bincode::deserialize(&std::fs::read(dir.join("mphf.phf")).unwrap()).unwrap();
            let meta = String::from_utf8(std::fs::read(dir.join("mphf.meta")).unwrap()).unwrap();
            let n: usize = meta.split(' ').next().unwrap().parse().unwrap();
            let m = map("mphf.arr");
            Box::new(move |k, out| {
                let w = |i: usize| u32::from_le_bytes(m[i * 4..i * 4 + 4].try_into().unwrap());
                let Some(h) = phf.try_hash(&k) else { return };
                let h = h as usize;
                if w(h) != k as u32 {
                    return;
                }
                let v = w(n + h);
                if v & 0x8000_0000 == 0 {
                    out.push(locate(v));
                } else {
                    let at = 2 * n + (v & 0x7FFF_FFFF) as usize;
                    for j in 0..w(at) as usize {
                        out.push(locate(w(at + 1 + j)));
                    }
                }
            })
        }
        "sqlite" => {
            let c = rusqlite::Connection::open_with_flags(
                dir.join("keymap.sqlite"),
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            let c = Box::leak(Box::new(c));
            let st = std::cell::RefCell::new(
                c.prepare("SELECT book, line FROM key_line WHERE key = ?1")
                    .unwrap(),
            );
            Box::new(move |k, out| {
                let mut st = st.borrow_mut();
                let mut rows = st.query([k as i64]).unwrap();
                while let Some(r) = rows.next().unwrap() {
                    out.push((r.get(0).unwrap(), r.get(1).unwrap()));
                }
            })
        }
        "scan" => {
            let m = map("scan.bin");
            // A query looks up its whole batch (80 keys) in one pass over every key.
            let keys: &[u64] =
                unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u64, m.len() / 8) };
            let t = Instant::now();
            let mut hits = 0;
            for batch in present.chunks(80).take(20) {
                let want: HashSet<u64> = batch.iter().copied().collect();
                hits += keys.iter().filter(|k| want.contains(k)).count();
            }
            let per_query = t.elapsed().as_secs_f64() / 20.0;
            println!("scan open_ms=0 ms_per_query_of_80_keys={:.1} hits={hits} rss_open_mb={rss0:.0} rss_after_mb={:.0}", per_query * 1e3, rss_mb());
            return;
        }
        _ => panic!("variant"),
    };
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let rss1 = rss_mb();
    let mut out = Vec::new();
    let mut time = |keys: &[u64], found: &mut u64| -> f64 {
        let t = Instant::now();
        for &k in keys {
            out.clear();
            run(k, &mut out);
            *found += out.len() as u64;
            sink ^= out.first().map_or(0, |p| p.0 as u64);
        }
        t.elapsed().as_secs_f64() / keys.len() as f64 * 1e9
    };
    // RSS after one query's worth of lookups (80 keys) and after a hundred queries.
    let mut scratch = 0u64;
    time(&present[..80], &mut scratch);
    let rss_q1 = rss_mb();
    time(&present[80..8_080], &mut scratch);
    let rss_q100 = rss_mb();
    let first = time(present, &mut found);
    let warm = time(present, &mut found);
    let mut none = 0u64;
    let miss = time(absent, &mut none);
    println!(
        "{variant} open_ms={open_ms:.1} ns_present_first_pass={first:.0} ns_present_warm={warm:.0} ns_absent={miss:.0} lines_found={} false_hits={none} rss_before_mb={rss0:.0} rss_after_open_mb={rss1:.0} rss_after_1_query_mb={rss_q1:.0} rss_after_100_queries_mb={rss_q100:.0} rss_after_100k_lookups_mb={:.0} sink={}",
        found / 2,
        rss_mb(),
        sink & 1
    );
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "build" => build(&a[2], &a[3]),
        "probe" => probe(&a[2], &a[3]),
        _ => panic!("build|probe"),
    }
}
