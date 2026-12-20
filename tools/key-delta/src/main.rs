//! The server's key file chores, and a check of the resolver over a real vector set.
//!
//! ```text
//! key-delta digests <file>                       id, lines, windows, block SHA-256 per book
//! key-delta extract <file> <ids> <out>           only the books listed (one id per line)
//! key-delta merge <base> <part> <drop> <version> <out>
//!                                                base without `drop`'s ids, with part's books
//!                                                (all of this version)
//! key-delta publish <previous|-> <fresh> <out>   the published file (blocks by release)
//! key-delta pack <package dir> <published> [<previous published>]
//!                                                into a release package: the key file
//!                                                (a base) or the key delta from the previous
//! key-delta delta <old> <new> <out>              the key delta from old to new
//! key-delta apply <old> <delta> <out>            the device's side: old + delta -> new
//! key-delta verify <file>
//! key-delta resolve --keys <file> --vectors <set> --queries <f32> [--k 100] [--filter <ids>]
//!                   [--seforim-db <db> --check <n>]
//! ```

use line_keys::{book_key, delta, KeyFile, KeyFileResolver, KeyFileWriter};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::oxv::scan::ScanRequest;
use otzaria_semantic_search::semantic::resolve::{BookSet, CandidateResolver};
use otzaria_semantic_search::semantic::segment_set::SegmentSet;
use otzaria_semantic_search::semantic::types::SearchFilters;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type Result<T> = std::result::Result<T, String>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn open(path: &str) -> Result<KeyFile> {
    KeyFile::open(Path::new(path)).map_err(|e| format!("{path}: {e}"))
}

fn ids(path: &str) -> Result<HashSet<i64>> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("{path}: {e}"))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.trim()
                .parse()
                .map_err(|_| format!("{path}: {l:?} is not an id"))
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn copy_book(w: &mut KeyFileWriter, file: &KeyFile, index: usize, release: u32) -> Result<()> {
    let b = file.block(index);
    w.add_book(
        file.books()[index].id,
        release,
        b.counts,
        b.keys,
        b.ordinals,
    )
    .map_err(|e| e.0)
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|p| p[0] == name)
        .map(|p| p[1].as_str())
}

fn run(args: &[String]) -> Result<()> {
    let arg = |i: usize| -> Result<&str> {
        args.get(i)
            .map(String::as_str)
            .ok_or_else(|| "missing argument; see the source's usage".to_string())
    };
    match arg(0)? {
        "digests" => {
            let file = open(arg(1)?)?;
            for (i, e) in file.books().iter().enumerate() {
                let b = file.block(i);
                let mut h = Sha256::new();
                for part in [bytes_of(b.keys), b.counts, b.ordinals] {
                    h.update(part);
                }
                println!(
                    "{}\t{}\t{}\t{}",
                    e.id,
                    e.lines,
                    e.windows,
                    hex(&h.finalize()[..16])
                );
            }
        }
        "extract" => {
            let file = open(arg(1)?)?;
            let keep = ids(arg(2)?)?;
            let mut w = KeyFileWriter::create(Path::new(arg(3)?), file.library_version())
                .map_err(|e| e.0)?;
            for i in 0..file.books().len() {
                if keep.contains(&file.books()[i].id) {
                    copy_book(&mut w, &file, i, file.library_version())?;
                }
            }
            let s = w.finish().map_err(|e| e.0)?;
            println!("{} books, {} bytes", s.books, s.bytes);
        }
        "merge" => {
            let (base, part) = (open(arg(1)?)?, open(arg(2)?)?);
            let drop = ids(arg(3)?)?;
            let version: u32 = arg(4)?.parse().map_err(|_| "the version is a number")?;
            let mut w = KeyFileWriter::create(Path::new(arg(5)?), version).map_err(|e| e.0)?;
            let (mut i, mut j) = (0, 0);
            let (bb, pb) = (base.books(), part.books());
            while i < bb.len() || j < pb.len() {
                let take_part = match (bb.get(i), pb.get(j)) {
                    (Some(b), Some(p)) => p.id <= b.id,
                    (None, Some(_)) => true,
                    _ => false,
                };
                if take_part {
                    if bb.get(i).is_some_and(|b| b.id == pb[j].id) {
                        i += 1;
                    }
                    copy_book(&mut w, &part, j, version)?;
                    j += 1;
                } else {
                    if !drop.contains(&bb[i].id) {
                        copy_book(&mut w, &base, i, version)?;
                    }
                    i += 1;
                }
            }
            let s = w.finish().map_err(|e| e.0)?;
            println!(
                "{} books, {} bytes, SHA-256 {}",
                s.books,
                s.bytes,
                hex(&s.sha256)
            );
        }
        "publish" => {
            let previous = match arg(1)? {
                "-" => None,
                p => Some(open(p)?),
            };
            let fresh = open(arg(2)?)?;
            let t = Instant::now();
            let p =
                delta::publish(previous.as_ref(), &fresh, Path::new(arg(3)?)).map_err(|e| e.0)?;
            println!(
                "published in {:.2} s: {} books unchanged, {} changed, {} added, {} removed; \
                 {} bytes, SHA-256 {}",
                t.elapsed().as_secs_f64(),
                p.unchanged,
                p.changed,
                p.added,
                p.removed,
                p.file.bytes,
                hex(&p.file.sha256)
            );
        }
        "pack" => {
            let package = Path::new(arg(1)?);
            let keys = open(arg(2)?)?;
            keys.verify().map_err(|e| e.0)?;
            let out = match args.get(3) {
                None => {
                    let out = package.join(line_keys::FILE_NAME);
                    std::fs::copy(arg(2)?, &out).map_err(|e| e.to_string())?;
                    out
                }
                Some(previous) => {
                    let out = package.join(line_keys::DELTA_FILE_NAME);
                    let s = delta::build(&open(previous)?, &keys, &out).map_err(|e| e.0)?;
                    println!("{s:?}");
                    out
                }
            };
            let sha = delta::sha256_of(&out).map_err(|e| e.0)?;
            let size = std::fs::metadata(&out).map_err(|e| e.to_string())?.len();
            println!("{}: {size} bytes, SHA-256 {}", out.display(), hex(&sha));
        }
        "delta" => {
            let (old, new) = (open(arg(1)?)?, open(arg(2)?)?);
            let t = Instant::now();
            let s = delta::build(&old, &new, Path::new(arg(3)?)).map_err(|e| e.0)?;
            println!("{s:?}");
            println!("built in {:.2} s", t.elapsed().as_secs_f64());
        }
        "apply" => {
            let t = Instant::now();
            let a = delta::apply(Path::new(arg(1)?), Path::new(arg(2)?), Path::new(arg(3)?))
                .map_err(|e| e.0)?;
            println!(
                "applied in {:.2} s: library {}, {} books copied, {} rebuilt, {} bytes, SHA-256 {}",
                t.elapsed().as_secs_f64(),
                a.library_version,
                a.copied_books,
                a.rebuilt_books,
                a.file.bytes,
                hex(&a.file.sha256)
            );
        }
        "verify" => {
            let t = Instant::now();
            let file = open(arg(1)?)?;
            let opened = t.elapsed();
            file.verify().map_err(|e| e.0)?;
            println!(
                "ok: library {}, {} books, {} lines, {} windows, SHA-256 {}; opened in {:.1} ms, \
                 verified in {:.2} s",
                file.library_version(),
                file.books().len(),
                file.lines(),
                file.windows(),
                hex(&file.sha256()),
                opened.as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64()
            );
        }
        "resolve" => resolve(args)?,
        other => return Err(format!("no command {other:?}")),
    }
    Ok(())
}

fn bytes_of(words: &[u64]) -> &[u8] {
    // SAFETY: plain integers viewed as bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn resolve(args: &[String]) -> Result<()> {
    let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
    let t = Instant::now();
    let file = Arc::new(open(need("--keys")?)?);
    let resolver = KeyFileResolver::new(Arc::clone(&file));
    let startup = t.elapsed();
    let set = SegmentSet::open_without_recovery(Path::new(need("--vectors")?))
        .map_err(|e| e.to_string())?;
    let dim = set.codec().dim();
    let raw = std::fs::read(need("--queries")?).map_err(|e| e.to_string())?;
    let q: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let k: usize = flag(args, "--k").map_or(100, |s| s.parse().unwrap_or(100));
    let cancel = CancellationToken::new();
    let filters = flag(args, "--filter")
        .map(ids)
        .transpose()?
        .map(|ids| SearchFilters {
            book_paths: Some(ids.into_iter().map(book_key).collect()),
            ..SearchFilters::default()
        });
    let mut plan_ms = 0.0;
    if let Some(filters) = &filters {
        let t = Instant::now();
        let plan = resolver
            .plan(filters, &set, &cancel)
            .map_err(|e| e.to_string())?
            .expect("a filter");
        plan_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "plan: {} books, {} arrival texts, {} unreached slots, {plan_ms:.0} ms",
            plan.books.len(),
            plan.arrivals.len(),
            plan.unreached.len()
        );
    }
    let books: Option<BookSet> = resolver
        .admissible_books(filters.as_ref())
        .map_err(|e| e.to_string())?;
    let unreached = resolver
        .unreached(filters.as_ref(), set.generation(), &cancel)
        .map_err(|e| e.to_string())?;
    let (mut times, mut all) = (Vec::new(), Vec::new());
    let (mut hits_total, mut unresolved, mut lines_total) = (0usize, 0usize, 0usize);
    for qv in q.chunks_exact(dim) {
        let request = ScanRequest {
            top_k: k,
            books: books.as_ref(),
            threads: 4,
            window_penalty: 0.04,
        };
        let hits = set
            .scan_with(qv, &request, &unreached, &cancel)
            .map_err(|e| e.to_string())?;
        let t = Instant::now();
        let lines = resolver
            .resolve(&hits, filters.as_ref(), &cancel)
            .map_err(|e| e.to_string())?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        let mut held: HashSet<u64> = HashSet::new();
        for l in &lines {
            let id = line_keys::book_id(&l.file_path).expect("a library book");
            let b = file.block(file.find(id).expect("in the file"));
            let range = b.windows(l.segment as usize);
            held.extend(&b.keys[range]);
        }
        let resolved: HashSet<u32> = hits
            .iter()
            .enumerate()
            .filter(|(i, h)| {
                lines.iter().any(|l| l.hit == *i as u32) || held.contains(&h.key.column_value())
            })
            .map(|(i, _)| i as u32)
            .collect();
        hits_total += hits.len();
        unresolved += hits.len() - resolved.len();
        lines_total += lines.len();
        all.push((hits, lines));
    }
    // An unresolved hit under a filter must hold a text no admitted book holds.
    if let Some(books) = &books {
        let mut missing: HashSet<u64> = HashSet::new();
        for (hits, lines) in &all {
            let mut keys: HashSet<u64> = HashSet::new();
            for l in lines {
                let b = file.block(
                    file.find(line_keys::book_id(&l.file_path).expect("id"))
                        .expect("in"),
                );
                keys.extend(&b.keys[b.windows(l.segment as usize)]);
            }
            for (i, hit) in hits.iter().enumerate() {
                let resolved = lines.iter().any(|l| l.hit == i as u32)
                    || keys.contains(&hit.key.column_value());
                if !resolved && !hit.records.is_empty() {
                    missing.insert(hit.key.column_value());
                }
            }
        }
        let mut held = 0usize;
        for (i, e) in file.books().iter().enumerate() {
            if books.contains(&book_key(e.id)) {
                held += file
                    .block(i)
                    .keys
                    .iter()
                    .filter(|k| missing.contains(k))
                    .count();
            }
        }
        println!(
            "unresolved texts: {}, of which admitted books hold {held}",
            missing.len()
        );
    }
    let first = times[0];
    let mut warm = times[1..].to_vec();
    println!(
        "{} queries x top {k}: {hits_total} hits, {unresolved} unresolved, {lines_total} lines",
        times.len()
    );
    println!(
        "resolve: startup {:.1} ms, first {first:.1} ms, then p50 {:.2} / p95 {:.2} / max {:.2} ms \
         (plan {plan_ms:.0} ms)",
        startup.as_secs_f64() * 1e3,
        percentile(&mut warm, 0.5),
        percentile(&mut warm, 0.95),
        percentile(&mut warm, 1.0)
    );

    // Every resolved line, checked against the text: the window it names holds the hit's key.
    if let (Some(db), Some(n)) = (flag(args, "--seforim-db"), flag(args, "--check")) {
        let n: usize = n.parse().map_err(|_| "--check is a number")?;
        let mut lib = host_sim::Library::open(db).map_err(|e| e.0)?;
        let mut by_book: HashMap<i64, Vec<(u32, u8, Vec<u64>)>> = HashMap::new();
        for (hits, lines) in all.iter().take(n) {
            for line in lines {
                let hit = &hits[line.hit as usize];
                let keys = if line.window == ALIAS_WINDOW {
                    hit.records
                        .iter()
                        .filter_map(|r| r.anchor.filter(|_| r.window == ALIAS_WINDOW))
                        .map(|a| a.column_value())
                        .collect()
                } else {
                    vec![hit.key.column_value()]
                };
                let id = line_keys::book_id(&line.file_path).expect("a library book");
                by_book
                    .entry(id)
                    .or_default()
                    .push((line.segment as u32, line.window, keys));
            }
        }
        let (mut checked, mut wrong) = (0usize, 0usize);
        for (id, want) in &by_book {
            let mut held: HashMap<(u32, u8), u64> = HashMap::new();
            lib.for_each_window(*id, |w| {
                held.insert((w.ordinal, w.window), seforim_text::key(&w.text));
            })
            .map_err(|e| e.0)?;
            for (line, window, keys) in want {
                let at = if *window == ALIAS_WINDOW { 0 } else { *window };
                checked += 1;
                if !held.get(&(*line, at)).is_some_and(|k| keys.contains(k)) {
                    wrong += 1;
                }
            }
        }
        println!(
            "checked against the text: {checked} lines in {} books of {n} queries, {wrong} wrong",
            by_book.len()
        );
    }
    Ok(())
}
