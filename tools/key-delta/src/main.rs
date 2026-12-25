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
//!                [--extras <extras> [--previous-extras <extras>]]
//!                                                into a release package: the key file and
//!                                                key extras (a base) or their deltas from
//!                                                the previous
//! key-delta delta <old> <new> <out>              the key delta from old to new
//! key-delta apply <old> <delta> <out>            the device's side: old + delta -> new
//! key-delta verify <file>
//! key-delta simulate-device <new set> <release dir>...
//!                                                install releases (release.json and
//!                                                segment.oxv each), oldest first, into a
//!                                                new segment set: what a device holds
//! key-delta extras --set <segment set> --version <n> --out <file>
//!                                                the key extras of the server's set: alias
//!                                                pairs and book hashes
//! key-delta extras-delta <old> <new> <out>       the key extras delta from old to new
//! key-delta directory --vectors <keyed set>      build the open generation's key directory
//! key-delta install --vectors <keyed set> --manifest <release.json> --index <ivf> [--rotation <rot>]
//!                                                install a release's index into a keyed set
//! key-delta synthetic-retrain --vectors <keyed set> --out <dir>
//!                                                a retrain release of shifted centroids and
//!                                                spread lists, to measure its install
//! key-delta retrain --vectors <keyed set> --release <id.retrain.json> [--budget <bytes>]
//! key-delta resolve --vectors <keyed set> --queries <f32> [--k 100] [--filter <ids>]
//!                   [--seforim-db <db> --check <n>]
//! ```

use line_keys::{
    book_key, delta, DirectorySource, Extras, KeyFile, KeyFileResolver, KeyFileWriter,
};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::keyed_set::{KeyCatalog, KeyedSet, Penalties};
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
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
            if let Some(extras) = flag(args, "--extras") {
                let new = Extras::read(Path::new(extras)).map_err(|e| e.0)?;
                let out = match flag(args, "--previous-extras") {
                    None => {
                        let out = package.join(line_keys::extras::FILE_NAME);
                        new.write(&out).map_err(|e| e.0)?;
                        out
                    }
                    Some(previous) => {
                        let old = Extras::read(Path::new(previous)).map_err(|e| e.0)?;
                        let out = package.join(line_keys::extras::DELTA_FILE_NAME);
                        let s =
                            line_keys::extras::build_delta(&old, &new, &out).map_err(|e| e.0)?;
                        println!("{s:?}");
                        out
                    }
                };
                let size = std::fs::metadata(&out).map_err(|e| e.to_string())?.len();
                println!("{}: {size} bytes", out.display());
            }
        }
        "simulate-device" => {
            let dir = arg(1)?;
            let chain: Vec<&Path> = args[2..].iter().map(Path::new).collect();
            if chain.is_empty() {
                return Err("at least one release directory is required".to_string());
            }
            let set = otzaria_semantic_search::distribution::gates::simulate_device(
                Path::new(dir),
                &chain,
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{dir}: {} segment(s) from {} release(s)",
                set.segments().len(),
                chain.len()
            );
        }
        "extras" => {
            let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
            let set = SegmentSet::open_without_recovery(Path::new(need("--set")?))
                .map_err(|e| e.to_string())?;
            let version: u32 = need("--version")?
                .parse()
                .map_err(|_| "--version is a number")?;
            let extras = extras_of(&set, version);
            extras.write(Path::new(need("--out")?)).map_err(|e| e.0)?;
            println!(
                "{} alias pairs, {} book hashes, SHA-256 {}",
                extras.aliases.len(),
                extras.book_hashes.len(),
                hex(&extras.sha256())
            );
        }
        "extras-delta" => {
            let old = Extras::read(Path::new(arg(1)?)).map_err(|e| e.0)?;
            let new = Extras::read(Path::new(arg(2)?)).map_err(|e| e.0)?;
            let s =
                line_keys::extras::build_delta(&old, &new, Path::new(arg(3)?)).map_err(|e| e.0)?;
            println!("{s:?}");
        }
        "install" => {
            let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
            let json = std::fs::read_to_string(need("--manifest")?).map_err(|e| e.to_string())?;
            let manifest: otzaria_semantic_search::semantic::segment_set::ReleaseManifest =
                serde_json::from_str(&json).map_err(|e| e.to_string())?;
            let rotation = flag(args, "--rotation").map(Path::new);
            let t = Instant::now();
            let report = otzaria_semantic_search::semantic::keyed_set::install(
                Path::new(need("--vectors")?),
                &json,
                &otzaria_semantic_search::semantic::keyed_set::IvfFiles {
                    index: Path::new(need("--index")?),
                    rotation,
                    index_verified: false,
                },
                &otzaria_semantic_search::semantic::segment_set::InstallExpectation {
                    identity: manifest.identity.clone(),
                    published_manifest_sha256: None,
                },
                &CancellationToken::new(),
            )
            .map_err(|e| e.to_string())?;
            println!("{report:?} in {:.2} s", t.elapsed().as_secs_f64());
        }
        "synthetic-retrain" => synthetic_retrain(args)?,
        "retrain" => {
            let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
            let release = Path::new(need("--release")?);
            let json = std::fs::read_to_string(release).map_err(|e| e.to_string())?;
            let manifest: otzaria_semantic_search::semantic::keyed_set::RetrainManifest =
                serde_json::from_str(&json).map_err(|e| e.to_string())?;
            let at = |name: &str| release.with_file_name(name);
            let budget = flag(args, "--budget").map_or(
                otzaria_semantic_search::semantic::ivf::merge::DEFAULT_BUDGET,
                |b| b.parse().unwrap_or(64 << 20),
            );
            let t = Instant::now();
            let report = otzaria_semantic_search::semantic::keyed_set::install_retrain_within(
                Path::new(need("--vectors")?),
                &otzaria_semantic_search::semantic::keyed_set::RetrainFiles {
                    manifest_json: &json,
                    centroids: &at(&manifest.centroids.file),
                    assignment: &at(&manifest.assignment.file),
                },
                None,
                &DirectorySource::new(),
                &CancellationToken::new(),
                budget,
            )
            .map_err(|e| e.to_string())?;
            println!("{report:?} in {:.2} s", t.elapsed().as_secs_f64());
        }
        "directory" => {
            let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
            let set = KeyedSet::open_without_recovery(Path::new(need("--vectors")?))
                .map_err(|e| e.to_string())?;
            let path = set
                .generation_dir()
                .join(otzaria_semantic_search::semantic::keyed_set::DIRECTORY_FILE);
            let _ = std::fs::remove_file(&path);
            let t = Instant::now();
            let directory = DirectorySource::new().directory(&set).map_err(|e| e.0)?;
            let built = t.elapsed();
            let size = std::fs::metadata(&path).map_or(0, |m| m.len());
            let dead = (0..set.positions())
                .filter(|&p| !directory.is_live(p))
                .count();
            println!(
                "{}: {size} bytes, built in {:.2} s; {} windows, {} codes, {dead} dead",
                path.display(),
                built.as_secs_f64(),
                directory.windows(),
                set.positions()
            );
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

/// A retrain release for the keyed set at `--vectors`: its base's centroids shifted by one
/// list, and each window of its key file given the list `ordinal mod nlist` — what an install
/// moves, at the real set's scale, whatever the lists say.
fn synthetic_retrain(args: &[String]) -> Result<()> {
    use otzaria_semantic_search::semantic::keyed_set::{
        RetrainFile, RetrainManifest, RETRAIN_FORMAT, RETRAIN_FORMAT_VERSION,
    };
    let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
    let set = KeyedSet::open_without_recovery(Path::new(need("--vectors")?))
        .map_err(|e| e.to_string())?;
    let directory = DirectorySource::new().directory(&set).map_err(|e| e.0)?;
    let layout = set.layout(0);
    let (nlist, d) = (layout.nlist(), layout.dim());
    let mut centroids = layout.all_centroid_bytes().to_vec();
    centroids.rotate_left(4 * d);
    let windows = directory.windows();
    let assignment: Vec<u8> = (0..windows)
        .flat_map(|w| ((w % nlist as u64) as u16).to_le_bytes())
        .collect();
    let out = Path::new(need("--out")?);
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    std::fs::write(out.join("synthetic.centroids.f32"), &centroids).map_err(|e| e.to_string())?;
    std::fs::write(out.join("synthetic.assign.u16"), &assignment).map_err(|e| e.to_string())?;
    let sha = |bytes: &[u8]| hex(&Sha256::digest(bytes));
    let manifest = RetrainManifest {
        format: RETRAIN_FORMAT.to_string(),
        format_version: RETRAIN_FORMAT_VERSION,
        retrain_id: "synthetic".to_string(),
        identity_digest: set.identity().identity_digest_hex(),
        library_version: set.library_version(),
        keys_sha256: hex(&directory.key_file_sha256()),
        windows,
        d,
        nlist,
        codes: "sq8".to_string(),
        by_residual: false,
        rotated: set.rotated(),
        sq_sha256: sha(&layout.sq_bytes()),
        centroids: RetrainFile {
            file: "synthetic.centroids.f32".to_string(),
            sha256: sha(&centroids),
            size: centroids.len() as u64,
        },
        assignment: RetrainFile {
            file: "synthetic.assign.u16".to_string(),
            sha256: sha(&assignment),
            size: assignment.len() as u64,
        },
    };
    let path = out.join("synthetic.retrain.json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!("{}: {windows} windows, {nlist} lists", path.display());
    Ok(())
}

/// The key extras of the server's segment set: every alias record's pair, and every
/// book's source hash.
fn extras_of(set: &SegmentSet, version: u32) -> Extras {
    let mut names: Vec<&str> = set
        .segments()
        .iter()
        .flat_map(|segment| segment.books().iter().map(|book| &*book.name))
        .collect();
    names.sort_unstable();
    names.dedup();
    let mut aliases = Vec::new();
    let mut hashes = Vec::new();
    for name in names {
        for stored in set.book_slots(name) {
            if let (ALIAS_WINDOW, Some(anchor)) = (stored.window, stored.anchor) {
                aliases.push((anchor.column_value(), stored.slot.key.column_value()));
            }
        }
        if let (Some(id), Some(hash)) = (line_keys::book_id(name), set.book_source_hash(name)) {
            hashes.push((id, hash));
        }
    }
    Extras::new(version, aliases, hashes)
}

fn resolve(args: &[String]) -> Result<()> {
    let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
    let t = Instant::now();
    let mut set = KeyedSet::open_without_recovery(Path::new(need("--vectors")?))
        .map_err(|e| e.to_string())?;
    let directory = DirectorySource::new().directory(&set).map_err(|e| e.0)?;
    set.attach(directory.clone());
    let resolver = KeyFileResolver::new(directory.clone(), set.generation());
    let file = Arc::clone(directory.key_file());
    let extras = Extras::read(&line_keys::extras_path(set.dir(), set.library_version()))
        .unwrap_or_else(|_| Extras::new(set.library_version(), Vec::new(), Vec::new()));
    let startup = t.elapsed();
    let dim = set.dim();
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
    let books: Option<BookSet> = resolver
        .admissible_books(filters.as_ref())
        .map_err(|e| e.to_string())?;
    let mut admit_ms = 0.0;
    if let Some(books) = &books {
        let t = Instant::now();
        let admitted = directory.admit(books);
        admit_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "filter: {} books, {} codes, prepared in {admit_ms:.1} ms",
            books.len(),
            admitted.positions().len()
        );
    }
    let penalties = Penalties {
        window: 0.04,
        alias: 0.04,
    };
    let (mut times, mut search_times, mut all) = (Vec::new(), Vec::new(), Vec::new());
    let (mut hits_total, mut unresolved, mut lines_total) = (0usize, 0usize, 0usize);
    for qv in q.chunks_exact(dim) {
        let t = Instant::now();
        let hits = set
            .search(qv, k, books.as_ref(), penalties, &cancel)
            .map_err(|e| e.to_string())?;
        search_times.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let lines = resolver
            .resolve(&hits, filters.as_ref(), &cancel)
            .map_err(|e| e.to_string())?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        // A hit counts as resolved when a returned line holds its text: a line two hits
        // share is returned once.
        let mut held: HashSet<u64> = HashSet::new();
        for l in &lines {
            let id = line_keys::book_id(&l.file_path).expect("a library book");
            let b = file.block(file.find(id).expect("in the file"));
            held.extend(&b.keys[b.windows(l.segment as usize)]);
            if l.window == ALIAS_WINDOW {
                held.insert(hits[l.hit as usize].key.column_value());
            }
        }
        let resolved = hits
            .iter()
            .enumerate()
            .filter(|(i, h)| {
                lines.iter().any(|l| l.hit == *i as u32) || held.contains(&h.key.column_value())
            })
            .count();
        hits_total += hits.len();
        unresolved += hits.len() - resolved;
        lines_total += lines.len();
        all.push((hits, lines));
    }
    let first = times[0];
    let mut warm = times[1..].to_vec();
    let mut searched = search_times[1..].to_vec();
    println!(
        "{} queries x top {k}: {hits_total} hits, {unresolved} unresolved, {lines_total} lines",
        times.len()
    );
    println!(
        "search: first {:.2} ms, then p50 {:.3} / p95 {:.3} ms",
        search_times[0],
        percentile(&mut searched, 0.5),
        percentile(&mut searched, 0.95)
    );
    println!(
        "resolve: startup {:.1} ms, first {first:.3} ms, then p50 {:.3} / p95 {:.3} / max {:.3} ms \
         (filter {admit_ms:.1} ms)",
        startup.as_secs_f64() * 1e3,
        percentile(&mut warm, 0.5),
        percentile(&mut warm, 0.95),
        percentile(&mut warm, 1.0)
    );
    // Every resolved line names a window that holds the hit's key, or, for a short line, a
    // window 0 whose key borrows it.
    let mut wrong_by_file = 0usize;
    for (hits, lines) in &all {
        for line in lines {
            let key = hits[line.hit as usize].key.column_value();
            let id = line_keys::book_id(&line.file_path).expect("a library book");
            let b = file.block(file.find(id).expect("in the file"));
            let range = b.windows(line.segment as usize);
            let ok = if line.window == ALIAS_WINDOW {
                b.first_key(line.segment as usize)
                    .is_some_and(|short| extras.owners(short).iter().any(|&(_, o)| o == key))
            } else {
                b.keys[range].contains(&key)
            };
            wrong_by_file += usize::from(!ok);
        }
    }
    println!("checked against the key file: {lines_total} lines, {wrong_by_file} wrong");

    // Every resolved line, checked against the text: the window it names holds the hit's key.
    if let (Some(db), Some(n)) = (flag(args, "--seforim-db"), flag(args, "--check")) {
        let n: usize = n.parse().map_err(|_| "--check is a number")?;
        let mut lib = host_sim::Library::open(db).map_err(|e| e.0)?;
        let mut by_book: HashMap<i64, Vec<(u32, u8, u64)>> = HashMap::new();
        for (hits, lines) in all.iter().take(n) {
            for line in lines {
                let id = line_keys::book_id(&line.file_path).expect("a library book");
                by_book.entry(id).or_default().push((
                    line.segment as u32,
                    line.window,
                    hits[line.hit as usize].key.column_value(),
                ));
            }
        }
        let (mut checked, mut wrong) = (0usize, 0usize);
        for (id, want) in &by_book {
            let mut held: HashMap<(u32, u8), u64> = HashMap::new();
            lib.for_each_window(*id, |w| {
                held.insert((w.ordinal, w.window), seforim_text::key(&w.text));
            })
            .map_err(|e| e.0)?;
            for &(line, window, key) in want {
                checked += 1;
                let ok = if window == ALIAS_WINDOW {
                    held.get(&(line, 0))
                        .is_some_and(|&short| extras.owners(short).iter().any(|&(_, o)| o == key))
                } else {
                    held.get(&(line, window)) == Some(&key)
                };
                wrong += usize::from(!ok);
            }
        }
        println!(
            "checked against the text: {checked} lines in {} books of {n} queries, {wrong} wrong",
            by_book.len()
        );
    }
    Ok(())
}
