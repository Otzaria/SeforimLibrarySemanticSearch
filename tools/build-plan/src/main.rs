//! The plan of a vector build from `seforim.db`, with no lexical index: this tool plays the
//! host (`host-sim` reads the library), `seforim-text` gives every window, and the engine's
//! plan writers write `records.bin`, `books.json`, `book-hashes.json`, `embed.jsonl` with
//! `embed-manifest.json`, `tombstones.bin` and `plan-manifest.json`.
//!
//! What the old planner read from the release index comes from the library instead:
//! - a book's key is `id:<book.id>`, as the app indexes a library book;
//! - the books planned are those with text (the index held no others), ordered by key bytes;
//! - a line's ordinal is its position in the book's `\n`-split text (the index's line order);
//! - a book's hash is the index's `textHash`: FNV-1a of the book's joined text (`seforim-text`);
//! - parity is not checked: it held the index's `chunkKey` column to its text, and there is
//!   no index.
//!
//! With `--keys`, the same pass writes the key file (`line-keys`): every book of the library
//! by id, and every window's key by line and ordinal; with `--previous-keys`, published against
//! the last release's file, so a book it holds unchanged keeps its place before this release's
//! (`line_keys::update::publish`). `--keys-only` writes the key file alone.
//!
//! ```text
//! build-plan --seforim-db seforim.db --library-version 44 --model model.json --out plan \
//!   [--keys keys.olk [--previous-keys prev.olk]] [--release-tag T] [--passage-quantization int8] [--warehouse W] \
//!   [--previous-ledger L] [--created-at T] [--threads N]
//! build-plan --keys-only --seforim-db seforim.db --library-version 44 --keys keys.olk \
//!   [--previous-keys prev.olk]
//! ```

use otzaria_semantic_search::distribution::ledger::{split, Ledger};
use otzaria_semantic_search::distribution::package::utc_timestamp;
use otzaria_semantic_search::distribution::plan::{
    BookList, EmbedPlanWriter, HeldVectors, Parity, PlanManifest, PlanRecord, PlanRecords,
    RecordsWriter, BOOKS_FILE, BOOK_HASHES_FILE, RECORDS_FILE, TOMBSTONES_FILE,
};
use otzaria_semantic_search::distribution::warehouse::{Warehouse, WarehouseIdentity};
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::official_index::readable_store_identity;
use otzaria_semantic_search::semantic::recipe::EmbeddingRecipe;
use otzaria_semantic_search::semantic::versioning::{IndexVersion, ModelIdentity, TextIdentity};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process;

type Result<T> = std::result::Result<T, String>;

/// The line text `seforim-text` reproduces: the old index's version 4.
const LINE_TEXT_VERSION: u32 = 4;

/// Books read and keyed at once.
const BOOKS_PER_BATCH: usize = 64;

/// `seforim-text`'s recipe as the engine names it (Daas: chunking 3, text 3, normalization 4).
fn recipe_chunking() -> ChunkerConfig {
    ChunkerConfig {
        min_meaningful_chars: 20,
        context_window_lines: 2,
        max_chunk_chars: 512,
        min_embeddable_chars: 5,
        chunking_version: 3,
        embedding_text_version: 3,
        normalization_version: 4,
        window_chars: 512,
        window_overlap_chars: 128,
        max_windows_per_line: 255,
    }
}

thread_local! { static LIB: RefCell<Option<host_sim::Library>> = const { RefCell::new(None) }; }

struct Planned {
    book: Option<seforim_text::Book>,
    windows: Vec<(u32, u8, bool, [u8; 32], String)>,
    keys: Option<BookKeys>,
}

/// One book of the key file.
#[derive(Default)]
struct BookKeys {
    counts: Vec<u8>,
    keys: Vec<u64>,
    ordinals: Vec<u8>,
}

fn with_library<T>(db: &str, f: impl FnOnce(&mut host_sim::Library) -> Result<T>) -> Result<T> {
    LIB.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(host_sim::Library::open(db).map_err(|e| e.0)?);
        }
        f(slot.as_mut().expect("opened"))
    })
}

/// The key file's lines are the book's rows (its `lineIndex`), so every line must be one row.
fn book_keys(
    lib: &host_sim::Library,
    id: i64,
    book: Option<&seforim_text::Book>,
    windows: impl Iterator<Item = (u32, u32, u8, u64)>,
) -> Result<BookKeys> {
    let Some(book) = book else {
        return Ok(BookKeys::default());
    };
    let rows = lib.line_count(id).map_err(|e| e.0)?;
    if book.lines != rows {
        return Err(format!("book {id}: {} lines from {rows} rows", book.lines));
    }
    let mut out = BookKeys {
        counts: vec![0; book.lines as usize],
        ..BookKeys::default()
    };
    for (ordinal, row, window, key) in windows {
        if ordinal != row {
            return Err(format!("book {id}: line {ordinal} is not row {row}"));
        }
        let count = &mut out.counts[ordinal as usize];
        *count = count
            .checked_add(1)
            .ok_or_else(|| format!("book {id}: line {ordinal} has over 255 windows"))?;
        out.keys.push(key);
        out.ordinals.push(window);
    }
    Ok(out)
}

fn plan_book(db: &str, id: i64, with_keys: bool) -> Result<Planned> {
    with_library(db, |lib| {
        let mut windows = Vec::new();
        let mut rows = Vec::new();
        let book = lib
            .for_each_window(id, |w| {
                let sha256 = seforim_text::digest(&w.text);
                rows.push(w.row);
                windows.push((w.ordinal, w.window, w.short, sha256, w.text));
            })
            .map_err(|e| format!("book {id}: {}", e.0))?;
        let keys = with_keys
            .then(|| {
                let each = windows.iter().zip(&rows).map(|(w, &row)| {
                    (
                        w.0,
                        row,
                        w.1,
                        u64::from_be_bytes(w.3[..8].try_into().expect("8")),
                    )
                });
                book_keys(lib, id, book.as_ref(), each)
            })
            .transpose()?;
        Ok(Planned {
            book,
            windows,
            keys,
        })
    })
}

fn keys_only_book(db: &str, id: i64) -> Result<BookKeys> {
    with_library(db, |lib| {
        let mut windows = Vec::new();
        let book = lib
            .for_each_window(id, |w| {
                windows.push((w.ordinal, w.row, w.window, seforim_text::key(&w.text)));
            })
            .map_err(|e| format!("book {id}: {}", e.0))?;
        book_keys(lib, id, book.as_ref(), windows.into_iter())
    })
}

fn all_books(db: &str) -> Result<Vec<i64>> {
    host_sim::Library::open(db)
        .and_then(|lib| lib.book_ids())
        .map_err(|e| format!("reading {db}: {}", e.0))
}

/// Writes the key file through `write` (books in id order), then, with a previous release's
/// file, publishes it against that.
fn write_keys(
    args: &Args,
    path: &Path,
    write: impl FnOnce(&mut line_keys::KeyFileWriter) -> Result<()>,
) -> Result<()> {
    let fresh = match &args.previous_keys {
        Some(_) => {
            let mut p = path.as_os_str().to_owned();
            p.push(".fresh");
            PathBuf::from(p)
        }
        None => path.to_path_buf(),
    };
    let mut writer =
        line_keys::KeyFileWriter::create(&fresh, args.library_version).map_err(|e| e.0)?;
    write(&mut writer)?;
    let summary = writer.finish().map_err(|e| e.0)?;
    let Some(previous) = &args.previous_keys else {
        report_keys(path, &summary);
        return Ok(());
    };
    let open = |p: &Path| line_keys::KeyFile::open(p).map_err(|e| format!("{}: {e}", p.display()));
    let published = line_keys::update::publish(Some(&open(previous)?), &open(&fresh)?, path)
        .map_err(|e| e.0)?;
    std::fs::remove_file(&fresh).map_err(|e| e.to_string())?;
    report_keys(path, &published.file);
    println!(
        "  against {}: {} books unchanged, {} changed, {} added, {} removed; this release's \
         blocks from byte {}",
        previous.display(),
        published.unchanged,
        published.changed,
        published.added,
        published.removed,
        published.release_start
    );
    Ok(())
}

fn report_keys(path: &Path, summary: &line_keys::KeyFileSummary) {
    let hex: String = summary.sha256.iter().map(|b| format!("{b:02x}")).collect();
    println!("Key file:        {}", path.display());
    println!(
        "  books {}, lines {}, windows {}",
        summary.books, summary.lines, summary.windows
    );
    println!("  {} bytes, SHA-256 {hex}", summary.bytes);
}

/// The key file alone: books in id order, a batch at a time, streamed to the writer.
fn keys_only(args: &Args, path: &Path) -> Result<()> {
    let books = all_books(&args.db)?;
    write_keys(args, path, |writer| {
        for batch in books.chunks(BOOKS_PER_BATCH) {
            let keyed = batch
                .par_iter()
                .map(|&id| keys_only_book(&args.db, id))
                .collect::<Result<Vec<_>>>()?;
            for (&id, k) in batch.iter().zip(keyed) {
                writer
                    .add_book(id, args.library_version, &k.counts, &k.keys, &k.ordinals)
                    .map_err(|e| e.0)?;
            }
        }
        Ok(())
    })
}

struct Args {
    db: String,
    out: PathBuf,
    library_version: u32,
    release_tag: String,
    model: Option<ModelIdentity>,
    keys: Option<PathBuf>,
    previous_keys: Option<PathBuf>,
    keys_only: bool,
    passage_quantization: String,
    warehouse: Option<PathBuf>,
    previous_ledger: Option<PathBuf>,
    created_at: Option<String>,
    threads: Option<usize>,
}

fn parse_args() -> Result<Args> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        process::exit(0);
    }
    let flag = |name: &str| {
        args.windows(2)
            .find(|pair| pair[0] == name)
            .map(|pair| pair[1].clone())
    };
    let required = |name: &str| flag(name).ok_or_else(|| format!("{name} is required\n\n{USAGE}"));
    let keys_only = args.iter().any(|a| a == "--keys-only");
    let model = if keys_only {
        None
    } else {
        let model_path = required("--model")?;
        Some(
            std::fs::read_to_string(&model_path)
                .map_err(|e| e.to_string())
                .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
                .map_err(|e| format!("{model_path} is not a ModelIdentity: {e}"))?,
        )
    };
    let keys = flag("--keys").map(PathBuf::from);
    if keys_only && keys.is_none() {
        return Err(format!("--keys-only needs --keys\n\n{USAGE}"));
    }
    Ok(Args {
        db: required("--seforim-db")?,
        out: if keys_only {
            PathBuf::new()
        } else {
            required("--out")?.into()
        },
        keys,
        previous_keys: flag("--previous-keys").map(PathBuf::from),
        keys_only,
        library_version: required("--library-version")?
            .parse()
            .ok()
            .filter(|&v| v > 0)
            .ok_or("--library-version is the library's db_version, a whole number from 1")?,
        release_tag: flag("--release-tag").unwrap_or_default(),
        model,
        passage_quantization: flag("--passage-quantization").unwrap_or_else(|| "fp32".into()),
        warehouse: flag("--warehouse").map(Into::into),
        previous_ledger: flag("--previous-ledger").map(Into::into),
        created_at: flag("--created-at"),
        threads: flag("--threads")
            .map(|t| t.parse().map_err(|_| "--threads is a whole number"))
            .transpose()?,
    })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = parse_args()?;
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| e.to_string())?;
    }
    let s = |e: &dyn std::fmt::Display| e.to_string();
    if args.keys_only {
        let path = args.keys.clone().expect("checked");
        return keys_only(&args, &path);
    }
    let model = args.model.clone().expect("required without --keys-only");

    let chunking = recipe_chunking();
    if model.chunking_identity != chunking.identity() {
        return Err(format!(
            "the model's chunking_identity is {}, and seforim-text computes chunking {}",
            model.chunking_identity,
            chunking.identity()
        ));
    }
    EmbeddingRecipe::resolve(&chunking, &model).map_err(|e| s(&e))?;
    let passage_package = model
        .query_packages
        .iter()
        .find(|p| p.quantization == args.passage_quantization)
        .cloned()
        .ok_or_else(|| {
            format!(
                "the family has no {} package among its query packages",
                args.passage_quantization
            )
        })?;
    let identity = IndexVersion {
        text: TextIdentity::with_line_text_version(LINE_TEXT_VERSION),
        model: model.clone(),
        store: readable_store_identity(),
    };
    identity.validate_complete().map_err(|e| s(&e))?;
    let previous = args
        .previous_ledger
        .as_deref()
        .map(|dir| Ledger::open(dir, None))
        .transpose()
        .map_err(|e| format!("could not open the previous ledger: {e}"))?;
    let warehouse = args
        .warehouse
        .as_deref()
        .map(Warehouse::open)
        .transpose()
        .map_err(|e| format!("could not open the warehouse: {e}"))?;
    if let Some(warehouse) = &warehouse {
        let expected = WarehouseIdentity::of(&model, &passage_package);
        if warehouse.identity() != &expected {
            return Err(format!(
                "the warehouse holds {:?}, and this plan embeds {expected:?}",
                warehouse.identity()
            ));
        }
    }
    let held = warehouse.as_ref().map(|w| w as &dyn HeldVectors);

    let mut keyed: Vec<(String, i64)> = host_sim::Library::open(&args.db)
        .and_then(|lib| lib.book_ids())
        .map_err(|e| format!("reading {}: {}", args.db, e.0))?
        .into_iter()
        .map(|id| (format!("id:{id}"), id))
        .collect();
    keyed.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let dir: &Path = &args.out;
    std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    let mut records = RecordsWriter::create_windowed(&dir.join(RECORDS_FILE)).map_err(|e| s(&e))?;
    let mut embed = EmbedPlanWriter::create(dir, held).map_err(|e| s(&e))?;
    let mut names = Vec::new();
    let mut hashes = BTreeMap::new();
    let mut lines = 0u64;
    let with_keys = args.keys.is_some();
    let mut book_keys: std::collections::HashMap<i64, BookKeys> = Default::default();
    for batch in keyed.chunks(BOOKS_PER_BATCH) {
        let planned = batch
            .par_iter()
            .map(|(_, id)| plan_book(&args.db, *id, with_keys))
            .collect::<Result<Vec<_>>>()?;
        for ((name, id), planned) in batch.iter().zip(planned) {
            if let Some(keys) = planned.keys {
                book_keys.insert(*id, keys);
            }
            let Some(book) = planned.book else {
                continue;
            };
            let index = names.len() as u32;
            names.push(name.clone());
            hashes.insert(name.clone(), book.text_hash);
            lines += u64::from(book.lines);
            for (ordinal, window, short, sha256, text) in planned.windows {
                records
                    .push(PlanRecord {
                        book: index,
                        ordinal,
                        window,
                        short,
                        sha256,
                    })
                    .map_err(|e| s(&e))?;
                embed.offer(&sha256, &text).map_err(|e| s(&e))?;
            }
        }
    }
    let book_list = BookList::new(names).map_err(|e| s(&e))?;
    book_list.write(&dir.join(BOOKS_FILE)).map_err(|e| s(&e))?;
    std::fs::write(
        dir.join(BOOK_HASHES_FILE),
        serde_json::to_vec(&hashes).map_err(|e| s(&e))?,
    )
    .map_err(|e| format!("writing the book hashes: {e}"))?;
    let record_count = records.finish().map_err(|e| s(&e))?;
    let to_embed = embed.records();
    let embed = embed
        .finish(&model, chunking.identity(), &passage_package)
        .map_err(|e| s(&e))?;
    if record_count == 0 {
        return Err(format!(
            "the recipe embeds no line of the {} book(s)",
            book_list.len()
        ));
    }

    if let Some(path) = &args.keys {
        write_keys(&args, path, |writer| {
            for id in all_books(&args.db)? {
                let k = book_keys.remove(&id).unwrap_or_default();
                writer
                    .add_book(id, args.library_version, &k.counts, &k.keys, &k.ordinals)
                    .map_err(|e| e.0)?;
            }
            Ok(())
        })?;
    }
    drop(book_keys);

    let plan_records = PlanRecords::open(&dir.join(RECORDS_FILE)).map_err(|e| s(&e))?;
    let mut counts = split(
        &plan_records,
        &book_list,
        previous.as_ref(),
        held,
        &dir.join(TOMBSTONES_FILE),
    )
    .map_err(|e| s(&e))?
    .counts;
    counts.to_embed = to_embed;
    let manifest = PlanManifest::write(
        dir,
        identity,
        args.library_version,
        args.release_tag,
        previous.as_ref().map(Ledger::as_previous),
        counts,
        Parity::default(),
        args.created_at
            .unwrap_or_else(|| utc_timestamp(std::time::SystemTime::now())),
    )
    .map_err(|e| s(&e))?;

    let c = manifest.counts;
    println!("Planned v{}", manifest.library_version);
    println!("Lines:           {lines}");
    println!("Records:         {}", c.records);
    println!("Books:           {}", c.books);
    println!("Distinct keys:   {}", c.unique);
    println!("Reused:          {}", c.reused);
    println!("To ship:         {}", c.to_ship);
    println!("To embed:        {}", c.to_embed);
    println!("Revived:         {}", c.revived);
    println!("Tombstones:      {}", c.tombstones);
    println!("Foreign pairs:   {}", c.foreign_pairs);
    println!("Plan SHA-256:    {}", embed.plan_sha256);
    Ok(())
}

const USAGE: &str = "\
The plan of a vector build from seforim.db, through the kept text recipe.

Usage:
  build-plan --seforim-db <path> --library-version <N> --model <model.json> --out <dir>
  build-plan --keys-only --seforim-db <path> --library-version <N> --keys <file>

  --seforim-db             The library, opened read-only
  --library-version        Its db_version
  --release-tag            The release that edition was published as (default: none)
  --model                  JSON ModelIdentity; its chunking_identity must be seforim-text's
  --passage-quantization   The package the passages are embedded with (default: fp32)
  --out                    Receives records.bin, books.json, book-hashes.json, embed.jsonl,
                           embed-manifest.json, tombstones.bin and plan-manifest.json
  --keys <file>            Also write the key file there (line-keys)
  --previous-keys <file>   The last release's published key file, to publish against
  --keys-only              Write the key file alone: no model, no plan
  --warehouse <dir>        Leave out of embed.jsonl every text it holds a vector for
  --previous-ledger <dir>  The previous release's ledger, to split against
  --created-at <time>      The manifest's timestamp (default: now, UTC)
  --threads <N>            Worker threads (default: one per core)";
