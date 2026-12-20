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
//! ```text
//! build-plan --seforim-db seforim.db --library-version 44 --model model.json --out plan \
//!   [--release-tag T] [--passage-quantization int8] [--warehouse W] [--previous-ledger L] \
//!   [--created-at T] [--threads N]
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
}

fn plan_book(db: &str, id: i64) -> Result<Planned> {
    LIB.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(host_sim::Library::open(db).map_err(|e| e.0)?);
        }
        let lib = slot.as_mut().expect("opened");
        let mut windows = Vec::new();
        let book = lib
            .for_each_window(id, |w| {
                let sha256 = seforim_text::digest(&w.text);
                windows.push((w.ordinal, w.window, w.short, sha256, w.text));
            })
            .map_err(|e| format!("book {id}: {}", e.0))?;
        Ok(Planned { book, windows })
    })
}

struct Args {
    db: String,
    out: PathBuf,
    library_version: u32,
    release_tag: String,
    model: ModelIdentity,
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
    let model_path = required("--model")?;
    let model = std::fs::read_to_string(&model_path)
        .map_err(|e| e.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
        .map_err(|e| format!("{model_path} is not a ModelIdentity: {e}"))?;
    Ok(Args {
        db: required("--seforim-db")?,
        out: required("--out")?.into(),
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

    let chunking = recipe_chunking();
    if args.model.chunking_identity != chunking.identity() {
        return Err(format!(
            "the model's chunking_identity is {}, and seforim-text computes chunking {}",
            args.model.chunking_identity,
            chunking.identity()
        ));
    }
    EmbeddingRecipe::resolve(&chunking, &args.model).map_err(|e| s(&e))?;
    let passage_package = args
        .model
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
        model: args.model.clone(),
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
        let expected = WarehouseIdentity::of(&args.model, &passage_package);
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
    for batch in keyed.chunks(BOOKS_PER_BATCH) {
        let planned = batch
            .par_iter()
            .map(|(_, id)| plan_book(&args.db, *id))
            .collect::<Result<Vec<_>>>()?;
        for ((name, _), planned) in batch.iter().zip(planned) {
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
        .finish(&args.model, chunking.identity(), &passage_package)
        .map_err(|e| s(&e))?;
    if record_count == 0 {
        return Err(format!(
            "the recipe embeds no line of the {} book(s)",
            book_list.len()
        ));
    }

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

  --seforim-db             The library, opened read-only
  --library-version        Its db_version
  --release-tag            The release that edition was published as (default: none)
  --model                  JSON ModelIdentity; its chunking_identity must be seforim-text's
  --passage-quantization   The package the passages are embedded with (default: fp32)
  --out                    Receives records.bin, books.json, book-hashes.json, embed.jsonl,
                           embed-manifest.json, tombstones.bin and plan-manifest.json
  --warehouse <dir>        Leave out of embed.jsonl every text it holds a vector for
  --previous-ledger <dir>  The previous release's ledger, to split against
  --created-at <time>      The manifest's timestamp (default: now, UTC)
  --threads <N>            Worker threads (default: one per core)";
