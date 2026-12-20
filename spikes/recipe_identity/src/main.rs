//! Every window of a seforim.db through `seforim-text`, read by the stand-in host (`tools/host-sim`),
//! timed, written as records `{book u32, ordinal u32, window u8, row u32, sha256 [32]}`
//! (45 bytes) sorted by (book, ordinal, window), for `compare.py` to hold against the old build's plan.
//!
//! usage: recipe-identity <seforim.db> [--out records.bin] [--threads N]

use host_sim as host;
use rayon::prelude::*;
use std::cell::RefCell;
use std::io::Write;
use std::time::Instant;

thread_local! { static LIB: RefCell<Option<host::Library>> = const { RefCell::new(None) }; }

fn max_rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / 1048576.0
    } else {
        ru.ru_maxrss as f64 / 1024.0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let db = args[1].clone();
    let opt = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    if let Some(t) = opt("--threads") {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t.parse().unwrap())
            .build_global()
            .unwrap();
    }
    let out = opt("--out");
    if let Some(list) = opt("--books") {
        // One thread, each book timed alone, five times: what one changed book costs.
        let mut lib = host::Library::open(&db).unwrap();
        for id in list.split(',').map(|s| s.parse::<i64>().unwrap()) {
            let mut times = Vec::new();
            let mut n = 0;
            for _ in 0..5 {
                let t = Instant::now();
                n = 0;
                lib.for_each_window(id, |w| {
                    n += 1;
                    std::hint::black_box(seforim_text::digest(&w.text));
                })
                .unwrap();
                times.push(t.elapsed().as_secs_f64());
            }
            times.sort_by(f64::total_cmp);
            println!(
                "book={id} windows={n} median_ms={:.2} max_rss_mb={:.0}",
                times[2] * 1e3,
                max_rss_mb()
            );
        }
        return;
    }
    let ids = host::Library::open(&db).unwrap().book_ids().unwrap();
    let t = Instant::now();
    let keep = out.is_some();
    let per_book: Vec<(i64, usize, Vec<u8>)> = ids
        .par_iter()
        .map(|&id| {
            LIB.with(|cell| {
                let mut slot = cell.borrow_mut();
                let lib = slot.get_or_insert_with(|| host::Library::open(&db).unwrap());
                let mut n = 0;
                let mut buf = Vec::new();
                lib.for_each_window(id, |w| {
                    n += 1;
                    let digest = seforim_text::digest(&w.text);
                    if keep {
                        buf.extend_from_slice(&(id as u32).to_le_bytes());
                        buf.extend_from_slice(&w.ordinal.to_le_bytes());
                        buf.push(w.window);
                        buf.extend_from_slice(&w.row.to_le_bytes());
                        buf.extend_from_slice(&digest);
                    } else {
                        std::hint::black_box(digest);
                    }
                })
                .unwrap_or_else(|e| panic!("book {id}: {}", e.0));
                (id, n, buf)
            })
        })
        .collect();
    let secs = t.elapsed().as_secs_f64();
    let windows: usize = per_book.iter().map(|b| b.1).sum();
    println!(
        "threads={} books={} windows={windows} secs={secs:.1} max_rss_mb={:.0}",
        rayon::current_num_threads(),
        per_book.len(),
        max_rss_mb()
    );
    if let Some(path) = out {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        for (_, _, buf) in &per_book {
            f.write_all(buf).unwrap();
        }
    }
}
