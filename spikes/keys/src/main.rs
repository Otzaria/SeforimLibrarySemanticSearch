//! Spike: compute every embedded window's content key from `seforim.db` alone.
//!
//! What it measures: the device-side cost of the candidate key design: read a book's lines
//! and notes, decompress (zstd with the database's dictionary), clean, split into windows,
//! hash. Optionally writes the key map (`key -> (bookId, lineIndex, window)`) to SQLite.
//!
//! The recipe here is a candidate (HTML stripped, NFKC, no nikud/teamim, whitespace collapsed;
//! one window per line, short lines take balanced neighbour context inside their section, long
//! lines get overlapping 512-char windows, notes windowed on their own). Its cost is what the
//! final recipe will cost to within a small factor: decompression, a pass over the characters
//! and SHA-256 dominate.
//!
//! usage: slss-spike-keys <seforim.db> [--threads N] [--books id,id,..] [--repeat R]
//!                        [--sqlite out.db] [--limit-books N]

use rayon::prelude::*;
use rusqlite::{params, Connection, OpenFlags};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

const MIN_EMBEDDABLE: usize = 5;
const MIN_MEANINGFUL: usize = 20;
const CONTEXT_LINES: usize = 2;
const CAP: usize = 512;
const WINDOW: usize = 512;
const OVERLAP: usize = 128;
const MAX_WINDOWS: usize = 255;

type Key = [u8; 16];

#[derive(Clone, Copy)]
struct Rec {
    key: Key,
    book: u32,
    line: u32,
    window: u8,
}

struct Ctx {
    conn: Connection,
    dict: zstd::dict::DecoderDictionary<'static>,
}

thread_local! {
    static CTX: RefCell<Option<Ctx>> = const { RefCell::new(None) };
}

static mut DB_PATH: String = String::new();

fn open_ctx() -> Ctx {
    #[allow(static_mut_refs)]
    let path = unsafe { DB_PATH.clone() };
    let conn = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX).unwrap();
    conn.pragma_update(None, "cache_size", -16_000).unwrap(); // 16 MB page cache per connection
    conn.pragma_update(None, "mmap_size", 0).unwrap();
    let raw: Vec<u8> = conn.query_row("SELECT dict FROM zstd_dict ORDER BY id LIMIT 1", [], |r| r.get(0)).unwrap();
    Ctx { conn, dict: zstd::dict::DecoderDictionary::copy(&raw) }
}

fn decode(dec: &mut zstd::bulk::Decompressor, blob: &[u8]) -> String {
    if blob.len() >= 4 && blob[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        let cap = zstd::zstd_safe::get_frame_content_size(blob).ok().flatten().unwrap_or(1 << 20) as usize;
        let out = dec.decompress(blob, cap.max(1)).expect("zstd frame");
        String::from_utf8(out).expect("utf8")
    } else {
        String::from_utf8_lossy(blob).into_owned()
    }
}

/// HTML tags out, NFKC, nikud/teamim out (U+0591..U+05C7), whitespace collapsed, Hebrew quotes to ASCII.
fn clean(text: &str) -> String {
    let mut no_tags = String::with_capacity(text.len());
    let mut in_tag = false;
    for c in text.chars() {
        match (in_tag, c) {
            (false, '<') => in_tag = true,
            (true, '>') => {
                in_tag = false;
                no_tags.push(' ');
            }
            (false, _) => no_tags.push(c),
            _ => {}
        }
    }
    let mut out = String::with_capacity(no_tags.len());
    let mut ws = false;
    for c in no_tags.nfkc() {
        if ('\u{0591}'..='\u{05c7}').contains(&c) {
            continue;
        }
        if c.is_whitespace() {
            ws = !out.is_empty();
            continue;
        }
        if ws {
            out.push(' ');
            ws = false;
        }
        out.push(match c {
            '״' => '"',
            '׳' => '\'',
            _ => c,
        });
    }
    out
}

fn word_prefix_end(chars: &[char], cap: usize) -> usize {
    if chars.len() <= cap {
        return chars.len();
    }
    if cap == 0 {
        return 0;
    }
    if chars[cap].is_whitespace() || chars[cap - 1].is_whitespace() {
        return cap;
    }
    (1..cap).rev().find(|&at| chars[at].is_whitespace()).unwrap_or(cap)
}

fn spans_with_overlap(chars: &[char], first: usize, length: usize, overlap: usize, max: usize) -> Vec<(usize, usize)> {
    let mut out = vec![(0, word_prefix_end(chars, first))];
    while let Some(&(ps, pe)) = out.last() {
        if pe >= chars.len() || out.len() >= max {
            break;
        }
        let mut start = pe.saturating_sub(overlap).max(ps + 1);
        if start > 0 && !chars[start - 1].is_whitespace() {
            if let Some(sp) = (start..pe).find(|&at| chars[at].is_whitespace()) {
                start = sp + 1;
            }
        }
        let mut end = start + word_prefix_end(&chars[start..], length);
        if end <= pe {
            start = pe;
            end = start + word_prefix_end(&chars[start..], length);
        }
        if end <= pe {
            break;
        }
        out.push((start, end));
    }
    out
}

fn balanced_context(lines: &[&str], anchor: usize, cap: usize) -> String {
    let center = lines[anchor].trim();
    let center_len = center.chars().count();
    if center_len >= cap {
        let chars: Vec<char> = center.chars().collect();
        return chars[..word_prefix_end(&chars, cap)].iter().collect();
    }
    let before: Vec<char> = lines[..anchor].join(" ").trim().chars().collect();
    let after: Vec<char> = lines[anchor + 1..].join(" ").trim().chars().collect();
    let remaining = cap - center_len;
    let preceding = |budget: usize| -> String {
        if budget <= 1 || before.is_empty() {
            return String::new();
        }
        let mut start = before.len().saturating_sub(budget - 1);
        if start > 0 && !before[start - 1].is_whitespace() {
            if let Some(sp) = (start..before.len()).find(|&i| before[i].is_whitespace()) {
                start = sp + 1;
            }
        }
        before[start..].iter().collect::<String>().trim().to_string()
    };
    let following = |budget: usize| -> String {
        if budget <= 1 || after.is_empty() {
            return String::new();
        }
        after[..word_prefix_end(&after, budget - 1)].iter().collect::<String>().trim().to_string()
    };
    let cost = |t: &str| t.chars().count() + usize::from(!t.is_empty());
    let mut left = preceding(remaining / 2);
    let mut right = following(remaining - cost(&left));
    left = preceding(remaining - cost(&right));
    right = following(remaining - cost(&left));
    [left.as_str(), center, right.as_str()].into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Every window `texts[i]` embeds as (main text only).
fn windows_of(texts: &[String], sections: &[u32], i: usize, out: &mut Vec<String>) {
    let text = texts[i].trim();
    let n = text.chars().count();
    if n < MIN_EMBEDDABLE {
        return;
    }
    let first: String = if n < MIN_MEANINGFUL {
        let s = sections[i];
        let mut a = i;
        for _ in 0..CONTEXT_LINES {
            if a == 0 || sections[a - 1] != s {
                break;
            }
            a -= 1;
        }
        let mut b = i;
        for _ in 0..CONTEXT_LINES {
            if b + 1 >= texts.len() || sections[b + 1] != s {
                break;
            }
            b += 1;
        }
        let ctx: Vec<&str> = texts[a..=b].iter().map(String::as_str).collect();
        balanced_context(&ctx, i - a, CAP)
    } else {
        let chars: Vec<char> = text.chars().collect();
        chars[..word_prefix_end(&chars, CAP)].iter().collect()
    };
    out.push(first);
    if n < MIN_MEANINGFUL || n <= CAP {
        return;
    }
    let chars: Vec<char> = text.chars().collect();
    for (s, e) in spans_with_overlap(&chars, CAP, WINDOW, OVERLAP, MAX_WINDOWS).into_iter().skip(1) {
        let piece: String = chars[s..e].iter().collect::<String>().trim().to_string();
        if !piece.is_empty() && !out.contains(&piece) {
            out.push(piece);
        }
    }
}

fn key_of(text: &str) -> Key {
    let d = Sha256::digest(text.as_bytes());
    let mut k = [0u8; 16];
    k.copy_from_slice(&d[..16]);
    k
}

struct BookOut {
    lines: usize,
    chars: usize,
    recs: Vec<Rec>,
    secs: f64,
}

fn book_keys(book: u32, keep: bool) -> BookOut {
    CTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        let ctx = slot.get_or_insert_with(open_ctx);
        let t = Instant::now();
        let mut dec = zstd::bulk::Decompressor::with_prepared_dictionary(&ctx.dict).unwrap();
        let mut texts = Vec::new();
        let mut sections = Vec::new();
        let mut raw_chars = 0usize;
        {
            let mut st = ctx
                .conn
                .prepare_cached("SELECT c.content FROM line l JOIN line_content c ON c.id = l.id WHERE l.bookId = ?1 ORDER BY l.lineIndex")
                .unwrap();
            let mut rows = st.query(params![book]).unwrap();
            let mut section = 0u32;
            while let Some(r) = rows.next().unwrap() {
                let blob = r.get_ref(0).unwrap();
                let bytes = match blob {
                    rusqlite::types::ValueRef::Blob(b) | rusqlite::types::ValueRef::Text(b) => b,
                    _ => &[][..],
                };
                let html = decode(&mut dec, bytes);
                raw_chars += html.len();
                if html.trim_start().starts_with("<h") {
                    section = texts.len() as u32;
                }
                sections.push(section);
                texts.push(clean(&html));
            }
        }
        let mut notes: Vec<Vec<String>> = vec![Vec::new(); texts.len()];
        {
            let mut st = ctx
                .conn
                .prepare_cached("SELECT l.lineIndex, n.body FROM line_note n JOIN line l ON l.id = n.lineId WHERE l.bookId = ?1 ORDER BY l.lineIndex, n.noteIndex")
                .unwrap();
            let mut rows = st.query(params![book]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                let li: i64 = r.get(0).unwrap();
                let bytes = match r.get_ref(1).unwrap() {
                    rusqlite::types::ValueRef::Blob(b) | rusqlite::types::ValueRef::Text(b) => b,
                    _ => &[][..],
                };
                let body = decode(&mut dec, bytes);
                raw_chars += body.len();
                if let Some(v) = notes.get_mut(li as usize) {
                    v.push(clean(&body));
                }
            }
        }
        let mut recs = Vec::new();
        let mut wins = Vec::new();
        for i in 0..texts.len() {
            wins.clear();
            windows_of(&texts, &sections, i, &mut wins);
            for note in &notes[i] {
                let one = [note.clone()];
                windows_of(&one, &[0], 0, &mut wins);
            }
            wins.truncate(MAX_WINDOWS);
            for (w, text) in wins.iter().enumerate() {
                let key = key_of(text);
                if keep {
                    recs.push(Rec { key, book, line: i as u32, window: w as u8 });
                } else {
                    std::hint::black_box(key);
                    recs.push(Rec { key, book: 0, line: 0, window: 0 });
                }
            }
        }
        let n = recs.len();
        if !keep {
            recs.clear();
            recs.shrink_to_fit();
            recs.reserve_exact(0);
            // keep only the count
            return BookOut { lines: texts.len(), chars: raw_chars, recs: vec![Rec { key: [0; 16], book: n as u32, line: 0, window: 0 }], secs: t.elapsed().as_secs_f64() };
        }
        BookOut { lines: texts.len(), chars: raw_chars, recs, secs: t.elapsed().as_secs_f64() }
    })
}

fn max_rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as f64;
    if cfg!(target_os = "macos") { v / 1048576.0 } else { v / 1024.0 }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let db = args.get(1).expect("usage: slss-spike-keys <seforim.db> [options]").clone();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let threads: usize = opt("--threads").map(|s| s.parse().unwrap()).unwrap_or(0);
    let repeat: usize = opt("--repeat").map(|s| s.parse().unwrap()).unwrap_or(1);
    let sqlite_out = opt("--sqlite");
    unsafe { DB_PATH = db.clone() };
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    }

    let main_conn = Connection::open_with_flags(&db, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let mut books: Vec<(u32, i64, i64)> = {
        let mut st = main_conn.prepare("SELECT id, totalLines, contentHash FROM book ORDER BY id").unwrap();
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap().map(Result::unwrap).collect()
    };
    if let Some(list) = opt("--books") {
        let want: Vec<u32> = list.split(',').map(|s| s.parse().unwrap()).collect();
        books.retain(|b| want.contains(&b.0));
    }
    if let Some(n) = opt("--limit-books") {
        books.truncate(n.parse().unwrap());
    }
    // Largest books first, so one long book does not finish the run alone.
    books.sort_by_key(|b| std::cmp::Reverse(b.1));
    let keep = sqlite_out.is_some();

    for rep in 0..repeat {
        let t = Instant::now();
        let outs: Vec<(u32, i64, BookOut)> = books.par_iter().map(|&(id, _, hash)| (id, hash, book_keys(id, keep))).collect();
        let compute = t.elapsed().as_secs_f64();
        let lines: usize = outs.iter().map(|o| o.2.lines).sum();
        let chars: usize = outs.iter().map(|o| o.2.chars).sum();
        let windows: usize = if keep { outs.iter().map(|o| o.2.recs.len()).sum() } else { outs.iter().map(|o| o.2.recs[0].book as usize).sum() };
        println!(
            "rep={rep} threads={} books={} lines={lines} windows={windows} raw_mb={:.0} compute_s={compute:.2} max_rss_mb={:.0}",
            rayon::current_num_threads(),
            outs.len(),
            chars as f64 / 1e6,
            max_rss_mb()
        );
        if books.len() <= 20 {
            for (id, _, o) in &outs {
                println!("  book={id} lines={} windows={} secs={:.4}", o.lines, if keep { o.recs.len() } else { o.recs[0].book as usize }, o.secs);
            }
        }
        if rep + 1 == repeat {
            if let Some(path) = &sqlite_out {
                let _ = std::fs::remove_file(path);
                let t = Instant::now();
                let mut out = Connection::open(path).unwrap();
                out.execute_batch(
                    "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536;
                     CREATE TABLE book_state(book INTEGER PRIMARY KEY, content_hash INTEGER NOT NULL);
                     CREATE TABLE key_line(book INTEGER NOT NULL, line INTEGER NOT NULL, win INTEGER NOT NULL, key INTEGER NOT NULL,
                                           PRIMARY KEY(book, line, win)) WITHOUT ROWID;",
                )
                .unwrap();
                let tx = out.transaction().unwrap();
                {
                    let mut ins = tx.prepare("INSERT INTO key_line VALUES (?1, ?2, ?3, ?4)").unwrap();
                    let mut bs = tx.prepare("INSERT INTO book_state VALUES (?1, ?2)").unwrap();
                    let mut sorted: Vec<&(u32, i64, BookOut)> = outs.iter().collect();
                    sorted.sort_by_key(|o| o.0);
                    for (id, hash, o) in sorted {
                        bs.execute(params![id, hash]).unwrap();
                        for r in &o.recs {
                            let k = i64::from_be_bytes(r.key[..8].try_into().unwrap());
                            ins.execute(params![r.book, r.line, r.window, k]).unwrap();
                        }
                    }
                }
                tx.commit().unwrap();
                let rows_s = t.elapsed().as_secs_f64();
                out.execute_batch("CREATE INDEX key_line_key ON key_line(key);").unwrap();
                let idx_s = t.elapsed().as_secs_f64() - rows_s;
                let distinct: i64 = out.query_row("SELECT count(DISTINCT key) FROM key_line", [], |r| r.get(0)).unwrap();
                drop(out);
                let size = std::fs::metadata(path).unwrap().len();
                println!(
                    "sqlite rows_s={rows_s:.1} index_s={idx_s:.1} distinct_keys={distinct} file_mb={:.0} max_rss_mb={:.0}",
                    size as f64 / 1048576.0,
                    max_rss_mb()
                );
            }
        }
    }
}
