//! C ABI over the semantic engine (`seforim_semantic`).
//!
//! Conventions, as in `seforim_search_native`:
//! - An engine is an opaque pointer: `sem_open` returns one (null on error), `sem_close`
//!   frees it. One engine may be searched from many threads at once.
//! - Text and requests cross as `ptr + len` (UTF-8; no terminator needed).
//! - Structured requests and results are JSON, or MessagePack after
//!   `sem_set_wire_format(SEM_WIRE_MSGPACK)` (process-wide, maps with the same keys).
//! - A structured result is owned bytes `ptr + *out_len`, freed with
//!   `sem_bytes_free(ptr, len)`; null on error.
//! - Status calls return 0, or -1 on error.
//! - After any error `sem_last_error()` holds the calling thread's message (NUL-terminated
//!   UTF-8, valid until that thread's next call; never freed).
//! - The host passes nothing about its books: no text, no ids, no hashes. The engine never
//!   opens `seforim.db`; `sem_library_version` says which library version its data is for,
//!   and the host compares it with its own. Book ids in filters and results are u64 in
//!   `0..=i64::MAX` (`seforim.db` rowids).

mod engine;
pub mod resolver;
pub mod update;
mod wire;

pub use engine::{
    install, vectors_info, CompactRequest, Engine, InstallRequest, OpenRequest, SearchHit,
    SearchRequest, SearchResponse, SimilarRequest, TextsRequest, LINE_TEXT_VERSION, MAX_K,
};
pub use update::{Update, UpdateRequest};
pub use wire::{SEM_WIRE_JSON, SEM_WIRE_MSGPACK};

use std::ffi::c_char;
use std::ptr;
use wire::{guard, in_value, in_value_or_default, out_value};

/// Bumped on every change to a function, a request or a result the hosts read. The bindings
/// carry the value they were built for and refuse another.
pub const SEM_ABI_VERSION: u32 = 1;

#[no_mangle]
pub extern "C" fn sem_abi_version() -> u32 {
    SEM_ABI_VERSION
}

/// The crate version, for diagnostics. Static; never freed.
#[no_mangle]
pub extern "C" fn sem_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The calling thread's last error ("" when the last call succeeded).
#[no_mangle]
pub extern "C" fn sem_last_error() -> *const c_char {
    wire::last_error()
}

/// `SEM_WIRE_JSON` (0, the default) or `SEM_WIRE_MSGPACK` (1). Set once at startup, before
/// any structured call. 0, or -1 for an unknown format.
#[no_mangle]
pub extern "C" fn sem_set_wire_format(format: u32) -> i32 {
    guard(-1, || wire::set_wire_format(format).map(|()| 0))
}

#[no_mangle]
pub extern "C" fn sem_wire_format() -> u32 {
    wire::wire_format()
}

/// Frees a structured result.
///
/// # Safety
/// `data, len` as a call of this library returned them, freed once.
#[no_mangle]
pub unsafe extern "C" fn sem_bytes_free(data: *mut u8, len: usize) {
    wire::free_bytes(data, len)
}

/// Opens an installed vector set. Request:
/// `{"vectors_dir", "model_path", "model_json"?, "onnx_runtime"?, "line_text_version"?,
/// "scan_threads"?}`: the set and the query model, nothing about the host's library.
///
/// # Safety
/// `request` valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sem_open(request: *const u8, len: usize) -> *mut Engine {
    guard(ptr::null_mut(), || {
        let request: OpenRequest = in_value(request, len)?;
        Ok(Box::into_raw(Box::new(Engine::open(request)?)))
    })
}

/// Closes an engine; null is ignored.
///
/// # Safety
/// `engine` from `sem_open`, closed once, used by no other thread meanwhile.
#[no_mangle]
pub unsafe extern "C" fn sem_close(engine: *mut Engine) {
    if !engine.is_null() {
        guard((), || {
            drop(Box::from_raw(engine));
            Ok(())
        })
    }
}

/// The library version the open data is for (the newest installed release's), or -1 on
/// error. The host compares it with its `seforim.db` and pauses or filters results.
///
/// # Safety
/// `engine` live.
#[no_mangle]
pub unsafe extern "C" fn sem_library_version(engine: *const Engine) -> i64 {
    guard(-1, || {
        let engine = engine.as_ref().ok_or("null engine")?;
        Ok(i64::from(engine.library_version()?))
    })
}

/// Starts a check for updates on its own thread: reads the release index at `index_url`,
/// downloads the smallest set of packages that reaches its latest library version into the
/// set's `incoming/` (resumable), checks each file's SHA-256 and installs them. Request:
/// `{"vectors_dir", "model_path", "model_json"?, "line_text_version"?, "index_url"}`. Null on
/// a bad request. Poll with `sem_update_progress`, stop with `sem_update_cancel`, end with
/// `sem_update_wait`, free with `sem_update_free`. An open engine sees the new data after
/// `sem_reload`.
///
/// # Safety
/// `request` valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sem_check_for_updates(request: *const u8, len: usize) -> *mut Update {
    guard(ptr::null_mut(), || {
        let request: UpdateRequest = in_value(request, len)?;
        Ok(Box::into_raw(Box::new(Update::start(request))))
    })
}

/// A snapshot: `{"state": "running"|"done"|"failed"|"cancelled", "phase", "current_version",
/// "latest_version", "packages_total", "packages_done", "bytes_total", "bytes_done", "error"}`.
///
/// # Safety
/// `update` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_update_progress(
    update: *const Update,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let update = update.as_ref().ok_or("null update")?;
        out_value(&update.progress(), out_len)
    })
}

/// Asks the check to stop at its next block; it leaves the installed data as it was.
///
/// # Safety
/// `update` live.
#[no_mangle]
pub unsafe extern "C" fn sem_update_cancel(update: *const Update) -> i32 {
    guard(-1, || {
        update.as_ref().ok_or("null update")?.cancel();
        Ok(0)
    })
}

/// Blocks until the check ends. Its outcome: `{"updated", "from", "to", "packages": [{"from",
/// "to", "bytes"}], "downloaded_bytes"}`; null with the error when it failed or was
/// cancelled ("cancelled").
///
/// # Safety
/// `update` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_update_wait(update: *const Update, out_len: *mut usize) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let update = update.as_ref().ok_or("null update")?;
        out_value(&update.wait()?, out_len)
    })
}

/// Frees a check; one still running is cancelled and waited for. Null is ignored.
///
/// # Safety
/// `update` from `sem_check_for_updates`, freed once.
#[no_mangle]
pub unsafe extern "C" fn sem_update_free(update: *mut Update) {
    if !update.is_null() {
        guard((), || {
            drop(Box::from_raw(update));
            Ok(())
        })
    }
}

/// Opens the generation `CURRENT` names now: `{"reloaded", "generation"}`.
///
/// # Safety
/// `engine` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_reload(engine: *const Engine, out_len: *mut usize) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        out_value(&engine.reload()?, out_len)
    })
}

/// Compacts the set when the policy asks, then reloads. Policy (empty = defaults):
/// `{"max_delta_ratio", "max_segments", "max_dead_ratio", "min_free_space_factor",
/// "refresh_hints", "force"}`, each optional. Result: the compaction report.
///
/// # Safety
/// `engine` live; `policy` valid for `len` bytes; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_compact(
    engine: *const Engine,
    policy: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let policy: CompactRequest = in_value_or_default(policy, len)?;
        out_value(&engine.compact(policy)?, out_len)
    })
}

/// The open set: generation, library version, counts, model.
///
/// # Safety
/// `engine` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_info(engine: *const Engine, out_len: *mut usize) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        out_value(&engine.info()?, out_len)
    })
}

/// Searches: `{"query", "k"?, "offset"?, "books"?: [book.id]}`. Result: `{"hits": [{"book_id",
/// "line_index", "window", "score"}], "generation", "semantic_available",
/// "fallback_reason", "latency_ms"}`. A search the resolver cannot serve returns no hits and
/// says why in `fallback_reason`.
///
/// # Safety
/// `engine` live; `request` valid for `len` bytes; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_search(
    engine: *const Engine,
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let request: SearchRequest = in_value(request, len)?;
        out_value(&engine.search(&request)?, out_len)
    })
}

/// Lines like a line of the library, by its stored vector (no text crosses):
/// `{"book_id", "line_index", "k"?, "books"?: [book.id]}`. The line itself is left out.
/// Result as `sem_search`'s.
///
/// # Safety
/// As `sem_search`.
#[no_mangle]
pub unsafe extern "C" fn sem_similar(
    engine: *const Engine,
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let request: SimilarRequest = in_value(request, len)?;
        out_value(&engine.similar(&request)?, out_len)
    })
}

/// Vectors of texts in the open model: `{"texts", "as_passage"?}` -> `{"vectors",
/// "as_passage"}`. For hosts that compare passages themselves (Otzaria's plugin API).
///
/// # Safety
/// As `sem_search`.
#[no_mangle]
pub unsafe extern "C" fn sem_embed(
    engine: *const Engine,
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let request: TextsRequest = in_value(request, len)?;
        out_value(&engine.embed(&request)?, out_len)
    })
}

/// Each text's length as a query: `{"texts"}` -> `{"counts", "query_max_tokens",
/// "overhead_tokens"}`.
///
/// # Safety
/// As `sem_search`.
#[no_mangle]
pub unsafe extern "C" fn sem_query_tokens(
    engine: *const Engine,
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let request: TextsRequest = in_value(request, len)?;
        out_value(&engine.query_tokens(&request)?, out_len)
    })
}

/// What is installed in a set directory, without opening it: `{"vectors_dir"}` ->
/// `{"installed", "generation"?, "library_version"?, ...}`.
///
/// # Safety
/// `request` valid for `len` bytes; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_vectors_info(
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    #[derive(serde::Deserialize)]
    struct Dir {
        vectors_dir: std::path::PathBuf,
    }
    guard(ptr::null_mut(), || {
        let request: Dir = in_value(request, len)?;
        out_value(&vectors_info(&request.vectors_dir)?, out_len)
    })
}

/// Reads every block of the open set against its checksums (slow: the whole set).
///
/// # Safety
/// `engine` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_verify(engine: *const Engine, out_len: *mut usize) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        out_value(&engine.verify()?, out_len)
    })
}

/// Frees the fallback generation's disk, only while the open generation is still current.
///
/// # Safety
/// `engine` live; `out_len` writable.
#[no_mangle]
pub unsafe extern "C" fn sem_retire_previous(
    engine: *const Engine,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        out_value(&engine.retire_previous()?, out_len)
    })
}

/// Diagnostics: the scan's hits before resolution, as `sem_search` takes its request.
/// Result: `{"generation", "hits": [{"key", "score", "window", "records": [{"book",
/// "book_id", "line_index", "window"}]}]}`. Records are where each text was when the set
/// was built, not live lines.
///
/// # Safety
/// As `sem_search`.
#[no_mangle]
pub unsafe extern "C" fn sem_debug_scan(
    engine: *const Engine,
    request: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    guard(ptr::null_mut(), || {
        let engine = engine.as_ref().ok_or("null engine")?;
        let request: SearchRequest = in_value(request, len)?;
        out_value(&engine.debug_scan(&request)?, out_len)
    })
}
