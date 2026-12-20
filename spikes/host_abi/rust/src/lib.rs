//! The ABI shape: opaque handle, UTF-8 (ptr, len) in, an owned byte buffer out (JSON here; the
//! product may use MessagePack, as both hosts already do with other native libraries), one free
//! function, a thread-local last error. Nothing host-specific: C#, Dart, C, Python all bind it.

use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::sync::Mutex;

pub const ABI_VERSION: u32 = 1;

pub struct Library {
    db: Mutex<Connection>,
}

#[derive(Serialize)]
struct Hit {
    book_id: i64,
    line_index: i64,
    score: f32,
}

thread_local! { static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default()); }

fn fail(msg: String) {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(msg).unwrap_or_default());
}

unsafe fn utf8<'a>(p: *const u8, len: usize) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    std::str::from_utf8(std::slice::from_raw_parts(p, len)).ok()
}

#[no_mangle]
pub extern "C" fn slss_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn slss_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Opens a library: the path of seforim.db (the vector store directory would be the second argument).
#[no_mangle]
pub unsafe extern "C" fn slss_open(db: *const u8, db_len: usize) -> *mut Library {
    let Some(path) = utf8(db, db_len) else {
        fail("path is not UTF-8".into());
        return std::ptr::null_mut();
    };
    match Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY) {
        Ok(c) => Box::into_raw(Box::new(Library { db: Mutex::new(c) })),
        Err(e) => {
            fail(e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn slss_close(lib: *mut Library) {
    if !lib.is_null() {
        drop(Box::from_raw(lib));
    }
}

/// Searches and returns JSON hits `[{book_id, line_index, score}]`. In the spike the "search" is a
/// stand-in (the first k lines of the book whose title equals the query); what is real is the
/// shape: hits resolved to the live (book.id, lineIndex) of this seforim.db.
#[no_mangle]
pub unsafe extern "C" fn slss_search(lib: *const Library, q: *const u8, q_len: usize, k: u32, out_len: *mut usize) -> *mut u8 {
    let (Some(lib), Some(query)) = (lib.as_ref(), utf8(q, q_len)) else {
        fail("bad arguments".into());
        return std::ptr::null_mut();
    };
    let db = lib.db.lock().unwrap();
    let hits: rusqlite::Result<Vec<Hit>> = (|| {
        let mut st = db.prepare(
            "SELECT l.bookId, l.lineIndex FROM line l JOIN book b ON b.id = l.bookId WHERE b.title = ?1 ORDER BY l.lineIndex LIMIT ?2",
        )?;
        let rows = st.query_map(rusqlite::params![query, k], |r| Ok(Hit { book_id: r.get(0)?, line_index: r.get(1)?, score: 1.0 }))?;
        rows.collect()
    })();
    match hits {
        Ok(h) => {
            let mut v = serde_json::to_vec(&h).unwrap().into_boxed_slice();
            *out_len = v.len();
            let p = v.as_mut_ptr();
            std::mem::forget(v);
            p
        }
        Err(e) => {
            fail(e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn slss_free(p: *mut u8, len: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)));
    }
}
