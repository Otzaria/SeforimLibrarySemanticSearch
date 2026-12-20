//! Errors, the wire format and owned buffers: the conventions every call shares.

use serde::de::DeserializeOwned;
use serde::Serialize;
use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::sync::atomic::{AtomicU32, Ordering};

/// Structured data as UTF-8 JSON (the default).
pub const SEM_WIRE_JSON: u32 = 0;
/// Structured data as MessagePack: maps with the JSON keys (rmp-serde, named).
pub const SEM_WIRE_MSGPACK: u32 = 1;

static WIRE_FORMAT: AtomicU32 = AtomicU32::new(SEM_WIRE_JSON);

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn wire_format() -> u32 {
    WIRE_FORMAT.load(Ordering::SeqCst)
}

pub(crate) fn set_wire_format(format: u32) -> Result<(), String> {
    match format {
        SEM_WIRE_JSON | SEM_WIRE_MSGPACK => {
            WIRE_FORMAT.store(format, Ordering::SeqCst);
            Ok(())
        }
        other => Err(format!("unknown wire format {other}")),
    }
}

pub(crate) fn last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

fn set_error(message: &str) {
    let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = text);
}

/// Runs `f`, catching panics; on error records the message and returns `fallback`. Clears the
/// thread's last error first, so a message after a call belongs to that call.
pub(crate) fn guard<T>(fallback: T, f: impl FnOnce() -> Result<T, String>) -> T {
    set_error("");
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            set_error(&message);
            fallback
        }
        Err(_) => {
            set_error("internal panic in the semantic engine");
            fallback
        }
    }
}

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// # Safety
/// `ptr` valid for `len` bytes, or null with any length treated as empty only when `len == 0`.
pub(crate) unsafe fn bytes_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if ptr.is_null() {
        return if len == 0 {
            Ok(&[])
        } else {
            Err("null pointer with a non-zero length".into())
        };
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

/// A request in the wire format.
///
/// # Safety
/// As [`bytes_arg`].
pub(crate) unsafe fn in_value<T: DeserializeOwned>(
    ptr: *const u8,
    len: usize,
) -> Result<T, String> {
    let bytes = bytes_arg(ptr, len)?;
    if wire_format() == SEM_WIRE_MSGPACK {
        rmp_serde::from_slice(bytes).map_err(|e| format!("bad request: {e}"))
    } else {
        serde_json::from_slice(bytes).map_err(|e| format!("bad request: {e}"))
    }
}

/// As [`in_value`]; no bytes (or blank JSON) is the default.
///
/// # Safety
/// As [`bytes_arg`].
pub(crate) unsafe fn in_value_or_default<T: DeserializeOwned + Default>(
    ptr: *const u8,
    len: usize,
) -> Result<T, String> {
    let bytes = bytes_arg(ptr, len)?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    in_value(ptr, len)
}

/// A result in the wire format, as owned bytes: `*out_len` is set and the pointer is freed
/// with `sem_bytes_free(ptr, len)`.
///
/// # Safety
/// `out_len` writable.
pub(crate) unsafe fn out_value<T: Serialize + ?Sized>(
    value: &T,
    out_len: *mut usize,
) -> Result<*mut u8, String> {
    if out_len.is_null() {
        return Err("null out_len".into());
    }
    let bytes = if wire_format() == SEM_WIRE_MSGPACK {
        rmp_serde::to_vec_named(value).map_err(err)?
    } else {
        serde_json::to_vec(value).map_err(err)?
    };
    let boxed = bytes.into_boxed_slice();
    *out_len = boxed.len();
    Ok(Box::into_raw(boxed) as *mut u8)
}

/// # Safety
/// `ptr, len` from [`out_value`], freed once.
pub(crate) unsafe fn free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}
