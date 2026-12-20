//! A stand-in host for the tools and spikes: reads `seforim.db` as the app does to show
//! text (row order, the zstd dictionaries, `line_note`) and passes the decoded rows and
//! notes to `seforim-text`. The reading half of otzaria_search_engine
//! `rust/src/line_source.rs` (7.6.2).

use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use seforim_text::{Book, Note, Window};
use std::collections::HashMap;

/// A row larger than this is refused, as the old reader refuses it.
const MAX_LINE_BYTES: u64 = 256 << 20;

#[derive(Debug)]
pub struct Error(pub String);

impl<E: std::fmt::Display> From<E> for Error {
    fn from(e: E) -> Self {
        Error(e.to_string())
    }
}

pub struct Library {
    conn: Connection,
    dicts: HashMap<u32, zstd::zstd_safe::DDict<'static>>,
    dctx: zstd::zstd_safe::DCtx<'static>,
    split: bool,
    notes: bool,
}

impl Library {
    pub fn open(path: &str) -> Result<Self, Error> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let has = |name: &str| -> Result<bool, Error> {
            Ok(conn
                .query_row(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
                    [name],
                    |_| Ok(()),
                )
                .optional()?
                .is_some())
        };
        let split = has("line_content")?;
        let notes = has("line_note")?
            && conn.query_row(
                "SELECT count(*) FROM pragma_table_info('line_note') \
                 WHERE name IN ('lineId', 'noteIndex', 'charPos', 'hasMarker', 'body')",
                [],
                |r| r.get::<_, i64>(0),
            )? == 5;
        let mut dicts = HashMap::new();
        if has("zstd_dict")? {
            let mut stmt = conn.prepare("SELECT dict FROM zstd_dict")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let bytes: Vec<u8> = row.get(0)?;
                let id = zstd::zstd_safe::get_dict_id_from_dict(&bytes).map_or(0, |id| id.get());
                let ddict = zstd::zstd_safe::DDict::try_create(&bytes)
                    .ok_or_else(|| Error("ZSTD_createDDict failed".into()))?;
                dicts.insert(id, ddict);
            }
        }
        let dctx = zstd::zstd_safe::DCtx::try_create()
            .ok_or_else(|| Error("ZSTD_createDCtx failed".into()))?;
        Ok(Self {
            conn,
            dicts,
            dctx,
            split,
            notes,
        })
    }

    /// The book's ids in catalogue order.
    pub fn book_ids(&self) -> Result<Vec<i64>, Error> {
        let mut stmt = self.conn.prepare("SELECT id FROM book ORDER BY id")?;
        let ids = stmt
            .query_map([], |r| r.get(0))?
            .collect::<Result<_, _>>()?;
        Ok(ids)
    }

    /// The book's rows.
    pub fn line_count(&self, book_id: i64) -> Result<u32, Error> {
        let n: i64 = self
            .conn
            .prepare_cached("SELECT count(*) FROM line WHERE bookId = ?1")?
            .query_row([book_id], |r| r.get(0))?;
        Ok(n as u32)
    }

    /// The book's windows: its notes read whole, its rows streamed into the recipe. `None`
    /// for a book with no text.
    pub fn for_each_window(
        &mut self,
        book_id: i64,
        f: impl FnMut(Window),
    ) -> Result<Option<Book>, Error> {
        let notes = self.notes(book_id)?;
        let sql = if self.split {
            "SELECT lc.content FROM line l LEFT JOIN line_content lc ON lc.id = l.id \
             WHERE l.bookId = ?1 ORDER BY l.lineIndex, l.id"
        } else {
            "SELECT content FROM line WHERE bookId = ?1 ORDER BY lineIndex, id"
        };
        let Self {
            conn, dicts, dctx, ..
        } = self;
        let mut stmt = conn.prepare_cached(sql)?;
        let mut q = stmt.query([book_id])?;
        let mut failed = None;
        let rows = std::iter::from_fn(|| {
            let row = match q.next() {
                Ok(row) => row?,
                Err(e) => {
                    failed = Some(Error::from(e));
                    return None;
                }
            };
            let bytes = match row.get_ref(0) {
                Ok(ValueRef::Blob(frame)) => decode(dicts, dctx, frame),
                Ok(ValueRef::Text(b)) => Ok(b.to_vec()),
                Ok(ValueRef::Null) => Ok(Vec::new()),
                Ok(_) => Err(Error("a row that is neither TEXT nor BLOB".into())),
                Err(e) => Err(e.into()),
            };
            bytes.map_err(|e| failed = Some(e)).ok()
        });
        let windows = seforim_text::book_windows(rows, notes, f);
        if let Some(e) = failed {
            return Err(e);
        }
        windows.map_err(|e| Error(e.0))
    }

    /// The book's `line_note` rows in `(lineIndex, noteIndex)` order, bodies decoded.
    fn notes(&mut self, book_id: i64) -> Result<Vec<Note>, Error> {
        let mut notes = Vec::new();
        if !self.notes {
            return Ok(notes);
        }
        let Self {
            conn, dicts, dctx, ..
        } = self;
        let mut stmt = conn.prepare_cached(
            "SELECT l.lineIndex, n.noteIndex, n.charPos, n.hasMarker, n.body \
             FROM line l JOIN line_note n ON n.lineId = l.id \
             WHERE l.bookId = ?1 ORDER BY l.lineIndex, n.noteIndex",
        )?;
        let mut q = stmt.query([book_id])?;
        while let Some(row) = q.next()? {
            let (ValueRef::Integer(line_index), ValueRef::Integer(note_index)) =
                (row.get_ref(0)?, row.get_ref(1)?)
            else {
                continue;
            };
            let body = match row.get_ref(4)? {
                ValueRef::Null => continue,
                ValueRef::Text(b) => b.to_vec(),
                ValueRef::Blob(b) => decode(dicts, dctx, b)?,
                _ => return Err(Error("a note body that is neither TEXT nor BLOB".into())),
            };
            let char_pos = match row.get_ref(2)? {
                ValueRef::Integer(c) => Some(c),
                _ => None,
            };
            let has_marker = match row.get_ref(3)? {
                ValueRef::Integer(0) => false,
                ValueRef::Integer(1) => true,
                other => {
                    return Err(Error(format!(
                        "book {book_id} note {note_index} hasMarker {other:?}"
                    )))
                }
            };
            notes.push(Note {
                line_index,
                char_pos,
                has_marker,
                body,
            });
        }
        Ok(notes)
    }
}

fn decode(
    dicts: &HashMap<u32, zstd::zstd_safe::DDict<'static>>,
    dctx: &mut zstd::zstd_safe::DCtx<'static>,
    frame: &[u8],
) -> Result<Vec<u8>, Error> {
    let size = match zstd::zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) if size <= MAX_LINE_BYTES => size as usize,
        other => {
            return Err(Error(format!(
                "invalid zstd frame (content size {other:?})"
            )))
        }
    };
    // SAFETY: reads at most `frame.len()` bytes of a valid slice.
    let dict_id = unsafe {
        zstd::zstd_safe::zstd_sys::ZSTD_getDictID_fromFrame(frame.as_ptr().cast(), frame.len())
    };
    let ddict = dicts
        .get(&dict_id)
        .ok_or_else(|| Error(format!("missing zstd dictionary {dict_id}")))?;
    let mut out: Vec<u8> = Vec::with_capacity(size);
    dctx.decompress_using_ddict(&mut out, frame, ddict)
        .map_err(|code| {
            Error(format!(
                "zstd decode failed: {}",
                zstd::zstd_safe::get_error_name(code)
            ))
        })?;
    Ok(out)
}
