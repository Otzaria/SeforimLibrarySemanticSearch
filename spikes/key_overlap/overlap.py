"""Spike: how many windows of a recipe defined on seforim.db alone already have a published vector?

A key is the first bytes of SHA-256 of the exact text embedded, so a window whose text is byte-identical
to a text embedded for the published set has the same key, and its published vector can be reused on
the server without running the model. This measures that share.

Inputs: the published set's segment (its SLOT_KEYS section: one 8-byte key per stored vector) and the
key map the keys spike wrote (spikes/keys --sqlite).

usage: python overlap.py <segment.oxv> <keymap.db>
"""

import sqlite3
import struct
import sys

import numpy as np

seg, keymap = sys.argv[1], sys.argv[2]

with open(seg, "rb") as f:
    header = f.read(4096)
    assert header[:8] == b"OXVSEG\r\n", "not a segment"
    version = struct.unpack_from("<I", header, 8)[0]
    entries = {}
    for i in range(32):
        kind, flags, elem, off, length, count, crc = struct.unpack_from("<HHIQQQI", header, 224 + 40 * i)
        if kind:
            entries[kind] = (elem, off, length, count)
    elem, off, length, count = entries[0x0010]  # SLOT_KEYS
    f.seek(off)
    raw = f.read(elem * count)
published = np.frombuffer(raw, dtype=np.dtype((np.void, elem)))
# Compare on the first 8 bytes, as big-endian u64 (the key map stores i64 of the same 8 bytes).
pub8 = np.frombuffer(b"".join(bytes(k)[:8] for k in published[: len(published)]) if elem != 8 else raw, dtype=">u8")
pub8 = np.unique(pub8)

con = sqlite3.connect(f"file:{keymap}?mode=ro", uri=True)
rows = con.execute("SELECT key, win FROM key_line").fetchall()
keys = np.array([k & 0xFFFFFFFFFFFFFFFF for k, _ in rows], dtype=np.uint64)
wins = np.array([w for _, w in rows], dtype=np.uint8)
hit = np.isin(keys, pub8.astype(np.uint64))
distinct = np.unique(keys)
dhit = np.isin(distinct, pub8.astype(np.uint64))

print(f"segment_format={version} key_bytes={elem} published_vectors={count} published_distinct_keys={len(pub8)}")
print(f"recipe_windows={len(keys)} recipe_distinct_keys={len(distinct)}")
print(f"windows_with_published_vector={hit.sum()} ({100 * hit.mean():.1f}%)")
print(f"distinct_keys_with_published_vector={dhit.sum()} ({100 * dhit.mean():.1f}%)  to_embed={len(distinct) - dhit.sum()}")
print(f"first_windows_hit={100 * hit[wins == 0].mean():.1f}%  later_windows_hit={100 * hit[wins > 0].mean() if (wins > 0).any() else 0:.1f}%")

# Optional: books whose contentHash is the same in an older library (so also in the published set's
# library) isolate recipe disagreement from content change. Third argument: "id<TAB>contentHash" lines.
if len(sys.argv) > 3:
    old = {}
    for line in open(sys.argv[3]):
        i, h, *_ = line.split("\t")
        old[int(h)] = int(i)
    new = dict(con.execute("SELECT book, content_hash FROM book_state").fetchall())
    stable = np.array(sorted(b for b, h in new.items() if h in old), dtype=np.int64)
    books = np.array([b for (b,) in con.execute("SELECT book FROM key_line")], dtype=np.int64)
    m = np.isin(books, stable)
    lines_with_notes = set(r[0] for r in sqlite3.connect(f"file:{sys.argv[4]}?mode=ro", uri=True).execute(
        "SELECT DISTINCT l.bookId * 1000000 + l.lineIndex FROM line_note n JOIN line l ON l.id = n.lineId")) if len(sys.argv) > 4 else set()
    print(f"unchanged_books={len(stable)} windows={m.sum()} hit={100 * hit[m].mean():.1f}%  changed_books_hit={100 * hit[~m].mean():.1f}%")
    if lines_with_notes:
        lines = np.array([b * 1000000 + l for b, l in con.execute("SELECT book, line FROM key_line")], dtype=np.int64)
        n = np.isin(lines, np.array(sorted(lines_with_notes), dtype=np.int64))
        print(f"unchanged books, lines with notes: windows={(m & n).sum()} hit={100 * hit[m & n].mean():.1f}%; "
              f"lines without notes: hit={100 * hit[m & ~n].mean():.1f}%")
