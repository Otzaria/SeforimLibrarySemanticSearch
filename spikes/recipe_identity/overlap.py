"""Share of the kept recipe's windows that already have a published vector.

usage: python overlap.py <segment.oxv> <records.bin from recipe-identity> [old_books.tsv seforim.db]
"""

import sqlite3
import struct
import sys

import numpy as np

seg, recs = sys.argv[1], sys.argv[2]
with open(seg, "rb") as f:
    header = f.read(4096)
    assert header[:8] == b"OXVSEG\r\n"
    for i in range(32):
        kind, flags, elem, off, length, count, crc = struct.unpack_from("<HHIQQQI", header, 224 + 40 * i)
        if kind == 0x0010:
            break
    f.seek(off)
    published = np.unique(np.frombuffer(f.read(elem * count), dtype=">u8").astype(np.uint64))
r = np.fromfile(recs, dtype=np.dtype([("book", "<u4"), ("ordinal", "<u4"), ("window", "u1"), ("row", "<u4"), ("sha", "V32")]))
keys = np.frombuffer(r["sha"].tobytes(), dtype=">u8").reshape(-1, 4)[:, 0].astype(np.uint64)
hit = np.isin(keys, published)
distinct = np.unique(keys)
dhit = np.isin(distinct, published)
print(f"published_keys={len(published)} windows={len(keys)} distinct_keys={len(distinct)}")
print(f"windows_with_vector={hit.sum()} ({100 * hit.mean():.2f}%) distinct_with_vector={dhit.sum()} ({100 * dhit.mean():.2f}%) to_embed={len(distinct) - dhit.sum()}")
if len(sys.argv) > 4:
    old = {int(l.split("\t")[1]) for l in open(sys.argv[3])}
    con = sqlite3.connect(f"file:{sys.argv[4]}?mode=ro", uri=True)
    stable = np.array([b for b, h in con.execute("SELECT id, contentHash FROM book") if h in old], dtype=np.uint32)
    m = np.isin(r["book"], stable)
    print(f"books_unchanged_since_v42: windows={m.sum()} with_vector={100 * hit[m].mean():.2f}%; changed books: {100 * hit[~m].mean():.2f}%")
