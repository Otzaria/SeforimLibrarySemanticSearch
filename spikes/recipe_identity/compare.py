"""Hold seforim-text's windows against the old build's plan, window by window. Prints counts only.

The old side is the build machine's own plan (`export_semantic_plan`, records.bin OXVREC2 +
books.json) of an index built by the app's own indexing (`add_library_books`). The new side is
`recipe-identity --out`. A window is identical when (book, ordinal, window) match and so does
the SHA-256 of its text.

usage: python compare.py <plan dir> <new records.bin>
"""

import json
import sys

import numpy as np

plan, new_path = sys.argv[1], sys.argv[2]
books = json.load(open(f"{plan}/books.json"))
book_id = np.array([int(b.split(":")[1]) for b in books], dtype=np.int64)

raw = open(f"{plan}/records.bin", "rb").read()
assert raw[:8] == b"OXVREC2\n", raw[:8]
count = int.from_bytes(raw[8:16], "little")
old = np.frombuffer(raw, offset=16, count=count, dtype=np.dtype([
    ("book", "<u4"), ("ordinal", "<u4"), ("window", "u1"), ("flags", "u1"), ("pad", "u2"), ("sha", "V32")]))
new = np.fromfile(new_path, dtype=np.dtype([
    ("book", "<u4"), ("ordinal", "<u4"), ("window", "u1"), ("row", "<u4"), ("sha", "V32")]))


def keyed(book, ordinal, window):
    return (book.astype(np.uint64) << np.uint64(40)) | (ordinal.astype(np.uint64) << np.uint64(8)) | window.astype(np.uint64)


ok = book_id[old["book"]]
old_pos = keyed(ok, old["ordinal"], old["window"])
new_pos = keyed(new["book"].astype(np.int64), new["ordinal"], new["window"])
o = np.argsort(old_pos, kind="stable")
n = np.argsort(new_pos, kind="stable")
old_pos, old_sha = old_pos[o], old["sha"][o]
new_pos, new_sha = new_pos[n], new["sha"][n]

common, io, inn = np.intersect1d(old_pos, new_pos, assume_unique=False, return_indices=True)
same = (old_sha[io] == new_sha[inn])
only_old = len(old_pos) - len(common)
only_new = len(new_pos) - len(common)
print(f"old_windows={len(old_pos)} new_windows={len(new_pos)} same_position={len(common)}")
print(f"identical={int(same.sum())} text_differs={int((~same).sum())} only_in_old={only_old} only_in_new={only_new}")
print(f"identical_share={100 * same.sum() / max(len(old_pos), 1):.4f}%")
if (~same).any() or only_old or only_new:
    bad = common[~same]
    books_bad = np.unique(bad >> np.uint64(40))
    print(f"books_with_differences={len(books_bad)} first_book_ids={books_bad[:10].tolist()}")
