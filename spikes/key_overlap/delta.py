"""Spike: the real size of a semantic delta between two library versions.

Given the distinct keys of an older library (raw big-endian u64, sorted; spikes/keys --sqlite on the
older seforim.db, then dumped) and the key map of a newer one, a delta ships:
  - a vector (FAISS standalone code: 2-byte list number + 256-byte SQ8 code) plus its 8-byte key for
    every key the newer library has and the older did not;
  - an 8-byte tombstone for every key the older library had and the newer does not.

usage: python delta.py <old_keys.u64> <new_keymap.db>
"""

import sqlite3
import sys

import numpy as np

old = np.fromfile(sys.argv[1], dtype=">u8").astype(np.uint64)
con = sqlite3.connect(f"file:{sys.argv[2]}?mode=ro", uri=True)
new = np.unique(np.array([k & 0xFFFFFFFFFFFFFFFF for (k,) in con.execute("SELECT key FROM key_line")], dtype=np.uint64))

added = np.setdiff1d(new, old, assume_unique=True)
removed = np.setdiff1d(old, new, assume_unique=True)
vec_bytes = len(added) * (258 + 8)
tomb_bytes = len(removed) * 8
print(f"old_distinct={len(old)} new_distinct={len(new)} added={len(added)} ({100 * len(added) / len(new):.1f}%) removed={len(removed)}")
print(f"delta_vectors_mb={vec_bytes / 2**20:.0f} tombstones_mb={tomb_bytes / 2**20:.1f} "
      f"full_set_mb={len(new) * 264 / 2**20:.0f} delta_share={100 * (vec_bytes + tomb_bytes) / (len(new) * 264):.1f}%")
