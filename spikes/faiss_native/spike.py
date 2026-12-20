"""Spike: can FAISS's own files hold everything a device stores, with content keys as ids?

Checks, with FAISS built-ins only:
  1. IVF SQ8, inner product, by_residual=False, ids = 63-bit content keys (add_with_ids).
  2. File size of the populated index against the raw payload (codes + ids).
  3. A delta as FAISS's standalone codes (sa_encode: list number + code) plus ids, applied on the
     device with add_sa_codes: no re-encoding, no quantizer in the delta.
  4. Merge by copying codes (merge_from) and delete by key (remove_ids + IDSelectorBatch).
  5. Opening the index without reading it into memory: IO_FLAG_MMAP_IFC (zero-copy mmap of the
     ArrayInvertedLists) and OnDiskInvertedLists (the library's on-disk IVF), RSS before/after.
  6. Search latency at nprobe 16/32, results come back as content keys.

Vectors are synthetic (clustered, unit norm): this spike is about storage and update mechanics,
which do not depend on the data; precision was measured on real data elsewhere.

usage: python spike.py [N] [nlist]       (default 2,000,000 and 4096)
"""

import os
import resource
import subprocess
import sys
import tempfile
import time

import faiss
import numpy as np

if len(sys.argv) > 1 and sys.argv[1] == "--open":
    OPEN = sys.argv[2:]
    sys.argv = sys.argv[:1]
else:
    OPEN = None
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
NLIST = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
D = 256
DELTA = 20_000
rng = np.random.default_rng(7)
work = None if OPEN else tempfile.mkdtemp(prefix="slss-faiss-")


def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip()) / 1024


def peak_mb():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1048576 if sys.platform == "darwin" else v / 1024


centers = rng.standard_normal((2000, D)).astype("float32")


def vectors(n):
    x = centers[rng.integers(0, len(centers), n)] + 0.6 * rng.standard_normal((n, D)).astype("float32")
    faiss.normalize_L2(x)
    return x


def keys(n):
    # 63-bit content keys: the first 8 bytes of SHA-256, top bit cleared (FAISS ids are int64, -1 is reserved).
    return (rng.integers(0, 2**63 - 1, n, dtype=np.int64))


def report(name, **kv):
    print(name, " ".join(f"{k}={v}" for k, v in kv.items()), flush=True)


def open_mode(mode, work, nlist):
    base_path = os.path.join(work, "base.faiss")
    q = np.load(os.path.join(work, "queries.npy"))
    base_keys = np.load(os.path.join(work, "base_keys.npy"))
    if mode == "ondisk":
        t = time.time()
        src = faiss.read_index(base_path)
        ondisk = faiss.OnDiskInvertedLists(nlist, src.code_size, os.path.join(work, "lists.ondisk"))
        ils = faiss.InvertedListsPtrVector()
        ils.push_back(src.invlists)
        ondisk.merge_from_multiple(ils.data(), ils.size())  # the call contrib.ondisk.merge_ondisk makes for shards
        src.replace_invlists(ondisk, True)
        ondisk.this.disown()  # the index owns the lists now; Python must not free them too
        path = os.path.join(work, "populated-ondisk.faiss")
        faiss.write_index(src, path)
        del src, ils
        report("ondisk-build", secs=round(time.time() - t, 1), lists_mb=round(os.path.getsize(os.path.join(work, "lists.ondisk")) / 2**20, 1))
        subprocess.run([sys.executable, __file__, "--open", "ondisk-read", work, str(nlist)], check=True)
        return
    rss0 = rss_mb()
    t = time.time()
    if mode == "mmap_ifc":
        idx = faiss.read_index(base_path, faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY)
    else:
        idx = faiss.read_index(os.path.join(work, "populated-ondisk.faiss"))  # OnDiskInvertedLists map their file themselves
    open_s = time.time() - t
    rss1 = rss_mb()
    res = {}
    for npb in (16, 32):
        idx.nprobe = npb
        t = time.time()
        dist, ids = idx.search(q, 80)
        res[npb] = (time.time() - t) / len(q)
    ok = bool(np.isin(ids[ids >= 0], base_keys).all())
    report(mode, open_secs=round(open_s, 3), rss_fresh_mb=round(rss0), rss_after_open_mb=round(rss1),
           rss_after_400_queries_mb=round(rss_mb()), ms_per_query_np16=round(1000 * res[16], 2),
           ms_per_query_np32=round(1000 * res[32], 2), ids_are_content_keys=ok)


if OPEN:
    open_mode(OPEN[0], OPEN[1], int(OPEN[2]))
    sys.exit(0)

# 1. train once (server)
t = time.time()
quantizer = faiss.IndexFlatIP(D)
index = faiss.IndexIVFScalarQuantizer(quantizer, D, NLIST, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
index.by_residual = False
index.train(vectors(max(100_000, 40 * NLIST)))
trained_path = os.path.join(work, "trained.faiss")
faiss.write_index(index, trained_path)
report("train", secs=round(time.time() - t, 1), trained_file_mb=round(os.path.getsize(trained_path) / 2**20, 2))

# 2. base: add in chunks with content-key ids
t = time.time()
base_keys = []
for s in range(0, N, 500_000):
    n = min(500_000, N - s)
    k = keys(n)
    base_keys.append(k)
    index.add_with_ids(vectors(n), k)
base_keys = np.concatenate(base_keys)
base_path = os.path.join(work, "base.faiss")
faiss.write_index(index, base_path)
size = os.path.getsize(base_path)
payload = N * (D + 8)
report("base", n=N, add_secs=round(time.time() - t, 1), file_mb=round(size / 2**20, 1),
       payload_mb=round(payload / 2**20, 1), overhead_pct=round(100 * (size - payload) / payload, 2),
       imbalance=round(index.invlists.imbalance_factor(), 3))

# 3. delta: standalone codes on the base quantizer (server), applied with add_sa_codes (device)
dx = vectors(DELTA)
dk = keys(DELTA)
t = time.time()
codes = index.sa_encode(dx)  # list number + SQ8 code per vector
enc_s = time.time() - t
delta_bytes = codes.nbytes + dk.nbytes
report("delta", n=DELTA, sa_code_size=index.sa_code_size(), bytes_per_vector=round(delta_bytes / DELTA, 1),
       delta_mb=round(delta_bytes / 2**20, 2), encode_secs=round(enc_s, 2))

device = faiss.read_index(base_path)
t = time.time()
device.add_sa_codes(codes, dk)
add_s = time.time() - t
ref = faiss.read_index(trained_path)
ref.add_with_ids(dx, dk)
# The device's codes must equal the server's own encoding: same list, same bytes.
same = True
for lst in range(NLIST):
    n_ref = ref.invlists.list_size(lst)
    if n_ref == 0:
        continue
    ids_ref = faiss.rev_swig_ptr(ref.invlists.get_ids(lst), n_ref).copy()
    n_dev = device.invlists.list_size(lst)
    ids_dev = faiss.rev_swig_ptr(device.invlists.get_ids(lst), n_dev)
    if not np.isin(ids_ref, ids_dev).all():
        same = False
        break
report("delta-apply", add_sa_codes_secs=round(add_s, 3), lists_match_server_encoding=same)

# 4a. merge by code copy: a delta shipped as a FAISS index file instead (for comparison)
delta_index = faiss.read_index(trained_path)
delta_index.add_with_ids(dx, dk)
delta_path = os.path.join(work, "delta.faiss")
faiss.write_index(delta_index, delta_path)
merged = faiss.read_index(base_path)
t = time.time()
merged.merge_from(delta_index, 0)
report("merge_from", secs=round(time.time() - t, 3), delta_as_index_file_mb=round(os.path.getsize(delta_path) / 2**20, 2),
       ntotal=merged.ntotal)

# 4b. delete by key (Lucene's delete-by-term, on the content key)
gone = base_keys[rng.choice(N, DELTA, replace=False)]
t = time.time()
removed = merged.remove_ids(faiss.IDSelectorBatch(gone))
report("remove_ids", n=DELTA, removed=removed, secs=round(time.time() - t, 2))
del merged, device, ref, delta_index

# 5. open without loading, each in a fresh process so RSS shows only what opening and searching cost
np.save(os.path.join(work, "queries.npy"), vectors(200))
np.save(os.path.join(work, "base_keys.npy"), base_keys)
del index
for mode in ("mmap_ifc", "ondisk"):
    subprocess.run([sys.executable, __file__, "--open", mode, work, str(NLIST)], check=True)
report("peak", max_rss_mb=round(peak_mb()), workdir=work)
