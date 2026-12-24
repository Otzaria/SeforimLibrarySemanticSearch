# `tools/ivf/` — the IVF sidecar of a vector segment

`build_ivf.py` builds, on the server, the approximate-search index a client maps beside each
segment: `<id>.oxv` → `<id>.ivf.faiss` and `<id>.ivf.json`.

```sh
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir>                    # a base
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir> --base-index <base>.ivf.faiss  # a delta
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir> --codes sq4       # smaller: candidates only
python3 tools/ivf/build_ivf.py --segment <id>.oxv --decode --out-dir /tmp/x            # testing only
```

Requires numpy and `faiss-cpu==1.16.1`; any other faiss version is refused, since the file
format and the k-means are what the clients were checked against.

## The index

`IndexIVFScalarQuantizer(IndexFlatIP(d), d, nlist, QT_8bit, METRIC_INNER_PRODUCT)`, residual
encoding (the default), written with `faiss.write_index`, `nprobe` stored as **256**, the
shipped search width (64 before; the client passes its own with each search, so an older file
is searched at 256 too). Clients read it with `IO_FLAG_MMAP_IFC`.

- **ids are the slots' keys** (`ChunkKey::column_value`: the stored key's first 8 bytes,
  big-endian, as int64), added in slot order, so each book's codes lie together inside every
  inverted list. A key `0xffffffffffffffff` (FAISS's empty id) or two slots sharing 8 bytes are
  refused.
- **nlist**: 4096 from 1M slots; below that, the power of two nearest `slots / 256`, at
  least 1. `--nlist` overrides it.
- **Training**: FAISS's default sample — at most 256 points per centroid, so 1,048,576 at
  4096 lists — drawn with a fixed seed (`--seed`, default 1234, also `index.cp.seed`). The
  scalar quantizer's ranges come from FAISS's own 100k subsample of the residuals. The same
  inputs build the same bytes.
- **A delta** (`--base-index`) is not trained: it takes the base's centroids and SQ ranges,
  so a small delta is not clustered on its own handful of vectors, and its codes are the
  ones the base would hold. A base of another dimension or nlist is refused, and so is one
  whose `.ivf.json` names a segment of another identity (model); without that file it is
  built with a warning. The base's segment is recorded as `training.base_segment`. Any base
  of the set's identity serves — the one installed, or a compaction's — since a quantizer
  is a clustering of the model's space, not of a library version. A delta built without
  `--base-index` trains on its own vectors, with a warning; clients search it alike, but a
  device's compaction can carry indexes over to its new segment only when all of them are
  on one quantizer, so a delta trained alone leaves the compacted segment unindexed.
- **Rotation** (`--rotate SEED`, off by default): the index holds `R·x` for a random
  orthogonal `R` (QR of a seeded Gaussian matrix), so no single dimension carries an outsized
  share of a vector and SQ8's per-dimension ranges fit better. Inner products are unchanged.
  `R` is written to `<id>.ivf.rot`: header `OXVROT01`, `u32 d`, `u32 nlist`, `u64` CRC-32 of
  the index's centroid bytes, then `d×d` little-endian f32, row-major. Clients rotate the
  query (`R·q`) and refuse a file whose CRC is not their index's centroids. A delta copies
  its base's rotation; `--rotate` with `--base-index` is refused. The crate
  (`SegmentIvf::open_beside`) loads `<id>.ivf.rot` when it is there and refuses the index,
  so the segment is scanned exactly, when the file's size, magic, `d` or `nlist` is wrong,
  its CRC is not the CRC-32 of the centroid bytes as they lie in the index file, or `R` is
  not orthogonal. Rotated or not, scores are the same inner products.
- **SQ ranges** (`--range`, default `minmax`): FAISS's `rangestat`, e.g. `quantiles:0.001`
  clips the 0.1% tails of every dimension. Not for `pq64`, nor with `--base-index`, which
  takes the base's.
- **Non-residual codes** (`--no-residual`, off by default): `by_residual = False`, set before
  training, so the codes and their SQ ranges are of each vector itself, not of its offset
  from its list's centroid. A list then only picks which codes are read. A delta built with
  `--base-index` takes its base's encoding (with `--no-residual` it is refused); the flag
  is recorded as `by_residual` in `.ivf.json`, and clients read it from the index itself.

## Retraining the centroids (`retrain_ivf.py`)

```sh
python3 tools/ivf/retrain_ivf.py check <base>.ivf.faiss <delta>.ivf.faiss … [--queries q.f32]
python3 tools/ivf/retrain_ivf.py release --segments <base>.oxv <delta>.oxv … \
    --index <current quantizer>.ivf.faiss --keys <key file> [--extras <key extras>] \
    --warehouse <dir> --out-dir <dir>
```

`check` sums the set's list sizes (a search probes each list in every index) and asks for
a retrain when the largest list passes 6× the mean, FAISS's imbalance factor 1.22, or —
given sample queries — the p95 of probed codes 1.35× the balanced `nprobe·N/nlist`. Fresh
trainings of the real library sit at 3.7–3.9, 1.13–1.17 and 1.19; heavy growth or topic
drift on fixed centroids reaches 11–12, 1.25–1.31 and 1.42–1.50.

`release` trains new centroids with FAISS's IVF training of the coarse quantizer
(`train_q1`, spherical k-means, seeded sample of at most 256 per list) on the set's live
vectors, keeps the index's SQ8 ranges, assigns every live slot as `add_with_ids` would, gives
each window of the key file the list of the code it uses (its key's, or a short line's alias
owner's, from `--extras`; a window with neither is refused), and writes `<id>.retrain.json`, `<id>.centroids.f32`,
`<id>.assign.u16` (one `u16` per window; `docs/ARTIFACT_CONTRACT.md` §3.9) and
`<id>.quantizer.ivf.faiss`, the `--base-index` for the deltas after it and for that version's
base and every base after it. The three files ship in that version's delta release, each named
in the notes with its SHA-256; a device installs them right after the delta. Non-residual SQ8 only.
Each window's list is the one `build_ivf.py --base-index <id>.quantizer.ivf.faiss` puts its
code in.

A device (`keyed_set::install_retrain`) moves each index's live codes on its own, each to the
list of the first window that uses it: an external distribution sort in the new index file
itself, in a fixed memory budget (64 MB by default), with positioned reads and writes. The
whole install of the real library's release peaks at 113 MB resident on an M4 (requirement 9
of `docs/REQUIREMENTS.md`).

## Smaller codes (`--codes`)

`--codes sq8` is the default and the only index a segment can leave its vectors to. For a
segment that keeps its VECTORS, a smaller index may ship instead:

| `--codes` | index | bytes a vector | real library (11.5M × 256) |
|---|---|---|---|
| `sq8` | `IndexIVFScalarQuantizer`, `QT_8bit` | 256 | 3.05 GB |
| `sq4` | `IndexIVFScalarQuantizer`, `QT_4bit` (two components a byte, the even one low) | 128 | 1.57 GB |
| `pq64` | `IndexIVFPQ`, 64 sub-quantizers of 8 bits, residual | 64 | 0.83 GB |

Their own scores are too coarse to rank by (recall@10 / @80 against the f32 truth, `nprobe`
64: SQ4 0.815 / 0.864, PQ64 0.711 / 0.786), so such an index **only picks candidates**: the
client rescores every one from the segment's VECTORS, hands over more of them the coarser
the code (`CodeKind::candidates`: SQ8 `max(4k, k + 64)`, SQ4 `max(4k, 320)`, PQ64
`max(12k, 1000)`), and scans a filtered search exactly — whatever `set_ivf_rerank` and
`set_ivf_for_filters` say. Rescored so, all three reach recall@10 0.9950 and @80 0.992 against
the f32 truth (the int8 exact scan: 0.9966 / 0.9949). `release-ivf` refuses such an index:
a device ranks by its index's codes alone. A delta (`--base-index`) takes its
base's codes, quantizer and SQ ranges or PQ codebooks; `--codes` naming other codes is
refused. The metadata records `codes`, `index_type`, `qtype` or `pq`, and `scores_alone`.
Measured through the client on the real library — recall against its exact scan, warm
latency on an Apple M4 — in `docs/ARTIFACT_CONTRACT.md` §3.8: SQ4 0.9983 / 0.9972 at
3.9 ms, PQ64 0.9983 / 0.9974 at 2.5 ms, SQ8 with rerank 0.9983 / 0.9975 at 4.9 ms.

## The vectors

Exactly one source:

- `--warehouse DIR` — **production**. The original f32 vectors of the build machine's
  warehouse (`docs/VECTOR_BUILD.md` §4). Each slot's stored key — the first 16 bytes of
  the text's SHA-256 in format 2, the first 8 in format 3 — is looked up in `index.bin`.
  A key with no record, a prefix that two records share, a repeated slot key, an index
  that is not `keys.bin`'s or not of `warehouse.json`'s count, and a vector that is not
  finite and unit-length are all refused. Building from the originals matters: decoding
  the int8 codes and quantizing again to SQ8 rounds twice.
- `--decode` — **testing only**. Decodes the segment's own codes (`f32`, `i8-sym-dim`,
  `i8-sym-vec`, `rot192-i8i4`, the last back through `Rᵀ` into the model's space) and
  re-normalises. The metadata says `"vector_source": "decoded-oxv"`, so such an index is
  never mistaken for a production one.

## Checks

Before building: the segment's header CRC, every section CRC and every block CRC, and that
CODEC_PARAMS hashes to the header's digest. After writing, the file is read back as a
client reads it and must hold every slot's key exactly once, each list in slot order. The
index is written as `.partial` and renamed only then; the JSON likewise.

## After the build

`otzaria-semantic-search release-ivf --release R/release.json --index X.ivf.faiss` names the
index in the release's manifest, checking that its ids are the segment's keys
(`docs/ARTIFACT_CONTRACT.md` §3.7).

## `<id>.ivf.json`

The faiss version, the codes (`codes`, `index_type`, `qtype` or `pq`, `scores_alone`), d,
nlist, nprobe, ntotal, by_residual, the vector source (with the
warehouse's identity, record count and `warehouse.json` hash, or the codec), the training
sample, the segment's id, kind, format and library versions, SHA-256 of the segment, the
index and a delta's base, the list sizes and imbalance factor, timings and peak RSS.

## Tests

```sh
python3 -m pytest tools/ivf/test_build_ivf.py
```

Synthetic segments (only the sections the tool reads, every CRC correct) and warehouses:
the slot → record mapping in both formats, the refusals, ascending ids, byte-identical
rebuilds, the delta's reuse of the base (its codes, ranges and PQ codebooks), the smaller
codes, and the decoder against a hand computation. They
skip without faiss.
