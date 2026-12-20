# SeforimLibrarySemanticSearch: design

Status: design and spikes only (2026-12-20). No product code yet. Every number below comes from
a script in [`spikes/`](../spikes) run on real data, unless it is marked as an estimate.

**In short.** One Rust library behind a small C ABI. It never opens `seforim.db` and uses no
SQLite (R10): the host reads the library and passes the engine each book's id and content
hash, and the lines and notes of the books whose keys it must compute. Vectors live in
FAISS's own IVF files, with the content key of each text as its FAISS id. The device keeps
its state the way the working engine on `ivf-nonresidual` already does: immutable files, a
directory per generation, and a `CURRENT` pointer flipped by one rename (D2). The key map
(`key -> (book.id, lineIndex)`) is an immutable file the generation names; its format is
still open (U4). The device computes keys itself, with today's text recipe kept byte for
byte, only for books whose `book.contentHash` changed. The repository publishes its own
releases: a base, small deltas of standalone FAISS codes plus tombstones, and an occasional
retrain. A device applies a delta as an immutable segment plus a new generation. Hits come
back as `(book.id, lineIndex)`, the only key any lexical search needs for a merge; the host
reads the text to show.

The binding requirements are in [`docs/REQUIREMENTS.md`](REQUIREMENTS.md) (1–10);
references like "R7" below point to them.

---

## Decisions

Each decision gives the choice, the mature practice it follows, the evidence, and what is
kept from the old code (`otzaria-semantic-search`, branch `ivf-nonresidual`) and why.

### D1. Shape: a Rust core, a C ABI cdylib, thin C# and Dart bindings

- **Choice.** Crate `seforim-semantic` (the core: recipe, keys, catalog, FAISS store, sync,
  releases, query model). Crate `seforim-semantic-ffi` builds `seforim_semantic` as a
  `cdylib` and an `rlib`. Its ABI: opaque handles; UTF-8 `(ptr, len)` in; owned byte buffers
  out (MessagePack, or JSON); one `free`; a thread-local `last_error`; and an
  `abi_version()`. Thin bindings in the repository: `csharp/` (`[LibraryImport]`) and
  `dart/` (`dart:ffi`).
  - Otzaria's Rust plugin links the `rlib` directly (no FFI hop).
  - Kitvei HaKodesh's native-AOT service binds the `cdylib`.
  - **Input from the host (R10).** The host passes every book's `(book.id, contentHash)`;
    the engine answers with the books it needs; for each, the host passes its decoded lines
    in `lineIndex` order and its note rows. The engine never reads `seforim.db`'s storage.
- **Practice.** The pdfium, libgit2 and zstd pattern: one C library with many language
  bindings. It is also exactly what both hosts already do:
  - Kitvei HaKodesh loads `kleikodesh_calendar.dll` (a Rust cdylib with a MessagePack C API,
    `kk_calendar_call`), plus pdfium, tesseract and qpdf, through `[LibraryImport]`.
  - pcinfogmach's `SeforimLibrarySearchEngine` is a Rust engine behind `engine-ffi`
    (`seforim_search_native`, a JSON/MessagePack wire) with C# and Dart packages. This
    repository copies that shape on purpose, so both developers work with one familiar layout.
- **Evidence.** `spikes/host_abi`: the same `seforim_semantic` dylib, called from C#
  (.NET 9, `[LibraryImport]`) and from Dart 3.14 (`dart:ffi`) on macOS. Both return
  `[{book_id:1, line_index:0..2}]` read live from the real `seforim.db`. That spike opens
  `seforim.db` inside the library, which R10 now rules out: it is to be redone with the
  host passing the data.
- **From the old code.** Nothing. The old crate is reached only through Otzaria's
  Tantivy plugin (flutter_rust_bridge). Kitvei HaKodesh therefore re-implemented the old
  `.oxv` reader, chunker, install and compaction in its own Rust
  (`SeforimLibrarySearchEngine/semantic/seforim-vectors`). That duplicate exists only
  because no shared library existed. This design removes the need for it.

### D2. Vector storage: FAISS's own IVF files, a key-map file and the working engine's generation files; no custom segment format

- **Choice.** Codes and ids live only in FAISS IVF files:
  - `IndexIVFScalarQuantizer`, SQ8, inner product, `by_residual = False`;
  - ids = 64-bit content keys (D3);
  - read zero-copy with `IO_FLAG_MMAP_IFC`, or as `OnDiskInvertedLists` after a compaction.

  The key map is an immutable file of its own (D3). The *catalog*, the working engine's
  `CURRENT` pointer and generation files, says which files are live and what state they
  describe (below). The old `oxv` format and
  its sections (slot keys, hints, extras, foreign records, occurrences, the `rot192-i8i4`
  codec, block CRCs) are not needed and are not carried over.
- **Practice.** An ANN index file next to small metadata files that name the live state:
  - Lucene: immutable segment files plus a `segments_N` commit point and live-docs bitsets
    for deletes;
  - LanceDB: data files plus versioned manifests.

  In every one of them, ids are the application's key and metadata sits beside the index,
  not inside a bespoke vector format.
- **Evidence.** `spikes/faiss_native` (FAISS 1.16.1, 2M vectors, nlist 4096):
  - The file is 0.8% larger than the raw payload (codes plus 8-byte ids).
  - Ids come back as content keys.
  - Opening with `IO_FLAG_MMAP_IFC` takes 4 ms and adds 1 MB of RSS.
  - `merge_from` (code copy) and `remove_ids` with `IDSelectorBatch` (delete-by-key) take
    10–130 ms.
  - `OnDiskInvertedLists` builds and searches with the same results.

  Under today's recipe the library has 12,104,852 distinct keys, so the store is
  12.10M × 264 B = 2.98 GiB, against 3.26 GiB for today's published `oxv` file (R4).
- **From the old code.** Only the index choice (D6). The `oxv` format was there to hold
  vectors the old exact scan read, then for slot keys beside "vectorless" FAISS indexes. With
  content keys as FAISS ids, neither job remains.

#### The catalog: the working engine's generation files, reused

The catalog is the one place that says "this is the current state". An update changes
several things at once: a new segment, deleted keys, a new key map, the book states, the
release number. They must switch together or not at all, survive a crash or a power cut at
any moment, and let searches keep reading the old state while the update is written.

The working engine on `ivf-nonresidual` already does exactly this with plain files
(`src/semantic/segment_set/files.rs` and `mod.rs`), and this design reuses that mechanism
(the user's call). It uses no SQLite and nothing from Tantivy: only `std`, `serde`, `sha2`
and its own file lock.

```text
<set>/
  .lock                   held for install, compaction, retrain and recovery
  CURRENT                 {"generation":7,"set":"gen-000007/set.json","set_sha256":"…"}
  PREVIOUS                the generation CURRENT named before the last flip
  segments/<id>.faiss     immutable FAISS IVF files: a name never takes other bytes
  gen-000007/set.json     release; model, recipe and quantizer identity; live segments in order; counts
  gen-000007/books.bin    per book: book.id, contentHash, first global line, line count
  gen-000007/<id>.del     the segment's deleted keys, sorted
  gen-000007/keymap.bin   the key map this generation describes (format open, U4)
  staging/                work in progress, removed by recovery
  incoming/               where a download waits to be taken; resume state lives here
```

- **The flip.** Every file is written once under a temporary name, fsynced, renamed into
  place, and its directory fsynced where the platform allows it, before a pointer names it. A new generation is numbered
  past every one on disk, so writing it overwrites nothing. `CURRENT` is the only file ever
  replaced, by one rename: a crash leaves the old generation or the new one, never a mix.
  `PREVIOUS` is the fallback when `CURRENT`'s generation cannot be opened.
- **Garbage.** Generations neither pointer names, and segments only they use, are removed
  after every flip and at every open that takes the lock (Lucene's deletion policy).
- **Windows.** A reader reads `CURRENT` once and closes it. A rename or removal refused
  because another process holds the file without delete sharing (a scanner, the host) is
  retried for about 1.9 s (`retry.rs`, the policy of the lexical engine's index directory). A
  file that is still held stays until a later open finds it free; nothing depends on it
  being gone.
- **Retrain.** Its install already publishes through the same flip, with a
  `retrain.pending` journal and `.next` files that recovery completes or discards (D8).
- **Proven.** Over 4,300 lines of tests, a crash-injection matrix in its
  `docs/ARTIFACT_CONTRACT.md` (every row run with `CRASH_AT`), CI on Linux, Windows, Android
  and iOS, and the retrain measurements of R9.

What changes from the working engine:

| Working engine | Here | Why |
|---|---|---|
| `segments/<id>.oxv` | `segments/<id>.faiss` | FAISS files hold codes and ids (D2) |
| `<id>.del`: a bitmap of dead slots | the segment's deleted keys, sorted | ids are content keys, not slot numbers |
| `<id>.links`: where a delta's foreign records resolve | dropped | content keys need no links |
| no book state | `books.bin`, under 0.5 MB | sync compares it with the host's list (D4) |
| no key map | `keymap.bin` | D3; format open (U4) |
| `set.json` identity: model, codec, library version | plus the recipe id and the quantizer id | a release, model or recipe that does not match is refused |

### D3. Keys: a hash of the embedded text, computed on the device, kept in a key-map file

- **Choice.** `key = first 8 bytes of SHA-256(exact text given to the model)`, read as a
  big-endian `i64`. It is the FAISS id, and it is equal across server and devices by
  construction. Identical texts share one vector. The device computes keys with today's
  recipe (D5) from the lines and notes the host passes (R10), for changed books only (D4). No position hints are
  shipped.
  - Collisions: with N = 12.1M keys, the chance of any collision is N²/2⁶⁵ ≈ 4·10⁻⁶. The
    server refuses a release with one.
  - A new text that collides with an old key: about 10⁻⁷ per release.
- **The key map** (`key -> lines`). Recommended, not yet approved (U4): a sorted file,
  memory-mapped, `keymap.bin` in the generation:
  - an offset table on the key's top 20 bits (2²⁰ + 1 entries of `u32`, 4 MB);
  - then one 10-byte entry per (key, line), sorted by key: the key's low 48 bits (the top 20
    are the bucket, so the full key is exact) and the line's global number (`u32`);
  - the generation's `books.bin` maps a global number back to `(book.id, lineIndex)`.

  A lookup reads the bucket's two offsets and scans about a dozen entries: one or two pages.
  On sync the file is rewritten by one streaming merge:
  - the old file, minus the changed and removed books, with global numbers re-based;
  - plus the changed books' new entries, sorted;
  - written into the next generation's directory, which `CURRENT` names at the flip.

  This is the SSTable shape (a sorted, immutable run plus a sparse index), as in LevelDB,
  RocksDB and Lucene's term dictionary.
- **Practice.** Content addressing (git objects, rsync blocks, content-defined dedup), and
  Lucene's external application ids with delete-by-term: the key map is the postings list
  from key to lines, rewritten per book.
- **Evidence: key computation under today's recipe.** `spikes/recipe_identity` (Rust,
  `crates/seforim-text`, rows streamed, each window hashed and dropped):
  - real `seforim.db` v44: 8,372 books, 8,068,680 lines, 12,725,971 windows, 12,104,852
    distinct keys;
  - win-pc: its library is v42 (8,300 books, 12,595,817 windows).

  | Machine | Threads | Whole library | Peak RSS |
  |---|---|---|---|
  | Apple M4 | 4 | 41.5 s | 209 MB |
  | Apple M4 | 1 | 133 s | 143 MB |
  | M4, efficiency cores only (`taskpolicy -c background`) | 4 | 123 s | 184 MB |
  | win-pc WSL, CPUs 4,5 (probably one i7-14700 core with HT), `MemoryMax=4G` | 2 | 81.8 s | 95 MB |
  | win-pc WSL, as above | 1 | 154.5 s | 85 MB |

  A typical changed book, one thread, warm, median of 5 runs:

  | Book | M4 | win-pc |
  |---|---|---|
  | median, 200 lines | 1.1 ms | 0.7 ms |
  | p90, about 2,030 lines | 43 ms | 57 ms |
  | largest, 190,453 lines | 1.5 s (96 MB RSS) | 1.4 s (76 MB RSS) |

  A real update, v42 to v44: 552 books changed (6.6% of books), holding 1,881,462 lines
  (23%). Their keys take about 23% of the whole-library times: about 10 s on the M4 with
  4 threads, about 19 s on win-pc with 2 threads.
- **Evidence: the key map.** `spikes/keymap` on the real 12,725,971 (key, line) entries,
  M4, warm cache, each variant in a fresh process:

  | Variant | Size | Build | Lookup, present / absent key | RSS after open / 1 query (80 keys) / 100 queries |
  |---|---|---|---|---|
  | SQLite, clustered on `(key, book, line)`, plus per-book key blobs | 363.6 MB | 4.4 s | 4.0 µs / 5.0 µs | 6 / 6 / 8 MB (its own bounded page cache) |
  | sorted array `{key u64, book u32, line u32}`, mmap, binary search | 194.2 MB | 0.07 s + 0.29 s sort | 245 ns / 337 ns | 5 / 5 / 21 MB |
  | sorted array `{key u64, global line u32}` | 145.7 MB | 0.17 s + sort | 345 ns / 529 ns | 5 / 5 / 17 MB |
  | **bucket index + `{key low 48 bits, global line}` (chosen)** | **125.4 MB** | **0.20 s + sort** | **84 ns / 98 ns** | **5 / 5 / 15 MB** |
  | minimal perfect hash (`boomphf`) + 32-bit fingerprint + value | 101.7 MB | 1.4 s | 104 ns / 53 ns | 13 / 16 / 101 MB |
  | per-book key lists only, a query scans them all | 97.2 MB | 0.56 s | 79 ms a query | 102 MB |

  After 100,000 lookups spread over the whole file, every mmap variant has its whole file
  resident (clean file pages, which the OS can drop).
- **Why the bucket-indexed file.** (The SQLite row stays as a measurement only: R10 rules
  SQLite out.)
  - 66% smaller than SQLite (125 MB against 364 MB), and 46× faster to look up.
  - Exact, with no fingerprint: the top 20 bits come from the bucket, the low 48 are
    stored.
  - Built in well under a second.
  - It needs nothing beyond a file and `memmap2`.

  The minimal perfect hash is 19% smaller still (102 MB). But it adds a crate, has to be
  rebuilt whole, and answers "absent" only through a 32-bit fingerprint (a wrong line for
  about one absent key in 4·10⁹). Not worth 24 MB. The per-book scan is too slow for R5.
  Where RSS must stay flat even after many queries, the same file can be read with `pread`
  instead of mmap.
- **Alternatives weighed.**
  - *Ship hints* (`key -> position` per changed book). That would be about 10 B a changed
    line, about 19 MB for v42 to v44, and only valid for one exact `seforim.db` version. A
    device that skips a version, or updates the library before semantics, needs other hints.
    It also saves only seconds of CPU.
  - *Lucene-style stable external ids from the library*. `seforim.db` ids and positions are
    not stable (R7), so no such id exists. The content key is the only stable identity.
  - *Positional keys* (title + lineIndex). They break on any edit.
  - *FAISS ids as line locations*, so that no key map is needed at query time.
    - Every repeated text would need its own code: 0.62M more vectors, about 160 MB.
    - A relabelled book would need its ids rewritten inside the FAISS lists.
    - A key list per book would still be needed for updates.
- **From the old code.** The idea of keying vectors on the embedded text (the old
  `ChunkKey`). It is the right idea and is not code-specific. The old 16-byte keys and
  `compute_semantic_id` are dropped: 8 bytes is what FAISS ids hold and what the published
  set already stores (format 3).

### D4. Library sync: `book.contentHash` decides what to recompute

- **Choice.** On sync, compare the live generation's `books.bin` with the list the host
  passes: every book's `(book.id, contentHash)`, 8,372 entries, which the host reads with its
  own `SELECT id, contentHash FROM book` (R10). Matched as a multiset by hash:
  - same hash, same id: nothing to do;
  - same hash, new id: relabel the book in `books.bin`, no recompute;
  - new or changed hash: the engine asks the host for that book's lines and notes, and
    recomputes its keys (D3);
  - hash gone: drop that book.

  The key map is rewritten once for all of it (D3), and the switch is one generation flip
  (D2), so a result never names a line that the current
  `seforim.db` does not have (R7). Lines whose key has no vector yet are simply not
  semantically searchable until the delta that carries it. Vectors whose key no line holds
  are dropped at the next compaction (D7).
- **Practice.** Merkle and content-hash change detection (rsync, git trees, Bazel action
  caches): compare fingerprints, recompute only what differs.
- **Evidence.** The library generator defines `contentHash` as SHA-256 over every line's
  decoded text and every note row of the book, with row ids excluded
  (`SeforimLibrary/generator/common/.../BookContentHash.kt`). That is exactly the input of
  the recipe (D5): an unchanged hash guarantees unchanged keys at unchanged line indexes.
  Measured v42 to v44: 7,820 books matched by hash; none of them changed id; no duplicate
  hashes.
- **From the old code.** Nothing (the old code learnt positions from Tantivy's `line_id`).

### D5. Text recipe: today's recipe, byte for byte, from a minimal port of the code it reaches

- **Choice (the user's call).** Keep today's recipe exactly: the one the published vectors
  were built with. It has two halves.
  - **The line text** (version 4 of the Otzaria index):
    1. a book's rows, in `(lineIndex, id)` order, decoded with `zstd_dict` (the host's part,
       R10);
    2. `line_note` bodies put back in their lines;
    3. `data:` payloads removed;
    4. rows joined with `\n`, then split on `\n`;
    5. each line through `normalize_text_for_indexing`;
    6. a new section at every line that starts with `<h`.
  - **The Daas chunking:** chunking version 3, text version 3, normalization version 4
    (`daas_clean`):
    - short lines take balanced context within their section;
    - long lines are cut into word-snapped 512-character windows with 128 characters of
      overlap;
    - a later window that cleans to nothing, or repeats an earlier one, is dropped and its
      ordinal stays unused.

  The new crate `crates/seforim-text` computes it from the decoded rows and note rows the
  host passes (`for_each_window(rows, notes, f)`). Its former reader of `seforim.db`
  (`rusqlite`, the zstd dictionaries, the row and note queries) now sits in the harness that
  plays the host, `spikes/recipe_identity/src/host.rs` (R10).
- **Practice.** Freeze the input contract of a published embedding set. A vector is only
  reusable if the exact text it was made from can be rebuilt. The external write-up the user
  passed on found that chunk size mattered little to retrieval, which also argues against
  re-tuning the windows.
- **Evidence: byte identity over the whole library.** `spikes/recipe_identity`.
  - **Old side.** The build machine's own path:
    1. otzaria_search_engine 7.6.2's `add_library_books` indexes every book of `seforim.db`
       v44;
    2. `export_semantic_plan` writes the plan (`records.bin`: book, ordinal, window,
       SHA-256 of the text);
    3. the sidecar is pinned at 05693cf.
  - **New side.** `seforim-text` over the same file.
  - **Result:** `compare.py`, counts only: **12,725,971 of 12,725,971 windows identical**
    (same position, same window ordinal, same SHA-256). 0 differ, 0 missing, 0 extra. It was
    run twice: once with the whole-book reader, once with the streaming reader. Both
    readers sat inside the crate.
  - **Input through the API:** the same run with the rows and notes read by `host.rs` and
    passed to the crate writes a `records.bin` byte-identical (`cmp`) to the in-crate
    reader's at f817a78: 12,725,971 windows, 12,104,852 distinct keys.
- **What is kept, and its cost.** Only what the computation reaches, ported verbatim and
  then cut down until rustc reports no dead code:

  | Part | From | That file | Kept: lines (code lines) |
  |---|---|---|---|
  | `normalize_text_for_indexing`: HTML strip with the word-breaking and hanging-letter tag rule, presentation-form folding, attached-mark stripping, whitespace collapse | plugin `hebrew_query.rs` | 5,826 | 520 (424) |
  | notes put back in their lines (`rehydrate_row`) | plugin `inline_notes.rs` | 675 | 305 (250) |
  | the book read from the host's decoded rows and notes: note matching, the BOM and `data:` rules (`read_book_for_indexing_buffered`, `prepare_row`, `strip_data_uris_for_index`), streamed row by row; row order, dictionaries and `decode_frame` are the host's | plugin `line_source.rs` | 3,254 | 192 (157) |
  | the line split and section rule | plugin `api/search_engine.rs` | 23,000+ | about 10, in `lib.rs` |
  | Daas windows: the three span helpers verbatim, `windows_of` / `anchored_text` specialised to this one recipe | sidecar `chunker.rs` | 2,165 | 229 (199) |
  | Daas cleaning | sidecar `daas_clean.rs` | 123 | 55 (45) |
  | entry points and the key | (new) | | 57 (35) |
  | **Total** | | about 35,000 | **1,439 (1,188)** |

  - `note_spans.rs` is not reached at all: it serves only text recipe 4 (notes as separate
    bodies), which the published recipe does not use.
  - `spikes/recipe_closure/closure.py` measures the identifier closure from the roots as an
    upper bound: 556 lines of `hebrew_query.rs`, 297 of `inline_notes.rs`.
  - **Dependencies:** `regex` (the notes' patterns), `once_cell`, `unicode-normalization`,
    `sha2`. `rusqlite` and `zstd` leave the library with the reader (R10). No lexical-engine
    crate, no Tantivy (R8).
  - **Decoupling:** the copy is frozen and versioned with the recipe. A later change to the
    plugin's own line text does not move these keys.
  - **Speed and memory:** see D3 (41.5 s for the whole library on the M4, 82 s on win-pc's
    two CPUs, under 210 MB).
- **Evidence: vectors that need no re-embedding.** Measured against the published v43 set
  (11,532,847 keys):
  - 94.76% of today's windows already have a vector (11,487,868 of 12,104,852 distinct
    keys); 616,984 distinct texts are left.
  - Of the 667,396 windows without one, 578,785 are *short* windows: lines under 20
    characters embedded with their neighbours' context. The old build deliberately gave such
    a window a neighbour's vector (the plan's `short` flag) instead of one of its own.
  - Without them, 99.21% of windows have a vector. The remaining about 89K are text changed
    since v43.
  - In books unchanged since v42: 95.9%; 100% for lines with notes.
- **Cost of embedding what is left.** Daas-P256 on the M4 CPU (4 threads): 59 texts/s in
  length-sorted batches of 32. Texts average 67.5 tokens.
  - The 616,984 texts: about 2.9 h of M4 CPU, or minutes on a GPU (estimate).
  - Only the about 89K changed texts, if short windows keep sharing a neighbour's vector:
    about 25 min of CPU.

  Either is a one-time server cost. It never reaches a device.
- **What changed from the first version of this design.** A fresh recipe written on
  `seforim.db` without the old code: 82.6% reuse, 2.18M texts to embed. It is withdrawn by
  the user's decision. Its spike (`spikes/keys`, `spikes/key_overlap/overlap.py`) stays for
  the record.

### D6. Index and search: FAISS IVF4096 SQ8, non-residual, trained once on the server

- **Choice.**
  - **Index.** `IndexIVFScalarQuantizer(IndexFlatIP(256), 256, 4096, QT_8bit, IP)`,
    `by_residual = False`, centroids and SQ8 ranges trained once on the server.
  - **Search.** Embed the query, then:
    1. the coarse quantizer assigns the query once;
    2. FAISS's `search_preassigned` runs on each segment (all segments share one quantizer);
    3. the top-k lists are merged;
    4. deleted keys are excluded with `SearchParametersIVF.sel`;
    5. each key resolves through the key map and `books.bin` to `(book.id, lineIndex)`;
    6. hits fetch `k' > k` candidates, because one key can map to many lines and a key may
       have no line in this library.
- **Practice.** IVF with scalar quantization is FAISS's standard memory-bounded index. The
  shared quantizer plus `search_preassigned` is how FAISS itself searches sharded IVF.
- **Evidence.** Other agents measured it on the real library on `ivf-nonresidual`:
  - precision about equal to residual SQ8;
  - no recall loss under growth ×4–10, topic drift, deletes and changed books;
  - merges and retrains bit-identical.

  The spike adds 0.08–0.15 ms a query (warm, 2M synthetic vectors) with mmap. Each query
  reads nprobe/4096 of the codes: about 12 MB at nprobe 16 on the full set (R5).
- **From the old code.** The index decision itself, kept because it is measured, and the
  FAISS build recipe (`tools/faiss/build_faiss.sh`: FAISS 1.16.1 pinned and verified, static,
  C API). The recipe is built and tested on macOS, Linux, Windows, Android and iOS. Kept
  as-is (R1, R6): it builds upstream FAISS unchanged and has already been proven on the
  targets. One known caveat is kept with it: Windows stays on `FAISS_OPT_LEVEL=generic`.

### D7. Releases, deltas and atomic apply

- **What is published** (per model family; the repository's own releases, R2 and R7):
  - `manifest.json`:
    - release number N and previous N−1;
    - model identity (family id, tokenizer checksum, dim) and recipe id plus version;
    - quantizer id (SHA-256 of the trained empty index);
    - the library versions the release was built from (informational);
    - counts;
    - each file's SHA-256 and size.
  - `quantizer-<Q>.faiss`: the trained empty index, about 4 MB, published once per quantizer.
  - `delta-<N-1>-<N>.zst`:
    - the sorted added keys;
    - their FAISS standalone codes (`sa_encode`: a 2-byte list number plus a 256-byte code),
      i.e. 266 B a vector, with no quantizer inside;
    - the sorted tombstone keys.
  - `base-<N>.faiss.zst`: a full index, for first installs only. It is re-published
    periodically, so a new device never replays a long chain (snapshot plus log).
- **Measured delta size, v42 to v44** (`spikes/key_overlap/delta.py`, the keys of both real
  libraries):
  - 250,327 new distinct texts (2.0%) and 128,974 tombstones;
  - 64 MB of codes plus 1 MB of tombstones, i.e. 2.1% of the full set (3.03 GiB);
  - the books that changed hold 23% of the lines, yet only 2% of the texts changed: content
    keys confine a delta to text that actually changed.
- **How a device applies it** (crash-safe):
  1. Download into `incoming/` and verify SHA-256 against the manifest.
  2. Build the segment:
     `read_index(quantizer)`, `add_sa_codes(codes, keys)`, `write_index(segments/<N>.faiss.tmp)`,
     fsync, rename.
  3. A new generation (D2): `set.json` with the segment added and `release = N`; the
     deleted-key files with the tombstones that no local line still references (garbage
     collection that tolerates version skew between library and semantics); then the flip
     of `CURRENT`.

  The flip is the switch. Crash before it: the new file is an orphan, deleted at the next
  open. Crash after it: the release is fully in. Readers hold a generation and reopen. Files
  are deleted when no reader holds them. When segments exceed a count, or deleted keys
  exceed a share, the device compacts: all segments merge list by list into one
  `OnDiskInvertedLists` file (`merge_from_multiple`, the call FAISS's own `merge_ondisk`
  uses), dropping deleted and orphaned keys. The swap is again one flip. Memory is
  bounded by the largest list (about 5 MB).
- **Practice.** Lucene's immutable segments, commit point, deletion policy and tiered merges;
  LSM trees; snapshot plus incremental log (apt pdiffs, database backups); FAISS's standalone
  codec (`sa_encode` / `add_sa_codes`) as the wire format, so nothing is re-encoded.
- **Evidence.** `spikes/faiss_native`:
  - `add_sa_codes` on the device yields exactly the server's encoding (same list, same
    bytes);
  - 20K vectors apply in 0.08–0.22 s;
  - a delta shipped as a whole FAISS index would be 9.07 MB for 20K vectors, against 5.07 MB
    as standalone codes: the 4 MB quantizer would ride along every time.
- **From the old code.** Two principles: deltas encoded on the base quantizer, and merges by
  code copy. They now run through FAISS built-ins (`add_sa_codes`, `merge_from`,
  `merge_from_multiple`) instead of `oxv` compaction. The old segment set's generation
  files and `CURRENT` flip are kept as they are (D2); `install_package_with_ivf`'s `oxv`
  handling, the sidecars and the space accounting are replaced.

### D8. Retrain: kept, on FAISS files

- **Choice.** When lists grow unbalanced, the server retrains:
  - **When.** The largest list passes 6× the mean, or the imbalance factor passes 1.22, or
    the p95 of probed codes passes 1.35× the balanced count. These are the old thresholds,
    measured on the real library.
  - **How.** New centroids with FAISS's k-means; the SQ8 ranges stay. Codes are non-residual,
    so they stay valid.
  - **What ships.** `quantizer-<Q'>.faiss` plus each key's new list number (`u16`, sorted by
    key; 10–17 MB measured for the real set).
  - **On the device.** Codes are moved into a new `OnDiskInvertedLists` file without
    re-encoding, by an external distribution sort in a fixed memory budget, then one flip
    of `CURRENT` publishes them, through the existing journal and `.next` files.
- **Practice.** External merge or distribution sort, the textbook bounded-memory
  reorganisation; FAISS k-means.
- **Evidence.** The old retrain install (`c4701f9`, the real library's release, cold cache)
  **did not meet R9**:
  - peak VmHWM 3.7 GB on the weak laptop (WSL cgroup `MemoryMax=4G`, 2 CPUs; it hit the cap
    and was reclaimed 49k times);
  - 2.8 GB on the Android arm64 emulator (4 GB, 2 cores).

  Two anonymous buffers of about 1.2 GB each, plus about 2–3 GB of index pages mapped
  resident, made up the peak. The bounded-memory rewrite on `ivf-nonresidual` (`ef49c28`,
  external sort in a 64 MB budget, positioned I/O, no mmap) **meets R9** on the same data:
  peak VmHWM 165 MB on the weak laptop (49 s, was 102 s) and 161 MB on the Android emulator
  (29 s, was 270 s); in CI, 173 / 161 / 182 MB on Linux / Windows / macOS against a 256 MB
  budget. The indexes stay byte-identical to a server build, and recall is unchanged.
- **From the old code.** The algorithm and thresholds (`tools/ivf/retrain_ivf.py`,
  `install_ivf_retrain`), re-targeted from `oxv` slots to FAISS inverted lists. The
  server side and the thresholds are kept because they are measured. The device side is kept
  as an algorithm (external sort in a fixed budget), the textbook way to meet R9, and
  measured to meet it. An alternative needs no download of assignments: the device
  decodes its own codes and assigns them to the new centroids. It was rejected for now:
  about 12M × 4096 × 256 multiply-adds is too heavy for weak devices.

### D9. Hybrid merging only through `(book.id, lineIndex)`

- **Choice.** The library returns `(book.id, lineIndex, window, score)`. The host's lexical
  engine returns its hits in the same key, read from the same `seforim.db`. An optional
  helper fuses two ranked lists with Reciprocal Rank Fusion. Ranking policy (metadata
  bonuses, grouping) stays in the host, which also reads the text to show (R10).
- **Practice.** RRF is the standard hybrid fusion of mature search systems. It needs only
  ranks and a shared key, so it needs no shared index.
- **From the old code.** Nothing. The old `hybrid/` module and the plugin's semantic
  resolver are tied to Tantivy and to Otzaria's ranking; both stay out (R8).

### D10. Query model in the library

- **Choice.** The library embeds queries itself: ONNX Runtime through the `ort` crate,
  loaded dynamically so a host can share its own runtime (Kitvei HaKodesh already ships
  `onnxruntime.dll`), and the `tokenizers` crate. It checks the model's identity against the
  release manifest, so a query is never embedded with another model's recipe.
- **Practice.** The tokenizer plus ONNX Runtime pair that both hosts already run.
- **From the old code.** The model package, query prefixes and recipe identity are kept as
  data (`model.json`): they are the published model's contract. The backend code is written
  fresh around `ort` plus `tokenizers`, and only Daas-P256 is supported at first. The old
  ONNX backend notes on determinism are worth keeping as tests: no padding into a device-side
  query, and x86 int8 precision settings.

---

## What carries over from `ivf-nonresidual`, and why

| Piece | Carried over | Why |
|---|---|---|
| Index: IVF4096 SQ8 non-residual, IP, server-trained | yes, as a decision | measured on real data; meets R1, R3, R4 |
| FAISS build script for every target | yes, as-is | upstream FAISS unchanged; already proven on the five platforms (R6) |
| Deltas encoded on the base quantizer | yes, as a principle | codes equal the base's own; now through `sa_encode` / `add_sa_codes` |
| Merge by code copy | yes, as a principle | now FAISS `merge_from` / `merge_from_multiple`; no custom compaction |
| Bounded-memory retrain (server k-means, device external sort) | yes, algorithm and thresholds | the old install peaked at 3.7 GB / 2.8 GB; the bounded rewrite peaks at 165 MB / 161 MB (D8); re-targeted to FAISS lists |
| Set directory: generations, `CURRENT` / `PREVIOUS` flip, lock, Windows retries, retrain journal | yes, as-is | proven by tests, a crash matrix and CI on four platforms; no SQLite, no Tantivy (D2) |
| IVF install's `oxv` handling, sidecars, space accounting | no | replaced by FAISS files (D7) |
| `oxv` segments, slot keys, hints, extras, foreign, occurrences, `rot192-i8i4` | no | FAISS files hold codes and ids (D2) |
| Tantivy coupling (`chunkKey` column, resolver, line-text normalizer) | no | R8 |
| Old chunker code and legacy recipes | no | only the version 3 windowing parameters, as a spec (D5) |
| Hybrid ranking code | no | host's job (D9) |

## Kitvei HaKodesh: stack and integration

- **Stack.** Windows only:
  - a Vue 3 + TypeScript UI in WebView2;
  - .NET Framework 4.8 hosts (the Word VSTO add-in, the WebView2 host, the desktop app);
  - all data in `KitveiHakodeshService` (.NET 10, published native AOT), reached over a named
    pipe with MessagePack.
- **Native code** is bound with `[LibraryImport]`: pdfium, tesseract, qpdf, and the Rust
  cdylib `kleikodesh_calendar.dll`.
- **Search** runs on pcinfogmach's `SeforimLibrarySearchEngine`: Rust (Tantivy) behind the
  `seforim_search_native` C ABI, with C# and Dart packages. Its `semantic/` folder (planned to
  move to its own repository) reads Otzaria's `.oxv` sets and keeps its own copy of the
  chunker and installer.
- **Integration.** The service binds `seforim_semantic` with `[LibraryImport]` (AOT-safe),
  exactly like its other native libraries. Alternatively, pcinfogmach links the
  `seforim-semantic` crate into his `engine-ffi` (it is Rust already), which replaces
  `seforim-vectors`. Search requests then carry book filters as `book.id` lists, and hits
  return as `(book.id, lineIndex)`, which his FTS engine already uses.

## Decisions that need the user's call

- **U1. Notes: inline (today's recipe) or separate.**
  - Keeping today's recipe (D5) keeps notes inline, as the published vectors have them.
    Every window with a note already has its vector (100% in unchanged books).
  - Separating them is a recipe change (the old code's text recipe 4). The note's subject
    never mixes into its line, but every line with a note gets new windows to embed.
  - Needs a retrieval check on labelled queries.
  - External evidence (the user passed this on, from the same write-up): keep content that
    changes at different times in separate indexes or segments, so an edit to one never
    re-embeds the other. That argues for notes as chunks of their own. Left to the user.
- **U2. Short windows: own vectors or a neighbour's.**
  - Under today's recipe 94.8% of windows already have a vector.
  - Option A: embed the 578,785 short-context windows their own vectors (about 2.9 h of CPU
    together with the about 89K changed texts; minutes on a GPU). Every key then simply has
    a vector.
  - Option B: keep the old rule that such a window shares a neighbour's vector. Only the
    about 89K changed texts are embedded (about 25 min of CPU), but the key map must then
    point a short window at another key.
- **U3. Search inside selected books** (Kitvei HaKodesh's `Selection` / `AtBookIds`).
  - Option (a): an `IDSelector` of the books' keys with nprobe escalation (pure FAISS; slow
    for very narrow filters).
  - Option (b): a per-book exact scan of the keys from the key map, through a FAISS direct
    map (`make_direct_map`, about 200 MB of RAM at 12M ids).
  - Option (c): the old per-book runs table re-targeted to FAISS lists.
  - External evidence (the user passed this on, from the same write-up): filter *during* the
    vector search, not after it. Running the vector search and the metadata filter
    separately and intersecting the results often returned nothing; filtering inside the
    search fixed it. That supports testing FAISS's built-in ID filter (`IDSelector`, option
    (a)) first. Left to the user.
- **U4. Key map format** (recommended: the bucket-indexed sorted file, D3).
  - It is 125 MB, 84 ns a lookup, exact, built in under a second, and needs nothing beyond
    a file.
  - The MPHF is 102 MB but adds a crate and a 32-bit fingerprint.
  - SQLite (364 MB, 4 µs a lookup) is ruled out by R10.
- **U5. How Otzaria binds it.**
  - The plugin links the Rust crate: fastest, but two integration paths to test.
  - Or both hosts use the C ABI: one path, one more FFI hop for Otzaria.
- **U6. ABI wire format.** MessagePack (compact; both hosts already use it) or JSON (easy to
  debug). pcinfogmach's engine supports both behind a switch.
- **U7. Retrain assignments.**
  - Shipped by the server: 10–17 MB, cheap on devices.
  - Computed on devices: no download, heavy CPU.
- **U8. Release integrity.** SHA-256 in a manifest over HTTPS (as today), or also a signed
  manifest (minisign/ed25519, a TUF-style root) against a compromised release account.
- **U9. Models.** Daas-P256 only at launch, or several model families from day one (each
  family has its own quantizer, keys and releases).

---

## Spikes

| Folder | What it measures | Run |
|---|---|---|
| `spikes/recipe_identity` | today's recipe through `crates/seforim-text`, `seforim.db` read by a stand-in host (`host.rs`): every window written as the old plan's records, timed; `compare.py` holds them against the old build's plan (counts only); `overlap.py` measures published-vector reuse | `cargo run --release -p recipe-identity -- <seforim.db> [--out r.bin] [--threads N] [--books a,b]`; `python compare.py <plan dir> r.bin`; `python overlap.py <set.oxv> r.bin [old_books.tsv seforim.db]` |
| `spikes/recipe_closure` | the identifier closure of the old code from given roots (upper bound) | `python closure.py <file.rs> <root>... [--extract out.rs]` |
| `spikes/keymap` | key-map variants on the real windows: size, build, lookup, RSS | `cargo run --release -p keymap-spike -- build r.bin <dir>`; `... probe <variant> <dir>` |
| `spikes/keys` | the withdrawn fresh recipe: every window's key from `seforim.db`; whole library, per book, peak RSS; optional SQLite key map | `cargo run --release -- <seforim.db> [--threads N] [--books a,b] [--repeat R] [--sqlite out.db]` |
| `spikes/key_overlap` | share of windows that already have a published vector (`overlap.py`); real delta size between two library versions (`delta.py`) | `python overlap.py <set.oxv> <keymap.db> [old_books.tsv seforim.db]`, `python delta.py <old.u64> <keymap.db>` |
| `spikes/faiss_native` | FAISS-only storage: content-key ids, standalone-code deltas, merge, delete-by-key, mmap, on-disk lists | `python spike.py [N] [nlist]` (`faiss-cpu==1.16.1`, numpy) |
| `spikes/embed_cost` | model throughput on CPU, tokens per text | `python spike.py <seforim.db> <model dir> [samples] [threads]` (onnxruntime, zstandard, `tokenizers<1`) |
| `spikes/host_abi` | the C ABI from C# (`[LibraryImport]`) and Dart (`dart:ffi`) | `cargo build --release` in `rust/`; `dotnet run -- <db> <title>`; `dart run abi_check.dart <dylib> <db> <title>` |

Under R10, `host_abi` reads `seforim.db` inside library code: it is to be redone with a
harness that plays the host, as `recipe_identity` now is. The Python scripts are measurement
tools, not part of the library.

**Data.**
- `seforim.db` v44, 5.09 GB, Mac;
- `seforim.db` v42 on win-pc;
- the published Daas-P256 set v43 (one 3.5 GB segment, format 3);
- the Daas-P256 model from Otzaria's catalogue.

**Machines.**
- Apple M4 (10 cores, 16 GB);
- win-pc: i7-14700, WSL2, run inside `systemd-run --user --scope -p MemoryMax=4G -p AllowedCPUs=4,5`.

All runs are warm-cache, except the first full Mac run. Page cache was not dropped on win-pc,
so as not to disturb other measurements there.
