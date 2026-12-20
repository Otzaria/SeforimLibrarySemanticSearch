# SeforimLibrarySemanticSearch: design

Status: design and spikes only (2026-12-20). No product code yet. Every number below comes from
a script in [`spikes/`](../spikes) run on real data, unless it is marked as an estimate.

**In short.** One Rust library behind a small C ABI. It depends on `seforim.db` and nothing
else. Vectors live in FAISS's own IVF files, with the content key of each text as its FAISS
id. A SQLite catalog on the device holds the key map (`key -> (book.id, lineIndex)`), the
state of each book, and the commit point. The device computes keys itself, only for books whose
`book.contentHash` changed. The repository publishes its own releases: a base, small deltas
of standalone FAISS codes plus tombstones, and an occasional retrain. A device applies a
delta as an immutable segment plus one SQLite transaction. Hits come back as
`(book.id, lineIndex)`, read live, which is the only key any lexical search needs for a merge.

The binding requirements are those of the old repository's `docs/REQUIREMENTS.md` (1–9);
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
- **Practice.** The SQLite, pdfium and libgit2 pattern: one C library with many language
  bindings. It is also exactly what both hosts already do:
  - Kitvei HaKodesh loads `kleikodesh_calendar.dll` (a Rust cdylib with a MessagePack C API,
    `kk_calendar_call`), plus pdfium, tesseract and qpdf, through `[LibraryImport]`.
  - pcinfogmach's `SeforimLibrarySearchEngine` is a Rust engine behind `engine-ffi`
    (`seforim_search_native`, a JSON/MessagePack wire) with C# and Dart packages. This
    repository copies that shape on purpose, so both developers work with one familiar layout.
- **Evidence.** `spikes/host_abi`: the same `seforim_semantic` dylib, called from C#
  (.NET 9, `[LibraryImport]`) and from Dart 3.14 (`dart:ffi`) on macOS. Both return
  `[{book_id:1, line_index:0..2}]` read live from the real `seforim.db`.
- **From the old code.** Nothing. The old crate is reached only through Otzaria's
  Tantivy plugin (flutter_rust_bridge). Kitvei HaKodesh therefore re-implemented the old
  `.oxv` reader, chunker, install and compaction in its own Rust
  (`SeforimLibrarySearchEngine/semantic/seforim-vectors`). That duplicate exists only
  because no shared library existed. This design removes the need for it.

### D2. Vector storage: FAISS's own IVF files and a SQLite catalog; no custom segment format

- **Choice.** Codes and ids live only in FAISS IVF files:
  - `IndexIVFScalarQuantizer`, SQ8, inner product, `by_residual = False`;
  - ids = 64-bit content keys (D3);
  - read zero-copy with `IO_FLAG_MMAP_IFC`, or as `OnDiskInvertedLists` after a compaction.

  Everything else lives in one SQLite file, the *catalog*: the key map, the state of each
  book, the segment list, the deleted keys, and the release number. The old `oxv` format and
  its sections (slot keys, hints, extras, foreign records, occurrences, the `rot192-i8i4`
  codec, block CRCs) are not needed and are not carried over.
- **Practice.** An ANN index file next to a transactional metadata store:
  - Lucene: immutable segment files plus a `segments_N` commit point and live-docs bitsets
    for deletes;
  - LanceDB: data files plus versioned manifests;
  - sqlite-vec: everything in SQLite, but the vector bytes stay in FAISS's mmap-able file
    here, because FAISS searches it in place.

  In every one of them, ids are the application's key and metadata sits beside the index,
  not inside a bespoke vector format.
- **Evidence.** `spikes/faiss_native` (FAISS 1.16.1, 2M vectors, nlist 4096):
  - The file is 0.8% larger than the raw payload (codes plus 8-byte ids).
  - Ids come back as content keys.
  - Opening with `IO_FLAG_MMAP_IFC` takes 4 ms and adds 1 MB of RSS.
  - `merge_from` (code copy) and `remove_ids` with `IDSelectorBatch` (delete-by-key) take
    10–130 ms.
  - `OnDiskInvertedLists` builds and searches with the same results.

  At 12.32M distinct keys, the store is 12.32M × 264 B = 3.03 GiB, against 3.26 GiB for
  today's published `oxv` file (R4).
- **From the old code.** Only the index choice (D6). The `oxv` format was there to hold
  vectors the old exact scan read, then for slot keys beside "vectorless" FAISS indexes. With
  content keys as FAISS ids, neither job remains.

### D3. Keys: a hash of the embedded text, computed on the device

- **Choice.** `key = first 8 bytes of SHA-256(exact text given to the model)`, read as a
  big-endian `i64`. It is the FAISS id, and it is equal across server and devices by
  construction. Identical texts share one vector. The device computes keys from its own
  `seforim.db`, for changed books only (D4), and stores `key -> (book.id, lineIndex, window)`
  in the catalog. No position hints are shipped.
  - Collisions: with N = 12.3M keys, the chance of any collision is N²/2⁶⁵ ≈ 4·10⁻⁶. The
    server refuses a release with one.
  - A new text that collides with an old key: about 10⁻⁷ per release.
- **Practice.** Content addressing (git objects, rsync blocks, content-defined dedup), and
  Lucene's external application ids with delete-by-term. Here the key map is the postings
  list from key to lines, rewritten per book.
- **Evidence.** `spikes/keys` (Rust; real `seforim.db` v44: 8,372 books, 8,068,680 lines,
  12,952,335 windows, 5.98 GB of decoded text):

  | Machine | Threads | Whole library | Peak RSS |
  |---|---|---|---|
  | Apple M4 | 10 | 35.5 s | 421 MB |
  | Apple M4 | 4 | 37.2 s | 245 MB |
  | Apple M4 | 1 | 97.9 s | 165 MB |
  | M4, efficiency cores only (`taskpolicy -c background`) | 4 | 147 s | 238 MB |
  | win-pc WSL, CPUs 4,5 (probably one i7-14700 core with HT), `MemoryMax=4G`; its library is v42 (8,300 books, 8.0M lines) | 2 | 116 s | 137 MB |
  | win-pc WSL, as above | 1 | 226 s | 98 MB |

  A typical changed book, one thread, warm:

  | Book | M4 | win-pc |
  |---|---|---|
  | median, 200 lines | 0.5 ms | 1.7 ms |
  | p90, about 2,030 lines | 31–35 ms | 95–110 ms |
  | largest, 190,453 lines | 1.0 s | 2.4 s |

  A real update, v42 to v44: 552 books changed (6.6% of books), holding 1,881,462 lines (23%).
  Their keys take about 23% of the whole-library times: about 9 s on the M4 with 4 threads,
  about 27 s on win-pc with 2 threads.

  The catalog write for all 12.95M rows takes 4.0 s, plus 6.0 s for the index, on the M4
  (13.3 s plus 13.5 s on win-pc). Size: 536 MB
  in the naive layout; 354 MB in the chosen layout (table clustered on `(key, book, line)`
  234 MB, plus per-book key blobs for delete-by-book 102 MB).
- **Alternatives weighed.**
  - *Ship hints* (`key -> position` per changed book). That would be about 10 B a changed
    line, about 19 MB for v42 to v44, and only valid for one exact `seforim.db` version. A
    device that skips a version, or updates the library before semantics, needs other hints.
    It also saves only seconds of CPU.
  - *Lucene-style stable external ids from the library*. `seforim.db` ids and positions are
    not stable (R7), so no such id exists. The content key is the only stable identity.
  - *Positional keys* (title + lineIndex). They break on any edit.
- **From the old code.** The idea of keying vectors on the embedded text (the old
  `ChunkKey`). It is the right idea and is not code-specific. The old 16-byte keys and
  `compute_semantic_id` are dropped: 8 bytes is what FAISS ids hold and what the published
  set already stores (format 3).

### D4. Library sync: `book.contentHash` decides what to recompute

- **Choice.** On open, compare the catalog's `book_state(book, content_hash)` with
  `SELECT id, contentHash FROM book` (8,372 rows, milliseconds). Matched as a multiset by hash:
  - same hash, same id: nothing to do;
  - same hash, new id: relabel the rows, no recompute;
  - new or changed hash: recompute that book's keys (D3);
  - hash gone: delete that book's rows.

  All of it runs in one SQLite transaction, so a result never names a line that the current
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

### D5. Text recipe: our own recipe on `seforim.db`; reuse vectors by text identity, without porting code

- **Choice.** Recipe `seforim-text-1`, defined on `seforim.db` alone:
  1. **Decode.** `line_content` and `line_note.body` are zstd frames with the `zstd_dict`
     dictionary.
  2. **Clean.** The cleaning the Daas model was trained with: tags out, NFKC, U+0591–U+05C7
     out, whitespace collapsed, ״→" and ׳→'.
  3. **Sections.** A line whose HTML starts with `<h` opens a new section.
  4. **Windows.** The windowing the model was built and evaluated with:
     - a line shorter than 20 characters takes balanced context from up to 2 lines on each
       side, inside its section;
     - longer lines are cut into word-snapped 512-character windows with 128 characters of
       overlap, as many as are needed to cover the line (at most 255).
  5. **Notes.** Notes are windowed on their own, or inline; see the user decision U1.

  The key is SHA-256 of the final string (D3). The recipe is versioned in every release
  manifest.
- **Why not byte-identical with today's keys.** Today's keys are computed from the Tantivy
  plugin's indexed text: `LINE_TEXT_VERSION` 4, `hebrew_query::normalize_text_for_indexing`
  and the `note_spans` projection. That is about 8,000 lines of lexical-engine code
  (`hebrew_query.rs` 5,825 lines, `note_spans.rs` 2,044), followed by the old windowing.
  Reproducing it bit for bit means porting the lexical engine's normalizer into a repository
  that must not depend on it (R8). Any slip silently leaves lines without vectors.
- **Why re-embedding is mostly unnecessary anyway.** A vector belongs to its text, so any
  window whose text is byte-identical to an already embedded text reuses that vector. The
  build machine's warehouse of f32 vectors, keyed by the text's full SHA-256, makes that free
  and lossless. `spikes/key_overlap` against the published v43 set (11,532,847 keys):
  - 82.6% of this recipe's windows already have a vector, without any tuning;
  - in books unchanged since v42: 87.9% for lines without notes, 3.8% for the 0.57M windows
    of lines with notes (v43 kept notes inline);
  - left to embed: 2,176,504 distinct texts.
- **Cost of the alternatives.** Daas-P256 measured on the M4 CPU (4 threads): 59 texts/s in
  length-sorted batches of 32; 19 texts/s one text at a time. Texts average 67.5 tokens
  (median 33).

  | Work | M4 CPU, no GPU at all | One server GPU, estimate only (assumes 20–50× the M4 rate) |
  |---|---|---|
  | Full re-embed, 12.32M texts | about 58 h | about 1–3 h |
  | Reuse plus the remaining 2.18M | about 10 h | under 30 min |

  Either is a one-time server cost. It never reaches a device.
- **External evidence (the user passed this on, from a published write-up on semantic search
  over billions of notes).** For them, chunk size made little difference to retrieval
  accuracy. That backs keeping the existing recipe's windows rather than tuning them.
- **From the old code.** The windowing *semantics and parameters* (the old chunker's
  version 3: 20, 2, 512, 512/128, 255). They are the model's input contract: the model was
  fine-tuned and measured on them. Kept as a specification, re-implemented in a small module.
  The Daas cleaning rules are kept for the same reason; the old file states them as a frozen
  Python reference. Not kept: chunker versions 1 and 2, text recipes 1–4 for other models,
  the "short" flag, and semantic ids.

### D6. Index and search: FAISS IVF4096 SQ8, non-residual, trained once on the server

- **Choice.**
  - **Index.** `IndexIVFScalarQuantizer(IndexFlatIP(256), 256, 4096, QT_8bit, IP)`,
    `by_residual = False`, centroids and SQ8 ranges trained once on the server.
  - **Search.** Embed the query, then:
    1. the coarse quantizer assigns the query once;
    2. FAISS's `search_preassigned` runs on each segment (all segments share one quantizer);
    3. the top-k lists are merged;
    4. deleted keys are excluded with `SearchParametersIVF.sel`;
    5. each key resolves through the catalog to `(book.id, lineIndex)`;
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
  3. One SQLite transaction: insert the segment row; record the tombstones that no local
     line still references (garbage collection that tolerates version skew between library
     and semantics); set `release = N`.

  The commit is the switch. Crash before it: the new file is an orphan, deleted at the next
  open. Crash after it: the release is fully in. Readers hold a generation and reopen. Files
  are deleted when no reader holds them. When segments exceed a count, or deleted keys
  exceed a share, the device compacts: all segments merge list by list into one
  `OnDiskInvertedLists` file (`merge_from_multiple`, the call FAISS's own `merge_ondisk`
  uses), dropping deleted and orphaned keys. The swap is again one transaction. Memory is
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
  `merge_from_multiple`) instead of `oxv` compaction. The old `install_package_with_ivf`,
  segment-set files, sidecars and space accounting are replaced by the commit protocol above.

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
    re-encoding, by an external distribution sort in a fixed memory budget, then one
    transaction swaps the files.
- **Practice.** External merge or distribution sort, the textbook bounded-memory
  reorganisation; FAISS k-means.
- **Evidence.** Today's retrain install (old code at `c4701f9`, the real library's release,
  cold cache) **does not meet R9**:
  - peak VmHWM 3.7 GB on the weak laptop (WSL cgroup `MemoryMax=4G`, 2 CPUs; it hit the cap
    and was reclaimed 49k times);
  - 2.8 GB on the Android arm64 emulator (4 GB, 2 cores).

  Two anonymous buffers of about 1.2 GB each, plus about 2–3 GB of index pages mapped
  resident, make up the peak. The bounded-memory rewrite (external sort in a fixed budget)
  is still being built on `ivf-nonresidual`: its memory is **pending measurement**.
- **From the old code.** The algorithm and thresholds (`tools/ivf/retrain_ivf.py`,
  `install_ivf_retrain`), re-targeted from `oxv` slots to FAISS inverted lists. The
  server side and the thresholds are kept because they are measured. The device side is kept
  as an algorithm (external sort in a fixed budget), the textbook way to meet R9; whether
  it does is pending the rewrite's measurement. An alternative needs no download of assignments: the device
  decodes its own codes and assigns them to the new centroids. It was rejected for now:
  about 12M × 4096 × 256 multiply-adds is too heavy for weak devices.

### D9. Hybrid merging only through `(book.id, lineIndex)`

- **Choice.** The library returns `(book.id, lineIndex, window, score)`. The host's lexical
  engine returns its hits in the same key, read from the same `seforim.db`. An optional
  helper fuses two ranked lists with Reciprocal Rank Fusion. Ranking policy (metadata
  bonuses, grouping) stays in the host.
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
| Bounded-memory retrain (server k-means, device external sort) | yes, algorithm and thresholds | today's install peaks at 3.7 GB (weak laptop) / 2.8 GB (Android emulator), over R9; the bounded rewrite is pending measurement; re-targeted to FAISS lists |
| IVF install | no | replaced by immutable segments plus a SQLite commit (D7) |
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

- **U1. Notes: separate or inline.**
  - Separate: a note's subject never mixes into its line, which is better semantics in
    principle; about 0.57M windows need embedding.
  - Inline (as v43): about 88% vector reuse.
  - Needs a retrieval check on labelled queries.
  - External evidence (the user passed this on, from the same write-up): keep content that
    changes at different times in separate indexes or segments, so an edit to one never
    re-embeds the other. That argues for notes as chunks of their own. Left to the user.
- **U2. Reuse or a clean re-embed.**
  - Reuse warehouse vectors for identical texts: about 2.2M to embed, under 30 GPU minutes
    (estimate).
  - Re-embed all 12.3M once: about 1–3 GPU hours (estimate), about 58 h on a Mac CPU, and
    one provenance for every vector.
- **U3. Search inside selected books** (Kitvei HaKodesh's `Selection` / `AtBookIds`).
  - Option (a): an `IDSelector` of the books' keys with nprobe escalation (pure FAISS; slow
    for very narrow filters).
  - Option (b): a per-book exact scan of the keys from the catalog, through a FAISS direct
    map (`make_direct_map`, about 200 MB of RAM at 12M ids).
  - Option (c): the old per-book runs table re-targeted to FAISS lists.
  - External evidence (the user passed this on, from the same write-up): filter *during* the
    vector search, not after it. Running the vector search and the metadata filter
    separately and intersecting the results often returned nothing; filtering inside the
    search fixed it. That supports testing FAISS's built-in ID filter (`IDSelector`, option
    (a)) first. Left to the user.
- **U4. Key map footprint.** 354 MB SQLite (about 12% of the vector store), versus a custom
  sorted file of about 220 MB, which is smaller but no longer a proven transactional store.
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
| `spikes/keys` | every window's key from `seforim.db` alone; whole library, per book, peak RSS; optional SQLite key map | `cargo run --release -- <seforim.db> [--threads N] [--books a,b] [--repeat R] [--sqlite out.db]` |
| `spikes/key_overlap` | share of windows that already have a published vector (`overlap.py`); real delta size between two library versions (`delta.py`) | `python overlap.py <set.oxv> <keymap.db> [old_books.tsv seforim.db]`, `python delta.py <old.u64> <keymap.db>` |
| `spikes/faiss_native` | FAISS-only storage: content-key ids, standalone-code deltas, merge, delete-by-key, mmap, on-disk lists | `python spike.py [N] [nlist]` (`faiss-cpu==1.16.1`, numpy) |
| `spikes/embed_cost` | model throughput on CPU, tokens per text | `python spike.py <seforim.db> <model dir> [samples] [threads]` (onnxruntime, zstandard, `tokenizers<1`) |
| `spikes/host_abi` | the C ABI from C# (`[LibraryImport]`) and Dart (`dart:ffi`) | `cargo build --release` in `rust/`; `dotnet run -- <db> <title>`; `dart run abi_check.dart <dylib> <db> <title>` |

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
