# SeforimLibrarySemanticSearch: design

Status: separation in progress (2026-12-20). Scope and binding requirements:
[`docs/REQUIREMENTS.md`](REQUIREMENTS.md); "R7" below means its requirement 7.

## In short

The working semantic engine (from `otzaria-semantic-search`, branch `ivf-nonresidual` at
`ef49c28`, now `crates/engine`) is kept as it is: its index, `oxv` segments, set and generation
files, release packages and deltas, the bounded retrain and the query model. The only goal is to
separate it from the Tantivy (lexical) engine where the two are tangled, so that it works on
its own beside any host (R8, R10).

The server builds everything: the vectors, as today, and now also the **key file** that ties
vectors to lines. A device only downloads, as small incremental updates riding in the same
release packages (R2). A device computes nothing from text and never opens `seforim.db`.

## What is tangled today (from the code)

- **Hit to line.** A scan returns a key and records `(book, hint)`: where the text was when the
  vectors were built. The engine asks its host to turn them into live lines through two ports,
  `CandidateResolver` and `LiveKeySource` (`crates/engine/src/semantic/resolve.rs`). Today
  the Tantivy plugin implements them (`semantic_resolver.rs`, 4,814 lines; `semantic_moves.rs`)
  over a FAST column `chunkKey` (a line's first-window key, 64 bits) that **every** lexical
  indexing computes and stores. No lexical query reads that column.
- **Server build.** The vector plan is read from the Tantivy release index
  (`semantic_plan.rs`, `semantic_corpus.rs`, `export_semantic_plan`).
- **Delivery.** The engine is an `rlib` with no FFI of its own; it reaches the app only inside
  the plugin.
- **Small helpers** the lexical engine borrows from the semantic crate in every build:
  `quoted_phrases`, `CancellationToken`, `LineRef`. Hybrid fusion is called from the plugin.

## S1. Server build: planned through the recipe, not the lexical index (done)

`tools/build-plan` reads `seforim.db` through a stand-in host (`tools/host-sim`), runs the kept
recipe (`crates/seforim-text`), and writes the plan only through the engine's own writers.
On `seforim.db` v44, against today's planner's output: `records.bin`, `books.json`,
`book-hashes.json`, `embed-manifest.json` and `tombstones.bin` are byte-identical,
`embed.jsonl` has the same SHA-256 (9.2 GB), and `plan-manifest.json` differs only in
`parity.checked` (0: there is no lexical `chunkKey` column to audit). 8,068,680 lines,
12,725,971 windows, 12,104,852 distinct keys.

The recipe is today's, byte for byte (line text version 4, Daas chunking 3/3/4). It now runs on
the server only. Its port:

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

Proven identical on all 12,725,971 windows of v44, both against the old build's plan
(`spikes/recipe_identity/compare.py`) and with the input passed through the host interface
(`records.bin` byte-identical, `cmp`). Whole library: 41.5 s on the M4 (4 threads), 82 s on
win-pc's two CPUs, under 210 MB.

## S2. The key file: built by the server, downloaded incrementally

Designed for small incremental updates from the start; it depends on nothing a published set
does or does not record.

- **What.** Per library version, every window's key, in reading order: books by `book.id`,
  lines by `lineIndex`, windows by ordinal. Three parts:
  - a header with the library version it is for, and a book table: `book.id`, first line,
    line count;
  - one `u8` per line: its window count;
  - per window, its `u64` key (the 64 bits a published set stores of each key) and its `u8`
    window ordinal (ordinals can skip: a window that cleans to nothing or repeats is dropped).

  A hit's record `(book, hint, window)` is checked by reading one entry, so no text and no
  `anchor` are needed on the device.
- **Built** in the same server pass that plans the vectors (S1), so it agrees with them by
  construction.
- **Size.** 12,725,971 × 9 B + 8,068,680 × 1 B + about 0.1 MB ≈ 123 MB, downloaded once with
  a base (the base vector set is 3.5 GB). Keys are hashes and do not compress.
- **Incremental updates.** The published key file keeps one self-contained block per book
  (offsets relative to the block, so lines that shift stay inside it), and orders the blocks by
  the release that last changed each book. Everything a device several versions behind lacks is
  then one suffix of the file, fetched with one range request (S2a). The device rebuilds its
  local file in one streaming pass (its unchanged books' blocks plus the downloaded ones),
  checks it against the manifest's chunk hashes, and flips `CURRENT`. Memory stays bounded (R9).
  The size for real updates is **to be measured** under the kept recipe.
- **In step with the host's library (R7).** Updates go by library version only: the engine
  knows the version its data is for and fetches what it needs itself (S2a). The engine reports that version; the host compares it with its own `seforim.db`
  version and, while they differ, decides what to do (wait, or filter the results). The engine
  takes nothing per book from the host.
- **Stored** in the existing set directory, as one more immutable file per generation; the
  generation and `CURRENT` mechanism is unchanged.

## S2a. Updates: the engine fetches its own, in one suffix from any version

Researched in [`UPDATE_DELIVERY_RESEARCH.md`](UPDATE_DELIVERY_RESEARCH.md) (sources there).
What professional systems learned, in short:

- Deltas from many old versions grow without bound on the server and only cover the versions
  chosen: Windows dropped exactly that (express updates) for one package valid from any
  baseline; Android installs an incremental only on its exact source build; Debian caps pdiff
  chains and falls back to the whole file.
- Content-addressed delivery (casync/desync, Riot's patcher, Steam's chunks) needs no chains and
  degrades gracefully with age (desync: 110 MB from a 2-day-old 3.2 GB image, 168 MB from a
  1-year-old one). Riot moved to it: downloads 22% larger than their old deltas, but updates
  fell from over 8 min to under 40 s and failures from 2.2% to 0.3%. No production system
  fetches tiny objects one by one: they pack them, and lay files out so a client's need is a
  few large ranges.
- GitHub Releases (our host) serves single HTTP ranges, not multi-range requests (measured: 501),
  allows assets under 2 GiB, and parallel ranges over HTTP/2 are fast (40 ranges: 1.5 s).

Our vectors are content-addressed already (the key is a hash of the text), so a device knows
exactly what it lacks. The layout makes that need one contiguous range:

- **Per release r, the server publishes** (one GitHub Release):
  - `manifest-r`: the recipe, model and quantizer identity; where the current base is; for
    each release j in the window, the offset, length and count of j's block in the tail; a
    SHA-256 per 8 MiB chunk of every file (content keys hash the text, not the vector bytes).
  - `tail-r`: every vector alive at r that was introduced since the last rebase, ordered by the
    release that introduced it: key, IVF list id (so a phone never computes nearest centroids)
    and codes. A device at version v needs exactly the suffix from `offset[v+1]`.
  - `keys-r`: the key file, its per-book blocks ordered by the release that last changed each
    book (S2), so the changed books are also one suffix; and a small book table.
  - At a rebase (every 16 releases or so, keeping the tail well under the 2 GiB asset limit):
    a full base. At a retrain: the new centroids and a list id per key (S5).
- **The device** reads the manifest; if the recipe, model or quantizer changed, or it is older
  than the window, it takes the base. Otherwise it fetches the tail's suffix and the key file's
  suffix as parallel 8 MiB single ranges, checks every chunk, skips keys it already holds,
  finds removals by merging the old and new sorted key lists, writes a new delta segment through
  the existing install path, and flips `CURRENT`. Resume is per verified chunk; a crash or a
  lost connection leaves the old data in use. No binary patching: the device's work is hashing,
  merging sorted lists and one bounded bucket sort.
- **Estimates** (to be measured on real releases; about 1% churn per release): 1 version
  behind about 35–40 MB in about 8 requests; 5 behind about 0.17 GB; 30 behind about 1 GB
  (about 30% of a base). Server storage: one tail plus the current and previous base, instead
  of a growing fan of deltas.
- **Alternative**, if regenerating the tail every release is unwanted: immutable per-release
  packs plus roll-ups every 4 and 16 releases (cacheable forever, a few more requests, some
  vectors that died later are downloaded). Decided after measuring how many introduced vectors
  die later.
- **To measure first:** real churn and that dead fraction per release, changed books' key
  bytes, compression, GitHub behaviour under many parallel ranges, apply cost and peak memory
  on the weak laptop and a low-end phone.

## S3. Resolution on the device

The engine implements `CandidateResolver` and `LiveKeySource` itself, over the key file
(mmap), with today's algorithm: each record at its hint; else that book's lines nearest-first;
else one pass over the whole array for the hits still unresolved, cached per generation; the
same arrivals planning for filtered searches. No text is read and no key is recomputed: the
keys come from the same server pass as the vectors.

**Measured against today** (win-pc, 2 CPUs under `MemoryMax=4G`; library v42, with its own
Tantivy index and key file; the same 119 queries' top-100 hits from the published set, handed
to both sides). With the published Daas set, today's `LiveResolver` does not use the `chunkKey`
column (it holds another recipe's keys): it reads the text near each hint from `seforim.db`,
normalizes it and recomputes keys. That is where its time goes.

| | Today | Key file |
|---|---|---|
| Unfiltered, cold: first query, then p50 / p95 | 148 ms, then 2,252 / 5,254 ms | 74 ms, then 14.2 / 29.9 ms |
| Unfiltered, warm: p50 / p95 | 2,847 / 7,236 ms (machine loaded) | 13.8 / 30.2 ms |
| Talmud Bavli filter (1,966 books), cold: p50 / p95 | 756 / 3,283 ms | 9.2 / 15.1 ms |
| Mishna Berura filter (3 books), cold: p50 / p95 | 167 / 432 ms | 0.03 / 0.05 ms |
| Startup before the first resolve, cold | 143 ms index open (the app opens it anyway) + 31 ms | 3.7 ms |
| Peak RSS | 521 MB | 181 MB |

On the Mac (v44): today 1,775 / 4,088 ms, the key file 5.8 / 15.2 ms (p50 / p95, unfiltered).
Lines per hit: every line today returns, the key file returns too (one exception: an alias
whose text a book holds twice; each side picks a valid copy). The key file also finds 358–752
more lines per run, almost all further copies of a hit's text that today misses because it
looks for copies by raw `lineHash`. Today's key, recomputed from text, equals the key file's on
every sampled line (17,440 lines in 86 books on v42; 20,044 in 87 books on v44). Not measured:
describing the lines (id, section, facets), which today's resolve includes and the host does
after the key file's; arrivals planning on either side.

## S4. Host interface: a C ABI with C# and Dart bindings

`crates/ffi`, library `seforim_semantic`, in the shape of pcinfogmach's `seforim_search_native`:
opaque handles, UTF-8 `(ptr, len)` requests, owned result buffers freed by one function, a
thread-local last error, an ABI version, and its JSON / MessagePack switch. The host passes
nothing per book: `sem_open` takes the set directory and the query model, and
`sem_library_version` reports which library version the engine's data is for; the host compares it
with its own `seforim.db` and pauses or filters results. `sem_check_for_updates` runs S2a on a
native thread (poll `sem_update_progress`, `sem_update_cancel`, `sem_update_wait`): the release
index, resumable downloads into `incoming/` (HTTP ranges, `ureq` over rustls), SHA-256 checks,
then the existing install path. Its first version picks the smallest set of whole packages from a
provisional release index; it moves to S2a's suffix layout when the server publishes it. A search takes the query
and optional `book.id` filters and returns `(book.id, lineIndex, window, score)`; the host reads the
text it shows and merges with its lexical results through `(book.id, lineIndex)` (R8). One call per
capability Otzaria uses (search with paging and book filters, find similar to a line, embed, query
token counts, updates, compaction, verification, retiring the fallback). Proved from Rust and C;
the C# and Dart bindings wait for the user's call on how Otzaria binds it.

## S5. Kept as it is

| Part | Status |
|---|---|
| Index: IVF4096 SQ8 non-residual beside the `oxv` segments | unchanged |
| Set directory: generations, `CURRENT` / `PREVIOUS` flip, lock, Windows retries | unchanged; the key file is one more file per generation |
| Release packages and deltas | unchanged; a key delta rides in the same package |
| Bounded retrain install (R9): 165 MB weak laptop, 161 MB Android emulator | unchanged |
| Query model (ONNX Runtime + tokenizer) | unchanged |
| Engine tests: 804 / 844 / 871 passed (none / mock-embedding / faiss-ivf), as at `ef49c28` | unchanged |

## S6. Later, with the user's approval only

Switch Otzaria to this engine; then remove from the Tantivy engine the `chunkKey` column and its
computation, the semantic modules, and copy the three borrowed helpers into it.

## Decisions that need the user's call

- **How Otzaria binds it:** link the crate, or the C ABI like Kitvei HaKodesh.
- **ABI wire format:** MessagePack or JSON.

## Spikes and tools

| Folder | What it does |
|---|---|
| `tools/build-plan` | the server's vector plan from `seforim.db` through the recipe (S1) |
| `tools/host-sim` | the stand-in host that reads `seforim.db` for the tools and spikes |
| `spikes/recipe_identity` | every window of the library through the recipe; `compare.py` against the old plan |
| `spikes/recipe_closure` | the identifier closure of the old code from given roots |
| `spikes/keymap` | key-map variants on the real windows: size, build, lookup, RSS |
| `spikes/keys`, `spikes/key_overlap` | the withdrawn fresh recipe, kept for the record |
| `spikes/faiss_native`, `spikes/embed_cost` | earlier measurements, outside the separation |
| `crates/ffi` | the host interface (S4), its Rust tests and a C smoke program (`tests/c`) |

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
