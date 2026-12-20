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

## S2. The key file: built by the server, downloaded incrementally (built)

Designed for small incremental updates from the start; it depends on nothing a published set
does or does not record. Code: `crates/line-keys` (format, writer, reader, publishing, the
device's rebuild, resolver; no SQLite), written by `tools/build-plan`, with the server's chores
and checks in `tools/key-delta`. A crate of its own beside `crates/engine`, which stays as it
is; it uses the engine only for the resolver ports and the set it plans against.

- **What.** Per library version, every window's key: books by `book.id`, lines by `lineIndex`,
  windows by ordinal. Little-endian, written in one forward pass:

  | Part | Contents |
  |---|---|
  | header, 16 B | magic `OTZKEYS\0`, format version, library version |
  | one block per book, self-contained (offsets relative to the block), 8-aligned, ordered by the release that last changed the book, then `book.id` | keys `u64` x windows (`ChunkKey::column_value`, the 64 bits a published set stores); marks `u32` per 64 lines (window index of lines 0, 64, ...); window count `u8` per line; window ordinal `u8` per window (ordinals can skip: a window that cleans to nothing or repeats is dropped) |
  | book table, 32 B per book, by `book.id` | id, block offset, lines, windows, release |
  | footer, 32 B | table offset, lines, windows, books, library version |
  | trailer, 32 B | SHA-256 of every byte before it |

  A line is a row in `(lineIndex, id)` order; the builder refuses a book whose recipe lines are
  not exactly its rows (none in v42 or v44). A hit's record `(book, hint, window)` is checked by
  reading one entry, so no text and no `anchor` are needed on the device. Opening reads the
  table only (about 1-2 ms warm); each block is checked against its counts when first read,
  the whole file by `verify` (0.45 s on the M4).
- **Built** in the same server pass that plans the vectors (S1, `build-plan --keys`), so it
  agrees with them by construction, or alone (`build-plan --keys-only`). With
  `--previous-keys` it is published against the last release's file
  (`line_keys::update::publish`): a book whose block is unchanged keeps its release, so its
  block stays before this release's; changed and new books take this release.

  | | v44 (Mac M4) | v42 (win-pc, 2 CPUs) |
  |---|---|---|
  | Books / lines / windows | 8,372 / 8,068,680 / 12,725,971 | 8,300 / 8,002,738 / 12,595,817 |
  | File | 123,421,864 B | 122,177,680 B |
  | `--keys-only` build | 40.9 s, 385 MB peak RSS (10 threads); 63.7 s, 219 MB (4 threads) | 158 s, 132 MB (2 threads) |

  The 4- and 10-thread files are byte-identical.
- **Incremental updates (S2a).** Everything a device at version `v` lacks is one suffix: from
  the first block of a release after `v` (`KeyFile::suffix_start(v)`, or the manifest's
  offset) to the end, which carries the new table, footer and trailer. The device rebuilds the
  whole file in one streaming pass (`line_keys::update::rebuild`): its own blocks the new table
  places before the suffix, copied in file order (each must be in its old file with the same
  release), then the suffix as it is; the result is kept only if its trailer and the
  manifest's per-8-MiB SHA-256 (`update::chunk_hashes`) match. Memory: one book and the tables.
- **Measured, v42 to v44** (the real update; each side's key file built where its `seforim.db`
  is, only the changed books' blocks moved between the machines; v44 rebuilt from them on
  win-pc has the Mac file's SHA-256): 7,854 books unchanged, 418 changed, 100 added, 28
  removed. **Suffix 28,977,832 B raw, 22,713,454 B with zstd -19 (23,828,732 B with zstd -3)**;
  keys are hashes and barely compress. Rebuilt on win-pc (2 CPUs, `MemoryMax=4G`) in 0.45 s at
  **8.8 MB peak RSS**, byte-identical to the published v44 file, chunk hashes matching. The
  418 changed books are large (1,751,612 lines); 177,756 of their 2,814,820 windows are new,
  so a per-line edit script against the old blocks would carry 3.5 MB raw (2.6 MB with zstd),
  measured with an earlier build of this crate; that delivery was dropped for the suffix
  (S2a), which needs no per-version deltas.
- **In step with the host's library (R7).** Updates go by library version only: the engine
  knows the version its data is for and fetches what it needs itself (S2a). The engine reports
  that version (`KeyFileResolver::library_version`); the host compares it with its own
  `seforim.db` version and, while they differ, decides what to do (wait, or filter the
  results). The engine takes nothing per book from the host.
- **Stored** in the existing set directory, as one more immutable file per generation
  (`gen-NNNNNN/keys.olk`); the generation and `CURRENT` mechanism is unchanged. The API's seam
  (`resolver_for`, `live_keys_for`) opens it; putting it there on install is not wired yet.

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
- **To measure first:** real churn and that dead fraction per release (the key file's
  changed books and their bytes for v42 to v44 are in S2), GitHub behaviour under many parallel ranges, apply cost and peak memory
  on the weak laptop and a low-end phone.

## S3. Resolution on the device (built)

`line_keys::KeyFileResolver` implements `CandidateResolver` and `LiveKeySource` over the mapped
key file, with today's algorithm (the plugin's `LiveResolver`): each record at its hint (the
line holds the hit's key in any window; an alias record, its anchor in window 0); else the
nearest line of that book that holds it; under a filter's plan, the admitted books the text
arrived in; then each book's other lines of the text, nearest first, while `MAX_LINES_PER_HIT`
(32) lasts; for hits still unresolved, one pass over the whole file (every window, in
parallel), kept per value; then today's `finish_resolved_lines`: aliases beside their owners
left out, lines ordered by occurrence-adjusted score, a line two hits share kept once for the
better. No text is read and no key is recomputed. The API's `resolver_for` gives it for a
generation with a key file, and `Engine::similar` finds a line's vector by its key there.

- **Filters.** Admitted books are `book.id` lists: a filter's `book_paths` (`id:<n>`), or the
  host's own mapping (`with_admission`); facets without one are refused. `plan` (made before a
  filtered search, as today) finds the texts the admitted books hold that the set records in
  none of them (`SegmentSet::book_occurrences`), their live slots (one pass over the set) and
  the unreached ones; a planned search takes no whole-file pass.
- **What a line carries.** `file_path = "id:<book.id>"`, `segment = lineIndex`,
  `line_id = book.id << 32 | lineIndex`, `line_hash` = the line's window-0 key (0 without one),
  the window; section, facets, title and reference empty, for the host.
- **Compaction.** `book_keys` gives every line's window-0 key; `resolve_record` every line of the
  book that holds a record's text, nearest first, its window-0 key as the (narrow) anchor.
- **Not mirrored.** Arrivals for unfiltered searches (today's library plan); arrivals of short
  lines through their alias with no slot of their own; today's caps and budgets that bound
  recomputing keys from text; line ranges (`selected_slots` keeps the trait's refusal).
- **Measured on the Mac** (v44 key file, published set v43, the 119 queries' top 100 through
  the engine's own scan; resolve time only; a hit counts as resolved when a returned line holds
  its text, since a line two hits share is returned once):

  | | Lines | Hits with no line | Resolve: first, then p50 / p95 / max | Plan |
  |---|---|---|---|---|
  | Unfiltered | 12,709 | 45 (texts gone since v43) | 4.6 ms, then 2.2 / 9.3 / 18.6 ms | none |
  | Talmud Bavli (1,966 books) | 13,115 | 172, none held by an admitted book | 0.5 ms, then 1.1 / 2.5 / 3.3 ms | 929 ms once: 263 arrived texts, 0 unreached |
  | One Mishna Berura book | 11,395 | 0 | 0.8 ms, then 0.8 / 1.0 / 1.0 ms | 20 ms |

  The first whole-file pass after opening, which also checks every block, took 136-177 ms.
  Every resolved line of the first 20 queries (2,034 unfiltered, 2,058 Talmud, 1,901 Mishna
  Berura) was checked against the text through the recipe: the window it names holds the hit's
  key (or the alias's anchor), in every case. The resolver's own peak RSS was not separated
  from the scan's mapped 3.5 GB segment.

**Measured against today, by an earlier prototype** (win-pc, 2 CPUs under `MemoryMax=4G`; library v42, with its own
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

## S4. Host interface: a Rust API

`crates/api`, package `seforim-semantic`: plain Rust, one method per capability Otzaria uses, with
typed requests and results and one error type; no C layer yet (how Otzaria binds it is the
user's call, and a binding wraps these one-liners). The host passes nothing per book:
`Engine::open` takes the set directory and the query model, and `Engine::library_version` reports
which library version the engine's data is for; the host compares it with its own `seforim.db` and
pauses or filters results. `Engine::search` takes a query, paging and optional `book.id` filters
and returns `(book.id, lineIndex, window, score)`; `Engine::similar` does the same from a line's
stored vector, so no text crosses. The host reads the text it shows and merges with its lexical
results through `(book.id, lineIndex)` (R8). Also `embed`, `query_tokens`, `info`,
`vectors_info`, `reload`, `compact`, `verify`, `retire_previous` and `debug_scan`.
`Engine::check_for_updates` runs S2a on its own thread (poll `progress`, `cancel`, `wait`): the
release index, resumable downloads into `incoming/` (HTTP ranges, `ureq` over rustls with ring),
SHA-256 checks, then the existing install path. Its first version picks the smallest set of whole
packages from a provisional release index; it moves to S2a's suffix layout when the server
publishes it. Search resolves hits through one seam (`resolver::resolver_for`): the key-file resolver (S3)
for a generation with a key file, else the engine's `NoResolver`.

## S5. Kept as it is

| Part | Status |
|---|---|
| Index: IVF4096 SQ8 non-residual beside the `oxv` segments | unchanged |
| Set directory: generations, `CURRENT` / `PREVIOUS` flip, lock, Windows retries | unchanged; the key file is one more file per generation |
| Install path for a new segment | unchanged; what is downloaded and how is S2a |
| Bounded retrain install (R9): 165 MB weak laptop, 161 MB Android emulator | unchanged |
| Query model (ONNX Runtime + tokenizer) | unchanged |
| Engine tests: 804 / 844 / 871 passed (none / mock-embedding / faiss-ivf), as at `ef49c28` | unchanged |

## S6. Later, with the user's approval only

Switch Otzaria to this engine; then remove from the Tantivy engine the `chunkKey` column and its
computation, the semantic modules, and copy the three borrowed helpers into it.

## Decisions that need the user's call

- **How Otzaria binds it:** the user will say; the Rust API (S4) is what any binding wraps.

## Spikes and tools

| Folder | What it does |
|---|---|
| `tools/build-plan` | the server's vector plan from `seforim.db` through the recipe (S1), and the key file (S2) |
| `crates/line-keys` | the key file: format, writer, reader, publishing, the device's rebuild, resolver (S2, S3) |
| `tools/key-delta` | the server's key file chores (digests, subsets, merges, publish, suffix, rebuild) and a resolve check over a vector set |
| `tools/host-sim` | the stand-in host that reads `seforim.db` for the tools and spikes |
| `spikes/recipe_identity` | every window of the library through the recipe; `compare.py` against the old plan |
| `spikes/recipe_closure` | the identifier closure of the old code from given roots |
| `spikes/keymap` | key-map variants on the real windows: size, build, lookup, RSS |
| `spikes/keys`, `spikes/key_overlap` | the withdrawn fresh recipe, kept for the record |
| `spikes/faiss_native`, `spikes/embed_cost` | earlier measurements, outside the separation |
| `crates/api` | the host interface (S4) and its tests |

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
