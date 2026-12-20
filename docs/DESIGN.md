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
release packages (R2). A device computes nothing from text and never opens `seforim.db`: it
keeps the IVF indexes, each vector filed under its text's key, the key file and its extras, and
derives from them, per generation, the key directory that ties keys to lines and lines to
vectors (S3).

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
key delta and its applier, the key extras, the key directory and the resolver; no SQLite),
written by `tools/build-plan`, with the server's chores and checks in `tools/key-delta`. A
crate of its own beside `crates/engine`; it uses the engine for the resolver and catalog ports
and the IVF layout it reads ids from.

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
- **Incremental updates (S2a).** The package for library version N-1 -> N carries a key delta
  (`keys.kdelta`, `line_keys::delta`); a base carries the whole key file (`keys.olk`); the
  release index lists either as the package's `keys` file, with its size and SHA-256
  (`key-delta pack` writes it into the package). The server publishes each version's file
  against the last one, so books keep their order, and the delta holds: a header (from and to
  library versions, SHA-256 of the old and new files); in `book.id` order, removed books by id
  and, for each added or changed book, its line and window counts and an edit script against
  its previous lines: runs copied from the old lines `(old line, count)` and the new lines with
  their windows (count, ordinals only when not 0, 1, 2, ..., keys); varints throughout; a
  SHA-256 trailer. An unchanged book costs nothing; an unchanged line inside a changed book
  costs only its share of a copied run, however far it moved. The device (`crates/api`
  update) checks the download against the index, applies the delta in one streaming pass (the
  books it does not name copied in the old file's order, then the added and changed ones), keeps
  the result only when the delta's, the old file's and the new file's SHA-256 all match, and
  only then calls the engine's install, which flips `CURRENT`; a failed install takes the new
  key file back. Memory: the delta's own keys and one block.
- **Measured, v42 to v44** (the real update; each side's key file built where its `seforim.db`
  is, only the changed books' blocks moved between the machines; v44 rebuilt from them on
  win-pc has the Mac file's SHA-256): 7,854 books unchanged, 418 changed, 100 added, 28
  removed. The 418 changed books are large (1,751,612 lines); 177,756 of their 2,814,820
  windows are new. **The key delta is 3.5 MB raw (3,503,022 B), 2.6 MB with zstd -19
  (2,644,769 B)**, applied on win-pc (2 CPUs, `MemoryMax=4G`) in 0.40 s at **11 MB peak RSS**,
  byte-identical (measured with an earlier build of this crate). Shipping the changed and added
  books whole would be 28,977,832 B raw, 22,713,454 B with zstd -19: keys are hashes and barely
  compress, so eight times more.
- **Key extras** (`keys/v<N>.oka`, `line_keys::extras`): what the device cannot work out from
  the key file: the alias pairs (a short line's window-0 key and the key of the neighbour's
  vector it uses; 534,940 on the published v43 set) and each book's `textHash` (8,394). Header,
  pairs and hashes sorted, SHA-256 trailer: 8.69 MB, 8.54 MB with zstd -19 (hashes do not
  compress). Taken from the server's segment set (`key-delta extras`); a base package carries the
  file (`keys.oka`), a delta package the pairs and hashes removed and added (`keys.okadelta`, with
  the SHA-256 of both files), and the device keeps the result only when it is the server's file.
- **In step with the host's library (R7).** Updates go by library version only: the engine
  knows the version its data is for and fetches what it needs itself (S2a). The engine reports
  that version (`KeyFileResolver::library_version`); the host compares it with its own
  `seforim.db` version and, while they differ, decides what to do (wait, or filter the
  results). The engine takes nothing per book from the host.
- **Stored** in the existing set directory, one immutable file per library version
  (`keys/v<N>.olk`), written by the update before the engine's install and pruned after it to
  the new version's and the previous one's. Not inside a generation's directory: the engine's
  install creates and flips that directory itself, and a compaction makes a new generation of
  the same version, which keeps resolving through the same file. The key directory of each
  generation (S3) is built over the file of the version that generation is for.

## S2a. Updates: simple, incremental, cheap for the server and the user

- **The app only asks.** The app calls "check for updates". The engine reads the server's
  small release index, compares the library version its data is for with the latest, and
  downloads and installs what it needs on its own.
- **Release packages:** one delta package per library version (the IVF index of its new
  vectors, the key delta and the key extras delta of S2), and a full base re-published from time
  to time. Only the
  packages that exist are kept on the server: no fan of deltas from older versions.
- **The engine picks the cheapest path:** the chain of deltas from its version, or the full base
  when that is smaller (sizes from the index). This is how Otzaria's own `seforim.db` updater
  chooses, and how Debian's apt falls back to the whole file. As in Otzaria's vector updater, a
  chain longer than 8 deltas or above half the base's bytes gives way to the base.
- **The release index** (`index.json`, written by `tools/release-index` from the package
  directories; writer and reader share `crates/api`'s types): `latest` and, per package, `from`
  (absent for a base), `to`, and its files (`manifest`, `ivf_index`, optional `ivf_rotation`,
  `keys`, `key_extras`), each `{url | parts: [{url, size, sha256}], size, sha256,
  compression?}`: size and SHA-256 of what is downloaded, before `zstd` is undone; `parts` for
  a file split by GitHub's 2 GiB asset limit, joined in order. The IVF index is published as the
  files its manifest lists (`release-files`: compressed, split), or else as the `.ivf.faiss`
  `release-ivf` named; the server's `.oxv` segment is not published. URLs are absolute or relative to
  the index, and `../` steps up, so an index published as an asset of its own release names the
  packages' assets as `../<tag>/<asset>`: one plain `releases/download` URL (not the rate-limited
  API), and the same tree works from a mirror folder through `file://`. The writer checks every
  file against its release manifest, refuses a key file, key delta or key extras of another
  version, and
  refuses an index in which a package's version leads by no deltas to the latest; `--prune`
  keeps the newest base, the one before it and the deltas since that one.
- **Download** into the set's `incoming/` directory, resumable (HTTP ranges), each file checked
  against its SHA-256, then the existing install path and the usual generation flip, so a crash
  or a lost connection leaves the old data in use. Progress is reported; the app may cancel.
- **The model comes with the vectors.** The index lists `models`: each a model directory the
  server publishes (`family_id`, `tokenizer_checksum`, `packages: [{checksum, quantization,
  graph}]`, `files: {<name>: <file>}`, `license: [<name>]`), and each package carries its
  vectors' `identity` digest (the manifest's). The writer reads every directory holding a
  `model.json` and no release manifest, checks every graph against the family's query packages
  and the tokenizer against its checksum, and refuses an index in which a package accepts none
  of the models. The updater installs the model before the vectors, into
  `<set>/models/<package checksum>/`: assembled under a staging name, its package checksum
  computed from the files and held to the identity of the vectors it will serve (the first
  planned package's manifest, or the installed set's), and renamed into place whole. Int8 by
  default; fp32 when asked and published (other precisions' graphs are not downloaded, except
  the fp32 passage graph a role-capped family needs). Models the new vectors do not use are
  removed only after the install. `Engine::open` reads which packages the set accepts from the
  set itself and opens the installed one, or refuses, naming what the set needs and what is
  installed.
- **Which model is current: Otzaria's catalogue**, ported from the app
  (`semantic_model_catalog.dart`, `semantic_catalog_store.dart`) into `crates/api/src/catalog.rs`.
  The host passes its location (`catalog_url`), as it passes the index's; today the app reads it
  at `raw.githubusercontent.com/Otzaria/otzaria/<build commit>/assets/semantic/catalog.json`,
  else the copy it bundles. Same format and checks: schema 1, a revision, up to 16 profiles with
  one family each, each profile's files (`graph`, `tokenizer`, `identity`, `license`, `notice`)
  pinned by size and SHA-256 and agreeing with its `identityJson` (package checksum, tokenizer,
  `model.json` bytes), its model at the official releases (or, for a catalogue read from a local
  folder, there), the app's bundled families refused. The current model is the `recommended`
  profile; with none, the installed family's. A catalogue older than the last one read from the
  same location, or the same revision with other content, is refused; one that cannot be
  fetched leaves the last one read (`<set>/catalog.json`). The model files come from the
  profile, as in the app. The family's vectors come from the host's `index_url`, which must list
  vectors of the catalogue's current model; the app's own lookup (the release
  `<vectorReleasePrefix><library tag>` in SeforimLibrary, through its cached release list, the
  release page, then the API) is not ported yet, since the vector build does not yet publish the
  release index where that lookup would find it. Where the app's contract check names
  its own literals (known chunking identities, 512/128 tokens), the engine asks its own recipes
  (text and normalization versions it implements, pooling it implements).
- **A new model family** comes as a full base of a new identity: a delta applies only to a set
  of the same identity, so the planner takes only the packages of the newest base's identity,
  and a set of another identity starts again from that base. The new model is installed beside
  the old one, the base into a new generation; search keeps using the open generation and its
  model throughout, and the `CURRENT` flip switches vectors and model together, since the set
  names the model it accepts. A cancel or a failure before the flip leaves the old pair in use
  (the new model waits for the next try). After the flip the old model is removed (one still
  held open stays until a later update), and an open engine's `reload` refuses, asking to open
  again.
- **Index location.** The host passes `index_url` (and `catalog_url`); built-in defaults per
  family are on the roadmap.

Background research on how other systems deliver updates:
[`UPDATE_DELIVERY_RESEARCH.md`](UPDATE_DELIVERY_RESEARCH.md).

## S3. The device's set and the key directory (built)

A device holds no `.oxv` segment. Its set (`semantic::keyed_set`) is the IVF indexes the
releases name: a base (or one compacted or relisted on the device) and the deltas after it, on
one quantizer and rotation, each code filed under its text's key (`ChunkKey::column_value`, the
8 bytes a format-3 segment stores; the build refuses `u64::MAX`, FAISS's empty id, and two keys
sharing 8 bytes). Generations, `CURRENT` / `PREVIOUS`, the lock, recovery and collection are the
segment set's. A **position** numbers every code of a generation: segments in order, lists in
order, codes in list order.

- **The key directory** (`line_keys::directory`, `gen-N/keys.okd`): built on the device after
  every install, compaction or retrain, and when missing at open, from the key file, the key
  extras and the generation's indexes' ids. Windows are numbered by their ordinal in the key file
  (books in table order). Sections: 2^20 bucket offsets (4 MB); one entry per window sorted by
  key, bits 12–43 of the key above the ordinal (8 B each, 102 MB): an entry matches by 52 bits
  and the key file's own key at its ordinal settles it, which a resolution reads anyway to name
  the line; each window's code position (`u32`, 51 MB; a short line's alias owner's, flagged;
  the newest code of a key a later delta shipped again); a bit per position no line uses
  (1.4 MB); and the short lines that borrow each owner's code, sorted by owner (6 MB). Bound to
  its inputs by a SHA-256 of the key file's and the extras' SHA-256 and every index's id and
  count. Built in passes over the key file (read, not mapped) and the indexes' ids, each holding
  32 MB of keys: on the real library (v43 set, 11,532,847 codes; v44 key file, 12,725,971
  windows) 164 MB, 2.1–2.4 s, 155 MB peak RSS on the M4.
- **Catalog.** The directory is the set's `KeyCatalog`: a key's role (its lines' smallest window,
  `ALIAS_WINDOW` when only short lines use it, none when no line does), the codes a filter's books
  use with their roles (sorted pairs for few books, a per-position table for many; kept for the
  last eight filters), whether a position is live, and each position's first window (worked out a
  million positions at a time from the file).
- **Search.** Unfiltered, each index's 64 nearest lists give `max(4k, k + 64)` candidates
  (FAISS); the best raw score first, each key's role is asked until `k` hits outscore the next
  candidate, and a key no line holds is passed over. Filtered, the books' codes become runs per
  list (once per filter): all scored up to 20,000 a segment, past that those in the 64 lists
  nearest the query among the lists that hold any; each with the role its admitted lines give it.
- **Resolution** (`line_keys::KeyFileResolver`, a `CandidateResolver`): a hit's lines are the
  windows that hold its key and the short lines that borrow it, in the admitted books; a line of
  each book first, then the books' other lines, up to `MAX_LINES_PER_HIT` (32); then aliases
  beside their owners left out, lines ordered by occurrence-adjusted score, a line two hits share
  kept once for the better.
- **Similar.** A line's code is its first window's that has one, read through the directory and
  decoded from the index.
- **Compaction** merges the indexes into one, copying each live code with its key and leaving
  the dead out, each list in the key file's order of its codes' first windows. **Retrain** relists
  each index under the release's centroids: every live code to the list the release gives its
  first window (`retrain_ivf.py` writes one `u16` per window of the key file of the release's
  library version), in the same order, dead codes left out; on the real library 15.7 s at 113 MB
  peak RSS, then the directory is built again.
- **What a line carries.** `file_path = "id:<book.id>"`, `segment = lineIndex`,
  `line_id = book.id << 32 | lineIndex`, `line_hash` = the line's window-0 key (0 without one),
  the window; section, facets, title and reference empty, for the host.
- **Measured on the Mac** (M4, the real v43 index keyed by text, its directory over the v44 key
  file, the 119 queries, k = 80, one thread, warm): unfiltered search 4.84 ms p50 / 5.87 ms p95
  (FAISS alone over the same lists 4.72 / 5.78); resolution of a query's 80 hits 0.049 ms p50 /
  0.060 ms p95; filters:

  | Filter | Codes | Search p50 / p95 | Preparation (once per filter) |
  |---|---|---|---|
  | 1 book | 300 | 0.026 / 0.028 ms | 0.0 ms + 0.6 ms first search |
  | 1 book | 1,500 | 0.081 / 0.082 ms | 0.0 ms + 2.9 ms |
  | 1 book | 6,001 | 0.163 / 0.198 ms | 0.1 ms + 2.0 ms |
  | 1 book | 18,097 | 0.617 / 0.937 ms | 0.2 ms + 18.4 ms |
  | 3 books | 4,499 | 0.234 / 0.239 ms | 0.1 ms + 4.1 ms |
  | 3 books | 17,999 | 0.556 / 0.576 ms | 0.2 ms + 8.5 ms |
  | 2,000 consecutive books | 1,595,804 | 0.942 / 1.306 ms | 6.8 ms + 5.2 ms |
  | 2,000 random books | 2,765,242 | 2.144 / 2.460 ms | 10.4 ms + 11.9 ms |

  Every resolved line of the 119 queries' top 100 (12,757 unfiltered, 11,403 under a 1,966-book
  filter) names a window that holds its hit's key, or a short line whose extras name the hit's
  key as its owner; no hit is left without a line.

## S4. Host interface: a Rust API

`crates/api`, package `seforim-semantic`: plain Rust, one method per capability Otzaria uses, with
typed requests and results and one error type; no C layer yet (how Otzaria binds it is the
user's call, and a binding wraps these one-liners). The host passes nothing per book:
`Engine::open` takes the set directory (and the ONNX Runtime library the host ships;
`OpenRequest::installed`) and opens the model the updater installed for the set, or a model the
host names (`OpenRequest::new`); `Engine::model_info` gives the opened model's identity and
licence text. `Engine::library_version` reports
which library version the engine's data is for; the host compares it with its own `seforim.db` and
pauses or filters results. `Engine::search` takes a query, paging and optional `book.id` filters
and returns `(book.id, lineIndex, window, score)`; `Engine::similar` does the same from a line's
stored vector, so no text crosses. The host reads the text it shows and merges with its lexical
results through `(book.id, lineIndex)` (R8). Also `highlights` (below), `embed`, `query_tokens`,
`info`, `vectors_info`, `reload`, `compact`, `verify`, `retire_previous` and `debug_scan`.
`Engine::check_for_updates` runs S2a on its own thread (poll `progress`, `cancel`, `wait`): the
release index, resumable downloads into `incoming/` (HTTP ranges, `ureq` over rustls with ring),
SHA-256 checks, then the existing install path. It picks the cheapest chain of packages, or the
base, from the release index (S2a), joins split files and undoes `zstd` as it downloads, and
installs the model the vectors need first (S2a), unless the host keeps its own (`model_path`). A
package's key file or key delta and key extras or their delta (S2) are written into
`keys/v<N>.olk` and `keys/v<N>.oka` before the install, which takes the IVF index alone
(`keyed_set::install`); then the new generation's key directory is built. The engine opens the
set through a `line_keys::DirectorySource`, which gives every generation it opens its directory,
and search resolves hits through one seam (`resolver::resolver_for`): the key-file resolver (S3)
over that directory. `similar` reads a line's code through the same directory; `compact`,
`verify` and `retire_previous` go to the keyed set.

`Engine::highlights` takes the query (and, optionally, the query vector already in hand) and the
texts of the lines the host shows, and returns for each text the span of its clause nearest the
query as UTF-16 code-unit offsets plus the cosine, or `None`; the host draws the mark, the engine
emits no HTML. The method is today's in Otzaria (docs/HIGHLIGHT_RESEARCH.md): lines of 12 words or
fewer get nothing, clauses of 4–20 words cut at punctuation (14-word windows, step 10), the nearest by
cosine, widened up to three words to take in query words. Changed: `None` when the best cosine is under
`HIGHLIGHT_MIN_SCORE` (0.45) or ahead of the runner-up by less than `HIGHLIGHT_MIN_MARGIN` (0, so
off), both calibrated on 175 labelled Hebrew items (docs/HIGHLIGHT_RESEARCH.md §4); up to three
clauses per line preselected by the first clause and query-word overlap; a clause sharing two or more
query words, more than any other, marked without the model (`score: None`); the rest of the call's
clauses in padded runs, shortest together (`EmbeddingRuntime::embed_padded`, never for stored vectors);
an LRU of 1,024 results keyed by model, query (and vector) and text. A screen of 10 long lines takes
~0.3 s on the M4 and ~0.7 s on two x86 CPUs (was 1.5 s and 4.6 s), so `Engine::highlights_now` gives
in under a millisecond, without the model, every line it settles and the indices still pending; the
host shows those as lines scroll in and asks `highlights` for the pending ones. The hit's window is not used:
its span is in the recipe's normalized text, not the host's.

## S5. Kept as it is

| Part | Status |
|---|---|
| Index: IVF4096 SQ8 non-residual | on the device alone, its ids the texts' keys (S3); the server's `oxv` segments keep the vectors for exact builds |
| Set directory: generations, `CURRENT` / `PREVIOUS` flip, lock, Windows retries | shared by the server's segment set and the device's keyed set; the key file and extras are files per library version, the key directory one per generation |
| Install path | a release's IVF index (and rotation), checked against its manifest; what is downloaded and how is S2a |
| Bounded retrain install (R9) | 113 MB peak RSS on the real library (M4), then the key directory at 155 MB |
| Query model (ONNX Runtime + tokenizer) | unchanged |

## S6. Later, with the user's approval only

Switch Otzaria to this engine; then remove from the Tantivy engine the `chunkKey` column and its
computation, the semantic modules, and copy the three borrowed helpers into it.

## Decisions that need the user's call

- **How Otzaria binds it:** the user will say; the Rust API (S4) is what any binding wraps.

## Spikes and tools

| Folder | What it does |
|---|---|
| `tools/build-plan` | the server's vector plan from `seforim.db` through the recipe (S1), and the key file (S2) |
| `crates/line-keys` | the key file: format, writer, reader, publishing, the key delta and its applier, the key extras, the key directory, resolver (S2, S3) |
| `tools/key-delta` | the server's key file chores (digests, subsets, merges, publish, the key file and key extras or their deltas into a package, delta, apply, key extras from the server's set) and, over a keyed set, install, directory, retrain and a resolve check |
| `tools/release-index` | the release index (S2a) from the package directories: hashed, checked, pruned |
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
- the published Daas-P256 set v43 (one 3.5 GB segment, format 3), and its non-residual IVF
  index keyed by text (`key-ivf`, 3.05 GB);
- the Daas-P256 model from Otzaria's catalogue.

**Machines.**
- Apple M4 (10 cores, 16 GB);
- win-pc: i7-14700, WSL2, run inside `systemd-run --user --scope -p MemoryMax=4G -p AllowedCPUs=4,5`.

All runs are warm-cache, except the first full Mac run. Page cache was not dropped on win-pc,
so as not to disturb other measurements there.
