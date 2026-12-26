# SeforimSemanticSearch: design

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
  (`line_keys::delta::publish`): a book whose block is unchanged keeps its release, so its
  block stays before this release's; changed and new books take this release.

  | | v44 (Mac M4) | v42 (win-pc, 2 CPUs) |
  |---|---|---|
  | Books / lines / windows | 8,372 / 8,068,680 / 12,725,971 | 8,300 / 8,002,738 / 12,595,817 |
  | File | 123,421,864 B | 122,177,680 B |
  | `--keys-only` build | 40.9 s, 385 MB peak RSS (10 threads); 63.7 s, 219 MB (4 threads) | 158 s, 132 MB (2 threads) |

  The 4- and 10-thread files are byte-identical.
- **Incremental updates (S2a).** The delta release for library version N-1 -> N carries a key
  delta (`keys.kdelta`, `line_keys::delta`); a base release carries the whole key file
  (`keys.olk`), each a release asset held to its GitHub `digest` and `size`. The server publishes each version's file
  against the last one, so books keep their order, and the delta holds: a header (from and to
  library versions, SHA-256 of the old and new files); in `book.id` order, removed books by id
  and, for each added or changed book, its line and window counts and an edit script against
  its previous lines: runs copied from the old lines `(old line, count)` and the new lines with
  their windows (count, ordinals only when not 0, 1, 2, ..., keys); varints throughout; a
  SHA-256 trailer. An unchanged book costs nothing; an unchanged line inside a changed book
  costs only its share of a copied run, however far it moved. The device (`crates/api`
  update) checks the download against its published SHA-256, applies the delta in one streaming pass (the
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
  compress). Taken from the server's segment set (`key-delta extras`); a base release carries the
  file (`keys.oka`), a delta release the pairs and hashes removed and added (`keys.okadelta`, with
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

## S2a. Updates: the app's release lookup, ported

- **The app only asks.** The host calls "check for updates" with its library version (and its
  tag when it knows it), the catalogue's location, and where the releases are. The engine finds
  the release of that version as the app does, and downloads and installs what it needs on its
  own.
- **Which model is current: Otzaria's catalogue**, ported from the app
  (`semantic_model_catalog.dart`, `semantic_catalog_store.dart`) into `crates/api/src/catalog.rs`.
  The host passes its location (`catalog_url`); today the app reads it at
  `raw.githubusercontent.com/Otzaria/otzaria/<build commit>/assets/semantic/catalog.json`, else
  the copy it bundles. Same format and checks, literally: schema 1, a revision, up to 16
  profiles with one family each, each profile's files (`graph`, `tokenizer`, `identity`,
  `license`, `notice`) pinned by size and SHA-256 and agreeing with its `identityJson` (package
  checksum, tokenizer, `model.json` bytes), its model at the official releases on github.com,
  the app's bundled families refused, and the app's model contract: a chunking identity among
  its known recipes with that recipe's normalization and text versions, 512 tokens, 128 for a
  query, pooling in the graph. The current model is the `recommended` profile; a catalogue with
  none offers no update. The store (`semantic-catalog.json` in the set directory) keeps the last
  good catalogue and every profile any catalogue named, by immutable ID and one per family; a
  catalogue older than the last one read from the same location, or the same revision with
  other content, is refused, and one that cannot be fetched is logged and the last good one
  kept. No catalogue at all: no update.
- **Where the vectors are: the app's locator** (`semantic_release_locator.dart`), ported into
  `crates/api/src/locator.rs`. The release is `<vectorReleasePrefix><library tag>`, the tag
  `v<N>-<timestamp>` found in the host's cached release list or the repository's release list
  when the host does not pass it. A release is read from the cached list first; one missing
  from it is asked of the API only when its github.com page does not answer GitHub's 404; one in
  the list that does not parse is asked of the API again. Its manifest (an asset named
  `otzaria-vectors-*.manifest.json`, `*-base.manifest.json` for a base) is held to the SHA-256
  the release notes give after its name or the asset's `digest`, both when both are given; its
  model family and chunking identity must be the profile's. Timeouts: 10 s for the catalogue,
  15 s for each request of the locator; a host client that answers from a local source has
  none, skips the cached list and the page probe, as the app's `LocalSourceClient`.
- **When the API's rate limit is used up** (60 calls an hour for an address, which everyone behind
  a filter or an institution shares), and only then, the locator reads the same release from the
  repository's github.com pages, which have no such quota: a library tag from `releases?page=N`
  (10 pages at most), the files and GitHub's SHA-256 of each from
  `releases/expanded_assets/<tag>`, the size of each key asset and retrain file from a one-byte
  range of its download (the page rounds sizes). The manifest and the rest are held to those
  SHA-256s as to the API's `digest`; the release notes are not read there. A page that cannot be
  read, or gives no SHA-256 for a file held to one, leaves the rate limit as the answer.
- **Deltas** (`findDeltaChain`): from the target back to the installed version, each delta the
  release `<vectorReleasePrefix>delta-<library tag>` (the pipeline's naming; the app's
  catalogue families name no delta prefix), of the target's identity and chunking; at most 8,
  of at most half the base's bytes (the retrains they carry counted), else the base. A delta
  that fails for anything but the network or a cancel gives way to the base (`_isBrokenDelta`,
  `_installRelease`).
- **What a release carries** (`crates/api/src/release_assets.rs`): the manifest, the IVF index
  as the files its manifest lists (compressed with zstd, split by GitHub's 2 GiB asset limit,
  joined in order), the rotation when the manifest names one (`*.ivf.rot`), and the key file
  and key extras of a base (`keys.olk`, `keys.oka`) or their deltas in a delta (`keys.kdelta`,
  `keys.okadelta`). The manifest does not list the key assets: each is held, as the manifest
  is, to the SHA-256 published outside it (its asset `digest`, or the notes' value after its
  name) and to its `size`, then to its own header and SHA-256 checks when staged. A base
  without its key assets is refused; a delta without them is a broken delta.
- **A retrain rides in its version's delta.** The delta to v`N` may also carry
  `<id>.retrain.json`, `<id>.centroids.f32` and `<id>.assign.u16` (uncompressed,
  `retrain_ivf.py release`), each held as the key assets are (the notes' line
  `` `<file>`, SHA-256 `<hex>` ``, or the asset's `digest`). They download with the delta and
  count in its bytes, the chain's share of the base and the space check (the retrain writes the
  set's indexes again). Once the delta has installed, `keyed_set::install_retrain` relists the
  set on the new centroids in the same step. Before the delta installs, the retrain is checked
  against the set the delta makes (identity, version, key file, its files). A retrain that does
  not install is a broken delta: the base of v`N`, built on the retrain's quantizer as every
  release after it is, replaces the set. So a fresh install and a device that took the delta
  end on one quantizer, and the later deltas apply to both. A retrain the delta left behind (a
  cancel, a crash or the disk after the delta's flip) is recorded in `incoming/` before the
  delta installs and installed first at the next check, with no download.
- **Download** into the set's `incoming/` directory over HTTPS only, resumable (HTTP ranges),
  each file checked against its SHA-256, then the install path and the usual generation flip,
  so a crash or a lost connection leaves the old data in use. Progress is reported; the app may
  cancel, the install included. As the app: a download the network cuts off is resumed after
  2, 5 and 15 s; whatever in `incoming/` the plan does not download is removed before it
  starts, and all of it once it is installed; the plan's downloads, index, key files and key
  extras must fit on the disk first; one check runs on a set at a time, a second waiting for
  it; a set another install holds is checked again 2 minutes later; a chain of deltas that
  failed is not tried again by the process. GitHub's rate limit reaches the host with when it
  lifts, when the pages above could not stand in for the API. Every request goes through one client the host may replace: a mirror answers the same
  URLs from somewhere else. No `file://` source is trusted.
- **What the check repairs.** A download the network cuts off, or whose server answers 408 or 5xx,
  goes on from where it stopped, and its waits start over whenever it got further. The space check
  counts the query model and the key directories too. A set whose index is missing or damaged is
  replaced by its base; a lost or damaged key file or key extras are fetched again on their own,
  and an open engine's `reload` takes them up. A set this device cannot read (access denied, too
  many open files) is an I/O error and downloads nothing. A base that still does not open once
  installed is named in `<set>/base-unopened.json`, and that build does not fetch it again.
- **The model comes from the catalogue.** The profile's files are downloaded from its
  `baseUrl` and installed before the vectors into `<set>/models/<package checksum>/`: assembled
  under a staging name, its package checksum computed from the files and held to the profile's
  identity, and renamed into place whole. The catalogue offers the int8 package. Every
  profile's model is kept, as the app keeps them; only staging and removal leftovers are
  cleared. `Engine::open` reads which packages the set accepts from the set itself and opens the
  installed one, or refuses, naming what the set needs and what is installed.
- **A new model family** comes as a full base of a new identity: a delta applies only to a set
  of the same identity, so a set of another identity starts again from the base. The new model
  is installed beside the old one, the base into a new generation; search keeps using the open
  generation and its model throughout, and the `CURRENT` flip switches vectors and model
  together, since the set names the model it accepts. A cancel or a failure before the flip
  leaves the old pair in use, and an open engine's `reload` refuses, asking to open again.
- **Release location.** The host passes the API and web bases of the releases' repository and
  the catalogue's location; built-in defaults are on the roadmap.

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
- **Search.** Unfiltered, each index's 256 nearest lists (`NPROBE`, passed with each search whatever
  the file stores) give `max(4k, k + 64)` candidates
  (FAISS); the best raw score first, each key's role is asked until `k` hits outscore the next
  candidate, and a key no line holds is passed over. Filtered, the books' codes become runs per
  list (once per filter): all scored up to 20,000 a segment, past that those in the 256 lists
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
  the window; section, facets, title and reference empty, for the host. Facets, optionally: a
  hybrid request's `foundational_books` (an Otzaria feature, empty by default) gives their lines
  the `/base` facet, for the foundational bonus, and turns the foundational-books query's facet
  into those books; with none, that query does not run.
- **The host's resolver, an option** (`Engine::set_resolver`, or one search's hook through
  `hybrid_search_with_resolver`; off by default): the host wraps the key file's resolver, for
  example to move each line to where it is in the host's library now, before fusion. Rarely
  needed, by design: a library update always comes together with its vector set's update (one
  atomic update), and a library updated without its set is a wrong update. It exists because
  Otzaria asked for it. The engine never turns search off when the set's library version and the
  host's differ: it reports the set's (`library_version`), and the host decides.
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
`OpenRequest::new`) and opens the model the updater installed for the set; `Engine::model_info` gives the opened model's identity and
licence text. `Engine::library_version` reports
which library version the engine's data is for; the host compares it with its own `seforim.db` and
pauses or filters results. `Engine::search` takes a query, paging and optional `book.id` filters
and returns `(book.id, lineIndex, window, score)`; `Engine::similar` does the same from a line's
stored vector, so no text crosses. The host reads the text it shows and merges with its lexical
results through `(book.id, lineIndex)` (R8). `search`, `similar`, `nearest`, `embed` and
`highlights`, `compact`, `verify` and `retire_previous` take a cancel handle. Also `nearest` (the lines nearest up to 64 points, texts or
vectors, pooled or per point), `coverage`, `covered_books` and `covered_books_stamp` (ported from
the engine the app uses today), `highlights` (below), `embed`, `query_tokens`, `info`,
`vectors_info`, `reload`, `compact`, `verify` and `retire_previous`.
`Engine::check_for_updates` runs S2a on its own thread (poll `progress`, `cancel`, `wait`): the
catalogue, the locator, resumable downloads into `incoming/` (HTTP ranges, `ureq` over rustls
with ring, HTTPS only), SHA-256 checks, then the install path. It takes the chain of deltas or
the base (S2a), joins split files and undoes `zstd` as it downloads, and installs the
catalogue's model first (S2a). A release's key file or key delta and key extras or their delta
(S2) are written into
`keys/v<N>.olk` and `keys/v<N>.oka` before the install, which takes the IVF index alone
(`keyed_set::install`); then the new generation's key directory is built. The engine opens the
set through a `line_keys::DirectorySource`, which gives every generation it opens its directory,
and search resolves hits through one seam (`resolver::resolver_for`): the key-file resolver (S3)
over that directory; without the key file of the set's library version the engine does not
open, and says which file is missing. `similar` reads a line's code through the same directory; `compact`,
`verify` and `retire_previous` go to the keyed set.

**Sharing a set between apps.** Two apps (Otzaria and another program) may use one set
directory at once:

- Searching never waits. An open engine answers from the files its generation mapped at open;
  another app's install, compaction or retirement flips `CURRENT` and collects the old
  generation under it (on Unix a mapped file stays readable after it is unlinked; on Windows a
  mapped file is removed with POSIX semantics or left for the next collection), and the engine
  keeps answering from it until `reload`. An open or `vectors_info` that meets a flip
  collecting the generation it was reading reads the one `CURRENT` names then.
- A check holds `<set>/.update.lock` for its whole run: the catalogue, downloads into
  `incoming/`, the model, the key files, the installs and the key directory. A check in another
  app gets `Error::Busy` at once, before it sends a request or touches a file, and `Update`
  runs it again after `BUSY_RETRY_DELAY` (2 min); in one app a second check waits for the first.
- Each install, compaction, retrain and retirement also holds the set's `.lock` while it runs.
  A host's `compact` or `retire_previous` that meets another app's install is `Error::Busy`, and
  so is an install that meets them, or the short recovery `Engine::open` runs when that lock is
  free; the check then runs again later and keeps its downloads.
- Both apps may build a new generation's key directory at once: each writes a temporary file
  of its own and renames the same bytes into place.
- The locks are the OS's advisory locks (`flock`, `LockFileEx`), released when a process ends,
  however it ends; the lock files are empty and never removed, and nothing reads them or asks
  whether they exist.

`Engine::highlights` takes the query and the
texts of the lines the host shows, and returns for each text the span of its clause nearest the
query as UTF-16 code-unit offsets plus the cosine, or `None`; the host draws the mark, the engine
emits no HTML. The method is today's in Otzaria (docs/HIGHLIGHT_RESEARCH.md): lines of 12 words or
fewer get nothing, clauses of 4–20 words cut at punctuation (14-word windows, step 10), the nearest by
cosine, widened up to three words to take in query words. Changed: `None` when the best cosine is under
`HIGHLIGHT_MIN_SCORE` (0.45) or ahead of the runner-up by less than `HIGHLIGHT_MIN_MARGIN` (0, so
off), both calibrated on 175 labelled Hebrew items (docs/HIGHLIGHT_RESEARCH.md §4); up to three
clauses per line preselected by the first clause and query-word overlap; a clause sharing two or more
query words, more than any other, marked without the model (`score: None`); the rest of the call's
clauses in padded runs, shortest together (`EmbeddingRuntime::embed_padded`, never for stored vectors),
on a second session of the query graph whose int8 layers multiply in int8 (`accuracy_level` 4, set in a
temporary copy of the graph file) instead of dequantizing every weight per run. The first highlight call
that finds it absent starts its load in the background and the query session serves until it is in; it
is dropped after two minutes without a call (+250–350 MB while loaded; glibc's freed pages handed back
with `malloc_trim`). An LRU of 1,024 results keyed by model, query and text. A screen of 10
long lines takes ~0.15 s on the M4 and ~0.3 s on two x86 CPUs on that session (~0.3 s and ~0.7 s on the
query session; was 1.5 s and 4.6 s), so `Engine::highlights_now` gives in under a millisecond, without
the model, every line it settles and the indices still pending; the host shows those as lines scroll in
and asks `highlights` for the pending ones. Search returns only metadata (book, line, window, score), so
a host renders a window of results: it reads the text and asks for highlights only for the lines on
screen. For a long line, `window_span(text, window)` gives the UTF-16 span of the hit's window in the
line as shown, cut as the recipe cuts it (`seforim_text::window_chars`, points and accents not counted),
so the host shows and highlights that part alone.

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
| `tools/host-sim` | the stand-in host that reads `seforim.db` for the tools and spikes |
| `tools/e2e-github` | a device against real GitHub releases through the public API: the model's download faults, a keyed base, then its delta, searched after each; run by hand (`.github/workflows/e2e-device.yml`) |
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
