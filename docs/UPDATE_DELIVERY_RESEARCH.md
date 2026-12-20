# Incremental delivery of large data to many devices: survey and recommendation for the semantic-search vectors and key file

Date: 2026-12-20. Read-only research; no repository changed.
Convention: **[src]** = stated by the cited source; **[measured]** = I measured it in this session; **[inference]** = my own reasoning.

---

## 0. Input numbers used (from the task)

- N ≈ 12.1M distinct vectors; 256-dim SQ8; ~256–264 B each; full set ≈ 3.0–3.5 GB.
- Content key = first 8 B of SHA-256(text). Identical texts share a vector.
- Churn: ~2% new distinct texts over v42→v44, i.e. roughly **~1% per release ≈ 120k vectors ≈ 32 MB per release** (at ~266 B/entry incl. key u64 + list id u16). **[inference; real numbers pending]**
- Key file ≈ 123 MB full ≈ 13.7M windows × 9 B (u64 key + u8 ordinal). **[inference from 123 MB / 9 B]**
- Static hosting only (GitHub Releases or similar).

---

## 1. Findings per system family

### 1.1 Chrome / Chromium (Courgette, Zucchini, Puffin, Omaha)

- Courgette disassembles both executables into a symbolic form with labels for internal addresses, aligns them, then diffs. Example dev-channel update 190.1→190.4: full 10,385,920 B, bsdiff 704,512 B, Courgette 78,848 B. **[src]** https://www.chromium.org/developers/design-documents/software-updates-courgette/
- Zucchini models references (e.g. jump targets) to make executable patches small; generation is a run-once server step, "~15-20 min for Chrome, using 1 GB of RAM"; the README stresses client-side constraints (time, RAM, disk) are "more stringent". **[src]** https://chromium.googlesource.com/chromium/src/+/HEAD/components/zucchini/README.md
- Puffin (puffdiff/puffpatch) converts deflate streams to a "puff" stream so bsdiff can diff it, then deterministically re-deflates on the client. **[src]** https://android.googlesource.com/platform/external/puffin/+/refs/heads/main/README.md
- Omaha 3.1: the client reports a "differential fingerprint" (`fp`, Google sends "1.<sha256 of payload>") of what it has; the response may carry both a full package and a diff (`namediff`, `sizediff`, `hashdiff_sha256`); "Clients should attempt a differential patch of package first" and fall back to full on failure, including hash/size mismatch. The protocol does not document how the server chooses which source versions get diffs. **[src]** https://chromium.googlesource.com/chromium/src/+/main/docs/updater/protocol_3_1.md
- Lesson **[inference]**: binary-delta sophistication matters for *executables* whose bytes shift globally. Our vectors are content-addressed records; there is nothing for Courgette/Zucchini-style diffing to exploit. The transferable parts are: fingerprint-the-state, server returns diff-or-full, verify by hash, always fall back to full.

### 1.2 Android (A/B, Virtual A/B, incremental OTA, Play)

- A/B streaming: blocks are written to the inactive slot as they download, "only about 100 KiB" of temporary metadata storage; each operation's data is downloaded, applied and discarded; whole partitions are re-verified against hashes before activation; if interrupted, the current slot is intact and the update can be retried "possibly with a different payload"; the bootloader falls back if the new slot never boots successfully. **[src]** https://source.android.com/docs/core/ota/ab
- Virtual A/B: non-bootloader partitions are snapshotted (COW ops: Copy (incremental only), Replace, Zero, XOR); a merge runs after a successful boot and resumes if interrupted. Extra /data during OTA: 3.8 GB uncompressed vs 2.1 GB with compression; compression saves ~45% (full) / ~55% (incremental) of snapshot size; XOR saves 25–40% more on Pixel. **[src]** https://source.android.com/docs/core/ota/virtual_ab
- Incremental OTA (`ota_from_target_files -i`) installs "only on devices that have the source build used in constructing the package"; example ~1 MB vs 60 MB; Google recommends offering a full update after every three or four incrementals so users don't face long chains. **[src]** https://source.android.com/docs/core/ota/tools
- Google Play file-by-file patching (uncompress, bsdiff, deterministically recompress): on average 65% smaller than the full app, sometimes >90%; recompression costs a little over a second per MB on 2015-era devices; at launch only used for background updates. **[src]** https://android-developers.googleblog.com/2016/12/saving-data-reducing-the-size-of-app-updates-by-65-percent.html ; implementation and limits (no zip64, renamed+changed files not detected, brittle zlib fingerprinting): https://github.com/google/archive-patcher
- Lesson **[inference]**: (a) streaming apply into an inactive generation + atomic activation + re-verification is exactly our generation-dir + `CURRENT` flip; (b) exact-source deltas force chains or a full fallback; (c) client CPU for recompress/patch is a real cost on phones — our design should need *zero* patch application.

### 1.3 Steam (SteamPipe)

- Files are split into "roughly one megabyte (MB) chunks", compressed and encrypted; per-depot manifest with a 64-bit manifest ID; only new/modified chunks download; the client "builds the new version alongside the old version" then commits. **[src]** https://partner.steamgames.com/doc/sdk/uploading
- Download vs disk-IO trade-off: "to update a 25 GB pack file, SteamPipe will always build a new, 25GB file" → "quick download but a slow update process". Advice: keep packs to 1–2 GB, add new content in *new* pack files, keep one compact TOC (an early size change shifts all absolute offsets; an 8-byte change can force a new 1 MB chunk), compress per asset, no timestamps. **[src]** same page.
- Whether boundaries are content-defined is not stated; the text implies positional 1 MB chunks. **[inference]**
- Lesson **[inference]**: append new content into new files rather than rewriting old ones; avoid absolute offsets that shift (relevant to the key file, where "lines shift positions").

### 1.4 Content-defined chunking / content-addressed delivery

- casync: buzhash CDC; chunks named by SHA512/256, zstd; `.caibx` index = list of chunk hashes; published as plain files "in an HTTP and CDN friendly way"; `--seed` reuses local data. **[src]** https://github.com/systemd/casync
- desync (casync-compatible): a chunk store is "any static file host"; "Hash-named chunks never change, so a CDN can cache them indefinitely"; Debian 12 3.2 GB image: from nothing 292.2 MB, from a 2-day-old build 109.8 MB, from a **1-year-old** build 167.8 MB; six builds 832 MB in one store vs 1,753 MB as copies. **[src]** https://github.com/folbricht/desync — content addressing degrades gracefully with age; no chains.
- zsync: rsync algorithm computed *client-side*; "no special server software" beyond HTTP Range. **[src]** http://zsync.moria.org.uk/paper/ ; merging nearby needs into one fetch: http://zsync.moria.org.uk/paper/ch03s02.html . A zsync2 log shows range coalescing "old requests count 90, new requests count 6". **[src]** https://gitlab.com/librewolf-community/browser/appimage/-/issues/29 (via search; not opened in full)
- OSTree: object-by-object archive repos need "one HTTP fetch per client request"; static deltas are "the happy path"; generate deltas for the latest and optionally a few versions back (`--from=ref^^`), "scratch" deltas (`--empty`) for fresh clients, and **avoid a full matrix**, which "can get expensive"; scratch deltas trade server disk for fewer client requests. **[src]** https://ostreedev.github.io/ostree/repository-management/
- OCI layers: changesets with "whiteout" entries for deletions, applied in order. **[src]** https://github.com/opencontainers/image-spec/blob/main/layer.md
- restic: Rabin CDC, blobs 512 KiB–8 MiB, ~1 MiB average; blobs bundled into pack files with header at the end; index files kept below 8 MiB. **[src]** https://restic.readthedocs.io/en/latest/100_references.html — every serious chunk store bundles small objects into packs. **[inference]** that packs exist mainly to cut file/request counts (the doc does not say so).
- Lesson **[inference]**: content addressing gives "any old version → latest" for free, but every production system bundles objects (≥64 KB chunks, MB-sized packs); none fetches ~260-byte objects individually.

### 1.5 Windows (express vs forward/reverse differentials)

- Express: differentials per changed file from several historical revisions plus RTM (e.g. Sep→Oct, Aug→Oct, … RTM→Oct) in a PSF; PSFs grow with the number of baselines, so express was only feasible "for the most common baselines", and computing optimal differentials "is expensive in terms of system memory utilization, especially for low-cost systems". **[src]** https://learn.microsoft.com/windows/deployment/update/psfxwhitepaper
- Replacement: one package with forward (RTM→N) and reverse (N→RTM) differentials per file, "applicable to all baselines"; devices keep the reverse diff of their current revision. **[src]** same. Windows 11 removed reverse differentials from the package. **[src via search summary]** https://techcommunity.microsoft.com/blog/windows-itpro-blog/how-microsoft-reduced-windows-11-update-size-by-40/2839794
- Lesson **[inference]**: express ≈ our "fan of deltas from fixed offsets"; Microsoft abandoned it for a *single artifact valid from any baseline*, anchored to a common reference. Content keys + an "introduction release" ordering give us that property directly (§3).

### 1.6 Debian pdiffs

- `Index` lists Current/History/Patches/Download hashes; patches are ed scripts; dak patches apply one by one, reprepro's are "merged" (go straight to the final file, `X-Patch-Precedence: merged`). **[src]** https://wiki.debian.org/DebianRepository/Format
- apt: `Acquire::PDiffs::FileLimit` (max number of patch files) and `SizeLimit` ("maximum percentage of the size of all patches compared to the size of the targeted file") — beyond them apt downloads the whole index. **[src]** https://manpages.debian.org/unstable/apt/apt.conf.5.en.html
- Lesson **[inference]**: one-by-one chains were slow enough that merged patches and chain caps were added — the same "heavy chain" problem as the fan's 25% threshold.

### 1.7 Map data and game asset patching

- OsmAnd: full maps monthly; Live Updates every 15 min on the server, downloadable hourly/daily/weekly, "applied on top of the downloaded map and do not replace the full map file", ~2–4% of map size per month; the full monthly map is still needed periodically. **[src]** https://osmand.net/docs/user/personal/maps-resources/ — same shape as our base + delta segments + periodic rebase.
- Blizzard TACT/CASC: content key = MD5 of the uncompressed file; encoding key = MD5 of the encoded blob; small files packed into ~256 MB CDN archives with `.index` files (EKey, size, offset) so a client reads just `offset+size` from an archive; the patch manifest lists, per file, pairs for **older builds** (old EKey, patch hash, patch size). **[src]** https://wowdev.wiki/TACT (byte-range fetch inferred from the index format, as the wiki page says).
- Riot (League, 2019): FastCDC chunks ~64 KB average, 64-bit chunk IDs, zstd-19 per chunk; >300k chunks in <5k bundles; ~8 MB signed manifest; client diffs its chunk set against the manifest; whole bundle if all chunks needed, otherwise a **multipart range request**; 8 concurrent HTTP/1.1 connections ("sweet spot"); in-place apply in ≤64 MB slices with DB updates after each slice so cancellation leaves a known state; patch 9.9: 83 MB vs 68 MB for the old delta patcher (+22%) but update time <40 s vs >8 min, failures 2.2% → 0.3%; **any old version updates in one step**, whereas the old system "only had patches for the previous 8 versions". **[src]** https://www.riotgames.com/en/news/supercharging-data-delivery-new-league-patcher
- Lesson **[inference]**: Riot is the closest analog: they deliberately gave up some bytes vs deltas to gain one-step updates from any version, lower failure rate, and much faster apply.

### 1.8 Search-index replication

- OpenSearch segment replication copies segment files instead of re-indexing on replicas: lower CPU/memory, more network; primary publishes a checkpoint on refresh, replicas fetch; with remote storage replicas fetch from the object store. **[src]** https://docs.opensearch.org/latest/tuning-your-cluster/availability-and-recovery/segment-replication/index/
- **[inference]** (well known for Lucene, not verified from a primary doc here): shipping *merged* segments re-transfers already-replicated data. That is why our design should never ship server-side compactions as deltas: devices compact locally, the server ships only new data plus small metadata. I found no public primary documentation on how Apple/Google ship on-device vector indexes; not covered.

### 1.9 GitHub Releases as the static host [measured + src]

- Limits: <2 GiB per asset, ≤1000 assets per release, no total size or bandwidth limit. **[src]** https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases
- **[measured]** `github.com/.../releases/download/...` answers `302` to a signed `release-assets.githubusercontent.com` URL (Azure Blob behind Varnish, HTTP/2). The URL parameters indicate a ~1 hour signature lifetime (`skt`→`se`) **[inference from params]**, so a client can resolve once and issue many range requests to the signed URL.
- **[measured]** A single `Range: bytes=a-b` → `206` with `Content-Range`. A **multi-range** request (`bytes=0-9,200-209`) → **HTTP 501** from Varnish. So Riot-style multipart ranges are **not available on GitHub Releases**; each disjoint range costs one request.
- **[measured]** From this machine: 40 sequential 4 KB ranges took 20.8 s (~0.5 s each, cache MISS); the same 40 issued in parallel over one HTTP/2 connection took 1.5 s. Per-request latency is high, parallelism hides it, but tens of thousands of ranges are infeasible.

---

## 2. Critique of the draft (fan of deltas at offsets 1, 2, 4, 8, 16)

Per release r the server publishes Δ(r−1→r), Δ(r−2→r), Δ(r−4→r), Δ(r−8→r), Δ(r−16→r). For content-addressed vectors each Δ(a→r) = vectors alive at r and absent at a.

- **Server storage per release** ≈ (1+2+4+8+16) = **31 release-churn units** ≈ 31 × 32 MB ≈ **1 GB per release**, cumulative forever (minus deaths). This is Windows express's problem: storage grows with the number of baselines, so only a few baselines get covered. **[inference, using the src lesson in §1.5]**
- **Reach:** 16 versions in one hop; beyond that, chains (30 behind = 16+8+4+2 = 4 hops across intermediate releases). Chained hops download vectors that later died (transient churn) and, for binary formats, need sequential intermediate states. Android, OSTree and apt all cap chains for this reason. **[src lessons, §1.2/1.4/1.6]**
- **It solves a problem we don't have.** The fan exists for seforim.db because SQLite pages are not content-addressed and a binary delta needs an exact source. With content keys, deltas are *sets* — union is commutative and idempotent — so we don't need an exact-source delta at all. **[inference]**
- The client 25% "heavy" threshold exists to bound chain apply cost; with set-union packs there is no apply cost to bound, only bytes. **[inference]**

## 3. Evaluating the "fetch exactly the missing keys" idea

**Computing the need** from content keys is correct and exact: missing = keys(latest) − keys(local); removed = keys(local) − keys(latest), so removals need no download. This is the Riot/casync/Steam model. **[src §1.4, §1.7]**

**Fetching** each missing vector by HTTP Range from a store ordered by key or by IVF list is **not viable**:
- 1 version behind ≈ 120k missing vectors scattered uniformly over 3.2 GB → mean gap ≈ 3.2 GB / 120k ≈ 26 KB between needed 266 B records. Coalescing at that gap downloads ~100× too much; not coalescing means ~120k range requests. GitHub rejects multi-range (501, measured), so it is one request each: at ~40 parallel requests per 1.5 s that is ~75 minutes, with heavy CDN-miss load. **[measured + inference]**
- Even Riot, with multipart ranges, uses ≥64 KB chunks bundled into ~5k bundles — 250× larger than our records. **[src §1.7]**

**The fix is layout, not protocol.** Lay vectors out by **introduction release** (the start of the key's current continuous presence). Then, for a device at version v, "missing" is exactly the records introduced after v that are still alive, and in that layout they form **one contiguous suffix**. Content addressing gives the exact need; the layout makes that need one byte range. This is the Windows forward/reverse lesson (one artifact valid from every baseline, anchored to a shared reference), applied to sets. **[inference]**

Subtlety: a key alive at v that is removed and later re-added gets a new introduction release, so the device re-downloads it once. This is harmless and rare, and the device skips keys it already has. **[inference]**

---

## 4. Recommended design

### 4.1 What the server publishes per release r (one GitHub Release, e.g. tag `sem-r`)

| Asset | Content | Size (est.) |
|---|---|---|
| `manifest-r.json` (+ signature) | recipe id, SQ8 quantizer id, centroid generation g; base pointer (release b, part URLs, hashes); **tail layout**: for each introduction release j in the window: `[offset, length, count]`; SHA-256 per 8 MiB chunk of the tail; key-file layout (book-table hash, suffix offsets by last-modified release) | tens of KB |
| `tail-r.bin` | every vector **alive at r** whose introduction release > W_start, ordered by introduction release, then by IVF list id. Entry = key u64 + list id u16 + 256 B codes (+ optional per-text record data) | k_window × ~32 MB; with a 16–32-release window ≈ 0.5–1.0 GB (< 2 GiB) |
| `books-r.bin` | book table: book id, offset/length of its block in `keys-r.bin`, content hash, last-modified release, line count | ~0.5 MB **[inference: ~10k books × ~48 B; check real count]** |
| `keys-r.bin` | key file as **per-book blocks**, each self-contained (keys u64 + ordinals u8 + per-line window counts; offsets relative to the block), **blocks ordered by last-modified release** | ~123 MB full; the suffix after v ≈ changed books only |
| at rebase points only: `base-b.part{1,2}` | all vectors alive at b, ordered by IVF list (split under 2 GiB) | ~3.2 GB |
| at retrain only: `centroids-g.bin`, `assign-g.bin` | 4096×256 centroids; list id (u16) per key in key order | ~4 MB + ~24 MB (before compression) |

- **Window:** rebase every R = 16 releases. The tail covers introductions since the *previous* rebase, so it spans 16–32 releases and stays under ~1 GB. Delete old releases' tails and bases after a grace period of a few releases, so in-flight downloads finish. **[inference]**
- **Compression:** SQ8 codes compress poorly. Either store the tail raw or use a seekable zstd with one frame per 8 MiB chunk, aligned so a release boundary always starts a new frame. The book blocks (u8 ordinals, counts) compress well; random u64 keys do not. **[inference; measure]**
- **List id is shipped**, so the device never computes nearest centroids. That would be 4096×256 MACs per vector, ~1.3e11 ops for 120k vectors, which is too heavy for weak phones. **[inference]**

### 4.2 What the device does (any distance behind)

1. GET `manifest-latest` (1 request + 302). Check recipe id, quantizer id and centroid generation against local. If the recipe or quantizer changed → **full base** (every code changes).
2. **Vectors:** if v ≥ W_start, request `tail-r.bin` from `offset[v+1]` to the end, split into parallel 8 MiB single-range requests (no multi-range), with ~8 connections like Riot (HTTP/2 multiplexing also works on GitHub). Verify each 8 MiB chunk's SHA-256 against the manifest. A vector cannot be checked against its content key, because the key hashes the *text*, so chunk hashes are mandatory. Skip keys already held.
3. **Key file:** GET `books-r.bin` (1 request). Books with hash ≠ local hash are exactly those with last-modified > v, so fetch the `keys-r.bin` suffix from the first such block (1 range, or a few parallel ranges). Books missing from the table are deletions.
4. **Removals:** stream-merge the sorted key lists (old local vs new key file) in bounded memory and tombstone dead vectors. Local compaction reclaims them later, never the server.
5. Write a new delta segment (bucket the codes by list id: in memory for small updates, with the existing external bucket sort for large ones), write records from the new key file, fsync, then atomic `CURRENT` flip. Resume state = the set of verified chunks. If a new release appears mid-download, restart from the first *release block* not fully received in the new tail, so whole verified release blocks carry over. **[inference, following the patterns in §1.2 A/B and §1.7 Riot slices]**
6. On retrain (g changed): download `assign-g` and apply it with the existing external bucket sort. No code changes, since SQ8 is non-residual.

### 4.3 Quantities (assuming ~1% churn/release ≈ 32 MB of vectors; key-file changes ~1–5% of books → ~1–6 MB) **[inference]**

| Behind | Vectors downloaded | Key file | Total | HTTP requests (GitHub) | Draft fan |
|---|---|---|---|---|---|
| 1 | ~32 MB (1 suffix range, ~4 × 8 MiB parallel) | ~1–6 MB | **~35–40 MB** | manifest 1 + tail ~4 + books 1 + keys 1–2 ≈ **7–8** (+302s) | Δ1 ≈ same bytes, ~4 requests |
| 5 | ~150–160 MB minus dead | ~5–20 MB | **~0.17 GB** | ≈ 25 | 4+1 = 2 deltas, transient churn included |
| 30 | ~0.9–1.0 GB minus dead (≈30% of base) | ~30–60 MB | **~1.0 GB** | ≈ 125 parallel ranges (~seconds of latency, bandwidth-bound) | 16+8+4+2 chain, or "heavy" → full 3.2 GB |
| > window (rare) or recipe/quantizer change | base 3.2 GB + tail suffix since b | full 123 MB | ~3.3–3.5 GB | ~420 | full |

- **Server storage:** current tail (≤1 GB) + current/previous base (2 × 3.2 GB) + small files. The fan needs ~1 GB of new deltas *per release*, forever. **[inference]**
- **Device CPU:** SHA-256 over downloaded bytes (~0.2 s per 32 MB, ~5–10 s per 1 GB on a weak device **[inference]**), hash-set dedupe, a bounded-memory bucket sort. No binary patching (contrast Play's ~1 s/MB recompress, §1.2).
- **Device memory:** ~8 × 8 MiB buffers ≈ 64 MB plus streaming merge buffers, well within a few hundred MB **[inference]**. Avoid holding all 12.1M keys in RAM at once: that is ~97 MB as a sorted u64 array, acceptable but merge-stream it on 4 GB devices.
- **Device disk:** extra space ≈ download size, plus dead vectors until local compaction. A full base install needs old + new (≈ 6.4 GB peak) unless it replaces in place, so the suffix path is also the **low-disk** path. This is the Android Virtual A/B lesson: extra space is the binding constraint on phones. **[src §1.2 + inference]**
- **Crash safety:** staged generation, per-chunk verification, atomic flip, resumable at chunk granularity (A/B + Riot pattern).

### 4.4 When to fall back to a full base

- v < W_start (older than the previous rebase), or a recipe, quantizer or keyspace change, or failed local verification/corruption.
- Optionally, when the tail suffix exceeds ~60% of the base *and* the device has disk for old + new. Otherwise the suffix is always fewer bytes, needs less disk, and needs no extra compaction. Do **not** reuse the 25% "heavy" rule: it bounds chain-apply cost, which this design doesn't have. **[inference]**

### 4.5 Alternative if regenerating the tail each release is unwanted

Publish immutable per-release packs P_j ("introduced in j"), plus rollups every 4 and every 16 releases with dead entries removed. A device k behind fetches ≤ ~3 + 3 + ⌈k/16⌉ files. Storage ≈ 3 churn units per release, versus 31 for the fan. This is CDN-friendly (files never change, as desync and Debian by-hash rely on) and needs no tail cleanup. It costs a few more requests and downloads some vectors that died after the rollup. **[inference]** Choose between this and the tail after measuring the dead fraction (§5).

---

## 5. Open risks to measure

1. **Real churn per release** under the current recipe: new distinct keys/release, and the **dead fraction**, i.e. keys introduced in (v, r] that are gone by r. Repeated edits to the same books could make the second number large; it decides tail vs immutable packs.
2. Changed books per release, and the bytes of their key-file blocks.
3. Compressibility of the tail (SQ8 codes) and of the key blocks under zstd.
4. GitHub behavior at scale: throughput and latency of many parallel single ranges on cold (MISS) objects, the 302 signature lifetime (observed ~1 h), and any throttling of github.com redirects when many devices update at once. Multi-range was measured unsupported (501).
5. Upload time per release (~1 GB tail + key file) from CI, and atomic publish ordering: assets first, manifest last.
6. Apply cost on the weakest targets (2 CPU / 4 GB laptop, low-end Android): SHA-256 rate, bucket sort of a ~1 GB suffix, streaming key-file merge, fsync cost; peak RSS.
7. Disk headroom: delta segment plus tombstoned vectors before compaction; the base-install peak if not done in place.
8. Retrain frequency and `assign-g` size after compression. Confirm that SQ8 quantizer parameters never change without a recipe bump; if they do, every code changes.
9. Edge cases: a key's presence run broken and restored (re-download is harmless but costs bytes); a release published during a device's download (handled by restarting at the release-block level).
