# Requirements

These are binding for every change to this repository: its engine, index, updates and
builds, for people and AI agents alike. A design that misses one is not done, however well
it does on the others.

1. **A simple, tried-and-tested library.** FAISS's built-in features only: no custom
   rebalancing, no from-scratch index or search code. A small patch to the library only
   when truly needed.
2. **Small incremental updates only.** Devices download small deltas (and the small
   retrain update); they never download the whole index again.
3. **No degradation over time.** Precision holds across deltas, deletes and drift; list
   imbalance is fixed by the server's retrain update, not left to grow.
4. **About today's SQ8 size, with high precision.** Small clipping of the value ranges is
   acceptable.
5. **Search unnoticeable on low-end devices.** Not a 1 ms target; a cold first search may
   be a little slower.
6. **Every platform the hosts ship on:** Windows, macOS, Linux, Android and iOS.
7. **In step with the library, on its own.** `seforim.db` book ids, line ids and line
   positions all change between library versions: after a library update every vector must
   still map to the right line, semantic deltas must stay small, and a removed or
   renumbered line must never come back as a stale result. Semantic updates must not depend
   on the library's delta files: this repository ships its own updates.
8. **Self-contained.** No dependency on any lexical search. Vectors are keyed on something
   that survives library updates, and hybrid results are merged only through a shared
   stable key.
9. **A retrain that never strains the device.** Installing the retrain update on a device
   uses at most a few hundred MB of memory, measured as the real peak resident set (mapped
   file pages counted, not only allocations), and must not strain the device's resources
   in any other way. Parallel threads are fine when they help.
10. **No SQLite in the engine; the host reads `seforim.db`.** The engine never opens
    `seforim.db` and does not use SQLite at all, for any purpose. The host program (Otzaria,
    Kitvei HaKodesh) reads the library and passes the engine what it needs through the API:
    its library version and each book's id and content hash. The engine returns
    `(book.id, lineIndex)`; the host reads the text to show. The engine keeps its own state
    in plain files.
11. **The server builds, devices download.** The server builds the vectors and everything
    else a device needs to use them, including the key file that ties vectors to lines.
    A device computes nothing from text: it downloads small incremental updates (the key
    file included) and never downloads more than the change needs.

## Scope

The one goal of this repository is to separate the semantic engine from the Tantivy
(lexical) engine, where they are tangled. The working engine (its index, deltas, retrain,
set and generation files, and text recipe) stays as it is: change only what the separation
requires, and do not redesign what already works.

## How we work

- Use proven, ready-made solutions and established practice. Base a design on how mature
  libraries solve the problem, not on what existing code happens to do.
- Verify properly: measure on real data, on every platform and configuration a claim
  covers. No unchecked shortcuts.
- No from-scratch components where a library provides one.
