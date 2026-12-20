# SeforimLibrarySemanticSearch

On-device semantic (vector) search over the books database `seforim.db`: self-contained,
reusable by any program that ships `seforim.db`, with small incremental updates published by
this repository.

Created by pcinfogmach for use with the Otzaria and Kitvei HaKodesh programs.

## How the engine works

1. **The server builds, devices download.** Vectors, the key file and the IVF index are built on
   the server; a device computes nothing from text and never opens `seforim.db`. The app uses
   the engine; the engine asks the app for nothing and reports the library version its data is
   for, so the app can compare it with its own `seforim.db`.
2. **One vector per distinct text.** Each window of a line is embedded on the server with the
   Daas-P256 model (256 dimensions) and addressed by a content key: the first 8 bytes of the
   SHA-256 of the exact embedded text. Identical texts share one vector.
3. **What a device holds per segment.** A vectorless segment (`<id>.oxv`: keys and records,
   which text belongs to which book and line, and a binding to its index) and its IVF index
   (`<id>.ivf.faiss`). The IVF file holds the vectors themselves: 4,096 list centroids, every
   vector's SQ8 code (256 bytes, one byte per dimension, non-residual) grouped by list, and
   each vector's id. For the whole library (11.5M vectors) it is about 3.05 GB. An optional
   `<id>.ivf.rot` (about 256 KB) holds a random 256×256 rotation: the index stores rotated
   vectors and the engine rotates the query the same way, which loses less to 8-bit
   quantization; scores are unchanged.
4. **Search.** The query is embedded on the device (ONNX Runtime, loaded from the path the app
   passes), only the 64 lists nearest the query are read (nprobe 64 of 4,096), and each hit's
   key is resolved to `(book.id, lineIndex)` through the key file.
5. **The key file** (`keys/v<N>.olk`, about 123 MB for the whole library) holds every window's
   key in reading order (books by id, lines, windows), so resolving a hit reads one entry and
   no text. A file whose internal version is not `N` is refused.
6. **Updates.** The app calls "check for updates"; the engine reads the release index, compares
   its library version with the latest, and takes the cheapest path: a chain of per-version
   delta packages (at most 8 steps and half a base's size) or a full base. Files download with
   resume, are checked against their SHA-256, and are installed into a new generation that one
   rename makes current, so a crash leaves the old data in use. A delta carries new vectors
   and a key delta: per changed book, an edit script against its previous key list (2.6 MB
   compressed from library v42 to v44).
7. **Retrain.** When lists grow unbalanced, the server publishes new centroids and each
   vector's new list; codes are non-residual, so the device only moves them, in bounded
   memory (about 165 MB peak on a weak laptop).
8. **Highlights.** For lines shown on screen, the engine returns the span of the clause nearest
   the query (UTF-16 offsets) and its score, or nothing when no clause clearly fits; the app
   draws the mark.

- Requirements (binding): [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Design: [docs/DESIGN.md](docs/DESIGN.md)
- License: [LICENSE](LICENSE)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
