# SeforimSemanticSearch

On-device semantic (vector) search over the books database `seforim.db`: self-contained,
reusable by any program that ships `seforim.db`, with small incremental updates published by
this repository.

Created by pcinfogmach for use with the Otzaria and Kitvei HaKodesh programs.

## How the engine works

1. **Model** (ONNX, run by ONNX Runtime): turns the query text into a vector of 256 numbers. The
   same model turned every library text into vectors on the build server.
2. **IVF file** (`.ivf.faiss`): the vectors, compressed to 8 bits per number and grouped into
   4,096 clusters, with a centre point for each cluster. Each vector is filed under its key, a
   64-bit number computed from the text it was made from, so the same text has the same key in
   every library version.
3. **Rotation** (`.ivf.rot`, optional): a small table that turns the vectors and the query the
   same way, so the 8-bit compression loses less.
4. **FAISS**: compares the query with the 4,096 centres, opens only the closest 256 clusters,
   scores the vectors inside them and returns the best keys. A search limited to some books
   scores exactly the vectors those books use, found through the key directory.
5. **Key file** (`keys/v<N>.olk`), with the key extras (`keys/v<N>.oka`): every line of every
   book of library version N and the keys of its text, and which short lines use a
   neighbour's vector.
6. **Key directory** (`keys.okd`, built on the device for each installed version): from a key to
   the lines that hold it, from a line to its vector, and which vectors no line uses any more.
   It turns each result's key into a book and line, so the app can show the text.
7. **Highlights**: for the lines on screen, the app passes the text, and the engine returns the
   span of the clause closest to the query, which the app marks.
8. **Updates**: the app's own lookup, ported. Otzaria's model catalogue says which model is
   current; the engine finds the vectors release of the host's library version for it on GitHub
   (a base, and deltas from the version installed: an IVF file of the new vectors, plus key file
   and key extras deltas), as the app does, and takes the deltas or the base the way the app
   chooses. It downloads the catalogue's model, checks it against the catalogue, and keeps it
   beside the vectors, so opening needs only the directory. When the catalogue moves to a new
   model, the engine downloads the new model and a full new base while search keeps using the
   old ones, then swaps both in at once.

## Roadmap

- ✅ Separate the semantic engine from the Tantivy engine, in its own repository
- ✅ Server plan built from the library through the text recipe, without the lexical index (identical to the old plan)
- ✅ Key file, built on the server, with small per-version deltas
- ✅ Rust API: search, book filters, similar lines, highlights, updates, compaction, verification
- ✅ Updates by library version through the app's release lookup (chain of deltas or a full base)
- ✅ Highlights calibrated on labelled Hebrew data, and 5× faster
- ✅ CI on Linux, Windows and macOS, with the FAISS IVF tests
- ✅ Prebuilt FAISS for every target, published as a release
- ✅ End-to-end test with the real model and vector set
- ✅ Vector build in SeforimLibrary running from this repository, publishing the IVF index, key file, key extras and their deltas as release assets (proven end to end from a fork; on the real repository behind `LIBRARY_VECTORS_KEYED`, off until Otzaria switches over)
- ✅ IVF ids as text keys, with no `.oxv` on the device
- ✅ The engine downloads the embedding model that matches its index
- ✅ Switching to a new model family: new model and full new base, swapped in together
- ✅ Retrain in the vector build: shipped inside its version's delta release, the base and later deltas built on its quantizer (proven end to end from a fork on Windows and Linux)
- ⬜ Instant highlights for the visible window on weak devices
- ✅ ONNX Runtime comes from the host: Otzaria ships Microsoft's official 1.28.0 and passes its path (`OpenRequest::onnx_runtime`); without it the engine reports `OnnxRuntimeUnavailable`
- ✅ Publish test to a prerelease, installed end to end through the engine's update check (real pipeline publishing to a fork; a device on Windows and Linux downloads the model, installs the base, searches, then takes only the delta)
- ⬜ Built-in default release and catalogue locations (overridable for a mirror); until then the host passes them
- ✅ Hybrid search in the API: the host's word-search hits and the set's hits ranked as one list by the engine's coordinator
- ✅ Options Otzaria asked for, off by default: the host's foundational books (the `/base` bonus), and the host's own resolver for a library updated without its set (a wrong update: the two are one atomic update) ([design](docs/DESIGN.md))
- ⬜ Plug the engine into Otzaria, including merging with word-search results, and a prompt to download and install ONNX Runtime when it is missing
- ⬜ Optional reranker — assessed and set aside for now: too slow on devices ([notes](docs/RERANKER.md))

- Requirements (binding): [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Design: [docs/DESIGN.md](docs/DESIGN.md)
- License: [LICENSE](LICENSE); contributions: [CONTRIBUTING.md](CONTRIBUTING.md)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
