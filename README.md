# SeforimLibrarySemanticSearch

On-device semantic (vector) search over the books database `seforim.db`: self-contained,
reusable by any program that ships `seforim.db`, with small incremental updates published by
this repository.

Created by pcinfogmach for use with the Otzaria and Kitvei HaKodesh programs.

## How the engine works

1. **Model** (ONNX, run by ONNX Runtime): turns the query text into a vector of 256 numbers. The
   same model turned every library text into vectors on the build server.
2. **Segment** (`.oxv`): every library text's record (its key, meaning which text it is, and
   the book and line it belongs to), plus a link to its IVF file.
3. **IVF file** (`.ivf.faiss`): the vectors, compressed to 8 bits per number and grouped into
   4,096 clusters, with a centre point for each cluster and each vector's position in the
   segment.
4. **Rotation** (`.ivf.rot`, optional): a small table that turns the vectors and the query the
   same way, so the 8-bit compression loses less.
5. **FAISS**: compares the query with the 4,096 centres, opens only the closest 64 clusters,
   scores the vectors inside them and returns the best positions. When a segment has no IVF
   file, the engine scans every vector in it instead.
6. **Key file** (`keys/v<N>.olk`): turns each result's position into a book and line, so the app
   can show the text.
7. **Highlights**: for the lines on screen, the app passes the text, and the engine returns the
   span of the clause closest to the query, which the app marks.
8. **Updates**: each library version adds a delta (new vectors plus a key file delta), with a
   full base now and then. The release index lists them, and the engine picks the cheapest
   path.

- Requirements (binding): [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Design: [docs/DESIGN.md](docs/DESIGN.md)
- License: [LICENSE](LICENSE)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
