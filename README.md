# SeforimLibrarySemanticSearch

On-device semantic (vector) search over the books database `seforim.db`: self-contained,
reusable by any program that ships `seforim.db`, with small incremental updates published by
this repository. The host program reads `seforim.db` and passes the engine what it needs;
the engine itself uses no SQLite.

Created by pcinfogmach for use with the Otzaria and Kitvei HaKodesh programs.

- Requirements (binding): [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Design: [docs/DESIGN.md](docs/DESIGN.md)
- License: [LICENSE](LICENSE)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
