# For everyone working on this repository

The requirements in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) are binding for every
change here, for people and for AI agents alike. Read them before designing anything.

**Scope.** The only goal is to separate the semantic engine from the Tantivy engine where
they are tangled. Keep the working engine as it is (index, deltas, retrain, set and
generation files, text recipe) and change only what the separation requires; do not
redesign what already works.

Among the requirements:

- The engine never opens `seforim.db` and uses no SQLite at all; the host reads the
  library and passes the engine what it needs through the API (requirement 10).
- The server builds the vectors and the key file; devices only download small
  incremental updates and compute nothing from text (requirement 11).
- No dependency on any lexical search (requirement 8).
- Installing the retrain update on a device uses at most a few hundred MB of real peak
  resident set, without straining the device (requirement 9).

Conventions:

- Commit under the repository's configured git identity (`git config user.name` /
  `user.email`); never override it on the command line, and add no co-author or tool
  trailers.
- Keep comments short; delete them where the code speaks for itself.
- Design from proven practice, not from old code: keep old code only where it is truly
  the best choice, and say why.
