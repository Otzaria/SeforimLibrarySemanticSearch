//! A segment's IVF index: a FAISS `IndexIVFScalarQuantizer` (inner product, 8-bit codes,
//! non-residual) whose ids are the texts' keys (`ChunkKey::column_value`), and what a
//! search reads with it.
//!
//! * [`layout`] reads the index file's own bytes: list offsets, the scalar quantizer's
//!   ranges, the coarse centroids, the ids. Pure Rust, compiled into every build.
//! * [`vectors`] scores and decodes single codes, and turns a query into the index's space
//!   (the rotation of an index built over rotated vectors, `<id>.ivf.rot`).
//! * [`prefetch`] asks the OS for the pages a search is about to read.
//! * [`merge`] writes a compaction's index from its sources' on one quantizer, and a
//!   retrain's relisted one, in bounded memory, by positioned reads (`fileio`), never
//!   mapped.
//! * `faiss` (feature `faiss-ivf`) is the linked library: open, search.

pub(crate) mod fileio;
#[doc(hidden)]
pub mod fixture;
pub mod layout;
pub mod merge;
pub mod prefetch;
pub mod vectors;

pub use vectors::{rotation_path, IvfVectors};

#[cfg(feature = "faiss-ivf")]
pub mod faiss;
