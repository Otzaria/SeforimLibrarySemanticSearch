//! Building and packaging a prebuilt semantic index. Installing one is
//! [`segment_set`](crate::semantic::segment_set)'s.
//!
//! Nothing here talks to a remote service. A package is a directory of static payload
//! files plus a manifest and a per-payload descriptor table.
//!
//! The module was named `cloud` before S0; the name implied a runtime dependency
//! on a server that does not exist. See `docs/PRODUCT_CONTRACT.md` §5.
//!
//! [`builder`] applies the embedding recipe to a [`corpus`],
//! embeds what it derives and writes the base segment, the [`package`] around it and the
//! release manifest an installation takes — so the vectors and the identity that
//! describes them come from a single pass over a single model. [`shard`] cuts the same
//! work in two, for a library embedded on machines that never see the corpus.
pub mod alias;
pub mod assemble;
pub mod builder;
pub mod corpus;
pub(crate) mod files;
pub mod gates;
pub mod ledger;
pub mod package;
pub mod plan;
pub mod shard;
pub mod token_audit;
pub mod warehouse;

pub use files::{sha256_file, sha256_while};

#[cfg(test)]
mod assemble_tests;
#[cfg(test)]
mod plan_tests;
#[cfg(test)]
mod shard_tests;
#[cfg(test)]
pub(crate) mod testing;
#[cfg(test)]
mod warehouse_tests;
