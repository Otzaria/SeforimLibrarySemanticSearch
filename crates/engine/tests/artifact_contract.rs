//! The artifact contract as a consumer of this crate sees it.
//!
//! A builder writes a package and a reader verifies one, both from outside this crate.
//! These tests run that path through the public API only — no `cfg(test)` helper, no private
//! constructor — so a field that cannot be filled from outside, or a check that cannot
//! be reached from outside, fails here.
//!
//! The payload is deliberately meaningless bytes. Nothing in this contract reads it;
//! reading it belongs to the store backend, whose format version is part of the
//! identity being verified.

use otzaria_semantic_search::distribution::package::{
    ArtifactExpectation, IndexPackage, PackageCounts, PackageDescription, PackageKind,
    PackageManifest, PayloadDescriptor, VerificationDepth,
};
use otzaria_semantic_search::errors::ArtifactError;
use otzaria_semantic_search::semantic::versioning::{
    EmbeddingWorker, IdentityField, IdentityGroup, IndexVersion, ModelIdentity, ModelPackage,
    StoreIdentity, TextIdentity, VectorProvenance,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        // The clock alone collided: macOS ticks coarser than a test takes to start.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "otzaria_artifact_contract_{name}_{}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A build that diverges from the installation in exactly one identity field.
type Divergence = (IdentityField, fn(&mut IndexVersion));

/// What the installation requires. `without_published_digest` is the honest form for a
/// locally built fixture: there is no published digest for an artifact built here.
fn expectation() -> ArtifactExpectation {
    ArtifactExpectation::without_published_digest(identity())
}

/// What a builder records, and what the installation later requires. Every value here
/// is a fact about a specific build — the dimension and precision are not this crate's
/// decision, which is why they are data.
fn identity() -> IndexVersion {
    IndexVersion {
        text: TextIdentity::with_line_text_version(1),
        model: ModelIdentity {
            family_id: "ArieLLL123/judaic-semantic-round2-onnx-zayit".to_string(),
            tokenizer_checksum: "7".repeat(64),
            query_packages: vec![ModelPackage {
                checksum: "ab".repeat(32),
                quantization: "int8".to_string(),
            }],
            embedding_dim: 1024,
            pooling: "in-graph".to_string(),
            max_tokens: 512,
            query_max_tokens: None,
            embedding_text_version: 1,
            normalization_version: 1,
            chunking_identity: 0x0BAD_C0DE,
        },
        store: StoreIdentity {
            backend_id: "zevc-persistent-v1".to_string(),
            store_format_version: 1,
            vector_precision: "f32".to_string(),
            vector_normalization: None,
        },
    }
}

/// Build a package the way a builder would: write the payload, then the metadata that
/// describes it. Returns the digest a publisher would announce alongside it.
fn build_artifact(root: &Path, identity: IndexVersion, payload: &[u8]) -> String {
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("vectors.bin"), payload).unwrap();

    let package = IndexPackage {
        manifest: PackageManifest::new(
            identity,
            PackageDescription {
                kind: PackageKind::Base,
                from_library_version: 0,
                to_library_version: 30,
                library_release_tag: "v30-20260930120000".to_string(),
                counts: PackageCounts {
                    books: 12,
                    slots: 340,
                    ..PackageCounts::default()
                },
            },
            VectorProvenance {
                passage_package: ModelPackage {
                    checksum: "ab".repeat(32),
                    quantization: "int8".to_string(),
                },
                worker: EmbeddingWorker {
                    backend: "onnxruntime-sentence-v1".to_string(),
                    device: "cpu".to_string(),
                },
            },
            "2026-08-06T00:00:00Z".to_string(),
            payload.len() as u64,
        ),
        payloads: BTreeMap::from([(
            "vectors.bin".to_string(),
            PayloadDescriptor::of_bytes(payload),
        )]),
    };
    IndexPackage::write(root, &package).unwrap();
    package.digest()
}

#[test]
fn a_matching_artifact_verifies_at_either_depth() {
    let dir = TempDir::new("matching");
    let target = dir.path().join("semantic_index");
    build_artifact(&target, identity(), b"payload bytes");

    // Metadata, identity and payload presence, with no payload byte read.
    let opened = IndexPackage::verify_for_open(&target, &expectation()).unwrap();
    assert_eq!(opened.identity(), &identity());
    assert_eq!(opened.payload_names(), ["vectors.bin"]);
    assert_eq!(opened.counts().slots, 340);
    assert_eq!(opened.depth(), VerificationDepth::MetadataAndPresence);

    // The deeper check is still available, and says so.
    assert_eq!(
        IndexPackage::verify_for_install(&target, &expectation())
            .unwrap()
            .depth(),
        VerificationDepth::FullPayload
    );
}

/// What a distributed artifact needs and a locally built one does not: a digest that
/// arrived from somewhere other than the package. Without it, a package rebuilt with
/// matching internal checksums is indistinguishable from the published one.
#[test]
fn a_published_digest_is_what_makes_a_distributed_artifact_verifiable() {
    let dir = TempDir::new("published");
    let target = dir.path().join("official");
    let published = build_artifact(&target, identity(), b"payload bytes");

    let opened = IndexPackage::verify_for_open(
        &target,
        &ArtifactExpectation::with_published_digest(identity(), published.clone()),
    )
    .unwrap();
    assert_eq!(opened.artifact_digest(), published);

    // A different artifact, internally consistent, same identity: refused only because
    // the digest was published.
    let impostor = dir.path().join("impostor");
    build_artifact(&impostor, identity(), b"payload bytez");
    assert!(
        IndexPackage::verify_for_install(&impostor, &expectation()).is_ok(),
        "in-package checks can only prove self-consistency"
    );
    assert!(matches!(
        IndexPackage::verify_for_install(
            &impostor,
            &ArtifactExpectation::with_published_digest(identity(), published)
        ),
        Err(ArtifactError::UnexpectedArtifactDigest { .. })
    ));
}

/// One field at a time, from outside the crate: an artifact that disagrees with the
/// installation on *anything* is refused by name before its payload is read.
#[test]
fn every_identity_group_can_refuse_an_artifact_and_says_which_field_disagreed() {
    let dir = TempDir::new("mismatch");

    let cases: Vec<Divergence> = vec![
        // Keyed against lines another recipe made: no key resolves.
        (IdentityField::LineTextVersion, |identity| {
            identity.text.line_text_version = 2
        }),
        // The same family, and a query package the installation does not have.
        (IdentityField::QueryPackages, |identity| {
            identity.model.query_packages[0].checksum = "cd".repeat(32)
        }),
        // A payload layout this build does not read.
        (IdentityField::StoreFormatVersion, |identity| {
            identity.store.store_format_version = 9
        }),
    ];

    for (field, diverge) in cases {
        let source = dir.path().join(format!("artifact-{field}"));
        let mut built = identity();
        diverge(&mut built);
        build_artifact(&source, built, b"payload bytes");

        match IndexPackage::verify_for_install(&source, &expectation()) {
            Err(ArtifactError::IdentityMismatch { mismatches }) => {
                assert_eq!(mismatches.len(), 1, "{field}");
                assert_eq!(mismatches[0].field, field);
            }
            other => panic!("{field} must refuse the artifact, got {other:?}"),
        }
    }

    for group in [
        IdentityGroup::Text,
        IdentityGroup::Model,
        IdentityGroup::Store,
    ] {
        assert!(
            IdentityField::ALL.iter().any(|f| f.group() == group),
            "{group} must have comparable fields"
        );
    }
}

/// A damaged artifact and a foreign one are different problems: the first is fixed by
/// downloading this artifact again, the second by fetching the right one. The host
/// application shows different messages, so the crate must not collapse them.
#[test]
fn corruption_is_reported_separately_from_incompatibility() {
    let dir = TempDir::new("corrupt");
    let source = dir.path().join("build-output");
    build_artifact(&source, identity(), b"payload bytes");

    // A truncation changes the length, so even the cheap check sees it.
    fs::write(source.join("vectors.bin"), b"payload byte").unwrap();
    match IndexPackage::verify_for_open(&source, &expectation()) {
        Err(ArtifactError::ManifestDisagreesWithPayload { reason }) => {
            assert!(reason.contains("vectors.bin"), "{reason}")
        }
        other => panic!("expected a size rejection, got {other:?}"),
    }

    // A same-length edit needs the checksum.
    fs::write(source.join("vectors.bin"), b"payload byteZ").unwrap();
    match IndexPackage::verify_for_install(&source, &expectation()) {
        Err(ArtifactError::PayloadChecksumFailed { payload, .. }) => {
            assert_eq!(payload, "vectors.bin")
        }
        other => panic!("expected a checksum rejection, got {other:?}"),
    }
}

/// An installed artifact that is replaced under the runtime's feet does not stay
/// verified: the token describes the bytes that were checked, not the directory name.
///
/// And the two depths answer differently, which is the honest limit of opening without
/// hashing — recorded here so that nobody reads `verify_for_open` as tamper detection.
#[test]
fn an_installed_artifact_that_is_tampered_with_afterwards_stops_verifying() {
    let dir = TempDir::new("tamper");
    let target = dir.path().join("semantic_index");
    build_artifact(&target, identity(), b"payload bytes");
    assert!(IndexPackage::verify_for_install(&target, &expectation()).is_ok());

    fs::write(target.join("vectors.bin"), b"payload bytez").unwrap();
    assert!(matches!(
        IndexPackage::verify_for_install(&target, &expectation()),
        Err(ArtifactError::PayloadChecksumFailed { .. })
    ));
    assert!(
        IndexPackage::verify_for_open(&target, &expectation()).is_ok(),
        "a same-length edit is invisible without hashing; catching it while reading the \
         payload is the store backend's job, not this contract's"
    );
}
