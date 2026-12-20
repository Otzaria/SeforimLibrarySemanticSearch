//! The server's release index: written from package directories, read by the updater.

use seforim_semantic::release_index::{index, prune};
use seforim_semantic::update::{plan, IndexFile, IndexPackage, ReleaseIndex};

fn package(from: Option<u32>, to: u32, size: u64, keys: bool) -> IndexPackage {
    let file = |size| IndexFile {
        size,
        ..IndexFile::default()
    };
    IndexPackage {
        from,
        to,
        identity: None,
        manifest: file(0),
        ivf_index: file(size),
        ivf_rotation: None,
        keys: keys.then(|| file(0)),
        key_extras: None,
    }
}

fn names(packages: &[IndexPackage]) -> Vec<(Option<u32>, u32)> {
    packages.iter().map(|p| (p.from, p.to)).collect()
}

fn route(index: &ReleaseIndex, current: Option<u32>) -> Option<Vec<(Option<u32>, u32)>> {
    plan(index, current).map(|p| names(&p))
}

#[test]
fn pruning_keeps_two_bases_and_the_deltas_since_the_older() {
    let all = vec![
        package(None, 40, 1000, false),
        package(None, 42, 1000, false),
        package(None, 44, 1000, false),
        package(Some(39), 40, 10, false),
        package(Some(40), 41, 10, false),
        package(Some(41), 42, 10, false),
        package(Some(42), 43, 10, false),
        package(Some(43), 44, 10, false),
    ];
    let (kept, dropped) = prune(all.clone());
    assert_eq!(
        names(&index(kept).unwrap().packages),
        vec![(None, 42), (Some(42), 43), (None, 44), (Some(43), 44)]
    );
    assert_eq!(
        names(&dropped),
        vec![(None, 40), (Some(39), 40), (Some(40), 41), (Some(41), 42)]
    );
    // One base: nothing to prune.
    let (kept, dropped) = prune(all[2..].to_vec());
    assert_eq!((kept.len(), dropped.len()), (6, 0));
}

#[test]
fn an_index_that_is_not_whole_is_refused() {
    let refused = |packages: Vec<IndexPackage>, what: &str| {
        let error = index(packages).unwrap_err().to_string();
        assert!(error.contains(what), "{error}");
    };
    refused(Vec::new(), "no packages");
    refused(
        vec![package(None, 44, 1, false), package(None, 44, 2, false)],
        "the base of 44 is there twice",
    );
    refused(vec![package(Some(43), 44, 1, false)], "no base");
    refused(
        vec![
            package(None, 42, 1, false),
            package(None, 44, 1, false),
            package(Some(43), 44, 1, false),
        ],
        "the base of 42 reaches 42, from which no deltas lead to 44",
    );
    refused(
        vec![package(None, 44, 1, false), package(Some(40), 41, 1, false)],
        "the delta from 40 to 41 reaches 41",
    );
    refused(
        vec![package(None, 43, 1, false), package(Some(43), 44, 1, true)],
        "the delta from 43 to 44 carries a key delta, and the base of 43 no key file",
    );
    let whole = index(vec![
        package(Some(43), 44, 1, true),
        package(None, 43, 1, true),
    ])
    .unwrap();
    assert_eq!(whole.latest, 44);
    assert_eq!(names(&whole.packages), vec![(None, 43), (Some(43), 44)]);
}

#[test]
fn deltas_give_way_to_the_base_past_eight_steps_or_half_its_bytes() {
    let chain = |steps: u32, each: u64, base: u64| ReleaseIndex {
        format: String::new(),
        format_version: 1,
        latest: 30 + steps,
        models: Vec::new(),
        packages: std::iter::once(package(None, 30 + steps, base, false))
            .chain((0..steps).map(|i| package(Some(30 + i), 31 + i, each, false)))
            .collect(),
    };
    assert_eq!(route(&chain(8, 10, 1000), Some(30)).unwrap().len(), 8);
    assert_eq!(route(&chain(9, 10, 1000), Some(30)), Some(vec![(None, 39)]));
    assert_eq!(route(&chain(2, 250, 1000), Some(30)).unwrap().len(), 2);
    assert_eq!(
        route(&chain(2, 251, 1000), Some(30)),
        Some(vec![(None, 32)])
    );
    // A base older than the latest, then its deltas.
    let older = ReleaseIndex {
        packages: vec![
            package(None, 30, 1000, false),
            package(Some(30), 31, 10, false),
        ],
        ..chain(1, 10, 1000)
    };
    assert_eq!(route(&older, None), Some(vec![(None, 30), (Some(30), 31)]));
}

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_packages {
    use super::*;
    use otzaria_semantic_search::cancellation::CancellationToken;
    use seforim_semantic::release_index::{from_dir, write};
    use seforim_semantic::update::check_for_updates;
    use seforim_semantic::{Engine, UpdateRequest};
    use std::path::{Path, PathBuf};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "sem-index-{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sha256(path: &Path) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(std::fs::read(path).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn install(vectors: &Path, fixture: &fixture::Fixture, index: &Path) {
        let request = UpdateRequest {
            vectors_dir: vectors.to_path_buf(),
            model_path: Some(fixture.model_path.clone()),
            model_json: None,
            precision: None,
            catalog_url: None,
            line_text_version: None,
            index_url: url::Url::from_file_path(index).unwrap().to_string(),
        };
        check_for_updates(&request, &Default::default(), &CancellationToken::new()).unwrap();
    }

    /// A base and its key file written from the directory, read back, planned and installed;
    /// then a delta and its key delta.
    #[test]
    fn the_written_index_round_trips_through_the_reader_and_the_planner() {
        let scratch = Scratch::new("round-trip");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        let (written, dropped) = from_dir(out, "", true).unwrap();
        assert!(dropped.is_empty());
        let path = out.join("index.json");
        write(&written, &path).unwrap();

        let read: ReleaseIndex = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(read.latest, 30);
        let base = &read.packages[0];
        assert_eq!((base.from, base.to), (None, 30));
        for file in [&base.manifest, &base.ivf_index, base.keys.as_ref().unwrap()] {
            let local = out.join(&file.url);
            assert_eq!(file.size, std::fs::metadata(&local).unwrap().len());
            assert_eq!(file.sha256, sha256(&local));
            assert!(file.url.starts_with("release-v30/"));
        }
        assert_eq!(route(&read, None), Some(vec![(None, 30)]));
        let vectors = scratch.0.join("vectors");
        install(&vectors, &fixture, &path);
        assert!(vectors.join("keys/v30.olk").exists());

        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        fixture::keys(out, 31, &fixture::LINES[1..], Some(30));
        let path = fixture::index(out, 31, &[(None, 30), (Some(30), 31)]);
        let read: ReleaseIndex = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(route(&read, Some(30)), Some(vec![(Some(30), 31)]));
        assert_eq!(route(&read, None), Some(vec![(None, 30), (Some(30), 31)]));
        install(&vectors, &fixture, &path);
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            31
        );
        assert_eq!(
            std::fs::read(vectors.join("keys/v31.olk")).unwrap(),
            std::fs::read(out.join("keys-v31.olk")).unwrap()
        );
    }

    /// The IVF index published as GitHub does: zstd-compressed, in parts, the release index
    /// in a release of its own beside the package's, its URLs `../<tag>/<asset>`.
    #[test]
    fn a_compressed_index_in_parts_installs() {
        let scratch = Scratch::new("parts");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let out = fixture.index.parent().unwrap();
        std::fs::remove_file(&fixture.index).unwrap();
        let dir = &out.join("release-v30");
        let segment = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().ends_with(".ivf.faiss"))
            .unwrap();
        let compressed = zstd::encode_all(&std::fs::read(&segment).unwrap()[..], 19).unwrap();
        let half = compressed.len() / 2;
        let parts: Vec<PathBuf> = [&compressed[..half], &compressed[half..]]
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let part = dir.join(format!("v30-base.ivf.faiss.zst.part-00{i}"));
                std::fs::write(&part, bytes).unwrap();
                part
            })
            .collect();
        let release = dir.join("release.json");
        otzaria_semantic_search::distribution::assemble::release_with_files(
            &release, &parts, "zstd", &release,
        )
        .unwrap();
        std::fs::remove_file(&segment).unwrap();

        let (written, _) = from_dir(out, "../", false).unwrap();
        let file = &written.packages[0].ivf_index;
        assert_eq!(file.compression.as_deref(), Some("zstd"));
        assert_eq!(file.size, compressed.len() as u64);
        assert_eq!(file.parts.len(), 2);
        assert_eq!(
            file.parts[0].url,
            "../release-v30/v30-base.ivf.faiss.zst.part-000"
        );
        assert!(file.url.is_empty());
        let index = out.join("vectors-index").join("index.json");
        std::fs::create_dir_all(index.parent().unwrap()).unwrap();
        write(&written, &index).unwrap();

        let vectors = scratch.0.join("vectors");
        install(&vectors, &fixture, &index);
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            30
        );
        assert_eq!(
            std::fs::read_dir(vectors.join("incoming")).unwrap().count(),
            0
        );
    }

    #[test]
    fn inconsistent_packages_are_refused() {
        let scratch = Scratch::new("refusals");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        let v31 = out.join("release-v31");
        let refused = |what: &str| {
            let error = from_dir(out, "", false).unwrap_err().to_string();
            assert!(error.contains(what), "{error}");
        };

        // A base no delta leads on from.
        refused("the base of 30 reaches 30, from which no deltas lead to 31");
        std::fs::remove_dir_all(out.join("release-v30")).unwrap();

        // Another version's key file.
        let key_file = v31.join(line_keys::FILE_NAME);
        std::fs::copy(out.join("keys-v30.olk"), &key_file).unwrap();
        refused("is for library 30, the package reaches 31");
        std::fs::remove_file(&key_file).unwrap();

        // A key delta in a base.
        fixture::keys(out, 31, &fixture::LINES[1..], Some(30));
        let delta = v31.join(line_keys::DELTA_FILE_NAME);
        std::fs::rename(out.join("keys-v31.kdelta"), &delta).unwrap();
        refused("a base carries the key file only");
        std::fs::remove_file(&delta).unwrap();

        // An IVF index that is not the manifest's, then none, then two.
        let index = std::fs::read_dir(&v31)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().ends_with(".ivf.faiss"))
            .unwrap();
        let bytes = std::fs::read(&index).unwrap();
        std::fs::write(&index, &bytes[1..]).unwrap();
        refused("is not the file its manifest names");
        std::fs::remove_file(&index).unwrap();
        refused("the manifest names a .ivf.faiss file and there is none");
        std::fs::write(&index, &bytes).unwrap();
        std::fs::write(v31.join("x.ivf.faiss"), b"index").unwrap();
        refused("2 .ivf.faiss files, and the manifest names 1");
        std::fs::remove_file(v31.join("x.ivf.faiss")).unwrap();

        assert_eq!(from_dir(out, "", false).unwrap().0.latest, 31);
    }
}
