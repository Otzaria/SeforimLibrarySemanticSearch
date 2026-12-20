//! The query model the engine downloads beside its vectors: published in the release index,
//! verified against the vectors' identity, switched with them, opened from the directory.

use seforim_semantic::update::{plan_for_set, IndexFile, IndexPackage, ReleaseIndex};

fn package(from: Option<u32>, to: u32, size: u64, identity: &str) -> IndexPackage {
    let file = |size| IndexFile {
        size,
        ..IndexFile::default()
    };
    IndexPackage {
        from,
        to,
        identity: Some(identity.to_string()),
        manifest: file(0),
        ivf_index: file(size),
        ivf_rotation: None,
        keys: None,
        key_extras: None,
    }
}

#[test]
fn a_set_of_another_identity_starts_again_from_the_base() {
    let index = ReleaseIndex {
        format: String::new(),
        format_version: 1,
        latest: 31,
        packages: vec![
            package(None, 30, 1000, "a"),
            package(None, 31, 1000, "b"),
            package(Some(30), 31, 10, "a"),
            package(Some(30), 31, 20, "b"),
        ],
        models: Vec::new(),
    };
    let route = |current| {
        plan_for_set(&index, current)
            .unwrap()
            .iter()
            .map(|p| (p.from, p.to, p.identity.clone().unwrap()))
            .collect::<Vec<_>>()
    };
    assert_eq!(route(Some((30, "b"))), vec![(Some(30), 31, "b".into())]);
    assert_eq!(route(Some((30, "a"))), vec![(None, 31, "b".into())]);
    assert_eq!(route(Some((31, "a"))), vec![(None, 31, "b".into())]);
    assert!(route(Some((31, "b"))).is_empty());
    assert_eq!(route(None), vec![(None, 31, "b".into())]);
}

/// The published Daas model as the server's writer lists it.
///
/// ```text
/// SEFORIM_REAL_MODEL_DIR=<semantic-catalog-daas-p256-e4l8-v2> cargo test -p seforim-semantic \
///   --test model -- --ignored
/// ```
#[test]
#[ignore = "needs the real model directory; see the docs"]
fn the_real_model_directory_is_listed() {
    let Ok(dir) = std::env::var("SEFORIM_REAL_MODEL_DIR") else {
        eprintln!("skipped: SEFORIM_REAL_MODEL_DIR is not set");
        return;
    };
    let model = seforim_semantic::release_index::model(dir.as_ref(), "m/")
        .unwrap()
        .unwrap();
    assert_eq!(model.family_id, "otzaria/Daas-P256-v1");
    assert_eq!(model.packages.len(), 1);
    assert_eq!(model.packages[0].quantization, "int8");
    assert_eq!(model.packages[0].graph, "model.onnx");
    assert_eq!(model.license, vec!["LICENSE", "NOTICE.md"]);
    let names: Vec<&str> = model.files.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            "LICENSE",
            "NOTICE.md",
            "model.json",
            "model.onnx",
            "tokenizer.json"
        ]
    );
    assert_eq!(model.files["model.onnx"].url, "m/model.onnx");
}

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_packages {
    use super::fixture;
    use otzaria_semantic_search::cancellation::CancellationToken;
    use otzaria_semantic_search::semantic::model_package::validate_model;
    use otzaria_semantic_search::semantic::versioning::ModelPackage;
    use seforim_semantic::release_index::{from_dir, index_file, write};
    use seforim_semantic::update::{check_for_updates, ReleaseIndex, UpdateOutcome};
    use seforim_semantic::*;
    use std::path::{Path, PathBuf};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "sem-model-{name}-{}-{}",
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

    fn url(path: &Path) -> String {
        url::Url::from_file_path(path).unwrap().to_string()
    }

    /// `out/index.json` from every package and model directory under `out`.
    fn publish(out: &Path) -> PathBuf {
        let (index, _) = from_dir(out, "", false).unwrap();
        let path = out.join("index.json");
        write(&index, &path).unwrap();
        path
    }

    fn read(index: &Path) -> ReleaseIndex {
        serde_json::from_slice(&std::fs::read(index).unwrap()).unwrap()
    }

    fn check(vectors: &Path, index: &Path, precision: Option<&str>) -> Result<UpdateOutcome> {
        let request = UpdateRequest {
            precision: precision.map(str::to_string),
            ..UpdateRequest::new(vectors, url(index))
        };
        check_for_updates(&request, &Default::default(), &CancellationToken::new())
    }

    /// The fixture's stub model again, its graph named `graph`: another package checksum.
    fn other_model(dir: &Path, graph: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let source = otzaria_semantic_search::semantic::embedding::mock::write_stub_onnx_package(
            &dir.join("stub"),
        );
        let path = dir.join(graph);
        std::fs::rename(&source, &path).unwrap();
        std::fs::rename(dir.join("stub/tokenizer.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::remove_dir_all(dir.join("stub")).unwrap();
        std::fs::write(
            dir.join("model.json"),
            serde_json::to_vec_pretty(&fixture::model_identity(&path)).unwrap(),
        )
        .unwrap();
        path
    }

    /// The IVF index a release directory publishes.
    fn ivf_file(dir: &Path) -> PathBuf {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().ends_with(".ivf.faiss"))
            .unwrap()
    }

    fn checksum(graph: &Path) -> String {
        validate_model(graph).unwrap().checksum().to_string()
    }

    /// The model directories under `vectors/models`, staging and removal left out.
    fn models(vectors: &Path) -> Vec<String> {
        let mut names: Vec<String> =
            std::fs::read_dir(seforim_semantic::model::models_dir(vectors))
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .filter(|n| !n.starts_with('.'))
                        .collect()
                })
                .unwrap_or_default();
        names.sort();
        names
    }

    /// A fresh directory: one check installs the model and the base, and the engine opens
    /// with the directory alone and searches.
    #[test]
    fn a_fresh_directory_gets_its_model_and_opens_from_the_directory() {
        let scratch = Scratch::new("fresh");
        let fixture = fixture::write(&scratch.0.join("server"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        std::fs::write(fixture.model_path.with_file_name("LICENSE"), "the licence").unwrap();
        let index = publish(out);
        let published = read(&index);
        assert_eq!(published.models.len(), 1);
        assert_eq!(published.models[0].license, vec!["LICENSE"]);
        assert!(published.packages[0].identity.is_some());

        let vectors = scratch.0.join("vectors");
        let outcome = check(&vectors, &index, None).unwrap();
        assert!(outcome.updated);
        let model = outcome.model.unwrap();
        assert!(model.downloaded);
        assert_eq!(model.quantization, "int8");
        assert_eq!(model.checksum, checksum(&fixture.model_path));
        assert_eq!(models(&vectors), vec![model.checksum.clone()]);
        let info = Engine::vectors_info(&vectors).unwrap().unwrap();
        assert_eq!(info.models_installed, vec!["int8"]);

        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        let opened = engine.model_info();
        assert!(opened.managed);
        assert_eq!(opened.checksum, model.checksum);
        assert_eq!(opened.family_id, "api-test-family");
        assert_eq!(opened.license.len(), 1);
        assert_eq!(opened.license[0].text, "the licence");
        let result = engine
            .search(&SearchRequest {
                k: 3,
                ..SearchRequest::new("ויאמר אלהים יהי אור")
            })
            .unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 2));

        // Nothing new: nothing downloaded.
        let again = check(&vectors, &index, None).unwrap();
        assert!(!again.updated && !again.model.unwrap().downloaded);
    }

    /// A model whose files are whole but are not the package the vectors accept is refused
    /// before any vector is installed; a set without its model does not open.
    #[test]
    fn a_model_that_is_not_the_vectors_package_is_refused() {
        let scratch = Scratch::new("mismatch");
        let fixture = fixture::write(&scratch.0.join("server"));
        let out = fixture.index.parent().unwrap();
        let wrong = other_model(&scratch.0.join("wrong"), "query.onnx");
        let index = publish(out);
        let mut tampered = read(&index);
        let model = &mut tampered.models[0];
        model.packages[0].graph = "query.onnx".into();
        model.files.clear();
        for name in ["query.onnx", "tokenizer.json"] {
            let path = wrong.with_file_name(name);
            model
                .files
                .insert(name.into(), index_file(&path, url(&path)).unwrap());
        }
        write(&tampered, &index).unwrap();

        let vectors = scratch.0.join("vectors");
        let error = check(&vectors, &index, None).unwrap_err().to_string();
        assert!(error.contains("package checksum"), "{error}");
        assert!(models(&vectors).is_empty());
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());

        // Vectors installed with the host's model: the directory alone has none to open.
        let host = UpdateRequest {
            model_path: Some(fixture.model_path.clone()),
            ..UpdateRequest::new(&vectors, url(&fixture.index))
        };
        let outcome =
            check_for_updates(&host, &Default::default(), &CancellationToken::new()).unwrap();
        assert!(outcome.updated && outcome.model.is_none());
        let refused = Engine::open(OpenRequest::installed(&vectors))
            .err()
            .unwrap()
            .to_string();
        assert!(
            refused.contains("need a model of family api-test-family")
                && refused.contains("installed models are none"),
            "{refused}"
        );
        assert!(Engine::open(OpenRequest::new(&vectors, &fixture.model_path)).is_ok());
    }

    /// The server moves to another model: the device downloads it with the new base, and
    /// the old model goes only once the new vectors are in; a failed install leaves the old
    /// pair working.
    #[test]
    fn vectors_that_need_another_model_switch_with_it() {
        let scratch = Scratch::new("switch");
        let fixture = fixture::write(&scratch.0.join("a"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        let vectors = scratch.0.join("vectors");
        check(&vectors, &publish(out), None).unwrap();
        let first = checksum(&fixture.model_path);

        let out_b = scratch.0.join("b");
        let graph_b = other_model(&out_b.join("model-b"), "query.onnx");
        let second = checksum(&graph_b);
        assert_ne!(first, second);
        fixture::release(&out_b, &graph_b, 31, &fixture::LINES[1..]);
        fixture::keys(&out_b, 31, &fixture::LINES[1..], None);
        let good = publish(&out_b);

        let mut broken = read(&good);
        let wrong = ivf_file(&fixture.package_dir);
        broken.packages[0].ivf_index = index_file(&wrong, url(&wrong)).unwrap();
        let broken_path = out_b.join("broken.json");
        write(&broken, &broken_path).unwrap();
        assert!(check(&vectors, &broken_path, None).is_err());
        assert_eq!(models(&vectors).len(), 2);
        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(engine.library_version().unwrap(), 30);
        assert_eq!(engine.model_info().checksum, first);

        let outcome = check(&vectors, &good, None).unwrap();
        assert_eq!(outcome.packages.len(), 1);
        assert_eq!(outcome.packages[0].from, None);
        assert_eq!(outcome.model.unwrap().checksum, second);
        assert_eq!(models(&vectors), vec![second.clone()]);
        let refused = engine.reload().unwrap_err().to_string();
        assert!(refused.contains("open the engine again"), "{refused}");
        drop(engine);
        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(engine.library_version().unwrap(), 31);
        assert_eq!(engine.model_info().checksum, second);
    }

    /// FP32 when asked and published; int8 by default, the other precision removed.
    #[test]
    fn the_precision_asked_is_installed() {
        let scratch = Scratch::new("precision");
        let fixture = fixture::write(&scratch.0.join("server"));
        let out = fixture.index.parent().unwrap();
        let dir = fixture.model_path.parent().unwrap();
        let fp32 = dir.join("fp32.onnx");
        std::fs::copy(&fixture.model_path, &fp32).unwrap();
        let mut family = fixture::model_identity(&fixture.model_path);
        family.query_packages.push(ModelPackage {
            checksum: checksum(&fp32),
            quantization: "fp32".into(),
        });
        std::fs::write(
            dir.join("model.json"),
            serde_json::to_vec_pretty(&family).unwrap(),
        )
        .unwrap();
        std::fs::remove_dir_all(&fixture.package_dir).unwrap();
        fixture::release_as(out, &fixture.model_path, family, 30, &fixture::LINES);
        fixture::keys(out, 30, &fixture::LINES, None);
        let index = publish(out);
        assert_eq!(read(&index).models[0].packages.len(), 2);

        let vectors = scratch.0.join("vectors");
        let model = check(&vectors, &index, Some("fp32"))
            .unwrap()
            .model
            .unwrap();
        assert_eq!(
            (model.quantization.as_str(), model.downloaded),
            ("fp32", true)
        );
        let installed = seforim_semantic::model::models_dir(&vectors).join(&model.checksum);
        assert!(installed.join("fp32.onnx").exists() && !installed.join("model.onnx").exists());
        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(engine.model_info().quantization, "fp32");
        drop(engine);
        let int8 = OpenRequest {
            precision: Some("int8".into()),
            ..OpenRequest::installed(&vectors)
        };
        assert!(Engine::open(int8.clone()).is_err());

        let model = check(&vectors, &index, None).unwrap().model.unwrap();
        assert_eq!(
            (model.quantization.as_str(), model.downloaded),
            ("int8", true)
        );
        assert_eq!(models(&vectors), vec![model.checksum]);
        assert_eq!(
            Engine::open(int8).unwrap().model_info().quantization,
            "int8"
        );
    }

    /// Serves `root` over HTTP; a request for `gate` waits, after saying so, until released.
    fn serve(
        root: PathBuf,
        gate: String,
    ) -> (
        String,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        use std::io::{Read, Write};
        use std::sync::{mpsc, Arc, Mutex};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/", listener.local_addr().unwrap());
        let (requested, on_request) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let released = Arc::new(Mutex::new(released));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (root, gate, requested, released) = (
                    root.clone(),
                    gate.clone(),
                    requested.clone(),
                    released.clone(),
                );
                std::thread::spawn(move || {
                    let mut stream = stream;
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                        head.push(byte[0]);
                    }
                    let head = String::from_utf8_lossy(&head);
                    let path = head
                        .split(' ')
                        .nth(1)
                        .unwrap_or("/")
                        .trim_start_matches('/');
                    if path == gate {
                        let _ = requested.send(());
                        let _ = released.lock().unwrap().recv();
                    }
                    let body = std::fs::read(root.join(path)).unwrap_or_default();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(&body);
                });
            }
        });
        (base, on_request, release)
    }

    fn answers(engine: &Engine) -> (u64, u64) {
        let result = engine
            .search(&SearchRequest {
                k: 3,
                ..SearchRequest::new("ויאמר אלהים יהי אור")
            })
            .unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        (result.hits[0].book_id, result.hits[0].line_index)
    }

    /// A profile of Otzaria's catalogue for the model whose graph is `graph`, its files
    /// beside it (a `LICENSE` among them).
    fn profile(id: &str, graph: &Path) -> serde_json::Value {
        let dir = graph.parent().unwrap();
        let entry = |name: &str| {
            let path = dir.join(name);
            let bytes = std::fs::read(&path).unwrap();
            use sha2::{Digest, Sha256};
            let sha: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            serde_json::json!({"name": name, "size": bytes.len(), "sha256": sha})
        };
        serde_json::json!({
            "id": id,
            "label": id.to_uppercase(),
            "baseUrl": url(dir),
            "vectorReleasePrefix": "vectors-test-",
            "identityJson": std::fs::read_to_string(dir.join("model.json")).unwrap(),
            "graph": entry(graph.file_name().unwrap().to_str().unwrap()),
            "tokenizer": entry("tokenizer.json"),
            "identity": entry("model.json"),
            "license": entry("LICENSE"),
        })
    }

    fn catalogue(path: &Path, revision: u64, recommended: &str, profiles: &[serde_json::Value]) {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "revision": revision,
            "recommended": recommended,
            "profiles": profiles,
        });
        std::fs::write(path, serde_json::to_vec_pretty(&json).unwrap()).unwrap();
    }

    fn from_catalogue(vectors: &Path, catalogue: &Path, index: String) -> UpdateRequest {
        UpdateRequest {
            catalog_url: Some(url(catalogue)),
            ..UpdateRequest::new(vectors, index)
        }
    }

    /// Otzaria's catalogue moves to a new model family: its model and full base are fetched
    /// while search answers from the old pair, and the two switch together; a model that is
    /// not the catalogue's, or a cancel, leaves the old pair in use.
    #[test]
    fn the_catalogue_s_new_model_family_takes_over() {
        let scratch = Scratch::new("family");
        let fixture = fixture::write(&scratch.0.join("a"));
        let out_a = fixture.index.parent().unwrap();
        fixture::keys(out_a, 30, &fixture::LINES, None);
        std::fs::write(fixture.model_path.with_file_name("LICENSE"), "A").unwrap();
        let index_a = publish(out_a);
        let catalogue_path = scratch.0.join("catalog.json");
        let a = profile("a", &fixture.model_path);
        catalogue(&catalogue_path, 1, "a", std::slice::from_ref(&a));
        let vectors = scratch.0.join("vectors");
        let run = |request: UpdateRequest| {
            check_for_updates(&request, &Default::default(), &CancellationToken::new())
        };
        let outcome = run(from_catalogue(&vectors, &catalogue_path, url(&index_a))).unwrap();
        let model = outcome.model.unwrap();
        assert_eq!(model.label.as_deref(), Some("A"));
        let first = checksum(&fixture.model_path);
        assert_eq!(model.checksum, first);
        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(answers(&engine), (1, 2));
        assert_eq!(engine.model_info().license[0].text, "A");

        let out_b = scratch.0.join("b");
        let graph_b = other_model(&out_b.join("model-b"), "query.onnx");
        let family_b = otzaria_semantic_search::semantic::versioning::ModelIdentity {
            family_id: "api-test-family-b".into(),
            ..fixture::model_identity(&graph_b)
        };
        std::fs::write(
            graph_b.with_file_name("model.json"),
            serde_json::to_vec_pretty(&family_b).unwrap(),
        )
        .unwrap();
        std::fs::write(graph_b.with_file_name("LICENSE"), "B").unwrap();
        fixture::release_as(&out_b, &graph_b, family_b, 31, &fixture::LINES);
        fixture::keys(&out_b, 31, &fixture::LINES, None);
        let index_b = publish(&out_b);
        let second = checksum(&graph_b);

        catalogue(
            &catalogue_path,
            2,
            "b",
            &[a.clone(), profile("b", &graph_b)],
        );
        // The catalogue's current model is B, and the host's index still lists A's vectors.
        let error = run(from_catalogue(&vectors, &catalogue_path, url(&index_a)))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("current model is api-test-family-b"),
            "{error}"
        );

        // B's graph as served is not the catalogue's: refused, A stays.
        let good = std::fs::read(&graph_b).unwrap();
        std::fs::write(&graph_b, b"not the graph").unwrap();
        let error = run(from_catalogue(&vectors, &catalogue_path, url(&index_b)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("SHA-256"), "{error}");
        std::fs::write(&graph_b, &good).unwrap();
        assert_eq!(models(&vectors), vec![first.clone()]);
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            30
        );
        assert_eq!(answers(&engine), (1, 2));

        // Cancelled while B's base downloads, after B's model is in: A stays.
        let gate = format!(
            "release-v31/{}",
            ivf_file(&out_b.join("release-v31"))
                .file_name()
                .unwrap()
                .to_string_lossy()
        );
        let (base, requested, release) = serve(out_b.clone(), gate);
        let update = Engine::check_for_updates(from_catalogue(
            &vectors,
            &catalogue_path,
            format!("{base}index.json"),
        ));
        requested
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap();
        assert_eq!(models(&vectors).len(), 2);
        assert_eq!(answers(&engine), (1, 2));
        update.cancel();
        release.send(()).unwrap();
        assert!(matches!(update.wait(), Err(Error::Cancelled)));
        assert_eq!(update.progress().state, UpdateState::Cancelled);
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            30
        );
        let reopened = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(reopened.model_info().checksum, first);
        drop(reopened);

        // Through: search answers from A throughout, then B opens.
        let update =
            Engine::check_for_updates(from_catalogue(&vectors, &catalogue_path, url(&index_b)));
        while update.progress().state == UpdateState::Running {
            assert_eq!(answers(&engine), (1, 2));
        }
        let outcome = update.wait().unwrap();
        assert_eq!(outcome.to, Some(31));
        let model = outcome.model.unwrap();
        assert_eq!(
            (model.checksum.as_str(), model.label.as_deref()),
            (second.as_str(), Some("B"))
        );
        assert_eq!(models(&vectors), vec![second.clone()]);
        assert_eq!(answers(&engine), (1, 2));
        assert!(engine.reload().is_err());
        drop(engine);
        let engine = Engine::open(OpenRequest::installed(&vectors)).unwrap();
        assert_eq!(engine.library_version().unwrap(), 31);
        assert_eq!(engine.model_info().family_id, "api-test-family-b");
        assert_eq!(engine.model_info().license[0].text, "B");
        assert_eq!(answers(&engine), (1, 2));

        // A catalogue that goes back is refused.
        catalogue(&catalogue_path, 1, "a", &[a]);
        let error = run(from_catalogue(&vectors, &catalogue_path, url(&index_b)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("revision went back"), "{error}");
    }
}
