//! The C ABI as a host calls it: requests in, owned buffers out, errors per thread.

use seforim_semantic::*;
use serde_json::{json, Value};
use std::ffi::CStr;
use std::sync::Mutex;

/// The wire format is process-wide; tests that call the ABI take turns.
static ABI: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    let turn = ABI.lock().unwrap_or_else(|e| e.into_inner());
    sem_set_wire_format(SEM_WIRE_JSON);
    turn
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(sem_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn encode(value: &Value) -> Vec<u8> {
    if sem_wire_format() == SEM_WIRE_MSGPACK {
        rmp_serde::to_vec_named(value).unwrap()
    } else {
        serde_json::to_vec(value).unwrap()
    }
}

/// Takes ownership of a result buffer; `Err` with the last error for null.
fn take(ptr: *mut u8, len: usize) -> Result<Value, String> {
    if ptr.is_null() {
        return Err(last_error());
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    unsafe { sem_bytes_free(ptr, len) };
    Ok(if sem_wire_format() == SEM_WIRE_MSGPACK {
        rmp_serde::from_slice(&bytes).unwrap()
    } else {
        serde_json::from_slice(&bytes).unwrap()
    })
}

fn open(request: &Value) -> Result<*mut Engine, String> {
    let bytes = encode(request);
    let engine = unsafe { sem_open(bytes.as_ptr(), bytes.len()) };
    if engine.is_null() {
        Err(last_error())
    } else {
        Ok(engine)
    }
}

/// Runs a whole check through the ABI: start, poll once, wait, free.
fn update(request: &Value) -> (Value, Result<Value, String>) {
    let bytes = encode(request);
    let update = unsafe { sem_check_for_updates(bytes.as_ptr(), bytes.len()) };
    assert!(!update.is_null(), "{}", last_error());
    let mut len = 0;
    take(unsafe { sem_update_progress(update, &mut len) }, len).unwrap();
    let outcome = take(unsafe { sem_update_wait(update, &mut len) }, len);
    let progress = take(unsafe { sem_update_progress(update, &mut len) }, len).unwrap();
    assert!(unsafe { sem_update_wait(update, &mut len) }.is_null());
    unsafe { sem_update_free(update) };
    (progress, outcome)
}

#[test]
fn version_and_wire_format() {
    let _turn = lock();
    assert_eq!(sem_abi_version(), SEM_ABI_VERSION);
    let version = unsafe { CStr::from_ptr(sem_version()) }.to_str().unwrap();
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
    assert_eq!(sem_set_wire_format(7), -1);
    assert!(last_error().contains("unknown wire format 7"));
    assert_eq!(sem_wire_format(), SEM_WIRE_JSON);
    assert_eq!(sem_set_wire_format(SEM_WIRE_JSON), 0);
    assert_eq!(last_error(), "");
    unsafe { sem_bytes_free(std::ptr::null_mut(), 0) };
}

#[test]
fn errors_are_reported_per_call() {
    let _turn = lock();
    let mut len = 0;
    let bad = b"{not json";
    assert!(unsafe { sem_open(bad.as_ptr(), bad.len()) }.is_null());
    assert!(last_error().starts_with("bad request"), "{}", last_error());

    let missing = open(&json!({
        "vectors_dir": "/nonexistent/vectors",
        "model_path": "/nonexistent/model.onnx",
    }))
    .unwrap_err();
    assert!(missing.contains("model.json"), "{missing}");

    let not_identity = open(&json!({
        "vectors_dir": "/nonexistent/vectors",
        "model_path": "/nonexistent/model.onnx",
        "model_json": "{}",
    }))
    .unwrap_err();
    assert!(
        not_identity.contains("not a model identity"),
        "{not_identity}"
    );

    let no_url = b"{\"vectors_dir\": \"/x\", \"model_path\": \"/x/model.onnx\"}";
    assert!(unsafe { sem_check_for_updates(no_url.as_ptr(), no_url.len()) }.is_null());
    assert!(last_error().contains("index_url"), "{}", last_error());
    assert_eq!(unsafe { sem_update_cancel(std::ptr::null()) }, -1);
    let (progress, outcome) = update(&json!({
        "vectors_dir": std::env::temp_dir().join("sem-abi-no-index"),
        "model_path": "/nonexistent/model.onnx",
        "index_url": "file:///nonexistent/index.json",
    }));
    assert!(outcome.unwrap_err().contains("cannot read"));
    assert_eq!(progress["state"], "failed");
    unsafe { sem_update_free(std::ptr::null_mut()) };

    assert!(unsafe { sem_info(std::ptr::null(), &mut len) }.is_null());
    assert_eq!(last_error(), "null engine");
    assert_eq!(unsafe { sem_library_version(std::ptr::null()) }, -1);
    unsafe { sem_close(std::ptr::null_mut()) };
}

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_a_set {
    use super::*;

    fn on(
        f: unsafe extern "C" fn(*const Engine, *const u8, usize, *mut usize) -> *mut u8,
        engine: *const Engine,
        request: &Value,
    ) -> Result<Value, String> {
        let bytes = encode(request);
        let mut len = 0;
        let ptr = unsafe { f(engine, bytes.as_ptr(), bytes.len(), &mut len) };
        take(ptr, len)
    }

    use otzaria_semantic_search::cancellation::CancellationToken;
    use otzaria_semantic_search::semantic::resolve::{
        BookSet, CandidateResolver, ResolveError, ResolvedLine, VectorHit,
    };
    use otzaria_semantic_search::semantic::types::SearchFilters;
    use std::path::{Path, PathBuf};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "sem-abi-{name}-{}-{:?}",
                std::process::id(),
                std::time::SystemTime::now()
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

    /// Takes every record where it was built: enough to follow a hit through to a result.
    struct AtTheHint;

    impl CandidateResolver for AtTheHint {
        fn generation(&self) -> u64 {
            1
        }

        fn admissible_books(
            &self,
            filters: Option<&SearchFilters>,
        ) -> Result<Option<BookSet>, ResolveError> {
            Ok(filters
                .and_then(|f| f.book_paths.clone())
                .map(|books| books.into_iter().collect()))
        }

        fn resolve(
            &self,
            hits: &[VectorHit],
            filters: Option<&SearchFilters>,
            _cancel: &CancellationToken,
        ) -> Result<Vec<ResolvedLine>, ResolveError> {
            let admitted = self.admissible_books(filters)?;
            Ok(hits
                .iter()
                .enumerate()
                .flat_map(|(i, hit)| hit.records.iter().map(move |r| (i, r)))
                .filter(|(_, r)| admitted.as_ref().is_none_or(|b| b.contains(&r.book)))
                .map(|(i, r)| ResolvedLine {
                    window: r.window,
                    hit: i as u32,
                    line_id: u64::from(r.hint),
                    file_path: r.book.to_string(),
                    section_id: 0,
                    line_hash: 0,
                    segment: u64::from(r.hint),
                    is_pdf: false,
                    facets: Vec::new().into(),
                    title: String::new(),
                    reference: String::new(),
                })
                .collect())
        }
    }

    fn installation(vectors: &Path, fixture: &fixture::Fixture) -> Value {
        json!({
            "vectors_dir": vectors,
            "model_path": fixture.model_path,
        })
    }

    fn open_request(vectors: &Path, fixture: &fixture::Fixture) -> Value {
        installation(vectors, fixture)
    }

    fn update_request(vectors: &Path, fixture: &fixture::Fixture, index_url: String) -> Value {
        let mut request = installation(vectors, fixture);
        request["index_url"] = json!(index_url);
        request
    }

    fn file_url(path: &Path) -> String {
        format!("file://{}", path.display())
    }

    fn install_open_search(format: u32) {
        assert_eq!(sem_set_wire_format(format), 0);
        let scratch = Scratch::new(&format!("wire{format}"));
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");

        // No set yet.
        assert!(open(&open_request(&vectors, &fixture)).is_err());
        let dir = json!({"vectors_dir": vectors});
        let dir_bytes = encode(&dir);
        let mut dir_len = 0;
        let before = take(
            unsafe { sem_vectors_info(dir_bytes.as_ptr(), dir_bytes.len(), &mut dir_len) },
            dir_len,
        )
        .unwrap();
        assert_eq!(before["installed"], false);

        let check = update_request(&vectors, &fixture, file_url(&fixture.index));
        let (progress, outcome) = update(&check);
        let outcome = outcome.unwrap();
        assert_eq!(outcome["updated"], true, "{outcome}");
        assert_eq!(outcome["from"], Value::Null);
        assert_eq!(outcome["to"], fixture::LIBRARY_VERSION);
        assert_eq!(progress["state"], "done");
        assert_eq!(progress["bytes_done"], progress["bytes_total"]);
        assert_eq!(progress["packages_done"], 1);

        let engine = open(&open_request(&vectors, &fixture)).unwrap();
        let mut len = 0;
        let info = take(unsafe { sem_info(engine, &mut len) }, len).unwrap();
        assert_eq!(info["generation"], 1);
        assert_eq!(info["library_version"], fixture::LIBRARY_VERSION);
        assert_eq!(info["set_books"], 2);
        assert_eq!(
            unsafe { sem_library_version(engine) },
            i64::from(fixture::LIBRARY_VERSION)
        );
        assert_eq!(info["model_family"], "ffi-test-family");

        // The seam's resolver resolves nothing yet, and says why.
        let query = json!({"query": "ויאמר אלהים יהי אור", "k": 5});
        let result = on(sem_search, engine, &query).unwrap();
        assert_eq!(result["hits"], json!([]));
        assert_eq!(result["semantic_available"], false);
        assert!(result["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("resolver"));

        // The scan itself runs.
        let scan = on(sem_debug_scan, engine, &query).unwrap();
        let hits = scan["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 5);
        let best = &hits[0]["records"][0];
        assert_eq!(
            (best["book_id"].as_u64(), best["line_index"].as_u64()),
            (Some(1), Some(2))
        );
        let only_two = on(
            sem_debug_scan,
            engine,
            &json!({"query": "ויאמר אלהים", "k": 5, "books": [2]}),
        )
        .unwrap();
        let only_two = only_two["hits"].as_array().unwrap();
        assert_eq!(only_two.len(), 2);
        assert!(only_two.iter().all(|h| h["records"][0]["book_id"] == 2));

        assert!(on(sem_search, engine, &json!({"query": "x", "k": 0}))
            .unwrap_err()
            .contains("k must be"));
        assert_eq!(
            on(sem_search, engine, &json!({"query": "x", "books": []})).unwrap()["hits"],
            json!([])
        );

        // Up to date: nothing downloaded.
        let (_, same) = update(&check);
        assert_eq!(same.unwrap()["updated"], false);

        // The server publishes v31; the open engine moves to it on reload.
        let out = fixture.index.parent().unwrap();
        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        fixture::index(out, 31, &[(None, 30), (None, 31)]);
        let (_, newer) = update(&check);
        let newer = newer.unwrap();
        assert_eq!(
            (newer["from"].as_u64(), newer["to"].as_u64()),
            (Some(30), Some(31)),
            "{newer}"
        );
        assert_eq!(unsafe { sem_library_version(engine) }, 30);
        let reload = take(unsafe { sem_reload(engine, &mut len) }, len).unwrap();
        assert_eq!(
            (reload["reloaded"].as_bool(), reload["generation"].as_u64()),
            (Some(true), Some(2))
        );
        assert_eq!(unsafe { sem_library_version(engine) }, 31);
        let reload = take(unsafe { sem_reload(engine, &mut len) }, len).unwrap();
        assert_eq!(reload["reloaded"], false);

        let after = take(
            unsafe { sem_vectors_info(dir_bytes.as_ptr(), dir_bytes.len(), &mut dir_len) },
            dir_len,
        )
        .unwrap();
        assert_eq!(
            (
                after["installed"].as_bool(),
                after["library_version"].as_u64()
            ),
            (Some(true), Some(31))
        );

        // Find similar, by the line's stored vector; no resolver yet, so no lines.
        let similar = on(
            sem_similar,
            engine,
            &json!({"book_id": 1, "line_index": 0, "k": 3}),
        )
        .unwrap();
        assert_eq!(similar["hits"], json!([]));
        assert!(similar["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("resolver"));
        let missing = on(sem_similar, engine, &json!({"book_id": 9, "line_index": 0})).unwrap_err();
        assert!(missing.contains("no vector"), "{missing}");

        let embedded = on(
            sem_embed,
            engine,
            &json!({"texts": ["אור", "חושך"], "as_passage": true}),
        )
        .unwrap();
        let vectors_out = embedded["vectors"].as_array().unwrap();
        assert_eq!(
            (vectors_out.len(), vectors_out[0].as_array().unwrap().len()),
            (2, 64)
        );
        // The hash stand-in has no tokenizer: the call path reaches the backend and says so.
        let tokens = on(sem_query_tokens, engine, &json!({"texts": ["ויאמר אלהים"]})).unwrap_err();
        assert!(tokens.contains("cannot tokenize"), "{tokens}");

        let verified = take(unsafe { sem_verify(engine, &mut len) }, len).unwrap();
        assert_eq!(verified["superseded"], false, "{verified}");
        let retired = take(unsafe { sem_retire_previous(engine, &mut len) }, len).unwrap();
        assert_eq!(retired["retired"], true, "{retired}");

        let compacted = on(sem_compact, engine, &json!({"force": true})).unwrap();
        assert_eq!(compacted["compacted"], true, "{compacted}");
        assert_eq!(compacted["reloaded"], true);
        let info = take(unsafe { sem_info(engine, &mut len) }, len).unwrap();
        assert_eq!(info["generation"], compacted["generation"]);
        let empty_policy = take(
            unsafe { sem_compact(engine, std::ptr::null(), 0, &mut len) },
            len,
        )
        .unwrap();
        assert_eq!(empty_policy["compacted"], false);

        unsafe { sem_close(engine) };
        assert_eq!(sem_set_wire_format(SEM_WIRE_JSON), 0);
    }

    #[test]
    fn json() {
        let _turn = lock();
        install_open_search(SEM_WIRE_JSON);
    }

    #[test]
    fn msgpack() {
        let _turn = lock();
        install_open_search(SEM_WIRE_MSGPACK);
    }

    #[test]
    fn a_resolver_turns_hits_into_lines() {
        let scratch = Scratch::new("resolver");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        update(&update_request(
            &vectors,
            &fixture,
            file_url(&fixture.index),
        ))
        .1
        .unwrap();
        let engine =
            Engine::open(serde_json::from_value(open_request(&vectors, &fixture)).unwrap())
                .unwrap();
        let search = |books: Option<Vec<u64>>| {
            engine
                .search_with(
                    &SearchRequest {
                        query: "ויאמר אלהים יהי אור".into(),
                        k: 5,
                        books,
                        offset: 0,
                    },
                    &AtTheHint,
                )
                .unwrap()
        };
        let all = search(None);
        assert!(all.semantic_available, "{:?}", all.fallback_reason);
        assert_eq!(all.hits.len(), 5);
        assert_eq!(
            (
                all.hits[0].book_id,
                all.hits[0].line_index,
                all.hits[0].window
            ),
            (1, 2, 0)
        );
        assert!(all.hits.windows(2).all(|w| w[0].score >= w[1].score));
        let two = search(Some(vec![2]));
        assert_eq!(two.hits.len(), 2);

        let page = engine
            .search_with(
                &SearchRequest {
                    query: "ויאמר אלהים יהי אור".into(),
                    k: 2,
                    books: None,
                    offset: 2,
                },
                &AtTheHint,
            )
            .unwrap();
        assert_eq!(page.hits, all.hits[2..4]);

        let similar = |books: Option<Vec<u64>>| {
            engine
                .similar_with(
                    &SimilarRequest {
                        book_id: 1,
                        line_index: 2,
                        k: 3,
                        books,
                    },
                    &AtTheHint,
                )
                .unwrap()
        };
        let like = similar(None);
        assert_eq!(like.hits.len(), 3);
        assert!(like
            .hits
            .iter()
            .all(|h| (h.book_id, h.line_index) != (1, 2)));
        let like_two = similar(Some(vec![2]));
        assert_eq!(like_two.hits.len(), 2);
        assert!(like_two.hits.iter().all(|h| h.book_id == 2));
        assert!(two.hits.iter().all(|h| h.book_id == 2));
    }

    fn snapshot() -> std::sync::Mutex<seforim_semantic::update::Progress> {
        Default::default()
    }

    #[test]
    fn a_bad_digest_or_a_cancel_installs_nothing() {
        use seforim_semantic::update::check_for_updates;
        let scratch = Scratch::new("refusals");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let request: UpdateRequest =
            serde_json::from_value(update_request(&vectors, &fixture, file_url(&fixture.index)))
                .unwrap();

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let error = check_for_updates(&request, &snapshot(), &cancelled).unwrap_err();
        assert_eq!(error, "cancelled");

        let text = std::fs::read_to_string(&fixture.index).unwrap();
        let mut index: Value = serde_json::from_str(&text).unwrap();
        index["packages"][0]["segment"]["sha256"] = json!("00".repeat(32));
        std::fs::write(&fixture.index, index.to_string()).unwrap();
        let error =
            check_for_updates(&request, &snapshot(), &CancellationToken::new()).unwrap_err();
        assert!(error.contains("SHA-256"), "{error}");
        assert!(
            otzaria_semantic_search::semantic::segment_set::info(&vectors)
                .unwrap()
                .is_none()
        );
    }

    /// Serves `root` over HTTP/1.1 with byte ranges, one connection at a time.
    fn serve(root: PathBuf) -> String {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let mut start = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        start = range.trim().trim_end_matches('-').parse().unwrap();
                    }
                }
                let path = first.split(' ').nth(1).unwrap().trim_start_matches('/');
                let mut stream = stream;
                match std::fs::read(root.join(path)) {
                    Ok(body) => {
                        let status = if start > 0 {
                            "206 Partial Content"
                        } else {
                            "200 OK"
                        };
                        let body = &body[start..];
                        write!(
                            stream,
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .unwrap();
                        stream.write_all(body).unwrap();
                    }
                    Err(_) => {
                        write!(stream, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    }
                }
            }
        });
        format!("http://{address}")
    }

    #[test]
    fn over_http_resuming_a_partial_download() {
        let scratch = Scratch::new("http");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let base = serve(fixture.index.parent().unwrap().to_path_buf());

        // Half of the segment arrived before the connection dropped.
        let index: Value = serde_json::from_slice(&std::fs::read(&fixture.index).unwrap()).unwrap();
        let segment = &index["packages"][0]["segment"];
        let bytes = std::fs::read(fixture.package_dir.join("segment.oxv")).unwrap();
        let incoming = vectors.join("incoming");
        std::fs::create_dir_all(&incoming).unwrap();
        let half = bytes.len() / 2;
        std::fs::write(
            incoming.join(format!("dl-{}.part", segment["sha256"].as_str().unwrap())),
            &bytes[..half],
        )
        .unwrap();

        let request: UpdateRequest = serde_json::from_value(update_request(
            &vectors,
            &fixture,
            format!("{base}/index.json"),
        ))
        .unwrap();
        let progress = snapshot();
        let outcome = seforim_semantic::update::check_for_updates(
            &request,
            &progress,
            &CancellationToken::new(),
        )
        .unwrap();
        assert_eq!(outcome.to, Some(fixture::LIBRARY_VERSION));
        let progress = progress.into_inner().unwrap();
        assert_eq!(progress.bytes_done, progress.bytes_total);
        assert_eq!(outcome.downloaded_bytes, outcome.packages[0].bytes);
        let engine =
            Engine::open(serde_json::from_value(open_request(&vectors, &fixture)).unwrap())
                .unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        assert_eq!(std::fs::read_dir(&incoming).unwrap().count(), 0);
    }
}

mod planning {
    use seforim_semantic::update::{plan, IndexFile, IndexPackage, ReleaseIndex};

    fn package(from: Option<u32>, to: u32, size: u64) -> IndexPackage {
        let file = |size| IndexFile {
            url: String::new(),
            size,
            sha256: String::new(),
        };
        IndexPackage {
            from,
            to,
            manifest: file(0),
            segment: file(size),
            ivf_index: None,
            ivf_rotation: None,
        }
    }

    fn route(index: &ReleaseIndex, current: Option<u32>) -> Option<Vec<(Option<u32>, u32)>> {
        plan(index, current).map(|p| p.iter().map(|p| (p.from, p.to)).collect())
    }

    #[test]
    fn the_smallest_download_that_reaches_the_latest() {
        let index = ReleaseIndex {
            format: String::new(),
            format_version: 1,
            latest: 44,
            packages: vec![
                package(None, 44, 1000),
                package(Some(42), 43, 30),
                package(Some(43), 44, 30),
                package(Some(42), 44, 50),
                package(Some(41), 44, 2000),
            ],
        };
        assert_eq!(route(&index, Some(44)), Some(vec![]));
        assert_eq!(route(&index, Some(43)), Some(vec![(Some(43), 44)]));
        assert_eq!(route(&index, Some(42)), Some(vec![(Some(42), 44)]));
        assert_eq!(route(&index, Some(41)), Some(vec![(None, 44)]));
        assert_eq!(route(&index, None), Some(vec![(None, 44)]));
        let no_base = ReleaseIndex {
            packages: index.packages[1..4].to_vec(),
            ..index
        };
        assert_eq!(route(&no_base, Some(42)), Some(vec![(Some(42), 44)]));
        assert_eq!(route(&no_base, Some(40)), None);
    }
}
