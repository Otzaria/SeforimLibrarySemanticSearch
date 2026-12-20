//! The host API as a host calls it.

use seforim_semantic::update::{plan, IndexFile, IndexPackage, ReleaseIndex};
use seforim_semantic::*;

#[test]
fn errors_name_the_problem() {
    let missing = Engine::open(OpenRequest::new(
        "/nonexistent/vectors",
        "/nonexistent/model.onnx",
    ))
    .err()
    .unwrap();
    assert!(
        matches!(&missing, Error::Invalid(m) if m.contains("model.json")),
        "{missing}"
    );

    let mut request = OpenRequest::new("/nonexistent/vectors", "/nonexistent/model.onnx");
    request.model_json = Some("{}".into());
    let not_identity = Engine::open(request).err().unwrap();
    assert!(
        not_identity.to_string().contains("not a model identity"),
        "{not_identity}"
    );

    assert!(
        Engine::vectors_info(std::path::Path::new("/nonexistent/vectors"))
            .unwrap()
            .is_none()
    );

    let update = Engine::check_for_updates(UpdateRequest {
        model_path: Some("/nonexistent/model.onnx".into()),
        ..UpdateRequest::new(
            std::env::temp_dir().join("sem-api-no-index"),
            "file:///nonexistent/index.json",
        )
    });
    let error = update.wait().unwrap_err();
    assert!(
        matches!(&error, Error::Update(m) if m.contains("cannot read")),
        "{error}"
    );
    let progress = update.progress();
    assert_eq!(progress.state, UpdateState::Failed);
    assert!(progress.error.unwrap().contains("cannot read"));
    assert!(matches!(update.wait(), Err(Error::Invalid(_))));
}

fn package(from: Option<u32>, to: u32, size: u64) -> IndexPackage {
    let file = |size| IndexFile {
        size,
        ..IndexFile::default()
    };
    IndexPackage {
        from,
        to,
        identity: None,
        manifest: file(0),
        segment: file(size),
        ivf_index: None,
        ivf_rotation: None,
        keys: None,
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
        models: Vec::new(),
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

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_a_set {
    use super::*;
    use otzaria_semantic_search::cancellation::CancellationToken;
    use otzaria_semantic_search::semantic::resolve::{
        BookSet, CandidateResolver, ResolveError, ResolvedLine, VectorHit,
    };
    use otzaria_semantic_search::semantic::types::SearchFilters;
    use seforim_semantic::update::check_for_updates;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "sem-api-{name}-{}-{}",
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

    /// Takes every record where it was built: enough to follow a hit through to a result.
    struct AtTheHint;

    impl CandidateResolver for AtTheHint {
        fn generation(&self) -> u64 {
            1
        }

        fn admissible_books(
            &self,
            filters: Option<&SearchFilters>,
        ) -> std::result::Result<Option<BookSet>, ResolveError> {
            Ok(filters
                .and_then(|f| f.book_paths.clone())
                .map(|books| books.into_iter().collect()))
        }

        fn resolve(
            &self,
            hits: &[VectorHit],
            filters: Option<&SearchFilters>,
            _cancel: &CancellationToken,
        ) -> std::result::Result<Vec<ResolvedLine>, ResolveError> {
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

    fn update_request(
        vectors: &Path,
        fixture: &fixture::Fixture,
        index_url: String,
    ) -> UpdateRequest {
        UpdateRequest {
            vectors_dir: vectors.to_path_buf(),
            model_path: Some(fixture.model_path.clone()),
            model_json: None,
            precision: None,
            catalog_url: None,
            line_text_version: None,
            index_url,
        }
    }

    fn file_url(path: &Path) -> String {
        url::Url::from_file_path(path).unwrap().to_string()
    }

    fn open(vectors: &Path, fixture: &fixture::Fixture) -> Result<Engine> {
        Engine::open(OpenRequest::new(vectors, &fixture.model_path))
    }

    fn snapshot() -> Mutex<Progress> {
        Default::default()
    }

    /// Updates, opens, searches, finds similar lines, moves to a newer release, and keeps the
    /// set in order, all through the API with the seam's resolver (none yet).
    #[test]
    fn a_host_session() {
        let scratch = Scratch::new("session");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");

        assert!(open(&vectors, &fixture).is_err());
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());

        let check = update_request(&vectors, &fixture, file_url(&fixture.index));
        let update = Engine::check_for_updates(check.clone());
        let outcome = update.wait().unwrap();
        assert!(outcome.updated);
        assert_eq!(
            (outcome.from, outcome.to),
            (None, Some(fixture::LIBRARY_VERSION))
        );
        let progress = update.progress();
        assert_eq!(
            (progress.state, progress.phase),
            (UpdateState::Done, UpdatePhase::Finished)
        );
        assert_eq!(progress.bytes_done, progress.bytes_total);
        assert_eq!(progress.packages_done, 1);

        let engine = open(&vectors, &fixture).unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        let info = engine.info().unwrap();
        assert_eq!((info.generation, info.set_books), (1, 2));
        assert_eq!(info.model_family, "api-test-family");

        // The seam's resolver resolves nothing yet, and says why.
        let query = SearchRequest {
            k: 5,
            ..SearchRequest::new("ויאמר אלהים יהי אור")
        };
        let result = engine.search(&query).unwrap();
        assert!(result.hits.is_empty() && !result.semantic_available);
        assert!(result.fallback_reason.unwrap().contains("resolver"));

        // The scan itself runs, and filters by book.
        let scan = engine.debug_scan(&query).unwrap();
        assert_eq!(scan.hits.len(), 5);
        let best = &scan.hits[0].records[0];
        assert_eq!((best.book_id, best.line_index), (Some(1), 2));
        let only_two = engine
            .debug_scan(&SearchRequest {
                books: Some(vec![2]),
                ..query.clone()
            })
            .unwrap();
        assert_eq!(only_two.hits.len(), 2);
        assert!(only_two
            .hits
            .iter()
            .all(|h| h.records[0].book_id == Some(2)));

        let bad_k = engine
            .search(&SearchRequest {
                k: 0,
                ..SearchRequest::new("x")
            })
            .unwrap_err();
        assert!(matches!(&bad_k, Error::Invalid(m) if m.contains("k must be")));
        let none = engine
            .search(&SearchRequest {
                books: Some(vec![]),
                ..SearchRequest::new("x")
            })
            .unwrap();
        assert!(none.hits.is_empty());

        let similar = engine.similar(&SimilarRequest::new(1, 0)).unwrap();
        assert!(similar.hits.is_empty());
        assert!(similar.fallback_reason.unwrap().contains("resolver"));
        assert!(matches!(
            engine.similar(&SimilarRequest::new(9, 0)),
            Err(Error::NotFound(_))
        ));

        let vectors_out = engine.embed(&["אור", "חושך"], true).unwrap();
        assert_eq!((vectors_out.len(), vectors_out[0].len()), (2, 64));
        // The hash stand-in has no tokenizer: the call reaches the backend and says so.
        let tokens = engine.query_tokens(&["ויאמר אלהים"]).unwrap_err();
        assert!(tokens.to_string().contains("cannot tokenize"), "{tokens}");

        // Up to date: nothing downloaded.
        assert!(
            !Engine::check_for_updates(check.clone())
                .wait()
                .unwrap()
                .updated
        );

        // The server publishes v31; the open engine moves to it on reload.
        let out = fixture.index.parent().unwrap();
        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        fixture::index(out, 31, &[(None, 31)]);
        let newer = Engine::check_for_updates(check).wait().unwrap();
        assert_eq!((newer.from, newer.to), (Some(30), Some(31)));
        assert_eq!(engine.library_version().unwrap(), 30);
        assert_eq!(
            engine.reload().unwrap(),
            ReloadResult {
                reloaded: true,
                generation: 2
            }
        );
        assert_eq!(engine.library_version().unwrap(), 31);
        assert!(!engine.reload().unwrap().reloaded);
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            31
        );

        assert!(!engine.verify().unwrap().superseded);
        assert!(engine.retire_previous().unwrap().retired);

        let compacted = engine
            .compact(&CompactPolicy {
                force: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert!(compacted.compacted && compacted.reloaded);
        assert_eq!(engine.info().unwrap().generation, compacted.generation);
        assert!(!engine.compact(&CompactPolicy::default()).unwrap().compacted);
    }

    #[test]
    fn a_resolver_turns_hits_into_lines() {
        let scratch = Scratch::new("resolver");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        Engine::check_for_updates(update_request(&vectors, &fixture, file_url(&fixture.index)))
            .wait()
            .unwrap();
        let engine = open(&vectors, &fixture).unwrap();
        let search = |k, offset, books| {
            engine
                .search_with(
                    &SearchRequest {
                        query: "ויאמר אלהים יהי אור".into(),
                        k,
                        offset,
                        books,
                    },
                    &AtTheHint,
                )
                .unwrap()
        };
        let all = search(5, 0, None);
        assert!(all.semantic_available, "{:?}", all.fallback_reason);
        assert_eq!(all.hits.len(), 5);
        let best = &all.hits[0];
        assert_eq!((best.book_id, best.line_index, best.window), (1, 2, 0));
        assert!(all.hits.windows(2).all(|w| w[0].score >= w[1].score));
        let two = search(5, 0, Some(vec![2]));
        assert_eq!(two.hits.len(), 2);
        assert!(two.hits.iter().all(|h| h.book_id == 2));
        assert_eq!(search(2, 2, None).hits, all.hits[2..4]);

        let similar = |books| {
            engine
                .similar_with(
                    &SimilarRequest {
                        k: 3,
                        books,
                        ..SimilarRequest::new(1, 2)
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
    }

    #[test]
    fn highlights_point_at_the_clause_nearest_the_query() {
        let scratch = Scratch::new("highlights");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        Engine::check_for_updates(update_request(&vectors, &fixture, file_url(&fixture.index)))
            .wait()
            .unwrap();
        let engine = open(&vectors, &fixture).unwrap();
        // The fixture's normalization keeps points, which the query's strips: plain text here.
        let line = "אמר רבי יוחנן הלכה כרבי מאיר׃ ואמר רבי אלעזר בן עזריה בשמו \
                    (כדאיתא בברכות דף ב) ועוד אמרו חכמים זכרונם לברכה – שכל המקיים";
        let clause = "ועוד אמרו חכמים זכרונם לברכה – שכל המקיים";
        let query = "ועוד אמרו חכמים זכרונם לברכה";
        let texts = vec![line.to_string(), fixture::LINES[0].1.to_string()];
        let found = engine
            .highlights(&HighlightRequest::new(query, texts.clone()))
            .unwrap();
        let span = found[0].expect("a clear clause");
        let units: Vec<u16> = line.encode_utf16().collect();
        assert_eq!(
            String::from_utf16(&units[span.start..span.end]).unwrap(),
            clause
        );
        assert_eq!(span.score, None, "its five query words chose it");
        assert_eq!(found[1], None, "a short line");

        let vector = engine.embed(&[query], false).unwrap().remove(0);
        let by_vector = HighlightRequest {
            query_vector: Some(vector),
            ..HighlightRequest::new(query, texts)
        };
        assert_eq!(engine.highlights(&by_vector).unwrap(), found);
    }

    #[test]
    fn a_bad_digest_or_a_cancel_installs_nothing() {
        let scratch = Scratch::new("refusals");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let request = update_request(&vectors, &fixture, file_url(&fixture.index));

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let error = check_for_updates(&request, &snapshot(), &cancelled).unwrap_err();
        assert!(matches!(error, Error::Cancelled), "{error}");

        let text = std::fs::read_to_string(&fixture.index).unwrap();
        let mut index: serde_json::Value = serde_json::from_str(&text).unwrap();
        index["packages"][0]["segment"]["sha256"] = serde_json::json!("00".repeat(32));
        std::fs::write(&fixture.index, index.to_string()).unwrap();
        let error =
            check_for_updates(&request, &snapshot(), &CancellationToken::new()).unwrap_err();
        assert!(
            matches!(&error, Error::Update(m) if m.contains("SHA-256")),
            "{error}"
        );
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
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
                        write!(
                            stream,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .unwrap();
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
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&fixture.index).unwrap()).unwrap();
        let segment = &index["packages"][0]["segment"];
        let bytes = std::fs::read(fixture.package_dir.join("segment.oxv")).unwrap();
        let incoming = vectors.join("incoming");
        std::fs::create_dir_all(&incoming).unwrap();
        std::fs::write(
            incoming.join(format!("dl-{}.part", segment["sha256"].as_str().unwrap())),
            &bytes[..bytes.len() / 2],
        )
        .unwrap();

        let request = update_request(&vectors, &fixture, format!("{base}/index.json"));
        let progress = snapshot();
        let outcome = check_for_updates(&request, &progress, &CancellationToken::new()).unwrap();
        assert_eq!(outcome.to, Some(fixture::LIBRARY_VERSION));
        let progress = progress.into_inner().unwrap();
        assert_eq!(progress.bytes_done, progress.bytes_total);
        assert_eq!(outcome.downloaded_bytes, outcome.packages[0].bytes);
        let engine = open(&vectors, &fixture).unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        assert_eq!(std::fs::read_dir(&incoming).unwrap().count(), 0);
    }

    /// A base and its key file, then the next version's package and its key delta: the update
    /// writes each version's key file before the install, and searches resolve over it.
    #[test]
    fn key_files_ride_in_the_packages() {
        let scratch = Scratch::new("keys");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        fixture::index(out, 30, &[(None, 30)]);
        let vectors = scratch.0.join("vectors");
        let check = update_request(&vectors, &fixture, file_url(&fixture.index));
        Engine::check_for_updates(check.clone()).wait().unwrap();
        let read = |p: PathBuf| std::fs::read(p).unwrap();
        assert_eq!(
            read(vectors.join("keys/v30.olk")),
            read(out.join("keys-v30.olk"))
        );

        let engine = open(&vectors, &fixture).unwrap();
        let query = SearchRequest {
            k: 5,
            ..SearchRequest::new("ויאמר אלהים יהי אור")
        };
        let result = engine.search(&query).unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        assert_eq!(result.hits.len(), 5);
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 2));
        let like = engine
            .similar(&SimilarRequest {
                k: 3,
                ..SimilarRequest::new(1, 2)
            })
            .unwrap();
        assert_eq!(like.hits.len(), 3);
        assert!(like
            .hits
            .iter()
            .all(|h| (h.book_id, h.line_index) != (1, 2)));

        // v31 drops the first line: its package carries the key delta from v30.
        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        fixture::keys(out, 31, &fixture::LINES[1..], Some(30));
        fixture::index(out, 31, &[(None, 30), (Some(30), 31)]);
        let newer = Engine::check_for_updates(check).wait().unwrap();
        assert_eq!((newer.from, newer.to), (Some(30), Some(31)));
        assert_eq!(newer.packages[0].from, Some(30));
        assert_eq!(
            read(vectors.join("keys/v31.olk")),
            read(out.join("keys-v31.olk"))
        );
        assert!(vectors.join("keys/v30.olk").exists());
        assert!(engine.reload().unwrap().reloaded);
        let result = engine.search(&query).unwrap();
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 1));
        assert!(result
            .hits
            .iter()
            .all(|h| h.book_id != 1 || h.line_index < 2));

        // A compaction (a new generation of v31) keeps resolving through v31's key file.
        assert!(engine.retire_previous().unwrap().retired);
        let compacted = engine
            .compact(&CompactPolicy {
                force: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert!(compacted.compacted && compacted.reloaded);
        let result = engine.search(&query).unwrap();
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 1));
    }

    #[test]
    fn a_bad_key_delta_installs_nothing() {
        let scratch = Scratch::new("bad-keys");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let out = fixture.index.parent().unwrap();
        fixture::keys(out, 30, &fixture::LINES, None);
        fixture::index(out, 30, &[(None, 30)]);
        let vectors = scratch.0.join("vectors");
        let request = update_request(&vectors, &fixture, file_url(&fixture.index));
        check_for_updates(&request, &snapshot(), &CancellationToken::new()).unwrap();

        fixture::release(out, &fixture.model_path, 31, &fixture::LINES[1..]);
        fixture::keys(out, 31, &fixture::LINES[1..], Some(30));
        let rewrite = |edit: &dyn Fn(&mut serde_json::Value)| {
            fixture::index(out, 31, &[(None, 30), (Some(30), 31)]);
            let mut index: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&fixture.index).unwrap()).unwrap();
            edit(&mut index);
            std::fs::write(&fixture.index, index.to_string()).unwrap();
        };
        let installs_nothing = |what: &str| {
            let error =
                check_for_updates(&request, &snapshot(), &CancellationToken::new()).unwrap_err();
            assert!(
                matches!(&error, Error::Update(m) if m.contains(what)),
                "{error}"
            );
            let info = Engine::vectors_info(&vectors).unwrap().unwrap();
            assert_eq!(info.library_version, 30);
            assert!(!vectors.join("keys/v31.olk").exists());
        };

        // The index's SHA-256 of the key delta is not the file's.
        rewrite(&|index| {
            index["packages"][1]["keys"]["sha256"] = serde_json::json!("00".repeat(32));
        });
        installs_nothing("SHA-256");

        // The index vouches for the file, but the key delta inside is damaged.
        let path = out.join("keys-v31.kdelta");
        let mut bytes = std::fs::read(&path).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        rewrite(&|_| {});
        installs_nothing("key file");
    }
}
