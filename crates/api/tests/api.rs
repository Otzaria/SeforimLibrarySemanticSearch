//! The host API as a host calls it, against a stand-in GitHub.

#[path = "support/github.rs"]
mod github;

use seforim_semantic::*;

#[test]
fn errors_name_the_problem() {
    let missing = Engine::open(OpenRequest::new("/nonexistent/vectors"))
        .err()
        .unwrap();
    assert!(
        matches!(&missing, Error::NotFound(m) if m.contains("no vector set is installed")),
        "{missing}"
    );
    assert!(
        Engine::vectors_info(std::path::Path::new("/nonexistent/vectors"))
            .unwrap()
            .is_none()
    );

    // No catalogue can be read: nothing to choose a model or vectors by.
    let server = github::FakeGithub::start();
    let vectors = std::env::temp_dir().join(format!("sem-api-no-catalog-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&vectors);
    let update = Engine::check_for_updates(UpdateRequest {
        client: Some(server.client()),
        ..UpdateRequest::new(
            &vectors,
            30,
            github::CATALOG_URL,
            ReleaseSource {
                api_base: github::API_BASE.into(),
                web_base: Some(github::WEB_BASE.into()),
                cached_releases: None,
            },
        )
    });
    let error = update.wait().unwrap_err();
    assert!(
        matches!(&error, Error::Update(m) if m.contains("no model catalogue")),
        "{error}"
    );
    let progress = update.progress();
    assert_eq!(progress.state, UpdateState::Failed);
    assert!(progress.error.unwrap().contains("no model catalogue"));
    assert!(matches!(update.wait(), Err(Error::Invalid(_))));
    let _ = std::fs::remove_dir_all(&vectors);
}

/// With no catalogue saved, a server that cannot be reached is the network's error, as is one
/// that fails; not a catalogue that does not read.
#[test]
fn an_unreachable_catalogue_is_the_network_s() {
    struct Down(Option<u16>);
    impl HttpClient for Down {
        fn send(&self, _: &HttpRequest) -> std::io::Result<HttpResponse> {
            match self.0 {
                Some(status) => Ok(HttpResponse {
                    status,
                    headers: Vec::new(),
                    body: Box::new(std::io::empty()),
                }),
                None => Err(std::io::Error::other("offline")),
            }
        }
    }
    let vectors = std::env::temp_dir().join(format!("sem-api-offline-{}", std::process::id()));
    for status in [None, Some(503)] {
        let _ = std::fs::remove_dir_all(&vectors);
        let error = Engine::check_for_updates(UpdateRequest {
            client: Some(std::sync::Arc::new(Down(status))),
            ..UpdateRequest::new(
                &vectors,
                30,
                github::CATALOG_URL,
                ReleaseSource {
                    api_base: github::API_BASE.into(),
                    web_base: None,
                    cached_releases: None,
                },
            )
        })
        .wait()
        .unwrap_err();
        assert!(matches!(error, Error::Network(_)), "{status:?}: {error:?}");
    }
    let _ = std::fs::remove_dir_all(&vectors);
}

#[test]
fn the_built_in_client_speaks_https_only() {
    let request = UpdateRequest::new(
        std::env::temp_dir().join(format!("sem-api-http-{}", std::process::id())),
        30,
        "http://catalog.test/catalog.json",
        ReleaseSource {
            api_base: "http://api.github.test/repos/a/b".into(),
            web_base: None,
            cached_releases: None,
        },
    );
    let error = Engine::check_for_updates(request.clone())
        .wait()
        .unwrap_err();
    assert!(
        matches!(&error, Error::Update(m) if m.contains("no model catalogue")),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&request.vectors_dir);
}

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_fixture {
    use super::{fixture, github};
    use otzaria_semantic_search::semantic::ivf::layout::IvfLayout;
    use otzaria_semantic_search::semantic::keyed_set::KeyedSet;
    use seforim_semantic::update::check_for_updates;
    use seforim_semantic::*;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "sem-api-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn request(vectors: &Path, fixture: &fixture::Fixture, version: u32) -> UpdateRequest {
        request_through(vectors, fixture.github.client(), version)
    }

    fn request_through(
        vectors: &Path,
        client: std::sync::Arc<dyn HttpClient>,
        version: u32,
    ) -> UpdateRequest {
        UpdateRequest {
            client: Some(client),
            ..UpdateRequest::new(
                vectors,
                version,
                github::CATALOG_URL,
                ReleaseSource {
                    api_base: github::API_BASE.into(),
                    web_base: Some(github::WEB_BASE.into()),
                    cached_releases: None,
                },
            )
        }
    }

    fn snapshot() -> Mutex<Progress> {
        Default::default()
    }

    fn run(request: &UpdateRequest) -> Result<update::UpdateOutcome> {
        check_for_updates(request, &snapshot(), &CancellationToken::new())
    }

    fn open(vectors: &Path) -> Result<Engine> {
        Engine::open(OpenRequest::new(vectors))
    }

    fn installed(name: &str) -> (Scratch, fixture::Fixture, PathBuf, Engine) {
        let scratch = Scratch::new(name);
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        run(&request(&vectors, &fixture, fixture::LIBRARY_VERSION)).unwrap();
        let engine = open(&vectors).unwrap();
        (scratch, fixture, vectors, engine)
    }

    fn query() -> SearchRequest {
        SearchRequest {
            k: 5,
            ..SearchRequest::new("ויאמר אלקים יהי אור")
        }
    }

    fn never() -> CancellationToken {
        CancellationToken::new()
    }

    /// Updates, opens, searches, finds similar lines, moves to a newer release, and keeps the
    /// set in order, all through the API and its key directory.
    #[test]
    fn a_host_session() {
        let scratch = Scratch::new("session");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");

        assert!(open(&vectors).is_err());
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());

        let check = request(&vectors, &fixture, fixture::LIBRARY_VERSION);
        let update = Engine::check_for_updates(check.clone());
        let outcome = update.wait().unwrap();
        assert!(outcome.updated);
        assert_eq!(
            (outcome.from, outcome.to),
            (None, Some(fixture::LIBRARY_VERSION))
        );
        assert_eq!(outcome.packages[0].release_tag, fixture::release_tag(30));
        let model = outcome.model.unwrap();
        assert!(model.downloaded);
        assert_eq!(
            (model.label.as_str(), model.family_id.as_str()),
            ("Test", fixture::FAMILY)
        );
        let progress = update.progress();
        assert_eq!(
            (progress.state, progress.phase),
            (UpdateState::Done, UpdatePhase::Finished)
        );
        assert_eq!(progress.bytes_done, progress.bytes_total);
        assert_eq!(progress.packages_done, 1);

        let engine = open(&vectors).unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        let info = engine.info().unwrap();
        assert_eq!((info.generation, info.set_books), (1, 3));
        assert_eq!(info.model_family, fixture::FAMILY);
        assert_eq!(engine.model_info().license[0].text, "A");

        let result = engine.search(&query(), &never()).unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 2));

        let bad_k = engine
            .search(
                &SearchRequest {
                    k: 0,
                    ..SearchRequest::new("x")
                },
                &never(),
            )
            .unwrap_err();
        assert!(matches!(&bad_k, Error::Invalid(m) if m.contains("k must be")));
        let none = engine
            .search(
                &SearchRequest {
                    books: Some(vec![]),
                    ..SearchRequest::new("x")
                },
                &never(),
            )
            .unwrap();
        assert!(none.hits.is_empty());
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            engine.search(&query(), &cancelled),
            Err(Error::Cancelled)
        ));

        let similar = engine
            .similar(&SimilarRequest::new(1, 0), &never())
            .unwrap();
        assert!(similar
            .hits
            .iter()
            .all(|h| (h.book_id, h.line_index) != (1, 0)));
        assert!(matches!(
            engine.similar(&SimilarRequest::new(9, 0), &never()),
            Err(Error::NotFound(_))
        ));

        let vectors_out = engine.embed(&["אור", "חושך"], true, &never()).unwrap();
        assert_eq!((vectors_out.len(), vectors_out[0].len()), (2, 64));
        assert!(matches!(
            engine.embed(&["אור"], false, &cancelled),
            Err(Error::Cancelled)
        ));
        // The hash stand-in has no tokenizer: the call reaches the backend and says so.
        let tokens = engine.query_tokens(&["ויאמר אלקים"]).unwrap_err();
        assert!(tokens.to_string().contains("cannot tokenize"), "{tokens}");

        // Up to date: nothing downloaded.
        let again = run(&check).unwrap();
        assert!(!again.updated);
        assert!(!again.model.unwrap().downloaded);

        // The host moves to v31, whose base the server publishes; the open engine moves to
        // it on reload.
        fixture.publish_base(31);
        let newer = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!((newer.from, newer.to), (Some(30), Some(31)));
        assert_eq!(newer.packages[0].from, None);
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
        let added = engine
            .search(&SearchRequest::new(fixture::ADDED.1), &never())
            .unwrap();
        assert_eq!((added.hits[0].book_id, added.hits[0].line_index), (2, 2));

        assert!(!engine.verify(&never()).unwrap().superseded);
        // A role-capped identity with no FP32 package keeps no PREVIOUS to fall back to.
        assert!(!engine.retire_previous(&never()).unwrap().retired);

        let compacted = engine
            .compact(
                &CompactPolicy {
                    force: Some(true),
                    ..Default::default()
                },
                &never(),
            )
            .unwrap();
        assert!(compacted.compacted && compacted.reloaded);
        assert_eq!(engine.info().unwrap().generation, compacted.generation);
        assert!(
            !engine
                .compact(&CompactPolicy::default(), &never())
                .unwrap()
                .compacted
        );
    }

    /// The host's library version has no vectors yet: nothing is installed, and the outcome
    /// says which version is unpublished.
    #[test]
    fn an_unpublished_version_is_reported() {
        let scratch = Scratch::new("unpublished");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let outcome = run(&request(&vectors, &fixture, 33)).unwrap();
        assert!(!outcome.updated);
        assert_eq!(outcome.unpublished_version, Some(33));
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }

    /// A grouped line's semantic score and window are the ones fusion took for the line: the
    /// same as the line's own when it is not grouped (none when fusion left its vector out,
    /// as RRF does with the lowest one), and the window of that same occurrence.
    #[test]
    fn grouped_lines_carry_the_scores_fusion_took() {
        let (_scratch, _fixture, _vectors, engine) = installed("grouped-scores");
        let query = fixture::LINES[1].1;
        let semantic = engine
            .hybrid_search(
                &HybridRequest {
                    // Few lines: every one fits in its group's listed siblings.
                    k: 10,
                    mode: HybridMode::Semantic,
                    ..HybridRequest::new(query)
                },
                &[],
                &never(),
            )
            .unwrap();
        assert!(semantic.hits.len() > 2, "{:?}", semantic.hits);
        // Every line the semantic side found is found by the words too, in one section per book.
        let hits: Vec<LexicalHit> = semantic
            .hits
            .iter()
            .map(|h| LexicalHit {
                book_id: h.book_id,
                line_index: h.line_index,
                score: 1.0,
                text: String::new(),
                section: h.book_id,
                line_hash: 0,
                facets: Vec::new(),
            })
            .collect();
        // A threshold between the semantic scores: RRF leaves the vectors under it out.
        let middle = semantic.hits[semantic.hits.len() / 2]
            .semantic_score
            .unwrap();
        let request = HybridRequest {
            k: 50,
            ranking: Some(RankingProfile {
                fusion_strategy: FusionStrategy::RRF { k: 60 },
                semantic_threshold: (middle + 1.0) / 2.0,
                ..RankingProfile::from_profile(SearchProfile::Balanced)
            }),
            ..HybridRequest::new(query)
        };
        let flat = engine.hybrid_search(&request, &hits, &never()).unwrap();
        let own: std::collections::HashMap<(u64, u64), (Option<f32>, Option<u8>)> = flat
            .hits
            .iter()
            .map(|h| ((h.book_id, h.line_index), (h.semantic_score, h.window)))
            .collect();
        assert!(
            own.values().any(|(s, _)| s.is_none()),
            "RRF leaves the vectors under the threshold out"
        );
        let grouped = engine
            .hybrid_search(
                &HybridRequest {
                    grouping: Some(HybridGrouping::SameSection),
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        let mut seen = 0;
        for hit in &grouped.hits {
            assert_eq!(
                own[&(hit.book_id, hit.line_index)],
                (hit.semantic_score, hit.window)
            );
            for line in &hit.merged {
                assert_eq!(
                    own[&(line.book_id, line.line_index)],
                    (line.semantic_score, line.window),
                    "{line:?}"
                );
                seen += 1;
            }
        }
        assert!(seen > 0, "{:?}", grouped.hits);
        assert!(
            grouped
                .hits
                .iter()
                .flat_map(|h| h.merged.iter())
                .any(|l| l.semantic_score.is_none()),
            "a grouped line fusion left the vector of: {:?}",
            grouped.hits
        );
    }

    /// The host's word-search hits and the set's hits, ranked as one list by the coordinator.
    #[test]
    fn hybrid_search_ranks_both_sides_as_one_list() {
        let (_scratch, _fixture, _vectors, engine) = installed("hybrid");
        let lexical = |book_id, line_index, score| LexicalHit {
            book_id,
            line_index,
            score,
            text: String::new(),
            section: 0,
            line_hash: 0,
            facets: Vec::new(),
        };
        // Line (1, 1) is the query's own text: both sides find it. The semantic side searches
        // books 1 and 2 only, so book 3's word hits are found by the words alone.
        let request = HybridRequest {
            k: 10,
            books: Some(vec![1, 2]),
            ..HybridRequest::new(fixture::LINES[1].1)
        };
        let (far, farther) = ((3, 11), (3, 12));
        let hits = [
            lexical(1, 1, 9.0),
            lexical(far.0, far.1, 8.0),
            lexical(farther.0, farther.1, 0.5),
        ];
        let result = engine.hybrid_search(&request, &hits, &never()).unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        assert_eq!(result.mode, HybridMode::Hybrid);
        let first = &result.hits[0];
        assert_eq!((first.book_id, first.line_index), (1, 1));
        assert_eq!(first.source, HitSource::Both);
        assert_eq!(first.lexical_score, Some(9.0));
        assert!(first.semantic_score.is_some() && first.window.is_some());
        let words_only = result
            .hits
            .iter()
            .find(|h| (h.book_id, h.line_index) == far)
            .expect("the lexical-only line is ranked");
        assert_eq!(words_only.source, HitSource::Lexical);
        assert_eq!(words_only.window, None);
        assert!(result.hits.iter().any(|h| h.source == HitSource::Semantic));
        assert!(result.hits.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(result.total as usize >= result.hits.len());

        // Paging: the second page continues the first.
        let page = |offset| {
            engine
                .hybrid_search(
                    &HybridRequest {
                        k: 2,
                        offset,
                        ..request.clone()
                    },
                    &hits,
                    &never(),
                )
                .unwrap()
                .hits
        };
        let (one, two) = (page(0), page(2));
        assert_eq!(one[..], result.hits[..2]);
        assert_eq!(two[..], result.hits[2..4]);

        // The host's word search beside the semantic side: the same list; its own error
        // comes back as is.
        let parallel = engine
            .hybrid_search_with(&request, || Ok::<_, String>(hits.to_vec()), &never())
            .unwrap()
            .unwrap();
        assert_eq!(parallel.hits, result.hits);
        assert_eq!((parallel.total, parallel.mode), (result.total, result.mode));
        let failed =
            engine.hybrid_search_with(&request, || Err::<Vec<LexicalHit>, _>("io"), &never());
        assert_eq!(failed.unwrap_err(), "io");
        // A panic in the host's word search comes back as the panic (the semantic side stopped,
        // the call does not hang), and the engine serves the next search.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.hybrid_search_with(
                &request,
                || -> std::result::Result<Vec<LexicalHit>, String> { panic!("word search") },
                &never(),
            )
        }));
        assert!(panicked.is_err());
        assert_eq!(
            engine
                .hybrid_search_with(&request, || Ok::<_, String>(hits.to_vec()), &never())
                .unwrap()
                .unwrap()
                .hits,
            result.hits
        );
        let lexical_only = engine
            .hybrid_search_with(
                &HybridRequest {
                    mode: HybridMode::Lexical,
                    ..request.clone()
                },
                || Ok::<_, String>(hits.to_vec()),
                &never(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(lexical_only.hits.len(), 3);

        // One side only.
        let lexical_only = engine
            .hybrid_search(
                &HybridRequest {
                    mode: HybridMode::Lexical,
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        assert_eq!(lexical_only.mode, HybridMode::Lexical);
        assert_eq!(lexical_only.hits.len(), 3);
        assert!(lexical_only
            .hits
            .iter()
            .all(|h| h.source == HitSource::Lexical));
        let semantic_only = engine
            .hybrid_search(
                &HybridRequest {
                    mode: HybridMode::Semantic,
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        assert!(semantic_only
            .hits
            .iter()
            .all(|h| h.source == HitSource::Semantic));

        // Books limit the semantic side; none at all leaves the lexical hits.
        let in_book_two = engine
            .hybrid_search(
                &HybridRequest {
                    mode: HybridMode::Semantic,
                    books: Some(vec![2]),
                    ..request.clone()
                },
                &[],
                &never(),
            )
            .unwrap();
        assert!(!in_book_two.hits.is_empty());
        assert!(in_book_two.hits.iter().all(|h| h.book_id == 2));
        let no_books = engine
            .hybrid_search(
                &HybridRequest {
                    books: Some(Vec::new()),
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        assert!(no_books.hits.iter().all(|h| h.source == HitSource::Lexical));

        // Grouping by section: lines of one section become one hit.
        let sectioned = [
            LexicalHit {
                section: 4,
                ..lexical(3, 7, 2.0)
            },
            LexicalHit {
                section: 4,
                ..lexical(3, 8, 1.0)
            },
        ];
        let grouped = engine
            .hybrid_search(
                &HybridRequest {
                    mode: HybridMode::Lexical,
                    grouping: Some(HybridGrouping::SameSection),
                    ..request.clone()
                },
                &sectioned,
                &never(),
            )
            .unwrap();
        assert_eq!(grouped.hits.len(), 1);
        assert_eq!(grouped.hits[0].merged_count, 2);
        assert_eq!(grouped.group_count, Some(1));
        // Lexical only: the grouped line carries no semantic score or window.
        assert_eq!(
            (
                grouped.hits[0].merged[0].semantic_score,
                grouped.hits[0].merged[0].window
            ),
            (None, None)
        );
        // The set names no sections, so its lines stay apart...
        let by_section = || {
            engine
                .hybrid_search(
                    &HybridRequest {
                        mode: HybridMode::Semantic,
                        grouping: Some(HybridGrouping::SameSection),
                        k: 50,
                        ..request.clone()
                    },
                    &[],
                    &never(),
                )
                .unwrap()
        };
        assert!(by_section().hits.iter().all(|h| h.merged_count == 1));
        // ...until the host's resolver does. Every grouped line the semantic side found then
        // carries its own best vector score and window.
        let one_section: std::sync::Arc<ResolverHook> = std::sync::Arc::new(|inner| {
            std::sync::Arc::new(OneSection(inner))
                as std::sync::Arc<dyn resolver::CandidateResolver>
        });
        engine.set_resolver(Some(one_section));
        let semantic_grouped = by_section();
        engine.set_resolver(None);
        let members: Vec<_> = semantic_grouped
            .hits
            .iter()
            .flat_map(|h| h.merged.iter())
            .collect();
        assert!(!members.is_empty(), "{:?}", semantic_grouped.hits);
        assert!(members
            .iter()
            .all(|m| m.semantic_score.is_some() && m.window.is_some()));

        // A ranking passed with the search: RRF.
        let rrf = engine
            .hybrid_search(
                &HybridRequest {
                    ranking: Some(RankingProfile {
                        fusion_strategy: FusionStrategy::RRF { k: 60 },
                        ..RankingProfile::from_profile(SearchProfile::Balanced)
                    }),
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        assert_eq!((rrf.hits[0].book_id, rrf.hits[0].line_index), (1, 1));

        // Refusals and cancellation.
        let bad_k = HybridRequest {
            k: 0,
            ..request.clone()
        };
        assert!(matches!(
            engine.hybrid_search(&bad_k, &hits, &never()),
            Err(Error::Invalid(m)) if m.contains("k must be")
        ));
        assert!(matches!(
            engine.hybrid_search(&request, &[lexical(1, 0, f32::NAN)], &never()),
            Err(Error::Invalid(m)) if m.contains("finite")
        ));
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            engine.hybrid_search(&request, &hits, &cancelled),
            Err(Error::Cancelled)
        ));

        // Votes: the semantic side searches with the query moved toward the lines marked
        // relevant (Otzaria's Rocchio), so a marked line rises.
        let filler = fixture::filler();
        let voted_request = HybridRequest {
            k: 100,
            mode: HybridMode::Semantic,
            books: Some(vec![2, 3]),
            ..HybridRequest::new(fixture::LINES[4].1)
        };
        let rank_of = |result: &HybridResult, line: (u64, u64)| {
            result
                .hits
                .iter()
                .position(|h| (h.book_id, h.line_index) == line)
        };
        let unvoted = engine.hybrid_search(&voted_request, &[], &never()).unwrap();
        let marked = (3, 150);
        let before = rank_of(&unvoted, marked);
        let voted = engine
            .hybrid_search(
                &HybridRequest {
                    votes: vec![
                        Vote {
                            text: filler[150].1.clone(),
                            relevant: true,
                        },
                        Vote {
                            text: fixture::LINES[3].1.into(),
                            relevant: false,
                        },
                    ],
                    ..voted_request.clone()
                },
                &[],
                &never(),
            )
            .unwrap();
        let after = rank_of(&voted, marked).expect("the marked line is found");
        assert!(
            before.is_none_or(|before| after < before),
            "{before:?} -> {after}"
        );
        // A lexical search ignores votes.
        let lexical_voted = engine
            .hybrid_search(
                &HybridRequest {
                    mode: HybridMode::Lexical,
                    votes: vec![Vote {
                        text: "x".into(),
                        relevant: true,
                    }],
                    ..request.clone()
                },
                &hits,
                &never(),
            )
            .unwrap();
        assert_eq!(lexical_voted.hits, lexical_only.hits);
        let q = [3.0, 4.0];
        assert_eq!(moved_query(&q, &[], &[]), None);
        assert_eq!(moved_query(&q, &[&q], &[]), Some(vec![0.6, 0.8]));

        // No set open: the lexical hits alone, with the reason.
        let fallback = Engine::hybrid_search_without_vectors(&request, &hits, &never()).unwrap();
        assert_eq!(fallback.mode, HybridMode::Lexical);
        assert!(!fallback.semantic_available && fallback.fallback_reason.is_some());
        assert_eq!(
            fallback
                .hits
                .iter()
                .map(|h| (h.book_id, h.line_index))
                .collect::<Vec<_>>(),
            [(1, 1), far, farther]
        );
    }

    #[test]
    fn searches_page_filter_and_find_similar_lines() {
        let (_scratch, _fixture, _vectors, engine) = installed("resolver");
        let search = |k, offset, books| {
            engine
                .search(
                    &SearchRequest {
                        query: "ויאמר אלקים יהי אור".into(),
                        k,
                        offset,
                        books,
                    },
                    &never(),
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
                .similar(
                    &SimilarRequest {
                        k: 3,
                        books,
                        ..SimilarRequest::new(1, 2)
                    },
                    &never(),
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
        let most = engine
            .similar(
                &SimilarRequest {
                    k: MAX_K,
                    ..SimilarRequest::new(1, 2)
                },
                &never(),
            )
            .unwrap();
        assert!(!most.hits.is_empty());
    }

    #[test]
    fn nearest_finds_each_point_s_lines() {
        let (_scratch, _fixture, _vectors, engine) = installed("nearest");
        let point = |text: &str| NearestPoint {
            text: Some(text.into()),
            ..Default::default()
        };
        let base = NearestRequest {
            points: vec![point(fixture::LINES[2].1), point(fixture::LINES[4].1)],
            top_k: 5,
            books: None,
            exclude: Vec::new(),
            min_score: None,
            pool: NearestPool::PerPoint,
            max_candidates: 100,
            rescore: false,
        };
        let per_point = engine.nearest(&base, &never()).unwrap();
        assert!(per_point.hits.is_empty());
        assert_eq!(per_point.per_point.len(), 2);
        let first = |hits: &[NearestHit]| (hits[0].book_id, hits[0].line_index);
        assert_eq!(first(&per_point.per_point[0]), (1, 2));
        assert_eq!(first(&per_point.per_point[1]), (2, 1));
        assert_eq!(per_point.vectors_library_version, fixture::LIBRARY_VERSION);

        // One pool, each line at its best point, every line scored for every point.
        let best = engine
            .nearest(
                &NearestRequest {
                    pool: NearestPool::Best,
                    rescore: true,
                    ..base.clone()
                },
                &never(),
            )
            .unwrap();
        assert!(best.per_point.is_empty());
        assert!(best.hits.windows(2).all(|w| w[0].score >= w[1].score));
        for hit in &best.hits {
            assert_eq!(hit.point_scores.len(), 2);
            let top = hit.point_scores[hit.point as usize];
            assert!((top - hit.score).abs() < 1e-4, "{hit:?}");
        }
        let lines: Vec<(u64, u64)> = best
            .hits
            .iter()
            .map(|h| (h.book_id, h.line_index))
            .collect();
        assert!(lines.contains(&(1, 2)) && lines.contains(&(2, 1)));

        // A vector point, the passage itself excluded, one book.
        let vector = engine
            .embed(&[fixture::LINES[2].1], false, &never())
            .unwrap()
            .remove(0);
        let scaled: Vec<f32> = vector.iter().map(|v| v * 3.0).collect();
        let only = engine
            .nearest(
                &NearestRequest {
                    points: vec![NearestPoint {
                        vector: Some(scaled),
                        ..Default::default()
                    }],
                    books: Some(vec![1]),
                    exclude: vec![LineSpan {
                        book_id: 1,
                        from_line: 2,
                        to_line: 2,
                    }],
                    ..base.clone()
                },
                &never(),
            )
            .unwrap();
        assert!(only.per_point[0]
            .iter()
            .all(|h| h.book_id == 1 && h.line_index != 2));

        let refused = |request: NearestRequest| engine.nearest(&request, &never()).unwrap_err();
        assert!(matches!(
            refused(NearestRequest {
                points: Vec::new(),
                ..base.clone()
            }),
            Error::Invalid(_)
        ));
        assert!(matches!(
            refused(NearestRequest {
                points: vec![NearestPoint::default(); 65],
                ..base.clone()
            }),
            Error::Invalid(_)
        ));
        assert!(matches!(
            refused(NearestRequest {
                points: vec![NearestPoint {
                    vector: Some(vec![1.0; 3]),
                    ..Default::default()
                }],
                ..base.clone()
            }),
            Error::Invalid(m) if m.contains("64-dimensional")
        ));
        assert!(matches!(
            refused(NearestRequest {
                books: Some(Vec::new()),
                ..base.clone()
            }),
            Error::Invalid(_)
        ));
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            engine.nearest(&base, &cancelled),
            Err(Error::Cancelled)
        ));
    }

    #[test]
    fn coverage_counts_the_lines_the_set_holds() {
        let (_scratch, fixture, vectors, engine) = installed("coverage");
        let lines = fixture::library(30).len() as u64;
        let coverage = Engine::coverage(&vectors, &never()).unwrap();
        assert_eq!(
            (coverage.live_keyed_lines, coverage.covered_lines),
            (lines, lines)
        );
        assert_eq!((coverage.books_live, coverage.books_covered), (3, 3));
        assert_eq!(coverage.vectors_library_version, 30);
        assert_eq!(coverage.ratio, 1.0);
        let books = Engine::covered_books(&vectors, &never()).unwrap();
        assert_eq!(books.book_ids, vec![1, 2, 3]);
        assert_eq!(books.generation, 1);
        let stamp = Engine::covered_books_stamp(&vectors).unwrap().unwrap();

        // v31 adds a line: until its vectors come, the coverage is v30's; after, all again.
        fixture.publish_base(31);
        run(&request(&vectors, &fixture, 31)).unwrap();
        assert!(engine.reload().unwrap().reloaded);
        let after = Engine::coverage(&vectors, &never()).unwrap();
        assert_eq!(after.live_keyed_lines, lines + 1);
        assert_eq!(after.covered_lines, lines + 1);
        let moved = Engine::covered_books(&vectors, &never()).unwrap();
        assert_ne!(moved.set_key, books.set_key);
        assert_ne!(
            Engine::covered_books_stamp(&vectors).unwrap().unwrap(),
            stamp
        );

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            Engine::coverage(&vectors, &cancelled),
            Err(Error::Cancelled)
        ));
        let empty = vectors.with_file_name("none");
        assert!(Engine::covered_books_stamp(&empty).unwrap().is_none());
        assert!(matches!(
            Engine::coverage(&empty, &never()),
            Err(Error::NotFound(_))
        ));
    }

    #[test]
    fn highlights_point_at_the_clause_nearest_the_query() {
        let (_scratch, _fixture, _vectors, engine) = installed("highlights");
        let line = "אמר רבי יוחנן הלכה כרבי מאיר׃ ואמר רבי אלעזר בן עזריה בשמו \
                    (כדאיתא בברכות דף ב) ועוד אמרו חכמים זכרונם לברכה – שכל המקיים";
        let clause = "ועוד אמרו חכמים זכרונם לברכה – שכל המקיים";
        let query = "ועוד אמרו חכמים זכרונם לברכה";
        let texts = vec![line.to_string(), fixture::LINES[0].1.to_string()];
        let found = engine
            .highlights(&HighlightRequest::new(query, texts), &never())
            .unwrap();
        let span = found[0].expect("a clear clause");
        let units: Vec<u16> = line.encode_utf16().collect();
        assert_eq!(
            String::from_utf16(&units[span.start..span.end]).unwrap(),
            clause
        );
        assert_eq!(span.score, None, "its five query words chose it");
        assert_eq!(found[1], None, "a short line");
    }

    #[test]
    fn a_bad_digest_or_a_cancel_installs_nothing() {
        let scratch = Scratch::new("refusals");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let request = request(&vectors, &fixture, 30);

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let error = check_for_updates(&request, &snapshot(), &cancelled).unwrap_err();
        assert!(matches!(error, Error::Cancelled), "{error}");

        // The served index is not the one its manifest lists.
        let manifest = fixture::read_manifest(&fixture.out, 30);
        let name = &manifest.files[0].file;
        fixture
            .github
            .corrupt_asset(&fixture::release_tag(30), name, b"not the index".to_vec());
        let error = run(&request).unwrap_err();
        assert!(
            matches!(&error, Error::Update(m) if m.contains("SHA-256")),
            "{error}"
        );
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }

    /// A release of the earlier format, or one whose key files are not up yet.
    #[test]
    fn a_release_without_its_key_file_is_not_offered() {
        let scratch = Scratch::new("no-keys");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        fixture
            .github
            .edit_release(&fixture::release_tag(30), |release| {
                release["assets"]
                    .as_array_mut()
                    .unwrap()
                    .retain(|a| a["name"] != line_keys::FILE_NAME);
            });
        let outcome = run(&request(&vectors, &fixture, 30)).unwrap();
        assert_eq!(outcome.unpublished_version, Some(30));
        assert!(!outcome.updated);
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }

    /// Without the key file of its library version the engine refuses what needs one, and
    /// says so, rather than answering with nothing.
    #[test]
    fn no_key_file_is_refused_clearly() {
        let (_scratch, _fixture, vectors, engine) = installed("lost-keys");
        drop(engine);
        std::fs::remove_file(vectors.join("keys/v30.olk")).unwrap();
        let error = open(&vectors).err().unwrap();
        let file = Path::new("keys").join("v30.olk");
        assert!(
            error.to_string().contains(&*file.to_string_lossy()),
            "{error}"
        );
    }

    /// A set this build does not open (damaged, or of a line recipe it no longer writes) is not
    /// up to date: the check installs the base again
    /// (`_needsRepair`), even at the version it stands at.
    #[test]
    fn a_set_this_build_does_not_open_is_replaced_by_its_base() {
        for case in ["damaged", "line-recipe", "no-index", "short-index"] {
            let (_scratch, fixture, vectors, engine) = installed(&format!("repair-{case}"));
            drop(engine);
            match case {
                "damaged" => std::fs::write(vectors.join("CURRENT"), b"not a pointer").unwrap(),
                "line-recipe" => {
                    let pointer_path = vectors.join("CURRENT");
                    let mut pointer: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(&pointer_path).unwrap()).unwrap();
                    let set_path = vectors.join(pointer["set"].as_str().unwrap());
                    let mut set: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(&set_path).unwrap()).unwrap();
                    set["identity"]["text"]["line_text_version"] = 3.into();
                    let identity: otzaria_semantic_search::semantic::versioning::IndexVersion =
                        serde_json::from_value(set["identity"].clone()).unwrap();
                    set["identity_digest"] = identity.identity_digest_hex().into();
                    let bytes = serde_json::to_vec(&set).unwrap();
                    pointer["set_sha256"] = github::sha256_hex(&bytes).into();
                    std::fs::write(&set_path, bytes).unwrap();
                    std::fs::write(&pointer_path, serde_json::to_vec(&pointer).unwrap()).unwrap();
                }
                _ => {
                    let index = std::fs::read_dir(vectors.join("segments"))
                        .unwrap()
                        .map(|entry| entry.unwrap().path())
                        .find(|path| path.to_string_lossy().ends_with(".ivf.faiss"))
                        .unwrap();
                    if case == "no-index" {
                        std::fs::remove_file(index).unwrap();
                    } else {
                        let bytes = std::fs::read(&index).unwrap();
                        std::fs::write(&index, &bytes[..bytes.len() / 2]).unwrap();
                    }
                }
            }
            assert!(open(&vectors).is_err(), "{case}");
            let outcome = run(&request(&vectors, &fixture, 30)).unwrap();
            let tags: Vec<(&str, Option<u32>)> = outcome
                .packages
                .iter()
                .map(|p| (p.release_tag.as_str(), p.from))
                .collect();
            assert_eq!(tags, [(fixture::release_tag(30).as_str(), None)], "{case}");
            let engine = open(&vectors).unwrap();
            let result = engine.search(&query(), &never()).unwrap();
            assert_eq!(
                (result.hits[0].book_id, result.hits[0].line_index),
                (1, 2),
                "{case}"
            );
            assert!(!run(&request(&vectors, &fixture, 30)).unwrap().updated);
        }
    }

    /// The files a check fetched since `fixture`'s log was cleared, manifests left out.
    fn fetched(fixture: &fixture::Fixture) -> Vec<String> {
        fixture
            .github
            .log()
            .into_iter()
            .filter(|l| l.contains("/releases/download/") && !l.ends_with(".manifest.json"))
            .collect()
    }

    /// A set whose key extras are gone or damaged is not up to date: that one file is fetched
    /// again from its version's base, and a delta then applies to it. With no release to fetch
    /// it from, the check says so.
    #[test]
    fn lost_key_extras_are_fetched_again() {
        for case in ["missing", "damaged"] {
            let (_scratch, fixture, vectors, engine) = installed(&format!("extras-{case}"));
            drop(engine);
            let extras = vectors.join("keys/v30.oka");
            let whole = std::fs::read(&extras).unwrap();
            let lose = || match case {
                "missing" => std::fs::remove_file(&extras).unwrap(),
                _ => std::fs::write(&extras, &whole[..whole.len() - 1]).unwrap(),
            };

            lose();
            let plan = run(&UpdateRequest {
                check_only: true,
                ..request(&vectors, &fixture, 30)
            })
            .unwrap()
            .plan
            .unwrap();
            assert!(plan.releases.is_empty(), "{case}");
            assert_eq!(plan.bytes, whole.len() as u64, "{case}");
            fixture.github.clear_log();
            let outcome = run(&request(&vectors, &fixture, 30)).unwrap();
            assert!(outcome.updated && outcome.packages.is_empty(), "{case}");
            assert_eq!((outcome.from, outcome.to), (Some(30), Some(30)), "{case}");
            assert_eq!(outcome.downloaded_bytes, whole.len() as u64, "{case}");
            let files = fetched(&fixture);
            assert!(
                files.len() == 1 && files[0].ends_with(line_keys::extras::FILE_NAME),
                "{case}: {files:?}"
            );
            assert_eq!(std::fs::read(&extras).unwrap(), whole, "{case}");
            assert_eq!(
                std::fs::read_dir(vectors.join("incoming")).unwrap().count(),
                0
            );

            lose();
            fixture.publish_base(31);
            fixture.publish_delta(30, 31);
            let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
            assert_eq!(outcome.packages.len(), 1, "{case}");
            assert_eq!(outcome.packages[0].release_tag, fixture::delta_tag(31));
            let engine = open(&vectors).unwrap();
            assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2, "{case}");
            drop(engine);

            std::fs::remove_file(vectors.join("keys/v31.oka")).unwrap();
            fixture.github.unpublish(&fixture::release_tag(31));
            let error = run(&request(&vectors, &fixture, 31)).unwrap_err();
            assert!(
                matches!(&error, Error::Update(m) if m.contains("key extras of library 31")),
                "{case}: {error:?}"
            );
        }
    }

    /// `verify` reads the files that tie the vectors to the lines too; what it finds damaged, the
    /// next open or update check replaces.
    #[test]
    fn a_damaged_line_file_is_found_and_replaced() {
        let (_scratch, fixture, vectors, engine) = installed("damaged-lines");
        let directory = vectors.join("gen-000001/keys.okd");
        assert!(directory.exists());
        for file in [
            directory.clone(),
            vectors.join("keys/v30.oka"),
            vectors.join("keys/v30.olk"),
        ] {
            engine.verify(&never()).unwrap();
            let mut bytes = std::fs::read(&file).unwrap();
            let at = bytes.len() - 5;
            bytes[at] ^= 1;
            // A new file under the name: the engine has the old one mapped.
            let damaged = file.with_extension("damaged");
            std::fs::write(&damaged, bytes).unwrap();
            std::fs::rename(&damaged, &file).unwrap();
            assert!(engine.verify(&never()).is_err(), "{}", file.display());
            assert!(!file.exists(), "{}", file.display());
            if file != directory {
                fixture.github.clear_log();
                let outcome = run(&request(&vectors, &fixture, 30)).unwrap();
                assert!(outcome.updated && outcome.packages.is_empty());
                let name = match file.extension().unwrap().to_str() {
                    Some("oka") => line_keys::extras::FILE_NAME,
                    _ => line_keys::FILE_NAME,
                };
                let files = fetched(&fixture);
                assert!(
                    files.len() == 1 && files[0].ends_with(name),
                    "{}: {files:?}",
                    file.display()
                );
                assert!(file.exists(), "{}", file.display());
                assert!(!run(&request(&vectors, &fixture, 30)).unwrap().updated);
            }
        }
        let engine = open(&vectors).unwrap();
        engine.verify(&never()).unwrap();
    }

    /// Key extras fetched again under an open engine: the check says the set changed, and a
    /// reload, the generation the same, finds the short lines again.
    #[test]
    fn a_reload_takes_up_key_extras_fetched_again() {
        let scratch = Scratch::new("extras-reload");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        fixture.publish_base_with_a_short_line(30);
        run(&request(&vectors, &fixture, 30)).unwrap();
        let finds = |engine: &Engine| {
            hits(engine, fixture::LINES[2].1)
                .iter()
                .any(|hit| (hit.0, hit.1) == fixture::SHORT_LINE)
        };
        assert!(finds(&open(&vectors).unwrap()));

        std::fs::remove_file(vectors.join("keys/v30.oka")).unwrap();
        let engine = open(&vectors).unwrap();
        assert!(!finds(&engine));
        assert!(!engine.reload().unwrap().reloaded);
        let generation = engine.generation();
        let outcome = run(&request(&vectors, &fixture, 30)).unwrap();
        assert!(outcome.updated && outcome.packages.is_empty());
        let reload = engine.reload().unwrap();
        assert!(reload.reloaded);
        assert_eq!(reload.generation, generation);
        assert!(finds(&engine));
        assert!(!engine.reload().unwrap().reloaded);
    }

    /// A damaged key file whose header reads is found before a delta is applied to it: that
    /// file and the delta are fetched, not the base.
    #[test]
    fn a_delta_over_a_damaged_key_file_fetches_that_file_only() {
        let (_scratch, fixture, vectors, engine) = installed("keys-delta");
        drop(engine);
        let keys = vectors.join("keys/v30.olk");
        let mut bytes = std::fs::read(&keys).unwrap();
        let at = bytes.len() - 5;
        bytes[at] ^= 1;
        std::fs::write(&keys, bytes).unwrap();
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        fixture.github.clear_log();
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(outcome.packages.len(), 1);
        assert_eq!(outcome.packages[0].release_tag, fixture::delta_tag(31));
        let of_v30: Vec<String> = fetched(&fixture)
            .into_iter()
            .filter(|l| l.contains(&format!("/{}/", fixture::release_tag(30))))
            .collect();
        assert!(
            of_v30.len() == 1 && of_v30[0].ends_with(line_keys::FILE_NAME),
            "{of_v30:?}"
        );
        let engine = open(&vectors).unwrap();
        assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2);
    }

    /// A file of the set this device cannot read (here a link to itself) is the disk's error:
    /// nothing is downloaded, and the set is as it was once the file reads again.
    #[cfg(unix)]
    #[test]
    fn a_set_the_device_cannot_read_is_not_downloaded_again() {
        let (_scratch, fixture, vectors, engine) = installed("unreadable");
        drop(engine);
        let index = std::fs::read_dir(vectors.join("segments"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.to_string_lossy().ends_with(".ivf.faiss"))
            .unwrap();
        for file in [
            index,
            vectors.join("keys/v30.olk"),
            vectors.join("keys/v30.oka"),
        ] {
            let aside = vectors.join("aside");
            std::fs::rename(&file, &aside).unwrap();
            std::os::unix::fs::symlink(&file, &file).unwrap();
            fixture.github.clear_log();
            let error = run(&request(&vectors, &fixture, 30)).unwrap_err();
            assert!(
                matches!(error, Error::Io(_)),
                "{}: {error:?}",
                file.display()
            );
            assert!(fetched(&fixture).is_empty(), "{}", file.display());
            std::fs::remove_file(&file).unwrap();
            std::fs::rename(&aside, &file).unwrap();
            assert!(!run(&request(&vectors, &fixture, 30)).unwrap().updated);
        }
    }

    /// A base installed over a set that did not open, which does not open either: the check
    /// says so, and later ones do not download that base again. A newer one is tried.
    #[cfg(feature = "test-support")]
    #[test]
    fn a_base_that_does_not_open_is_downloaded_once() {
        let (_scratch, fixture, vectors, engine) = installed("unopened");
        drop(engine);
        let failed = |version| {
            fixture.github.clear_log();
            update::set_no_set_opens_for_tests(true);
            let error = run(&request(&vectors, &fixture, version)).unwrap_err();
            update::set_no_set_opens_for_tests(false);
            assert!(
                matches!(&error, Error::Update(m) if m.contains("does not open")),
                "{error:?}"
            );
            !fetched(&fixture).is_empty()
        };
        assert!(failed(30));
        assert!(!failed(30));
        assert!(!failed(30));
        fixture.publish_base(31);
        assert!(failed(31));
        assert!(!failed(31));

        // It opens after all: nothing to do, and the next damage is repaired.
        assert!(!run(&request(&vectors, &fixture, 31)).unwrap().updated);
        assert!(!vectors.join("base-unopened.json").exists());
        assert!(failed(31));
    }

    /// Searches go on while a reload waits for one under way to end.
    #[test]
    fn a_waiting_reload_does_not_hold_up_a_search_s_start() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (_scratch, fixture, vectors, engine) = installed("reload-waits");
        fixture.publish_base(31);
        run(&request(&vectors, &fixture, 31)).unwrap();
        let asked = Asked::default();
        let host = host_hook(false, &asked);
        let started = std::sync::Arc::new(AtomicUsize::new(0));
        let count = started.clone();
        // Called when a search has the engine's resolver.
        let hook = move |inner: std::sync::Arc<dyn resolver::CandidateResolver>| {
            count.fetch_add(1, Ordering::SeqCst);
            host(inner)
        };
        engine.set_resolver(Some(std::sync::Arc::new(hook)));
        let pause = || std::thread::sleep(std::time::Duration::from_millis(300));
        let request = SearchRequest {
            books: Some(vec![1]),
            ..query()
        };
        std::thread::scope(|scope| {
            // The first search stops in the host's resolver, the vectors in use.
            let held = asked.lock().unwrap();
            let first = scope.spawn(|| engine.search(&request, &never()).map(drop));
            pause();
            let reload = scope.spawn(|| engine.reload());
            pause();
            let second = scope.spawn(|| engine.search(&request, &never()).map(drop));
            let mut both = false;
            for _ in 0..20 {
                both = both || started.load(Ordering::SeqCst) == 2;
                if !both {
                    pause();
                }
            }
            drop(held);
            first.join().unwrap().unwrap();
            second.join().unwrap().unwrap();
            assert!(reload.join().unwrap().unwrap().reloaded);
            assert!(both, "the second search waited for the reload");
        });
    }

    /// A reload that comes between a search taking its resolver and scanning: the hits, their
    /// lines and the generation reported are the new one's, whether or not the host's resolver
    /// passes on what the engine tells it.
    #[test]
    fn a_search_a_reload_overtakes_is_of_one_generation() {
        let (_scratch, fixture, vectors, engine) = installed("overtaken");
        fixture.publish_base(31);
        run(&request(&vectors, &fixture, 31)).unwrap();
        let engine = std::sync::Arc::new(engine);
        let host = host_hook(false, &Asked::default());
        let reloading = std::sync::Arc::downgrade(&engine);
        let first = std::sync::atomic::AtomicBool::new(true);
        // Made when the search has its resolver and has not yet scanned.
        let hook = move |inner: std::sync::Arc<dyn resolver::CandidateResolver>| {
            if first.swap(false, std::sync::atomic::Ordering::Relaxed) {
                let engine = reloading.upgrade().unwrap();
                assert!(engine.reload().unwrap().reloaded);
            }
            host(inner)
        };
        engine.set_resolver(Some(std::sync::Arc::new(hook)));
        let found = engine
            .search(&SearchRequest::new(fixture::ADDED.1), &never())
            .unwrap();
        assert!(found.semantic_available, "{:?}", found.fallback_reason);
        assert_eq!((found.hits[0].book_id, found.hits[0].line_index), (2, 2));
        assert_eq!(found.generation, engine.generation());
    }

    /// A check-only update plans without downloading: the releases it would install, the
    /// bytes, the model's share; nothing installed. Up to date, it plans nothing.
    #[test]
    fn a_check_only_update_plans_and_downloads_nothing() {
        let (scratch, fixture, vectors, _engine) = installed("check-only");
        let only = |vectors: &Path, version| UpdateRequest {
            check_only: true,
            ..request(vectors, &fixture, version)
        };
        let downloads = |log: Vec<String>| -> Vec<String> {
            log.into_iter()
                .filter(|l| {
                    (l.contains("/releases/download/") && !l.ends_with(".manifest.json"))
                        || l.contains("/model-test/")
                })
                .collect()
        };
        let current = run(&only(&vectors, fixture::LIBRARY_VERSION)).unwrap();
        assert!(!current.updated);
        assert!(current.plan.is_none(), "{:?}", current.plan);

        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        fixture.github.clear_log();
        let outcome = run(&only(&vectors, 31)).unwrap();
        assert!(!outcome.updated);
        assert_eq!((outcome.from, outcome.to), (Some(30), Some(30)));
        let plan = outcome.plan.unwrap();
        assert_eq!(plan.releases.len(), 1);
        assert_eq!(plan.releases[0].release_tag, fixture.delta_tag(31));
        assert_eq!((plan.releases[0].from, plan.releases[0].to), (Some(30), 31));
        assert_eq!(plan.model_bytes, 0);
        assert_eq!(plan.bytes, plan.releases[0].bytes);
        assert!(plan.bytes > 0);
        assert_eq!(plan.model_label, "Test");
        assert_eq!(downloads(fixture.github.log()), Vec::<String>::new());
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            30
        );

        let fresh = scratch.0.join("fresh");
        fixture.github.clear_log();
        let plan = run(&only(&fresh, 31)).unwrap().plan.unwrap();
        assert_eq!(plan.releases.len(), 1);
        assert_eq!(plan.releases[0].release_tag, fixture.release_tag(31));
        assert_eq!(plan.releases[0].from, None);
        assert!(plan.model_bytes > 0);
        assert_eq!(plan.bytes, plan.model_bytes + plan.releases[0].bytes);
        assert_eq!(downloads(fixture.github.log()), Vec::<String>::new());
        assert!(Engine::vectors_info(&fresh).unwrap().is_none());
        // A check-only run on a folder that is not there writes nothing: not even the folder.
        assert!(
            !fresh.exists(),
            "a check-only run created {}",
            fresh.display()
        );

        // The update the plan described installs what it named.
        let done = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(done.packages.len(), 1);
        assert_eq!(done.packages[0].release_tag, fixture.delta_tag(31));
        assert!(done.plan.is_none());
    }

    /// A delta that cannot install because another install holds the set (`vectorsBusy`) is
    /// not broken: the check fails, to be tried again, and does not download the base.
    #[test]
    fn a_busy_set_does_not_send_a_delta_to_the_base() {
        let (_scratch, fixture, vectors, engine) = installed("busy");
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(vectors.join(".lock"))
            .unwrap();
        lock.try_lock().unwrap();
        fixture.github.clear_log();
        let error = run(&request(&vectors, &fixture, 31)).unwrap_err();
        assert!(error.to_string().contains("another install"), "{error}");
        let base = format!("/releases/download/{}/", fixture::release_tag(31));
        let fetched: Vec<String> = fixture
            .github
            .log()
            .into_iter()
            .filter(|l| l.contains(&base) && !l.ends_with(".manifest.json"))
            .collect();
        assert!(fetched.is_empty(), "{fetched:?}");
        lock.unlock().unwrap();
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(outcome.packages[0].release_tag, fixture::delta_tag(31));
        assert!(engine.reload().unwrap().reloaded);
    }

    /// The base's download URLs `fixture` served since its log was cleared, its manifest
    /// (read to locate the release) left out.
    #[cfg(any(unix, feature = "test-support"))]
    fn base_downloads(fixture: &fixture::Fixture, version: u32) -> Vec<String> {
        let base = format!("/releases/download/{}/", fixture::release_tag(version));
        fixture
            .github
            .log()
            .into_iter()
            .filter(|l| l.contains(&base) && !l.ends_with(".manifest.json"))
            .collect()
    }

    /// `_ensureDiskSpace`: a plan that does not fit is refused before anything is fetched,
    /// a fresh install's as a delta's, and a delta refused so gives no base.
    #[cfg(feature = "test-support")]
    #[test]
    fn a_plan_that_does_not_fit_downloads_nothing() {
        let scratch = Scratch::new("no-space");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        update::set_free_space_for_tests(Some(1));
        let error = run(&request(&vectors, &fixture, 30)).unwrap_err();
        update::set_free_space_for_tests(None);
        assert!(
            error.to_string().contains("Not enough free space"),
            "{error}"
        );
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
        let log = fixture.github.log();
        assert!(!log.iter().any(|l| l.contains("/model-test/")), "{log:?}");
        assert!(base_downloads(&fixture, 30).is_empty());

        run(&request(&vectors, &fixture, 30)).unwrap();
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        fixture.github.clear_log();
        update::set_free_space_for_tests(Some(1));
        let error = run(&request(&vectors, &fixture, 31)).unwrap_err();
        update::set_free_space_for_tests(None);
        assert!(
            error.to_string().contains("Not enough free space"),
            "{error}"
        );
        assert!(base_downloads(&fixture, 31).is_empty());
        let delta = format!("/releases/download/{}/", fixture::delta_tag(31));
        assert!(!fixture
            .github
            .log()
            .iter()
            .any(|l| l.contains(&delta) && !l.ends_with(".manifest.json")));
        assert_eq!(
            Engine::vectors_info(&vectors)
                .unwrap()
                .unwrap()
                .library_version,
            30
        );
    }

    /// A delta that a file of this device stops (here the key directory refuses its write) is
    /// not broken: the check fails, and the base is not downloaded (`FileSystemException`).
    #[cfg(unix)]
    #[test]
    fn a_local_write_failure_does_not_send_a_delta_to_the_base() {
        use std::os::unix::fs::PermissionsExt;
        let (_scratch, fixture, vectors, _engine) = installed("local-io");
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let keys = vectors.join("keys");
        std::fs::set_permissions(&keys, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::write(keys.join("probe"), b"").is_ok() {
            // Permissions do not bind this user (root): nothing to test.
            std::fs::set_permissions(&keys, std::fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }
        fixture.github.clear_log();
        let error = run(&request(&vectors, &fixture, 31)).unwrap_err();
        std::fs::set_permissions(&keys, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(matches!(error, Error::Io(_)), "{error}");
        assert!(base_downloads(&fixture, 31).is_empty());
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(outcome.packages[0].release_tag, fixture::delta_tag(31));
    }

    #[test]
    fn over_http_resuming_a_partial_download() {
        let scratch = Scratch::new("resume");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");

        // Half of the index arrived before the connection dropped.
        let manifest = fixture::read_manifest(&fixture.out, 30);
        let file = &manifest.files[0];
        let bytes = std::fs::read(fixture.out.join("release-v30").join(&file.file)).unwrap();
        let incoming = vectors.join("incoming");
        std::fs::create_dir_all(&incoming).unwrap();
        std::fs::write(
            incoming.join(format!("dl-{}.part", file.sha256)),
            &bytes[..bytes.len() / 2],
        )
        .unwrap();

        let progress = snapshot();
        let outcome = check_for_updates(
            &request(&vectors, &fixture, 30),
            &progress,
            &CancellationToken::new(),
        )
        .unwrap();
        assert_eq!(outcome.to, Some(fixture::LIBRARY_VERSION));
        let progress = progress.into_inner().unwrap();
        assert_eq!(progress.bytes_done, progress.bytes_total);
        assert_eq!(
            outcome.downloaded_bytes,
            progress.bytes_total - (bytes.len() / 2) as u64
        );
        let ranged = fixture
            .github
            .log()
            .iter()
            .filter(|l| l.ends_with(&file.file))
            .count();
        assert_eq!(ranged, 1);
        let engine = open(&vectors).unwrap();
        assert_eq!(engine.library_version().unwrap(), fixture::LIBRARY_VERSION);
        assert_eq!(std::fs::read_dir(&incoming).unwrap().count(), 0);
    }

    /// A part already whole (the check before its rename cut short) is taken without a range
    /// past its end; an overlong one is fetched again.
    #[test]
    fn over_http_a_whole_or_overlong_part() {
        for (name, extra) in [("whole", &b""[..]), ("overlong", &b"junk"[..])] {
            let scratch = Scratch::new(name);
            let fixture = fixture::write(&scratch.0.join("fixture"));
            let vectors = scratch.0.join("vectors");
            let manifest = fixture::read_manifest(&fixture.out, 30);
            let file = &manifest.files[0];
            let mut bytes =
                std::fs::read(fixture.out.join("release-v30").join(&file.file)).unwrap();
            bytes.extend_from_slice(extra);
            let incoming = vectors.join("incoming");
            std::fs::create_dir_all(&incoming).unwrap();
            std::fs::write(incoming.join(format!("dl-{}.part", file.sha256)), &bytes).unwrap();

            let outcome = check_for_updates(
                &request(&vectors, &fixture, 30),
                &snapshot(),
                &CancellationToken::new(),
            )
            .unwrap();
            assert_eq!(outcome.to, Some(fixture::LIBRARY_VERSION), "{name}");
            let fetched = fixture
                .github
                .log()
                .iter()
                .filter(|l| l.ends_with(&file.file))
                .count();
            assert_eq!(fetched, usize::from(!extra.is_empty()), "{name}");
        }
    }

    /// A base with its key file, then the delta to the next version with the key delta: the
    /// update writes each version's key file before the install, and searches resolve over
    /// it.
    #[test]
    fn key_files_ride_in_the_releases() {
        let (_scratch, fixture, vectors, engine) = installed("keys");
        let read = |p: PathBuf| std::fs::read(p).unwrap();
        assert_eq!(
            read(vectors.join("keys/v30.olk")),
            read(fixture.out.join("keys-v30.olk"))
        );
        let result = engine.search(&query(), &never()).unwrap();
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 2));

        // v31 adds a line: its base and the delta to it are published.
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let newer = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!((newer.from, newer.to), (Some(30), Some(31)));
        assert_eq!(newer.packages.len(), 1);
        assert_eq!(newer.packages[0].release_tag, fixture::delta_tag(31));
        assert_eq!(newer.packages[0].from, Some(30));
        assert_eq!(
            read(vectors.join("keys/v31.olk")),
            read(fixture.out.join("keys-v31.olk"))
        );
        assert_eq!(
            read(vectors.join("keys/v31.oka")),
            read(fixture.out.join("keys-v31.oka"))
        );
        assert!(vectors.join("keys/v30.olk").exists());
        assert!(engine.reload().unwrap().reloaded);
        assert_eq!(engine.info().unwrap().segments, 2);
        let added = engine
            .search(&SearchRequest::new(fixture::ADDED.1), &never())
            .unwrap();
        assert_eq!((added.hits[0].book_id, added.hits[0].line_index), (2, 2));
        let result = engine.search(&query(), &never()).unwrap();
        assert_eq!((result.hits[0].book_id, result.hits[0].line_index), (1, 2));

        // A compaction (a new generation of v31) keeps resolving through v31's key file.
        let compacted = engine
            .compact(
                &CompactPolicy {
                    force: Some(true),
                    ..Default::default()
                },
                &never(),
            )
            .unwrap();
        assert!(compacted.compacted && compacted.reloaded);
        let added = engine
            .search(&SearchRequest::new(fixture::ADDED.1), &never())
            .unwrap();
        assert_eq!((added.hits[0].book_id, added.hits[0].line_index), (2, 2));
    }

    /// A delta that does not install — its key delta not what GitHub vouches for, or
    /// vouched for and damaged inside — gives way to the base (`_isBrokenDelta`).
    #[test]
    fn a_broken_delta_falls_back_to_the_base() {
        for damage in ["digest", "inside"] {
            let (_scratch, fixture, vectors, engine) = installed(&format!("broken-{damage}"));
            fixture.publish_base(31);
            fixture.publish_delta(30, 31);
            let path = fixture.out.join("keys-v31.kdelta");
            let mut bytes = std::fs::read(&path).unwrap();
            let at = bytes.len() / 2;
            bytes[at] ^= 1;
            let tag = fixture::delta_tag(31);
            if damage == "inside" {
                let digest = format!("sha256:{}", github::sha256_hex(&bytes));
                fixture.github.edit_release(&tag, |release| {
                    for asset in release["assets"].as_array_mut().unwrap() {
                        if asset["name"] == line_keys::DELTA_FILE_NAME {
                            asset["digest"] = digest.clone().into();
                        }
                    }
                });
            }
            fixture
                .github
                .corrupt_asset(&tag, line_keys::DELTA_FILE_NAME, bytes);
            let progress = snapshot();
            let outcome = check_for_updates(
                &request(&vectors, &fixture, 31),
                &progress,
                &CancellationToken::new(),
            )
            .unwrap();
            assert_eq!(outcome.to, Some(31), "{damage}");
            let tags: Vec<(&str, Option<u32>)> = outcome
                .packages
                .iter()
                .map(|p| (p.release_tag.as_str(), p.from))
                .collect();
            assert_eq!(
                tags,
                [(fixture::release_tag(31).as_str(), None)],
                "{damage}"
            );
            let progress = progress.into_inner().unwrap();
            assert_eq!(progress.packages_done, progress.packages_total);
            assert!(engine.reload().unwrap().reloaded);
            assert_eq!(engine.info().unwrap().segments, 1);
            let added = engine
                .search(&SearchRequest::new(fixture::ADDED.1), &never())
                .unwrap();
            assert_eq!((added.hits[0].book_id, added.hits[0].line_index), (2, 2));
        }
    }

    /// The engine's maintenance stops at the caller's cancel, as the app's
    /// `compactVectors`, `verifyVectors` and `retirePreviousGeneration` do, and changes
    /// nothing.
    #[test]
    fn maintenance_stops_when_cancelled() {
        let (_scratch, _fixture, _vectors, engine) = installed("maintenance-cancel");
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let generation = engine.info().unwrap().generation;
        let forced = CompactPolicy {
            force: Some(true),
            ..Default::default()
        };
        for error in [
            engine.compact(&forced, &cancelled).err(),
            engine.verify(&cancelled).err(),
            engine.retire_previous(&cancelled).err(),
        ] {
            assert!(matches!(error, Some(Error::Cancelled)), "{error:?}");
        }
        assert_eq!(engine.info().unwrap().generation, generation);
    }

    /// Without the model its vectors need, opening says so in its own variant, for the host
    /// to offer the download.
    #[test]
    fn no_installed_model_is_model_missing() {
        let (_scratch, _fixture, vectors, engine) = installed("no-model");
        drop(engine);
        std::fs::remove_dir_all(vectors.join("models")).unwrap();
        let error = open(&vectors).err().unwrap();
        assert!(
            matches!(&error, Error::ModelMissing(m) if m.contains("need a model")),
            "{error}"
        );
    }

    /// `_removeForeignDownloads`: downloads abandoned in `incoming/` (another release's, a
    /// check cut short) are removed when a release installs.
    #[test]
    fn abandoned_downloads_go_when_a_release_installs() {
        let scratch = Scratch::new("abandoned");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let incoming = vectors.join("incoming");
        std::fs::create_dir_all(&incoming).unwrap();
        for name in [format!("dl-{}.part", "0".repeat(64)), "dl-x.ivf".into()] {
            std::fs::write(incoming.join(name), vec![0u8; 1 << 16]).unwrap();
        }
        run(&request(&vectors, &fixture, 30)).unwrap();
        assert_eq!(std::fs::read_dir(&incoming).unwrap().count(), 0);
    }

    /// Sends through `inner`, holding the first file download until `release`; records which
    /// thread sent what.
    struct Gate {
        inner: std::sync::Arc<dyn HttpClient>,
        held: Mutex<Option<bool>>,
        changed: std::sync::Condvar,
        senders: Mutex<Vec<std::thread::ThreadId>>,
    }

    impl Gate {
        fn wait_until(&self, state: Option<bool>) {
            let mut held = self.held.lock().unwrap();
            while *held != state {
                held = self.changed.wait(held).unwrap();
            }
        }

        fn release(&self) {
            *self.held.lock().unwrap() = Some(false);
            self.changed.notify_all();
        }
    }

    impl HttpClient for Gate {
        fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
            self.senders
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            if request.url.contains("/releases/download/")
                && !request.url.ends_with(".manifest.json")
            {
                let mut held = self.held.lock().unwrap();
                if held.is_none() {
                    *held = Some(true);
                    self.changed.notify_all();
                    while *held == Some(true) {
                        held = self.changed.wait(held).unwrap();
                    }
                }
            }
            self.inner.send(request)
        }
    }

    /// One check at a time on a set, as the app runs one job: a second waits for the first,
    /// sending nothing meanwhile, and then finds the set up to date.
    #[test]
    fn two_checks_of_one_set_run_one_after_the_other() {
        let scratch = Scratch::new("serial");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let gate = std::sync::Arc::new(Gate {
            inner: fixture.github.client(),
            held: Mutex::new(None),
            changed: Default::default(),
            senders: Mutex::default(),
        });
        let request = UpdateRequest {
            client: Some(gate.clone()),
            ..request(&vectors, &fixture, 30)
        };
        let first = std::thread::spawn({
            let request = request.clone();
            move || run(&request)
        });
        gate.wait_until(Some(true));
        let second = std::thread::spawn({
            let request = request.clone();
            move || run(&request)
        });
        std::thread::sleep(std::time::Duration::from_millis(300));
        let senders = gate.senders.lock().unwrap().clone();
        assert!(
            senders.iter().all(|t| *t == senders[0]),
            "the second check sent while the first ran"
        );
        gate.release();
        assert!(first.join().unwrap().unwrap().updated);
        assert!(!second.join().unwrap().unwrap().updated);
    }

    /// With the API's rate limit used up (everyone behind one address shares it), the first
    /// install and a delta come through github.com's pages, the library's tag found there too.
    #[test]
    fn a_used_up_rate_limit_is_passed_by_the_pages() {
        let scratch = Scratch::new("pages");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        fixture.github.set_api_limited(true);
        let first = run(&request(&vectors, &fixture, 30)).unwrap();
        assert_eq!(first.packages[0].release_tag, fixture::release_tag(30));
        assert!(!run(&request(&vectors, &fixture, 30)).unwrap().updated);

        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let newer = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(newer.packages.len(), 1);
        assert_eq!(newer.packages[0].release_tag, fixture::delta_tag(31));
        let engine = open(&vectors).unwrap();
        assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2);

        // The sizes are the API's, to the byte: what a check plans is the same through both.
        let plan = |name: &str| {
            let fresh = scratch.0.join(name);
            let only = UpdateRequest {
                check_only: true,
                ..request(&fresh, &fixture, 31)
            };
            run(&only).unwrap().plan.unwrap().bytes
        };
        let through_pages = plan("pages-plan");
        fixture.github.set_api_limited(false);
        assert_eq!(through_pages, plan("api-plan"));
    }

    /// The pages stand in for the API only with the SHA-256s: without them the rate limit is the
    /// answer, and a file that is not what they say is refused.
    #[test]
    fn a_page_without_the_right_digests_installs_nothing() {
        let scratch = Scratch::new("page-digests");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        fixture.github.set_api_limited(true);
        fixture
            .github
            .set_page_digests(github::PageDigests::Missing);
        let error = run(&request(&vectors, &fixture, 30)).unwrap_err();
        assert!(matches!(error, Error::RateLimited { .. }), "{error:?}");
        fixture.github.set_page_digests(github::PageDigests::Wrong);
        let error = run(&request(&vectors, &fixture, 30)).unwrap_err();
        assert!(
            matches!(&error, Error::Update(m) if m.contains("not the published artifact")),
            "{error:?}"
        );
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }

    /// Answers GitHub's API with its rate limit, everything else through `inner`.
    struct Throttled(std::sync::Arc<dyn HttpClient>);

    impl HttpClient for Throttled {
        fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
            if !request.url.starts_with("https://api.github.com/") {
                return self.0.send(request);
            }
            Ok(HttpResponse {
                status: 403,
                headers: vec![
                    ("X-RateLimit-Remaining".into(), "0".into()),
                    ("X-RateLimit-Reset".into(), "1900000000".into()),
                ],
                body: Box::new(std::io::empty()),
            })
        }
    }

    /// GitHub's rate limit, with no pages to pass it by, reaches the host with when it lifts, for
    /// "in N minutes".
    #[test]
    fn a_rate_limit_says_when_it_lifts() {
        let scratch = Scratch::new("rate-limit");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let mut request = UpdateRequest {
            client: Some(std::sync::Arc::new(Throttled(fixture.github.client()))),
            ..request(&vectors, &fixture, 30)
        };
        request.releases.web_base = None;
        let error = run(&request).unwrap_err();
        let reset = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_900_000_000);
        assert!(
            matches!(&error, Error::RateLimited { reset_at, .. } if *reset_at == Some(reset)),
            "{error:?}"
        );
        let now = reset - std::time::Duration::from_secs(90);
        assert_eq!(error.minutes_until_reset(now), Some(2));
    }

    /// `_deltaChainFailedFor`: once a chain gave way to its base, later checks take the base
    /// straight away, even when that base failed too.
    #[test]
    fn a_chain_that_failed_is_not_tried_again() {
        let (_scratch, fixture, vectors, _engine) = installed("failed-chain");
        fixture.publish_base(31);
        let base_keys = std::fs::read(fixture.out.join("keys-v31.olk")).unwrap();
        fixture.publish_delta(30, 31);
        let delta_tag = fixture::delta_tag(31);
        let kdelta = std::fs::read(fixture.out.join("keys-v31.kdelta")).unwrap();
        let mut damaged = kdelta.clone();
        damaged[0] ^= 1;
        fixture
            .github
            .corrupt_asset(&delta_tag, line_keys::DELTA_FILE_NAME, damaged);
        let base_tag = fixture::release_tag(31);
        fixture.github.corrupt_asset(
            &base_tag,
            line_keys::FILE_NAME,
            b"not the key file".to_vec(),
        );
        let error = run(&request(&vectors, &fixture, 31)).unwrap_err();
        assert!(
            matches!(&error, Error::Update(m) if m.contains("SHA-256")),
            "{error}"
        );

        fixture
            .github
            .corrupt_asset(&base_tag, line_keys::FILE_NAME, base_keys);
        fixture.github.clear_log();
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(outcome.packages[0].release_tag, base_tag);
        let delta = format!("/releases/download/{delta_tag}/");
        let fetched: Vec<String> = fixture
            .github
            .log()
            .into_iter()
            .filter(|l| l.contains(&delta))
            .collect();
        assert!(fetched.is_empty(), "{fetched:?}");
    }

    /// `_scheduleBusyRetry`: a set another install holds is no failure; the check runs again
    /// after the delay and installs once the set is free.
    #[test]
    fn a_busy_set_is_checked_again_later() {
        let (_scratch, fixture, vectors, _engine) = installed("busy-retry");
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(vectors.join(".lock"))
            .unwrap();
        lock.try_lock().unwrap();
        fixture.github.clear_log();
        let update = Engine::check_for_updates(UpdateRequest {
            busy_retry_delay: Some(std::time::Duration::from_millis(200)),
            ..request(&vectors, &fixture, 31)
        });
        // the held set sends the check round again: its second read of the catalogue
        let catalogue_reads = || {
            let log = fixture.github.log();
            log.iter().filter(|l| l.contains("catalog.test/")).count()
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while catalogue_reads() < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "the check was never run again"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(update.progress().state, UpdateState::Running);
        lock.unlock().unwrap();
        let outcome = update.wait().unwrap();
        assert_eq!(outcome.packages[0].release_tag, fixture::delta_tag(31));
    }

    /// Each list's codes over a set's indexes, by key.
    fn lists(vectors: &Path) -> Vec<std::collections::BTreeSet<i64>> {
        let set = KeyedSet::open(vectors).unwrap();
        (0..set.layout(0).nlist())
            .map(|list| {
                (0..set.segment_ids().count())
                    .flat_map(|seg| set.layout(seg).ids(list).iter().collect::<Vec<i64>>())
                    .collect()
            })
            .collect()
    }

    /// Whether every index of the set at `vectors` is on the quantizer at `quantizer`.
    fn on_quantizer(vectors: &Path, quantizer: &Path) -> bool {
        let set = KeyedSet::open(vectors).unwrap();
        let q = IvfLayout::open(quantizer).unwrap();
        (0..set.segment_ids().count()).all(|seg| set.layout(seg).same_quantizer(&q))
    }

    fn hits(engine: &Engine, text: &str) -> Vec<(u64, u64, f32)> {
        let request = SearchRequest {
            k: 10,
            ..SearchRequest::new(text)
        };
        let result = engine.search(&request, &never()).unwrap();
        result
            .hits
            .iter()
            .map(|h| (h.book_id, h.line_index, h.score))
            .collect()
    }

    /// The assets of `tag` a device downloads, by name: all but the manifest.
    fn asset_bytes(fixture: &fixture::Fixture, tag: &str) -> u64 {
        let releases: serde_json::Value =
            serde_json::from_str(&fixture.github.releases_json()).unwrap();
        releases
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["tag_name"] == tag)
            .unwrap()["assets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| !a["name"].as_str().unwrap().ends_with(".manifest.json"))
            .map(|a| a["size"].as_u64().unwrap())
            .sum()
    }

    /// A delta that carries a retrain: installed with it in one step, its files counted in the
    /// plan, leaving the set as a fresh install of the base built on the retrain's quantizer
    /// holds it; the next delta, built on that quantizer, applies.
    #[test]
    fn a_delta_s_retrain_leaves_the_set_as_its_base_on_the_new_quantizer() {
        let (scratch, fixture, vectors, engine) = installed("retrain");
        let quantizer = fixture.retrain_quantizer(30, 31);
        fixture.publish_base_on(31, &quantizer);
        let retrain = fixture.publish_delta_with_retrain(30, 31, &quantizer, |_| {});
        let progress = snapshot();
        let outcome =
            check_for_updates(&request(&vectors, &fixture, 31), &progress, &never()).unwrap();
        let tag = fixture::delta_tag(31);
        assert_eq!(outcome.packages.len(), 1);
        let package = &outcome.packages[0];
        assert_eq!(
            (package.release_tag.as_str(), package.from),
            (tag.as_str(), Some(30))
        );
        assert_eq!(package.retrain.as_deref(), retrain["retrainId"].as_str());
        let bytes = asset_bytes(&fixture, &tag);
        let progress = progress.into_inner().unwrap();
        assert_eq!(
            (package.bytes, progress.bytes_total, progress.bytes_done),
            (bytes, bytes, bytes)
        );
        assert!(on_quantizer(&vectors, &quantizer));
        assert_eq!(
            std::fs::read_dir(vectors.join("incoming")).unwrap().count(),
            0
        );

        let fresh = scratch.0.join("fresh");
        run(&request(&fresh, &fixture, 31)).unwrap();
        assert!(on_quantizer(&fresh, &quantizer));
        assert_eq!(lists(&vectors), lists(&fresh));
        assert!(engine.reload().unwrap().reloaded);
        let fresh_engine = open(&fresh).unwrap();
        let mut texts = vec![fixture::ADDED.1.to_string(), query().query];
        texts.extend(fixture::filler().into_iter().step_by(7).map(|(_, t)| t));
        for text in &texts {
            let (device, fresh) = (hits(&engine, text), hits(&fresh_engine, text));
            assert_eq!(device.len(), fresh.len(), "{text}");
            for (a, b) in device.iter().zip(&fresh) {
                assert_eq!((a.0, a.1), (b.0, b.1), "{text}");
                assert!((a.2 - b.2).abs() < 1e-5, "{text}");
            }
        }
        assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2);

        fixture.publish_base_on(32, &quantizer);
        fixture.publish_delta_on(31, 32, &quantizer);
        let next = run(&request(&vectors, &fixture, 32)).unwrap();
        let tags: Vec<(&str, Option<u32>, Option<&str>)> = next
            .packages
            .iter()
            .map(|p| (p.release_tag.as_str(), p.from, p.retrain.as_deref()))
            .collect();
        assert_eq!(tags, [(fixture::delta_tag(32).as_str(), Some(31), None)]);
        assert!(on_quantizer(&vectors, &quantizer));
        assert!(engine.reload().unwrap().reloaded);
        let added = hits(&engine, fixture::ADDED_V32.1);
        assert_eq!((added[0].0, added[0].1), (1, 3));
    }

    /// A retrain that does not install gives way to the base, as a broken delta does: its file
    /// not what the notes vouch for (found on download), or vouched for and not for the set's
    /// quantizer (found once the delta installed).
    #[test]
    fn a_broken_retrain_falls_back_to_the_base() {
        for damage in ["digest", "inside"] {
            let (_scratch, fixture, vectors, engine) = installed(&format!("retrain-{damage}"));
            let quantizer = fixture.retrain_quantizer(30, 31);
            fixture.publish_base_on(31, &quantizer);
            let retrain = fixture.publish_delta_with_retrain(30, 31, &quantizer, |m| {
                if damage == "inside" {
                    m["sqSha256"] = "0".repeat(64).into();
                }
            });
            if damage == "digest" {
                let name = retrain["centroids"]["file"].as_str().unwrap();
                let tag = fixture::delta_tag(31);
                let path = fixture.out.join("delta-v31").join(name);
                let mut bytes = std::fs::read(path).unwrap();
                bytes[0] ^= 1;
                fixture.github.corrupt_asset(&tag, name, bytes);
            }
            fixture.github.clear_log();
            let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
            let tags: Vec<(&str, Option<u32>)> = outcome
                .packages
                .iter()
                .map(|p| (p.release_tag.as_str(), p.from))
                .collect();
            assert_eq!(
                tags,
                [(fixture::release_tag(31).as_str(), None)],
                "{damage}"
            );
            let index = format!("/releases/download/{}/", fixture::delta_tag(31));
            assert!(
                fixture
                    .github
                    .log()
                    .iter()
                    .any(|l| l.contains(&index) && l.ends_with(".ivf.faiss.zst")),
                "{damage}: the delta was not tried"
            );
            assert!(on_quantizer(&vectors, &quantizer), "{damage}");
            assert_eq!(
                std::fs::read_dir(vectors.join("incoming")).unwrap().count(),
                0,
                "{damage}"
            );
            assert!(engine.reload().unwrap().reloaded);
            assert_eq!(engine.info().unwrap().segments, 1);
            assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2, "{damage}");
        }
    }

    /// A chain within half the base by its indexes, past it with its retrain: the base.
    #[test]
    fn a_retrain_counts_in_the_chain_s_share_of_the_base() {
        let (_scratch, fixture, vectors, _engine) = installed("retrain-share");
        let quantizer = fixture.retrain_quantizer(30, 31);
        let base = fixture.publish_base_on(31, &quantizer);
        let base_bytes: u64 = base.files.iter().map(|f| f.size).sum();
        fixture.publish_delta_with_retrain(30, 31, &quantizer, |m| {
            m["notes"] = "x".repeat(base_bytes as usize).into();
        });
        fixture.github.clear_log();
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(outcome.packages[0].release_tag, fixture::release_tag(31));
        let delta = format!("/releases/download/{}/", fixture::delta_tag(31));
        let fetched: Vec<String> = fixture
            .github
            .log()
            .into_iter()
            .filter(|l| l.contains(&delta) && !l.ends_with(".manifest.json"))
            .collect();
        assert!(fetched.is_empty(), "{fetched:?}");
    }

    /// A retrain its delta left behind (a cancel or a crash after the delta's flip) installs
    /// at the next check, before anything else, with no download.
    #[test]
    fn a_retrain_left_pending_installs_at_the_next_check() {
        let (_scratch, fixture, vectors, engine) = installed("retrain-pending");
        let quantizer = fixture.retrain_quantizer(30, 31);
        fixture.publish_base_on(31, &quantizer);
        let retrain = fixture.publish_delta_with_retrain(30, 31, &quantizer, |_| {});
        let dir = fixture.out.join("delta-v31");
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        let files: Vec<(String, Vec<u8>)> = ["centroids", "assignment"]
            .iter()
            .map(|file| {
                let entry = &retrain[*file];
                (
                    format!("dl-{}", entry["sha256"].as_str().unwrap()),
                    read(entry["file"].as_str().unwrap()),
                )
            })
            .collect();
        let manifest = read(&format!(
            "{}.retrain.json",
            retrain["retrainId"].as_str().unwrap()
        ));
        // The delta alone, as a cancel right after its flip leaves the set.
        fixture.publish_delta(30, 31);
        run(&request(&vectors, &fixture, 31)).unwrap();
        assert!(!on_quantizer(&vectors, &quantizer));
        let incoming = vectors.join("incoming");
        std::fs::create_dir_all(&incoming).unwrap();
        let mut names = Vec::new();
        for (name, bytes) in files {
            std::fs::write(incoming.join(&name), bytes).unwrap();
            names.push(name);
        }
        let pending = serde_json::json!({
            "library_version": 31,
            "published_sha256": github::sha256_hex(&manifest),
            "manifest_json": String::from_utf8(manifest).unwrap(),
            "centroids": names[0],
            "assignment": names[1],
        });
        std::fs::write(incoming.join("retrain-pending.json"), pending.to_string()).unwrap();

        fixture.github.clear_log();
        let outcome = run(&request(&vectors, &fixture, 31)).unwrap();
        assert!(outcome.packages.is_empty());
        assert!(on_quantizer(&vectors, &quantizer));
        assert_eq!(std::fs::read_dir(&incoming).unwrap().count(), 0);
        assert!(!fixture
            .github
            .log()
            .iter()
            .any(|l| l.contains("/releases/download/")));
        assert!(engine.reload().unwrap().reloaded);
        assert_eq!(hits(&engine, fixture::ADDED.1)[0].0, 2);
    }

    // Two apps on one set: each test below starts this test binary again as the other app,
    // which runs `child_app` in the role it is given.

    const CHILD_ROLE: &str = "SEM_API_CHILD_ROLE";

    /// The other app; killed if it still runs when dropped.
    struct OtherApp(std::process::Child);

    impl OtherApp {
        fn start(
            role: &str,
            vectors: &Path,
            fixture: &fixture::Fixture,
            version: u32,
            signals: &Path,
        ) -> Self {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "with_fixture::child_app",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ROLE, role)
                .env("SEM_API_CHILD_VECTORS", vectors)
                .env("SEM_API_CHILD_PORT", fixture.github.port().to_string())
                .env("SEM_API_CHILD_VERSION", version.to_string())
                .env("SEM_API_CHILD_SIGNALS", signals)
                .spawn()
                .unwrap();
            Self(child)
        }

        /// Waits for it to end, which it must, and well.
        fn finish(mut self) {
            let mut status = None;
            wait_for("the other app's end", || {
                status = self.0.try_wait().unwrap();
                status.is_some()
            });
            assert!(status.unwrap().success(), "the other app failed");
        }

        fn kill(mut self) {
            self.0.kill().unwrap();
            self.0.wait().unwrap();
        }
    }

    impl Drop for OtherApp {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "no {what}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Where the two apps leave each other word.
    fn signals(scratch: &Scratch) -> PathBuf {
        let dir = scratch.0.join("signals");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn finished(update: Update) -> Result<update::UpdateOutcome> {
        wait_for("end of the check", || {
            update.progress().state != UpdateState::Running
        });
        update.wait()
    }

    /// A check that retries a busy set every 100 ms.
    fn retrying(request: UpdateRequest) -> Update {
        Engine::check_for_updates(UpdateRequest {
            busy_retry_delay: Some(std::time::Duration::from_millis(100)),
            ..request
        })
    }

    /// Every file under `dir`, with its size.
    fn listing(dir: &Path) -> std::collections::BTreeMap<PathBuf, u64> {
        let mut found = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                found.extend(listing(&path));
            } else {
                found.insert(path, entry.metadata().unwrap().len());
            }
        }
        found
    }

    /// Answers nothing: holds the check that sends through it, after saying so.
    struct Stall(PathBuf);

    impl HttpClient for Stall {
        fn send(&self, _: &HttpRequest) -> std::io::Result<HttpResponse> {
            std::fs::write(self.0.join("ready"), b"").unwrap();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(3600));
            }
        }
    }

    /// The other app of the tests above; nothing unless one of them started it.
    #[test]
    fn child_app() {
        let Ok(role) = std::env::var(CHILD_ROLE) else {
            return;
        };
        let var = |name: &str| std::env::var(name).unwrap();
        let vectors = PathBuf::from(var("SEM_API_CHILD_VECTORS"));
        let signals = PathBuf::from(var("SEM_API_CHILD_SIGNALS"));
        let version: u32 = var("SEM_API_CHILD_VERSION").parse().unwrap();
        let server = github::client_on(var("SEM_API_CHILD_PORT").parse().unwrap());
        let signal = |name: &str, text: String| std::fs::write(signals.join(name), text).unwrap();
        match role.as_str() {
            "check-busy" => {
                let refused = run(&request_through(&vectors, server, version));
                assert!(
                    matches!(&refused, Err(Error::Busy(m)) if m.contains("another install or update")),
                    "{refused:?}"
                );
            }
            "check" => {
                let outcome = finished(retrying(request_through(&vectors, server, version)));
                signal("result", format!("updated={}", outcome.unwrap().updated));
            }
            "stalled-check" => {
                let stall = std::sync::Arc::new(Stall(signals.clone()));
                let ended = run(&request_through(&vectors, stall, version));
                panic!("a stalled check ended: {ended:?}");
            }
            "held-set-lock" => {
                let lock = std::fs::OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .open(vectors.join(".lock"))
                    .unwrap();
                lock.try_lock().unwrap();
                signal("ready", String::new());
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3600));
                }
            }
            "search" => {
                let engine = open(&vectors).unwrap();
                let answers = |engine: &Engine| {
                    let found = engine.search(&query(), &never()).unwrap();
                    assert!(found.semantic_available, "{:?}", found.fallback_reason);
                    let similar = engine
                        .similar(&SimilarRequest::new(1, 0), &never())
                        .unwrap();
                    let lines = |hits: &[SearchHit]| -> Vec<(u64, u64)> {
                        hits.iter().map(|h| (h.book_id, h.line_index)).collect()
                    };
                    (lines(&found.hits), lines(&similar.hits))
                };
                let first = answers(&engine);
                let mut searches = 0u64;
                signal("progress", "0".into());
                while !signals.join("stop").exists() {
                    assert_eq!(answers(&engine), first, "after {searches} searches");
                    searches += 1;
                    signal("progress", searches.to_string());
                }
                assert!(engine.reload().unwrap().reloaded);
                assert_eq!(engine.library_version().unwrap(), version);
                assert_eq!(
                    hits(&engine, fixture::ADDED_V32.1)[0].0,
                    fixture::ADDED_V32.0
                );
            }
            other => panic!("no role {other}"),
        }
    }

    /// Two apps check one set at once. While the first runs, the second is refused before it
    /// sends anything or touches a file of the set — the first's downloads included — or,
    /// with the app's busy retry, waits, then finds the set up to date.
    #[test]
    fn two_apps_checking_one_set_take_turns() {
        let scratch = Scratch::new("apps-check");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let signals = signals(&scratch);
        let gate = std::sync::Arc::new(Gate {
            inner: fixture.github.client(),
            held: Mutex::new(None),
            changed: Default::default(),
            senders: Mutex::default(),
        });
        let mine = std::thread::spawn({
            let request = UpdateRequest {
                client: Some(gate.clone()),
                ..request(&vectors, &fixture, 30)
            };
            move || run(&request)
        });
        gate.wait_until(Some(true));
        let (sent, files) = (fixture.github.log().len(), listing(&vectors));

        OtherApp::start("check-busy", &vectors, &fixture, 30, &signals).finish();
        assert_eq!(listing(&vectors), files, "the refused app touched the set");
        let other = OtherApp::start("check", &vectors, &fixture, 30, &signals);
        std::thread::sleep(std::time::Duration::from_millis(500));
        assert_eq!(fixture.github.log().len(), sent, "the other app sent");
        assert_eq!(listing(&vectors), files, "the waiting app touched the set");

        gate.release();
        assert!(mine.join().unwrap().unwrap().updated);
        other.finish();
        assert_eq!(
            std::fs::read_to_string(signals.join("result")).unwrap(),
            "updated=false"
        );
        let left = listing(&vectors.join("incoming"));
        assert!(left.is_empty(), "{left:?}");
        let found = open(&vectors).unwrap().search(&query(), &never()).unwrap();
        assert_eq!((found.hits[0].book_id, found.hits[0].line_index), (1, 2));
    }

    /// An app searching a set keeps getting the same answers while another app installs
    /// deltas and compacts, each collecting the generation the searching app has open; it
    /// then reloads onto the newest.
    #[test]
    fn an_app_searching_while_another_updates_keeps_answering() {
        let (scratch, fixture, vectors, engine) = installed("apps-search");
        let signals = signals(&scratch);
        let searches = || -> u64 {
            std::fs::read_to_string(signals.join("progress"))
                .ok()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0)
        };
        let more_searches = || {
            let now = searches();
            wait_for("more searches", || searches() >= now + 3);
        };
        let other = OtherApp::start("search", &vectors, &fixture, 32, &signals);
        wait_for("first searches", || searches() >= 3);

        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        let newer = run(&request(&vectors, &fixture, 31)).unwrap();
        assert_eq!(newer.packages[0].release_tag, fixture::delta_tag(31));
        #[cfg(unix)]
        assert!(
            !vectors.join("gen-000001").exists(),
            "collected though the other app maps it"
        );
        more_searches();
        fixture.publish_base(32);
        fixture.publish_delta(31, 32);
        assert_eq!(run(&request(&vectors, &fixture, 32)).unwrap().to, Some(32));
        more_searches();
        assert!(engine.reload().unwrap().reloaded);
        let compact = CompactPolicy {
            force: Some(true),
            ..Default::default()
        };
        assert!(engine.compact(&compact, &never()).unwrap().compacted);
        more_searches();

        std::fs::write(signals.join("stop"), b"").unwrap();
        other.finish();
    }

    /// An app killed while it holds the set — an install's lock, or a check under way —
    /// leaves no lock behind: the OS drops it with the process. Until then a check here is
    /// busy; after, it goes ahead.
    #[test]
    fn an_app_killed_holding_the_set_leaves_no_lock() {
        let (scratch, fixture, vectors, engine) = installed("apps-killed");
        let signals = signals(&scratch);
        for (role, version) in [("held-set-lock", 31), ("stalled-check", 32)] {
            fixture.publish_base(version);
            fixture.publish_delta(version - 1, version);
            let _ = std::fs::remove_file(signals.join("ready"));
            let other = OtherApp::start(role, &vectors, &fixture, version, &signals);
            wait_for("hold on the set", || signals.join("ready").exists());
            let refused = run(&request(&vectors, &fixture, version));
            assert!(
                matches!(&refused, Err(Error::Busy(m)) if m.contains("another install")),
                "{role}: {refused:?}"
            );
            other.kill();
            let outcome = finished(retrying(request(&vectors, &fixture, version))).unwrap();
            assert_eq!(outcome.to, Some(version), "{role}");
        }
        assert!(engine.reload().unwrap().reloaded);
        assert_eq!(
            hits(&engine, fixture::ADDED_V32.1)[0].0,
            fixture::ADDED_V32.0
        );
    }

    /// Delegates to the engine's resolver and records each filter it is asked to admit; with
    /// `shift`, moves every line of book 1 [`SHIFT`] lines on, as a host's resolver would map a
    /// set's lines into a library where lines were inserted at the book's start.
    struct HostResolver {
        inner: std::sync::Arc<dyn resolver::CandidateResolver>,
        asked: std::sync::Arc<Mutex<Vec<Option<resolver::SearchFilters>>>>,
        shift: bool,
    }

    impl resolver::CandidateResolver for HostResolver {
        fn generation(&self) -> u64 {
            self.inner.generation() ^ u64::from(self.shift)
        }

        fn admissible_books(
            &self,
            filters: Option<&resolver::SearchFilters>,
        ) -> std::result::Result<Option<resolver::BookSet>, resolver::ResolveError> {
            self.asked.lock().unwrap().push(filters.cloned());
            self.inner.admissible_books(filters)
        }

        fn resolve(
            &self,
            hits: &[resolver::VectorHit],
            filters: Option<&resolver::SearchFilters>,
            cancel: &CancellationToken,
        ) -> std::result::Result<Vec<resolver::ResolvedLine>, resolver::ResolveError> {
            let mut lines = self.inner.resolve(hits, filters, cancel)?;
            if self.shift {
                for line in lines.iter_mut().filter(|l| l.file_path == "id:1") {
                    line.segment += SHIFT;
                    line.line_id += SHIFT;
                }
            }
            Ok(lines)
        }
    }

    /// The engine's resolver, with every line in section 1 of its book.
    struct OneSection(std::sync::Arc<dyn resolver::CandidateResolver>);

    impl resolver::CandidateResolver for OneSection {
        fn generation(&self) -> u64 {
            self.0.generation() ^ 2
        }

        fn admissible_books(
            &self,
            filters: Option<&resolver::SearchFilters>,
        ) -> std::result::Result<Option<resolver::BookSet>, resolver::ResolveError> {
            self.0.admissible_books(filters)
        }

        fn resolve(
            &self,
            hits: &[resolver::VectorHit],
            filters: Option<&resolver::SearchFilters>,
            cancel: &CancellationToken,
        ) -> std::result::Result<Vec<resolver::ResolvedLine>, resolver::ResolveError> {
            let mut lines = self.0.resolve(hits, filters, cancel)?;
            for line in &mut lines {
                line.section_id = 1;
            }
            Ok(lines)
        }
    }

    /// Lines a host inserted at the start of book 1 (more than the book has: no line of the
    /// set is at a shifted place).
    const SHIFT: u64 = 100;

    type Asked = std::sync::Arc<Mutex<Vec<Option<resolver::SearchFilters>>>>;

    fn host_hook(shift: bool, asked: &Asked) -> std::sync::Arc<ResolverHook> {
        let asked = asked.clone();
        std::sync::Arc::new(move |inner| {
            std::sync::Arc::new(HostResolver {
                inner,
                asked: asked.clone(),
                shift,
            }) as std::sync::Arc<dyn resolver::CandidateResolver>
        })
    }

    fn places(result: &HybridResult) -> Vec<(u64, u64)> {
        result
            .hits
            .iter()
            .map(|h| (h.book_id, h.line_index))
            .collect()
    }

    /// The host's resolver is an option: off, results are the key file's lines; on, every
    /// search (plain and hybrid) takes the lines the host maps them to, before fusion, so a
    /// word hit at a line's new place merges with it; off again, as before.
    #[test]
    fn the_hosts_resolver_is_an_option() {
        let (_scratch, _fixture, _vectors, engine) = installed("host-resolver");
        let asked = Asked::default();
        let semantic = HybridRequest {
            k: 20,
            mode: HybridMode::Semantic,
            ..HybridRequest::new(fixture::LINES[1].1)
        };
        let before = engine.hybrid_search(&semantic, &[], &never()).unwrap();
        assert_eq!(places(&before)[0], (1, 1));
        let plain_before = engine
            .search(&SearchRequest::new(fixture::LINES[1].1), &never())
            .unwrap();

        engine.set_resolver(Some(host_hook(true, &asked)));
        let moved = engine.hybrid_search(&semantic, &[], &never()).unwrap();
        let want: Vec<(u64, u64)> = places(&before)
            .into_iter()
            .map(|(b, l)| (b, if b == 1 { l + SHIFT } else { l }))
            .collect();
        assert_eq!(places(&moved), want);
        let plain = engine
            .search(&SearchRequest::new(fixture::LINES[1].1), &never())
            .unwrap();
        assert_eq!(
            plain
                .hits
                .iter()
                .map(|h| (h.book_id, h.line_index))
                .collect::<Vec<_>>(),
            plain_before
                .hits
                .iter()
                .map(|h| (
                    h.book_id,
                    if h.book_id == 1 {
                        h.line_index + SHIFT
                    } else {
                        h.line_index
                    }
                ))
                .collect::<Vec<_>>()
        );
        // The word search finds the line at its new place: fused as one line.
        let word = LexicalHit {
            book_id: 1,
            line_index: 1 + SHIFT,
            score: 9.0,
            text: String::new(),
            section: 0,
            line_hash: 0,
            facets: Vec::new(),
        };
        let hybrid = HybridRequest {
            mode: HybridMode::Hybrid,
            ..semantic.clone()
        };
        let fused = engine
            .hybrid_search(&hybrid, std::slice::from_ref(&word), &never())
            .unwrap();
        assert_eq!(places(&fused)[0], (1, 1 + SHIFT));
        assert_eq!(fused.hits[0].source, HitSource::Both);
        // One search's own hook, in place of the engine's.
        let once = engine
            .hybrid_search_with_resolver(
                &semantic,
                || Ok::<_, String>(Vec::new()),
                Some(&*host_hook(false, &asked)),
                &never(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(places(&once), places(&before));

        engine.set_resolver(None);
        let after = engine.hybrid_search(&semantic, &[], &never()).unwrap();
        assert_eq!(places(&after), places(&before));
        let unmoved = engine
            .hybrid_search(&hybrid, std::slice::from_ref(&word), &never())
            .unwrap();
        let at = |r: &HybridResult, place| {
            r.hits
                .iter()
                .find(|h| (h.book_id, h.line_index) == place)
                .map(|h| h.source)
        };
        // Off: the word line at the new place is another line than the set's (1, 1).
        assert!(unmoved.hits.iter().all(|h| h.source != HitSource::Both));
        assert_eq!(at(&unmoved, (1, 1)), Some(HitSource::Semantic));
    }

    /// Votes on a query the model cannot embed leave the lexical hits with the reason, as the
    /// same query without votes does; a phrase or lexical search says the side was not asked.
    #[test]
    fn votes_that_fail_leave_the_lexical_hits() {
        let (_scratch, _fixture, _vectors, engine) = installed("votes-fail");
        let word = [LexicalHit {
            book_id: 1,
            line_index: 1,
            score: 9.0,
            text: String::new(),
            section: 0,
            line_hash: 0,
            facets: Vec::new(),
        }];
        let request = HybridRequest {
            votes: vec![Vote {
                text: fixture::LINES[1].1.into(),
                relevant: true,
            }],
            ..HybridRequest::new(" ")
        };
        let beside = |request: &HybridRequest| {
            engine
                .hybrid_search_with(request, || Ok::<_, String>(word.to_vec()), &never())
                .unwrap()
                .unwrap()
        };
        let serial = engine.hybrid_search(&request, &word, &never()).unwrap();
        for result in [serial, beside(&request)] {
            assert_eq!(places(&result), [(1, 1)]);
            assert_eq!(result.mode, HybridMode::Lexical);
            assert!(!result.semantic_available && result.fallback_reason.is_some());
            assert!(!result.semantic_skipped());
        }
        for skipped in [
            HybridRequest {
                mode: HybridMode::Lexical,
                ..request.clone()
            },
            HybridRequest {
                query: format!("\"{}\"", fixture::LINES[1].1),
                ..request.clone()
            },
        ] {
            let result = beside(&skipped);
            assert_eq!(places(&result), [(1, 1)]);
            assert!(result.semantic_skipped(), "{:?}", result.fallback_reason);
        }
    }

    /// Pages of one search share the pool's scan, and are the pages of one long list; another
    /// search, or a page past its depth, scans.
    #[test]
    fn a_pool_scans_once_for_the_pages_it_reaches() {
        let (_scratch, _fixture, _vectors, engine) = installed("pool");
        let asked = Asked::default();
        engine.set_resolver(Some(host_hook(false, &asked)));
        let scans = || std::mem::take(&mut *asked.lock().unwrap()).len();
        let request = HybridRequest {
            k: 4,
            mode: HybridMode::Semantic,
            ..HybridRequest::new(fixture::LINES[1].1)
        };
        let whole = engine.hybrid_search(&request, &[], &never()).unwrap();
        assert_eq!(whole.hits.len(), 4);
        assert_eq!(scans(), 1);

        let mut pool = SemanticPool::new(4);
        let mut page = |request: &HybridRequest| {
            engine
                .hybrid_search_pooled(
                    request,
                    || Ok::<_, String>(Vec::new()),
                    None,
                    &mut pool,
                    &never(),
                )
                .unwrap()
                .unwrap()
        };
        let at = |offset| HybridRequest {
            k: 2,
            offset,
            ..request.clone()
        };
        assert_eq!(page(&at(0)).hits, whole.hits[..2]);
        assert_eq!(scans(), 1);
        assert_eq!(page(&at(2)).hits, whole.hits[2..]);
        assert_eq!(scans(), 0, "the same search");
        page(&at(3));
        assert_eq!(scans(), 1, "past its depth");
        let voted = HybridRequest {
            votes: vec![Vote {
                text: fixture::LINES[2].1.into(),
                relevant: true,
            }],
            ..at(0)
        };
        page(&voted);
        assert_eq!(scans(), 1, "another search");
        page(&voted);
        assert_eq!(scans(), 0);
        engine.set_resolver(None);
    }

    /// Foundational books are an option: without them the foundational query does not run
    /// (the resolver is never asked about it) and no semantic line gets the bonus; with them
    /// their lines carry `/base`, the bonus lifts them, and the query searches them.
    #[test]
    fn foundational_books_are_an_option() {
        let (_scratch, _fixture, _vectors, engine) = installed("foundational");
        let asked = Asked::default();
        engine.set_resolver(Some(host_hook(false, &asked)));
        let request = HybridRequest {
            k: 20,
            mode: HybridMode::Semantic,
            ranking: Some(RankingProfile {
                foundational_bonus: 1.0,
                foundational_candidate_share: 0.5,
                ..RankingProfile::from_profile(SearchProfile::Balanced)
            }),
            ..HybridRequest::new(fixture::LINES[1].1)
        };
        let foundational_query = |asked: &Asked| {
            asked
                .lock()
                .unwrap()
                .iter()
                .flatten()
                .any(|f| f.book_paths.as_deref() == Some(&["id:2".to_string()][..]))
        };
        let off = engine.hybrid_search(&request, &[], &never()).unwrap();
        assert_eq!(places(&off)[0], (1, 1));
        assert!(!foundational_query(&asked), "{:?}", asked.lock().unwrap());
        assert!(asked
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .all(|f| f.facets.is_none()));

        let on = engine
            .hybrid_search(
                &HybridRequest {
                    foundational_books: vec![2],
                    ..request.clone()
                },
                &[],
                &never(),
            )
            .unwrap();
        assert_eq!(on.hits[0].book_id, 2, "{:?}", places(&on));
        assert!(foundational_query(&asked), "{:?}", asked.lock().unwrap());
        // The facet never reaches the key file's resolver, which refuses facets.
        assert!(asked
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .all(|f| f.facets.is_none()));
        let book_2 = |r: &HybridResult| {
            r.hits
                .iter()
                .filter(|h| h.book_id == 2)
                .map(|h| (h.line_index, h.score))
                .collect::<std::collections::HashMap<_, _>>()
        };
        let (off_2, on_2) = (book_2(&off), book_2(&on));
        assert!(on_2
            .iter()
            .all(|(l, s)| off_2.get(l).is_none_or(|before| *s > *before)));
        engine.set_resolver(None);
    }
}
