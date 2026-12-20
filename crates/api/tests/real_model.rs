//! The API against the real query model and a published set; ignored by default.
//!
//! ```text
//! SEFORIM_REAL_VECTORS=<set dir, with keys/v<N>.olk> SEFORIM_REAL_MODEL=<model.onnx> \
//! OTZARIA_ONNX_RUNTIME=<libonnxruntime> cargo test -p seforim-semantic --release \
//!   --features onnx-backend,test-support --test real_model -- --ignored --nocapture
//! ```

#![cfg(feature = "test-support")]

use line_keys::KeyFile;
use seforim_semantic::resolver::key_file_path;
use seforim_semantic::*;
use std::collections::HashSet;
use std::time::Instant;

const QUERIES: &[&str] = &[
    "מצות הדלקת נר חנוכה",
    "כיבוד אב ואם עד היכן",
    "שומר חנם ושומר שכר",
    "אין עונשין מן הדין",
];

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Every hit names a window the key file holds, once, best first.
fn check_hits(keys: &KeyFile, hits: &[SearchHit]) {
    let mut seen = HashSet::new();
    for pair in hits.windows(2) {
        assert!(pair[0].score >= pair[1].score, "{pair:?}");
    }
    for hit in hits {
        assert!(seen.insert((hit.book_id, hit.line_index)), "{hit:?} twice");
        let book = keys
            .find(hit.book_id as i64)
            .unwrap_or_else(|| panic!("{hit:?}: no such book"));
        let block = keys.block(book);
        let line = hit.line_index as usize;
        assert!(line < block.lines(), "{hit:?}: past the book's lines");
        assert!(
            usize::from(hit.window) < block.windows(line).len(),
            "{hit:?}: no such window"
        );
    }
}

#[test]
#[ignore = "needs the real model and set; see the module docs"]
fn real_model_and_set() {
    let (Ok(vectors), Ok(model)) = (
        std::env::var("SEFORIM_REAL_VECTORS"),
        std::env::var("SEFORIM_REAL_MODEL"),
    ) else {
        eprintln!("skipped: SEFORIM_REAL_VECTORS and SEFORIM_REAL_MODEL are not set");
        return;
    };
    let installed = Engine::vectors_info(vectors.as_ref()).unwrap().unwrap();

    let started = Instant::now();
    let engine = Engine::open_with_model(OpenRequest::new(&vectors), model.as_ref()).unwrap();
    let never = CancellationToken::new();
    println!("open {:?}", started.elapsed());
    let version = engine.library_version().unwrap();
    assert_eq!(version, installed.library_version);
    let info = engine.info().unwrap();
    assert!(info.model_loaded);
    let dim = info.embedding_dim as usize;
    let keys = KeyFile::open(&key_file_path(vectors.as_ref(), version)).unwrap();
    println!(
        "library v{version}, key file v{}, {} slots, backend {:?}",
        keys.library_version(),
        info.slots_live,
        info.embedding_backend
    );

    let tokens = engine.query_tokens(&[QUERIES[0], "", "   "]).unwrap();
    assert!(tokens.counts[0] > tokens.overhead_tokens, "{tokens:?}");
    assert_eq!(&tokens.counts[1..], &[0, 0]);

    let vectors_of = engine
        .embed(
            &["כיבוד אב ואם", "מצות כיבוד הורים", "הלכות שחיטה"],
            false,
            &never,
        )
        .unwrap();
    for v in &vectors_of {
        assert_eq!(v.len(), dim);
        assert!((cos(v, v) - 1.0).abs() < 1e-3);
    }
    assert!(cos(&vectors_of[0], &vectors_of[1]) > cos(&vectors_of[0], &vectors_of[2]));
    let passage = engine.embed(&["כיבוד אב ואם"], true, &never).unwrap();
    assert_eq!(passage[0].len(), dim);

    let mut first = None;
    for query in QUERIES {
        let started = Instant::now();
        let mut request = SearchRequest::new(*query);
        request.k = 50;
        let result = engine.search(&request, &never).unwrap();
        println!(
            "{query}: {} hits in {:?}",
            result.hits.len(),
            started.elapsed()
        );
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        assert!(!result.hits.is_empty());
        check_hits(&keys, &result.hits);
        for hit in result.hits.iter().take(3) {
            println!("  {hit:?}");
        }
        first.get_or_insert(result.hits[0].clone());
    }
    let top = first.unwrap();

    let mut page = SearchRequest::new(QUERIES[0]);
    page.k = 10;
    let mut paged = engine.search(&page, &never).unwrap().hits;
    page.offset = 10;
    paged.extend(engine.search(&page, &never).unwrap().hits);
    let mut whole = SearchRequest::new(QUERIES[0]);
    whole.k = 20;
    assert_eq!(paged, engine.search(&whole, &never).unwrap().hits);

    let mut filtered = SearchRequest::new(QUERIES[0]);
    filtered.books = Some(vec![top.book_id]);
    let hits = engine.search(&filtered, &never).unwrap().hits;
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.book_id == top.book_id), "{hits:?}");
    check_hits(&keys, &hits);
    filtered.books = Some(vec![]);
    assert!(engine.search(&filtered, &never).unwrap().hits.is_empty());

    let started = Instant::now();
    let similar = engine
        .similar(&SimilarRequest::new(top.book_id, top.line_index), &never)
        .unwrap();
    println!(
        "similar to {top:?}: {} hits in {:?}",
        similar.hits.len(),
        started.elapsed()
    );
    assert!(!similar.hits.is_empty());
    assert!(similar
        .hits
        .iter()
        .all(|h| (h.book_id, h.line_index) != (top.book_id, top.line_index)));
    check_hits(&keys, &similar.hits);
}
