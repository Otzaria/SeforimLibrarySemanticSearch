//! A tiny release package and the stub model it was built with (mock embedding only).

use otzaria_semantic_search::distribution::builder::{build, BuildRequest};
use otzaria_semantic_search::distribution::corpus::{
    CorpusIdentity, CorpusLine, CorpusLineRecord, JsonlCorpus,
};
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::embedding::mock;
use otzaria_semantic_search::semantic::model_package::validate_model;
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage, TextIdentity};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const LIBRARY_VERSION: u32 = 30;

/// `(book.id, text)` in reading order; a line's index is its place among its book's lines.
pub const LINES: [(u64, &str); 5] = [
    (1, "בראשית ברא אלהים את השמים ואת הארץ"),
    (1, "והארץ היתה תהו ובהו וחשך על פני תהום"),
    (1, "ויאמר אלהים יהי אור ויהי אור"),
    (
        2,
        "מאימתי קורין את שמע בערבית משעה שהכהנים נכנסין לאכול בתרומתן",
    ),
    (2, "עד סוף האשמורה הראשונה דברי רבי אליעזר"),
];

pub struct Fixture {
    pub model_path: PathBuf,
    pub package_dir: PathBuf,
    /// `index.json` offering `package_dir` as the latest base.
    pub index: PathBuf,
}

pub fn model_identity(model_path: &Path) -> ModelIdentity {
    ModelIdentity {
        family_id: "api-test-family".to_string(),
        tokenizer_checksum: mock::stub_tokenizer_checksum(),
        query_packages: vec![ModelPackage {
            checksum: validate_model(model_path).unwrap().checksum().to_string(),
            quantization: "int8".to_string(),
        }],
        embedding_dim: 64,
        pooling: "in-graph".to_string(),
        max_tokens: 512,
        query_max_tokens: None,
        embedding_text_version: 1,
        normalization_version: 1,
        chunking_identity: ChunkerConfig::default().identity(),
    }
}

/// Writes `model/` (graph, tokenizer, model.json), `release-v30/` (release.json,
/// segment.oxv) and `index.json` under `out`.
pub fn write(out: &Path) -> Fixture {
    std::fs::create_dir_all(out).unwrap();
    let model_path = mock::write_stub_onnx_package(&out.join("model"));
    std::fs::write(
        model_path.with_file_name("model.json"),
        serde_json::to_vec_pretty(&model_identity(&model_path)).unwrap(),
    )
    .unwrap();
    let package_dir = release(out, &model_path, LIBRARY_VERSION, &LINES);
    let index = index(out, LIBRARY_VERSION, &[(None, LIBRARY_VERSION)]);
    Fixture {
        model_path,
        package_dir,
        index,
    }
}

/// A base release of `lines` for `version`, at `out/release-v<version>`.
pub fn release(out: &Path, model_path: &Path, version: u32, lines: &[(u64, &str)]) -> PathBuf {
    let identity_path = out.join(format!("corpus-identity-{version}.json"));
    let identity = CorpusIdentity {
        text: TextIdentity::with_line_text_version(4),
        library_version: version,
        library_release_tag: format!("v{version}-20261201000000"),
        document_id_scheme_version: 1,
    };
    std::fs::write(&identity_path, serde_json::to_vec(&identity).unwrap()).unwrap();
    let lines_path = out.join(format!("corpus-lines-{version}.jsonl"));
    let body: String = lines
        .iter()
        .enumerate()
        .map(|(i, (book, text))| {
            serde_json::to_string(&CorpusLineRecord {
                line_id: i as u64 + 1,
                line: CorpusLine {
                    semantic_text: None,
                    semantic_notes: Vec::new(),
                    source_book_key: format!("id:{book}"),
                    title: format!("book {book}"),
                    reference: String::new(),
                    section_id: 1,
                    segment: 0,
                    is_pdf: false,
                    line_hash: 0,
                    content_hash: *book,
                    facets: Vec::new(),
                    text: text.to_string(),
                },
            })
            .unwrap()
                + "\n"
        })
        .collect();
    std::fs::write(&lines_path, body).unwrap();

    let package_dir = out.join(format!("release-v{version}"));
    build(
        BuildRequest {
            output_path: package_dir.clone(),
            model_path: model_path.to_path_buf(),
            model: model_identity(model_path),
            chunking: ChunkerConfig::default(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            batch_size: 2,
            codec: Default::default(),
            allow_non_semantic_backend: true,
        },
        &JsonlCorpus::load(&identity_path, &lines_path).unwrap(),
    )
    .unwrap();
    package_dir
}

fn index_file(out: &Path, path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap();
    let sha: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    serde_json::json!({
        "url": path.strip_prefix(out).unwrap().to_str().unwrap(),
        "size": bytes.len(),
        "sha256": sha,
    })
}

/// `out/index.json`: each `(from, to)` names `out/release-v<to>`, with relative URLs.
pub fn index(out: &Path, latest: u32, packages: &[(Option<u32>, u32)]) -> PathBuf {
    let packages: Vec<_> = packages
        .iter()
        .map(|(from, to)| {
            let dir = out.join(format!("release-v{to}"));
            serde_json::json!({
                "from": from,
                "to": to,
                "manifest": index_file(out, &dir.join("release.json")),
                "segment": index_file(out, &dir.join("segment.oxv")),
            })
        })
        .collect();
    let path = out.join("index.json");
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "format": "otzaria-vectors-index",
            "format_version": 1,
            "latest": latest,
            "packages": packages,
        }))
        .unwrap(),
    )
    .unwrap();
    path
}
