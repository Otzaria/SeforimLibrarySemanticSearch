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

/// The server's key file for `out/release-v<version>`, built from its segment's records
/// (`lines` as given to [`release`]) and published against `previous`'s, at
/// `out/keys-v<version>.olk`; into the package goes the key file itself (no `previous`) or the
/// key delta from `previous`.
pub fn keys(out: &Path, version: u32, lines: &[(u64, &str)], previous: Option<u32>) {
    use line_keys::{delta, KeyFile, KeyFileWriter};
    use otzaria_semantic_search::semantic::oxv::reader::Segment;
    let dir = out.join(format!("release-v{version}"));
    let segment = Segment::open(&dir.join("segment.oxv")).unwrap();
    let fresh = out.join(format!("keys-v{version}.fresh"));
    let mut w = KeyFileWriter::create(&fresh, version).unwrap();
    let mut ids: Vec<u64> = lines.iter().map(|(b, _)| *b).collect();
    ids.dedup();
    for id in ids {
        let count = lines.iter().filter(|(b, _)| *b == id).count();
        let mut windows: Vec<Vec<(u8, u64)>> = vec![Vec::new(); count];
        if let Some(book) = segment
            .books()
            .iter()
            .find(|b| *b.name == *format!("id:{id}"))
        {
            for slot in book.slots.clone() {
                let window = segment.slot_window(slot);
                assert_ne!(window, u8::MAX, "the fixture has no short lines");
                windows[segment.hint(slot) as usize]
                    .push((window, segment.key(slot).column_value()));
            }
        }
        for line in &mut windows {
            line.sort_unstable();
        }
        let counts: Vec<u8> = windows.iter().map(|l| l.len() as u8).collect();
        let keys: Vec<u64> = windows.iter().flatten().map(|w| w.1).collect();
        let ordinals: Vec<u8> = windows.iter().flatten().map(|w| w.0).collect();
        w.add_book(id as i64, version, &counts, &keys, &ordinals)
            .unwrap();
    }
    w.finish().unwrap();
    let published = out.join(format!("keys-v{version}.olk"));
    let fresh_file = KeyFile::open(&fresh).unwrap();
    match previous {
        None => {
            delta::publish(None, &fresh_file, &published).unwrap();
            std::fs::copy(&published, dir.join(line_keys::FILE_NAME)).unwrap();
        }
        Some(previous) => {
            let old = KeyFile::open(&out.join(format!("keys-v{previous}.olk"))).unwrap();
            delta::publish(Some(&old), &fresh_file, &published).unwrap();
            let new = KeyFile::open(&published).unwrap();
            delta::build(&old, &new, &dir.join(line_keys::DELTA_FILE_NAME)).unwrap();
        }
    }
    std::fs::remove_file(fresh).unwrap();
}

/// `out/index.json`: each `(from, to)` names `out/release-v<to>`, with relative URLs, and its
/// key file or key delta when [`keys`] put one there.
pub fn index(out: &Path, latest: u32, packages: &[(Option<u32>, u32)]) -> PathBuf {
    let packages: Vec<_> = packages
        .iter()
        .map(|(from, to)| {
            let dir = out.join(format!("release-v{to}"));
            let mut package = serde_json::json!({
                "from": from,
                "to": to,
                "manifest": index_file(out, &dir.join("release.json")),
                "segment": index_file(out, &dir.join("segment.oxv")),
            });
            let keys = dir.join(match from {
                None => line_keys::FILE_NAME,
                Some(_) => line_keys::DELTA_FILE_NAME,
            });
            if keys.exists() {
                package["keys"] = index_file(out, &keys);
            }
            package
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
