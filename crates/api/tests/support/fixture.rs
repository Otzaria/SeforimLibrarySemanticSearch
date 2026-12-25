//! A tiny library, the stub model, Otzaria's catalogue naming it, and its vectors released
//! as the pipeline publishes them on a stand-in GitHub (mock embedding only).
#![allow(dead_code)]

use super::github::{sha256_hex, Asset, FakeGithub, CATALOG_URL};
use otzaria_semantic_search::distribution::assemble::{
    asset_stem, release_with_files, release_with_ivf,
};
use otzaria_semantic_search::distribution::builder::{build, BuildRequest};
use otzaria_semantic_search::distribution::corpus::{
    CorpusIdentity, CorpusLine, CorpusLineRecord, JsonlCorpus,
};
use otzaria_semantic_search::distribution::package::PackageKind;
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::embedding::mock;
use otzaria_semantic_search::semantic::ivf::fixture::{index_of_segment, keyed_vectors, Quantizer};
use otzaria_semantic_search::semantic::ivf::layout::IvfLayout;
use otzaria_semantic_search::semantic::model_package::validate_model;
use otzaria_semantic_search::semantic::oxv::reader::Segment;
use otzaria_semantic_search::semantic::segment_set::ReleaseManifest;
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage, TextIdentity};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const LIBRARY_VERSION: u32 = 30;
/// The profile's `vectorReleasePrefix`.
pub const PREFIX: &str = "vectors-test-p64-";
pub const FAMILY: &str = "otzaria/Test-P64-v1";
pub const MODEL_BASE: &str =
    "https://github.com/Otzaria/otzaria-semantic-search/releases/download/model-test";

/// `(book.id, text)` in reading order; a line's index is its place among its book's lines.
pub const LINES: [(u64, &str); 5] = [
    (1, "בראשית ברא אלקים את השמים ואת הארץ"),
    (1, "והארץ היתה תהו ובהו וחשך על פני תהום"),
    (1, "ויאמר אלקים יהי אור ויהי אור"),
    (
        2,
        "מאימתי קורין את שמע בערבית משעה שהכהנים נכנסין לאכול בתרומתן",
    ),
    (2, "עד סוף האשמורה הראשונה דברי רבי אליעזר"),
];

/// The book and line of [`Fixture::publish_base_with_a_short_line`]'s short line.
pub const SHORT_LINE: (u64, u64) = (9, 0);

/// A line v31 adds to book 2.
pub const ADDED: (u64, &str) = (
    2,
    "וחכמים אומרים עד חצות רבן גמליאל אומר עד שיעלה עמוד השחר",
);

/// A line v32 adds to book 1.
pub const ADDED_V32: (u64, &str) = (1, "ויקרא אלקים לאור יום ולחשך קרא לילה");

/// Book 3: lines enough that a delta of one line is a small share of a base.
pub fn filler() -> Vec<(u64, String)> {
    const WORDS: [&str; 10] = [
        "אבן", "בית", "גן", "דלת", "הר", "ורד", "זית", "חלון", "טל", "ים",
    ];
    (0..200)
        .map(|n| {
            let w = |d: usize| WORDS[(n / d) % 10];
            (
                3,
                format!("{} {} {} שדה {} נחל {}", w(1), w(10), w(1), w(10), n),
            )
        })
        .collect()
}

/// The library of `version`: v30's lines, from v31 on [`ADDED`] too, and from v32 on
/// [`ADDED_V32`].
pub fn library(version: u32) -> Vec<(u64, String)> {
    let mut lines: Vec<(u64, String)> = LINES.iter().map(|(b, t)| (*b, t.to_string())).collect();
    if version > LIBRARY_VERSION {
        lines.insert(5, (ADDED.0, ADDED.1.to_string()));
    }
    if version > LIBRARY_VERSION + 1 {
        lines.insert(3, (ADDED_V32.0, ADDED_V32.1.to_string()));
    }
    lines.extend(filler());
    lines
}

pub fn library_tag(version: u32) -> String {
    format!("v{version}-20261201000000")
}

pub fn release_tag(version: u32) -> String {
    format!("{PREFIX}{}", library_tag(version))
}

pub fn delta_tag(version: u32) -> String {
    format!("{PREFIX}delta-{}", library_tag(version))
}

/// The chunking of Otzaria's Daas profile: a recipe the catalogue knows.
pub fn chunking() -> ChunkerConfig {
    ChunkerConfig {
        min_meaningful_chars: 20,
        context_window_lines: 2,
        max_chunk_chars: 512,
        min_embeddable_chars: 5,
        chunking_version: 3,
        embedding_text_version: 3,
        normalization_version: 4,
        window_chars: 512,
        window_overlap_chars: 128,
        max_windows_per_line: 255,
    }
}

pub fn model_identity(model_path: &Path) -> ModelIdentity {
    model_identity_of(FAMILY, model_path)
}

pub fn model_identity_of(family: &str, model_path: &Path) -> ModelIdentity {
    ModelIdentity {
        family_id: family.to_string(),
        tokenizer_checksum: mock::stub_tokenizer_checksum(),
        query_packages: vec![ModelPackage {
            checksum: validate_model(model_path).unwrap().checksum().to_string(),
            quantization: "int8".to_string(),
        }],
        embedding_dim: 64,
        pooling: "in-graph".to_string(),
        max_tokens: 512,
        query_max_tokens: Some(128),
        embedding_text_version: 3,
        normalization_version: 4,
        chunking_identity: chunking().identity(),
    }
}

pub struct Fixture {
    pub out: PathBuf,
    pub model_path: PathBuf,
    pub github: FakeGithub,
    /// The profile's `vectorReleasePrefix`.
    pub prefix: String,
}

/// The stub model at `dir/model.onnx` with its `model.json` (family `family`) and `LICENSE`
/// (`license`); the model's identity.
pub fn model(dir: &Path, family: &str, license: &str) -> (PathBuf, ModelIdentity) {
    let graph = mock::write_stub_onnx_package(dir);
    let identity = model_identity_of(family, &graph);
    std::fs::write(
        graph.with_file_name("model.json"),
        serde_json::to_string_pretty(&identity).unwrap(),
    )
    .unwrap();
    std::fs::write(graph.with_file_name("LICENSE"), license).unwrap();
    (graph, identity)
}

/// The catalogue profile `id` of the model at `graph`, its files served at `base`.
pub fn profile(id: &str, label: &str, graph: &Path, base: &str, prefix: &str) -> Value {
    let dir = graph.parent().unwrap();
    let entry = |name: &str| {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        json!({"name": name, "size": bytes.len(), "sha256": sha256_hex(&bytes)})
    };
    json!({
        "id": id,
        "label": label,
        "identityJson": std::fs::read_to_string(dir.join("model.json")).unwrap(),
        "baseUrl": base,
        "vectorReleasePrefix": prefix,
        "graph": entry(graph.file_name().unwrap().to_str().unwrap()),
        "tokenizer": entry("tokenizer.json"),
        "identity": entry("model.json"),
        "license": entry("LICENSE"),
    })
}

/// Serves `graph`'s files at `base` and a catalogue of `profiles` at [`CATALOG_URL`].
pub fn serve_model(github: &FakeGithub, graph: &Path, base: &str) {
    let dir = graph.parent().unwrap();
    for name in [
        graph.file_name().unwrap().to_str().unwrap(),
        "tokenizer.json",
        "model.json",
        "LICENSE",
    ] {
        github.put(
            &format!("{base}/{name}"),
            std::fs::read(dir.join(name)).unwrap(),
        );
    }
}

pub fn serve_catalogue(github: &FakeGithub, revision: u64, recommended: &str, profiles: &[Value]) {
    let catalogue = json!({
        "schemaVersion": 1,
        "revision": revision,
        "recommended": recommended,
        "profiles": profiles,
    });
    github.put(CATALOG_URL, catalogue.to_string().into_bytes());
}

/// The model, its catalogue, and v30's base released, with v30's library release, under
/// `out`.
pub fn write(out: &Path) -> Fixture {
    std::fs::create_dir_all(out).unwrap();
    let github = FakeGithub::start();
    let (model_path, _) = model(&out.join("model"), FAMILY, "A");
    serve_model(&github, &model_path, MODEL_BASE);
    serve_catalogue(
        &github,
        1,
        "test-p64",
        &[profile("test-p64", "Test", &model_path, MODEL_BASE, PREFIX)],
    );
    let fixture = Fixture {
        out: out.to_path_buf(),
        model_path,
        github,
        prefix: PREFIX.to_string(),
    };
    fixture.publish_base(LIBRARY_VERSION);
    fixture
}

impl Fixture {
    /// Releases of the model at `model_path` under `prefix`, built in `out`, on the same server.
    pub fn for_model(&self, out: &Path, model_path: &Path, prefix: &str) -> Fixture {
        Fixture {
            out: out.to_path_buf(),
            model_path: model_path.to_path_buf(),
            github: self.github.clone(),
            prefix: prefix.to_string(),
        }
    }

    fn identity(&self) -> ModelIdentity {
        read_json(&self.model_path.with_file_name("model.json"))
    }

    pub fn release_tag(&self, version: u32) -> String {
        format!("{}{}", self.prefix, library_tag(version))
    }

    pub fn delta_tag(&self, version: u32) -> String {
        format!("{}delta-{}", self.prefix, library_tag(version))
    }

    /// v`version`'s library release and its vectors base, published as the pipeline does.
    pub fn publish_base(&self, version: u32) -> ReleaseManifest {
        self.publish_base_with(version, None, false)
    }

    /// [`Self::publish_base`], the index built on the quantizer at `quantizer`.
    pub fn publish_base_on(&self, version: u32, quantizer: &Path) -> ReleaseManifest {
        self.publish_base_with(version, Some(quantizer), false)
    }

    /// [`Self::publish_base`], its key file with a short line besides ([`SHORT_LINE`]), which
    /// only the key extras tie to a vector: that of line 2 of book 1.
    pub fn publish_base_with_a_short_line(&self, version: u32) -> ReleaseManifest {
        self.publish_base_with(version, None, true)
    }

    fn publish_base_with(
        &self,
        version: u32,
        quantizer: Option<&Path>,
        short_line: bool,
    ) -> ReleaseManifest {
        let lines = library(version);
        build_release_on(
            &self.out,
            &self.model_path,
            self.identity(),
            version,
            &lines,
            quantizer,
        );
        keys(&self.out, version, &lines, None, short_line);
        self.github.publish_library(&library_tag(version));
        let dir = self.out.join(format!("release-v{version}"));
        publish(
            &self.github,
            &self.release_tag(version),
            &dir.join("release.json"),
            &[
                (
                    line_keys::FILE_NAME,
                    self.out.join(format!("keys-v{version}.olk")),
                ),
                (
                    line_keys::extras::FILE_NAME,
                    self.out.join(format!("keys-v{version}.oka")),
                ),
            ],
            false,
        )
    }

    /// The delta from v`from` to v`version` (its base built first, as the pipeline does): the
    /// lines v`version` adds, indexed on v`from`'s quantizer, with the key file's and extras'
    /// deltas.
    pub fn publish_delta(&self, from: u32, version: u32) -> ReleaseManifest {
        self.publish_delta_with(from, version, None)
    }

    /// [`Self::publish_delta`], the index built on the quantizer at `quantizer`.
    pub fn publish_delta_on(&self, from: u32, version: u32, quantizer: &Path) -> ReleaseManifest {
        self.publish_delta_with(from, version, Some(quantizer))
    }

    /// The quantizer a retrain of v`version`'s set moves to, as `retrain_ivf.py release`
    /// writes `<id>.quantizer.ivf.faiss`: centroids fitted again to v`version`'s vectors, the
    /// SQ ranges and encoding of v`from`'s base index kept. At
    /// `out/quantizer-v<version>.ivf.faiss`.
    pub fn retrain_quantizer(&self, from: u32, version: u32) -> PathBuf {
        let dir = self.out.join(format!("release-v{version}"));
        if !dir.exists() {
            build_release(
                &self.out,
                &self.model_path,
                self.identity(),
                version,
                &library(version),
            );
        }
        let segment = Segment::open(&dir.join("segment.oxv")).unwrap();
        let vectors: Vec<Vec<f32>> = keyed_vectors(&segment)
            .into_iter()
            .rev()
            .map(|(_, v)| v)
            .collect();
        let base_dir = self.out.join(format!("release-v{from}"));
        let base: ReleaseManifest = read_json(&base_dir.join("release.json"));
        let old =
            IvfLayout::open(&base_dir.join(format!("{}.ivf.faiss", base.segment_id))).unwrap();
        let quantizer = Quantizer {
            centroids: Quantizer::fit(&vectors, old.nlist()).centroids,
            ..Quantizer::of(&old)
        };
        let path = self.out.join(format!("quantizer-v{version}.ivf.faiss"));
        quantizer.write(&[], &path).unwrap();
        path
    }

    /// [`Self::publish_delta`], carrying a retrain of v`version`'s set to the quantizer at
    /// `quantizer` as the pipeline publishes one: its centroids, and each window of
    /// v`version`'s key file given the list the quantizer files its code in. `edit` changes the
    /// retrain's manifest first. Its three files are vouched for by the notes alone. Returns
    /// the retrain's manifest.
    pub fn publish_delta_with_retrain(
        &self,
        from: u32,
        version: u32,
        quantizer: &Path,
        edit: impl FnOnce(&mut Value),
    ) -> Value {
        let delta = self.publish_delta(from, version);
        let q = Quantizer::of(&IvfLayout::open(quantizer).unwrap());
        let segment =
            Segment::open(&self.out.join(format!("release-v{version}/segment.oxv"))).unwrap();
        let vectors: HashMap<u64, Vec<f32>> = keyed_vectors(&segment)
            .into_iter()
            .map(|(key, v)| (key as u64, v))
            .collect();
        let keys =
            line_keys::KeyFile::open(&self.out.join(format!("keys-v{version}.olk"))).unwrap();
        let mut assignment = Vec::new();
        for book in 0..keys.books().len() {
            keys.block(book).for_each(|_, _, key| {
                assignment.extend((nearest(&q, &vectors[&key]) as u16).to_le_bytes());
            });
        }
        let centroids: Vec<u8> = q.centroids.iter().flat_map(|x| x.to_le_bytes()).collect();
        let sq: Vec<u8> = q
            .vmin
            .iter()
            .chain(&q.vdiff)
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let id = sha256_hex(&centroids)[..32].to_string();
        let file = |suffix: &str, bytes: &[u8]| json!({"file": format!("{id}{suffix}"), "sha256": sha256_hex(bytes), "size": bytes.len()});
        let mut manifest = json!({
            "format": "otzaria-ivf-retrain",
            "formatVersion": 2,
            "retrainId": id,
            "identityDigest": delta.identity_digest,
            "libraryVersion": version,
            "keysSha256": hex(&keys.sha256()),
            "windows": keys.windows(),
            "d": q.d,
            "nlist": q.centroids.len() / q.d,
            "codes": "sq8",
            "byResidual": false,
            "rotated": false,
            "sqSha256": sha256_hex(&sq),
            "centroids": file(".centroids.f32", &centroids),
            "assignment": file(".assign.u16", &assignment),
        });
        edit(&mut manifest);
        let files = [
            (
                format!("{id}.retrain.json"),
                serde_json::to_vec_pretty(&manifest).unwrap(),
            ),
            (format!("{id}.centroids.f32"), centroids),
            (format!("{id}.assign.u16"), assignment),
        ];
        let dir = self.out.join(format!("delta-v{version}"));
        let mut extra = self.delta_assets(version);
        for (name, bytes) in &files {
            std::fs::write(dir.join(name), bytes).unwrap();
            extra.push((name.clone(), dir.join(name)));
        }
        let tag = self.delta_tag(version);
        let extra: Vec<(&str, PathBuf)> =
            extra.iter().map(|(n, p)| (n.as_str(), p.clone())).collect();
        publish(&self.github, &tag, &dir.join("release.json"), &extra, true);
        self.github.edit_release(&tag, |release| {
            let mut notes = release["body"].as_str().unwrap().to_string();
            for asset in release["assets"].as_array_mut().unwrap() {
                if let Some((name, bytes)) = files.iter().find(|(n, _)| asset["name"] == **n) {
                    asset.as_object_mut().unwrap().remove("digest");
                    notes += &format!("\n`{name}`, SHA-256 `{}`", sha256_hex(bytes));
                }
            }
            release["body"] = notes.into();
        });
        manifest
    }

    /// A delta release's key delta and extras delta.
    fn delta_assets(&self, version: u32) -> Vec<(String, PathBuf)> {
        vec![
            (
                line_keys::DELTA_FILE_NAME.to_string(),
                self.out.join(format!("keys-v{version}.kdelta")),
            ),
            (
                line_keys::extras::DELTA_FILE_NAME.to_string(),
                self.out.join(format!("keys-v{version}.okadelta")),
            ),
        ]
    }

    fn publish_delta_with(
        &self,
        from: u32,
        version: u32,
        quantizer: Option<&Path>,
    ) -> ReleaseManifest {
        let lines = library(version);
        if !self.out.join(format!("release-v{version}")).exists() {
            build_release(
                &self.out,
                &self.model_path,
                self.identity(),
                version,
                &lines,
            );
        }
        keys(&self.out, version, &lines, Some(from), false);
        let old = library(from);
        let added: Vec<(u64, String)> =
            lines.iter().filter(|l| !old.contains(l)).cloned().collect();
        let dir = self.out.join(format!("delta-v{version}"));
        let _ = std::fs::remove_dir_all(&dir);
        build_package(
            &self.out,
            &dir,
            &self.model_path,
            self.identity(),
            version,
            &added,
        );
        let base_dir = self.out.join(format!("release-v{from}"));
        let base: ReleaseManifest = read_json(&base_dir.join("release.json"));
        let base_layout = IvfLayout::open(&quantizer.map_or_else(
            || base_dir.join(format!("{}.ivf.faiss", base.segment_id)),
            Path::to_path_buf,
        ))
        .unwrap();
        let segment = Segment::open(&dir.join("segment.oxv")).unwrap();
        let index = dir.join(format!("{}.ivf.faiss", hex(&segment.segment_id())));
        index_of_segment(&segment, Some(&base_layout), 2, &index).unwrap();
        let release = dir.join("release.json");
        release_with_ivf(&release, &index, None, &release).unwrap();
        let mut manifest: ReleaseManifest = read_json(&release);
        manifest.kind = PackageKind::Delta;
        manifest.from_library_version = from;
        manifest.package_digest = manifest.package().digest();
        std::fs::write(&release, manifest.to_json()).unwrap();
        let extra = self.delta_assets(version);
        let extra: Vec<(&str, PathBuf)> =
            extra.iter().map(|(n, p)| (n.as_str(), p.clone())).collect();
        publish(
            &self.github,
            &self.delta_tag(version),
            &release,
            &extra,
            true,
        )
    }
}

/// The list `quantizer` files `x` in: the nearest centroid by inner product, the first of
/// equals, as [`Quantizer::write`] picks it.
fn nearest(quantizer: &Quantizer, x: &[f32]) -> usize {
    let d = quantizer.d;
    let mut best = (0, f32::NEG_INFINITY);
    for (list, centroid) in quantizer.centroids.chunks(d).enumerate() {
        let score: f32 = centroid.iter().zip(x).map(|(c, v)| c * v).sum();
        if score > best.1 {
            best = (list, score);
        }
    }
    best.0
}

/// The manifest published for v`version`'s base.
pub fn read_manifest(out: &Path, version: u32) -> ReleaseManifest {
    let dir = out.join(format!("release-v{version}"));
    let release: ReleaseManifest = read_json(&dir.join("release.json"));
    read_json(&dir.join(format!("{}.manifest.json", asset_stem(&release))))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Publishes the release at `release` (its IVF index beside it) under `tag`: the manifest
/// listing the compressed index, the index, and `extra` assets; the notes name the manifest's
/// SHA-256. Returns the manifest.
pub fn publish(
    github: &FakeGithub,
    tag: &str,
    release: &Path,
    extra: &[(&str, PathBuf)],
    prerelease: bool,
) -> ReleaseManifest {
    let dir = release.parent().unwrap();
    let manifest: ReleaseManifest = read_json(release);
    let stem = asset_stem(&manifest);
    let index = std::fs::read(dir.join(format!("{}.ivf.faiss", manifest.segment_id))).unwrap();
    let compressed = dir.join(format!("{stem}.ivf.faiss.zst"));
    std::fs::write(&compressed, zstd::encode_all(&index[..], 3).unwrap()).unwrap();
    let manifest_path = dir.join(format!("{stem}.manifest.json"));
    let (manifest, sha) = release_with_files(
        release,
        std::slice::from_ref(&compressed),
        "zstd",
        &manifest_path,
    )
    .unwrap();
    let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_string();
    let mut assets = vec![
        Asset::new(name(&manifest_path), std::fs::read(&manifest_path).unwrap()),
        Asset::new(name(&compressed), std::fs::read(&compressed).unwrap()),
    ];
    for (asset, path) in extra {
        assets.push(Asset::new(*asset, std::fs::read(path).unwrap()));
    }
    github.publish(
        tag,
        Some(format!(
            "Manifest: `{}`, SHA-256 `{sha}`",
            name(&manifest_path)
        )),
        assets,
        prerelease,
    );
    manifest
}

/// A base release of `lines` for `version`, at `out/release-v<version>`, with its IVF index.
pub fn build_release(
    out: &Path,
    model_path: &Path,
    model: ModelIdentity,
    version: u32,
    lines: &[(u64, String)],
) -> PathBuf {
    build_release_on(out, model_path, model, version, lines, None)
}

/// [`build_release`], the index built on the quantizer at `quantizer` when given.
pub fn build_release_on(
    out: &Path,
    model_path: &Path,
    model: ModelIdentity,
    version: u32,
    lines: &[(u64, String)],
    quantizer: Option<&Path>,
) -> PathBuf {
    let package_dir = out.join(format!("release-v{version}"));
    let _ = std::fs::remove_dir_all(&package_dir);
    build_package(out, &package_dir, model_path, model, version, lines);
    let segment = Segment::open(&package_dir.join("segment.oxv")).unwrap();
    let index = package_dir.join(format!("{}.ivf.faiss", hex(&segment.segment_id())));
    let on = quantizer.map(|path| IvfLayout::open(path).unwrap());
    index_of_segment(&segment, on.as_ref(), 2, &index).unwrap();
    let release = package_dir.join("release.json");
    release_with_ivf(&release, &index, None, &release).unwrap();
    package_dir
}

/// The builder's package of `lines` for `version` at `package_dir`.
fn build_package(
    out: &Path,
    package_dir: &Path,
    model_path: &Path,
    model: ModelIdentity,
    version: u32,
    lines: &[(u64, String)],
) {
    let name = package_dir.file_name().unwrap().to_str().unwrap();
    let identity_path = out.join(format!("corpus-identity-{name}.json"));
    let identity = CorpusIdentity {
        text: TextIdentity::with_line_text_version(4),
        library_version: version,
        library_release_tag: format!("v{version}-20261201000000"),
        document_id_scheme_version: 1,
    };
    std::fs::write(&identity_path, serde_json::to_vec(&identity).unwrap()).unwrap();
    let lines_path = out.join(format!("corpus-lines-{name}.jsonl"));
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
                    text: text.clone(),
                },
            })
            .unwrap()
                + "\n"
        })
        .collect();
    std::fs::write(&lines_path, body).unwrap();

    build(
        BuildRequest {
            output_path: package_dir.to_path_buf(),
            model_path: model_path.to_path_buf(),
            model,
            chunking: chunking(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            batch_size: 2,
            codec: Default::default(),
            allow_non_semantic_backend: true,
        },
        &JsonlCorpus::load(&identity_path, &lines_path).unwrap(),
    )
    .unwrap();
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The server's key file for `out/release-v<version>`, built from its segment's records
/// (`lines` as given to [`release`]) and published against `previous`'s, at
/// `out/keys-v<version>.olk`, and its key extras at `out/keys-v<version>.oka`; with
/// `previous`, their deltas from it at `out/keys-v<version>.kdelta` and `.okadelta`; with
/// `short_line`, [`SHORT_LINE`] too.
pub fn keys(
    out: &Path,
    version: u32,
    lines: &[(u64, String)],
    previous: Option<u32>,
    short_line: bool,
) {
    use line_keys::{delta, Extras, KeyFile, KeyFileWriter};
    let dir = out.join(format!("release-v{version}"));
    let segment = Segment::open(&dir.join("segment.oxv")).unwrap();
    let fresh = out.join(format!("keys-v{version}.fresh"));
    let mut w = KeyFileWriter::create(&fresh, version).unwrap();
    let mut ids: Vec<u64> = lines.iter().map(|(b, _)| *b).collect();
    ids.dedup();
    let mut aliases = Vec::new();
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
        if short_line && id == 1 {
            let owner = windows[2][0].1;
            aliases.push((owner ^ 1, owner));
        }
        let counts: Vec<u8> = windows.iter().map(|l| l.len() as u8).collect();
        let keys: Vec<u64> = windows.iter().flatten().map(|w| w.1).collect();
        let ordinals: Vec<u8> = windows.iter().flatten().map(|w| w.0).collect();
        w.add_book(id as i64, version, &counts, &keys, &ordinals)
            .unwrap();
    }
    let book = SHORT_LINE.0;
    for &(short, _) in &aliases {
        w.add_book(book as i64, version, &[1], &[short], &[0])
            .unwrap();
    }
    w.finish().unwrap();
    let published = out.join(format!("keys-v{version}.olk"));
    let fresh_file = KeyFile::open(&fresh).unwrap();
    let mut hashes: Vec<(i64, u64)> = lines
        .iter()
        .map(|(book, _)| (*book as i64, 1000 + *book))
        .collect();
    hashes.dedup();
    if short_line {
        hashes.push((book as i64, 1000 + book));
    }
    let extras = Extras::new(version, aliases, hashes);
    extras
        .write(&out.join(format!("keys-v{version}.oka")))
        .unwrap();
    match previous {
        None => {
            delta::publish(None, &fresh_file, &published).unwrap();
        }
        Some(previous) => {
            let old = KeyFile::open(&out.join(format!("keys-v{previous}.olk"))).unwrap();
            delta::publish(Some(&old), &fresh_file, &published).unwrap();
            let new = KeyFile::open(&published).unwrap();
            delta::build(&old, &new, &out.join(format!("keys-v{version}.kdelta"))).unwrap();
            let old = Extras::read(&out.join(format!("keys-v{previous}.oka"))).unwrap();
            line_keys::extras::build_delta(
                &old,
                &extras,
                &out.join(format!("keys-v{version}.okadelta")),
            )
            .unwrap();
        }
    }
    std::fs::remove_file(fresh).unwrap();
}
