//! The key extras from release directories: `simulate-device` keeps the set a device holds
//! after a chain, and `extras --set` on it is, byte for byte, the extras of the set the
//! engine's `simulate_device` installs.

use line_keys::Extras;
use otzaria_semantic_search::distribution::assemble::{
    assemble, fit_rot_i8i4, AssembleRequest, EpochChoice,
};
use otzaria_semantic_search::distribution::corpus::{
    CorpusIdentity, CorpusLine, CorpusLineRecord, JsonlCorpus,
};
use otzaria_semantic_search::distribution::gates::simulate_device;
use otzaria_semantic_search::distribution::ledger::Ledger;
use otzaria_semantic_search::distribution::package::PackageKind;
use otzaria_semantic_search::distribution::plan::{
    plan_from_corpus, read_embed_plan, EmbedManifest, Plan, PlanManifest, PlanRecord, PlanRecords,
    PlanRequest, BOOK_HASHES_FILE, RECORDS_FILE,
};
use otzaria_semantic_search::distribution::shard::{
    ShardManifest, ShardPolicy, WorkerInfo, KEYS_FILE, MODE_MOCK, SHARD_FORMAT,
    SHARD_FORMAT_VERSION, SHARD_MANIFEST_FILE, VECTORS_FILE,
};
use otzaria_semantic_search::distribution::warehouse::{Warehouse, WarehouseIdentity};
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage, TextIdentity};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_key-delta");
const DIM: u32 = 64;
const AT: &str = "2026-12-20T00:00:00Z";

fn key_delta(args: &[&Path]) -> String {
    let output = Command::new(BIN).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout).to_string()
        + &String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{args:?}:\n{text}");
    text
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Line `i`: eight Hebrew words, the first spelling `i`.
fn text(i: usize) -> String {
    let letter = |n: usize| char::from_u32(0x05D0 + (n % 22) as u32).unwrap();
    let mut words = vec![(0..4)
        .map(|d| letter(i / 22usize.pow(d) + d as usize))
        .collect()];
    words.extend((1..8).map(|w| (0..5).map(|k| letter(w * 5 + k)).collect::<String>()));
    words.join(" ")
}

fn unit_vector(seed: &[u8; 32]) -> Vec<f32> {
    let mut state = u64::from_le_bytes(seed[..8].try_into().unwrap()) | 1;
    let mut vector: Vec<f32> = (0..DIM)
        .map(|_| {
            (0..4)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .sum()
        })
        .collect();
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    vector.iter_mut().for_each(|x| *x /= norm);
    vector
}

/// Two releases' library: books of long lines, and short lines right after a line they embed
/// almost as (aliases), one short line first in its book (no alias).
fn library(version: u32) -> Vec<(&'static str, Vec<String>)> {
    let mut books = vec![
        ("id:1", (0..300).map(text).collect()),
        ("id:2", (300..600).map(text).collect()),
        (
            "id:3",
            vec![
                text(600),
                "שורה קצרה א".to_string(),
                text(601),
                text(602),
                "שורה קצרה ב".to_string(),
            ],
        ),
        (
            "id:4",
            vec!["שורה קצרה ג".to_string(), text(603), text(604)],
        ),
    ];
    if version > 1 {
        books.push(("id:5", vec![text(605), "שורה קצרה ד".to_string()]));
    }
    books
}

struct Machine {
    dir: PathBuf,
    chunking: ChunkerConfig,
    model: ModelIdentity,
    package: ModelPackage,
    warehouse: PathBuf,
}

impl Machine {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("key-delta-extras-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let chunking = ChunkerConfig {
            max_chunk_chars: 200,
            chunking_version: 2,
            window_chars: 16,
            window_overlap_chars: 4,
            max_windows_per_line: 3,
            ..ChunkerConfig::default()
        };
        let package = ModelPackage {
            checksum: "a".repeat(64),
            quantization: "fp32".to_string(),
        };
        let model = ModelIdentity {
            family_id: "otzaria-key-delta-family".to_string(),
            tokenizer_checksum: "b".repeat(64),
            embedding_dim: DIM,
            pooling: "in-graph".to_string(),
            max_tokens: 512,
            query_max_tokens: None,
            embedding_text_version: 1,
            normalization_version: 1,
            chunking_identity: chunking.identity(),
            query_packages: vec![package.clone()],
        };
        let warehouse = dir.join("warehouse");
        Warehouse::create(&warehouse, WarehouseIdentity::of(&model, &package)).unwrap();
        Self {
            dir,
            chunking,
            model,
            package,
            warehouse,
        }
    }

    /// Plan `version` against `previous`, with its books' source hashes, and add its vectors
    /// to the warehouse: each short line after a long one almost its neighbour's.
    fn plan(&self, version: u32, previous: Option<&Ledger>) -> Plan {
        let name = format!("v{version}");
        let identity = self.dir.join(format!("{name}-identity.json"));
        std::fs::write(
            &identity,
            serde_json::to_vec(&CorpusIdentity {
                text: TextIdentity::with_line_text_version(1),
                library_version: version,
                library_release_tag: format!("v{version}-20260930120000"),
                document_id_scheme_version: 1,
            })
            .unwrap(),
        )
        .unwrap();
        let books = library(version);
        let mut lines = String::new();
        let mut line_id = 0;
        for (book, texts) in &books {
            for text in texts {
                line_id += 1;
                let line = CorpusLine {
                    semantic_text: None,
                    semantic_notes: Vec::new(),
                    source_book_key: book.to_string(),
                    title: String::new(),
                    reference: String::new(),
                    section_id: 1,
                    segment: 0,
                    is_pdf: false,
                    line_hash: 0,
                    content_hash: 1,
                    facets: Vec::new(),
                    text: text.clone(),
                };
                lines += &serde_json::to_string(&CorpusLineRecord { line_id, line }).unwrap();
                lines.push('\n');
            }
        }
        let records = self.dir.join(format!("{name}-lines.jsonl"));
        std::fs::write(&records, lines).unwrap();
        let out = self.dir.join(format!("plan-{name}"));
        {
            let warehouse = Warehouse::open(&self.warehouse).unwrap();
            plan_from_corpus(
                &JsonlCorpus::load(&identity, &records).unwrap(),
                PlanRequest {
                    out_dir: out.clone(),
                    model: self.model.clone(),
                    chunking: self.chunking.clone(),
                    passage_package: self.package.clone(),
                    previous,
                    warehouse: Some(&warehouse),
                    created_at: AT.to_string(),
                },
            )
            .unwrap();
        }
        let shard = self.shard(&out, &self.dir.join(format!("shard-{name}")));
        Warehouse::open_for_append(&self.warehouse)
            .unwrap()
            .add_shards(
                Some(&out),
                &[shard],
                &ShardPolicy {
                    allow_non_semantic: true,
                },
                AT.to_string(),
            )
            .unwrap();
        let hashes: BTreeMap<String, u64> = books
            .iter()
            .enumerate()
            .map(|(i, (book, _))| (book.to_string(), 100 * u64::from(version) + i as u64))
            .collect();
        std::fs::write(
            out.join(BOOK_HASHES_FILE),
            serde_json::to_vec(&hashes).unwrap(),
        )
        .unwrap();
        let original = Plan::open(&out).unwrap().manifest;
        PlanManifest::write(
            &out,
            original.identity,
            original.library_version,
            original.library_release_tag,
            original.previous,
            original.counts,
            original.parity,
            original.created_at,
        )
        .unwrap();
        Plan::open(&out).unwrap()
    }

    fn shard(&self, plan: &Path, out: &Path) -> PathBuf {
        let records = PlanRecords::open(&plan.join(RECORDS_FILE)).unwrap();
        let first: Vec<PlanRecord> = records.iter().filter(|r| r.window == 0).collect();
        let near: HashMap<[u8; 32], [u8; 32]> = first
            .windows(2)
            .filter(|p| {
                p[1].short
                    && !p[0].short
                    && p[0].book == p[1].book
                    && p[1].ordinal == p[0].ordinal + 1
            })
            .map(|p| (p[1].sha256, p[0].sha256))
            .collect();
        let manifest = EmbedManifest::read(plan).unwrap();
        let (mut vectors, mut keys) = (Vec::new(), Vec::new());
        for record in read_embed_plan(plan, 0, u64::MAX).unwrap() {
            let (_, record) = record.unwrap();
            let sha: [u8; 32] = Sha256::digest(record.embedding_text.as_bytes()).into();
            keys.extend_from_slice(&sha);
            let vector = match near.get(&sha) {
                Some(neighbour) => {
                    let mut v = unit_vector(neighbour);
                    for (value, noise) in v.iter_mut().zip(unit_vector(&sha)) {
                        *value += 0.002 * noise;
                    }
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    v.iter().map(|x| x / norm).collect()
                }
                None => unit_vector(&sha),
            };
            for value in vector {
                vectors.extend_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::create_dir_all(out).unwrap();
        std::fs::write(out.join(VECTORS_FILE), &vectors).unwrap();
        std::fs::write(out.join(KEYS_FILE), &keys).unwrap();
        let records = (keys.len() / 32) as u64;
        let shard = ShardManifest {
            format: SHARD_FORMAT.to_string(),
            version: SHARD_FORMAT_VERSION,
            plan_sha256: manifest.plan_sha256,
            skip: 0,
            take: records,
            records,
            dim: DIM,
            vectors_sha256: hex(&Sha256::digest(&vectors)),
            keys_sha256: hex(&Sha256::digest(&keys)),
            model: manifest.model,
            passage_package: manifest.passage_package,
            worker: WorkerInfo {
                name: "test-worker".into(),
                version: "1".into(),
                device: "cpu".into(),
                ep: "cpu".into(),
                mode: MODE_MOCK.into(),
            },
            parity: None,
        };
        std::fs::write(
            out.join(SHARD_MANIFEST_FILE),
            serde_json::to_vec_pretty(&shard).unwrap(),
        )
        .unwrap();
        out.to_path_buf()
    }

    fn assemble(
        &self,
        plan: &Plan,
        kind: PackageKind,
        previous: Option<&Ledger>,
        epoch: EpochChoice,
        out: &str,
        threshold: Option<f32>,
    ) -> PathBuf {
        let warehouse = Warehouse::open(&self.warehouse).unwrap();
        assemble(&AssembleRequest {
            plan,
            warehouse: &warehouse,
            kind,
            previous,
            epoch,
            out_dir: self.dir.join(out),
            created_at: AT.to_string(),
            built_by: None,
            alias_threshold: threshold,
        })
        .unwrap()
        .out_dir
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn extras_of_a_release_chain_are_those_of_the_set_a_device_installs() {
    let machine = Machine::new();
    let p1 = machine.plan(1, None);
    let codec = fit_rot_i8i4(
        &Warehouse::open(&machine.warehouse).unwrap(),
        10_000,
        48,
        16,
    )
    .unwrap();
    let base = machine.assemble(
        &p1,
        PackageKind::Base,
        None,
        EpochChoice::Given(codec),
        "base",
        Some(0.99),
    );
    let ledger = Ledger::open(&base, Some(1)).unwrap();
    let p2 = machine.plan(2, Some(&ledger));
    let delta = machine.assemble(
        &p2,
        PackageKind::Delta,
        Some(&ledger),
        EpochChoice::Previous,
        "delta",
        None,
    );

    let at = |name: &str| machine.dir.join(name);
    let extras = |set: &str, version: &str, out: &str| {
        key_delta(&[
            Path::new("extras"),
            Path::new("--set"),
            &at(set),
            Path::new("--version"),
            Path::new(version),
            Path::new("--out"),
            &at(out),
        ]);
        std::fs::read(at(out)).unwrap()
    };
    for (chain, version, name) in [
        (vec![base.as_path()], "1", "base"),
        (vec![base.as_path(), delta.as_path()], "2", "chain"),
    ] {
        drop(simulate_device(&at(&format!("{name}-engine")), &chain).unwrap());
        let kept = at(&format!("{name}-cli"));
        let mut args: Vec<&Path> = vec![Path::new("simulate-device"), &kept];
        args.extend(&chain);
        assert!(key_delta(&args).contains(&format!("from {} release(s)", chain.len())));
        let engine = extras(
            &format!("{name}-engine"),
            version,
            &format!("{name}-engine.oka"),
        );
        let cli = extras(&format!("{name}-cli"), version, &format!("{name}-cli.oka"));
        assert_eq!(cli, engine, "{name}");
    }

    let v1 = Extras::read(&at("base-cli.oka")).unwrap();
    let v2 = Extras::read(&at("chain-cli.oka")).unwrap();
    assert_eq!((v1.aliases.len(), v1.book_hashes.len()), (2, 4));
    assert_eq!((v2.aliases.len(), v2.book_hashes.len()), (3, 5));
    assert!(v2
        .book_hashes
        .iter()
        .all(|&(id, hash)| hash == 200 + id as u64 - 1));

    // The delta the next release carries turns one into the other.
    key_delta(&[
        Path::new("extras-delta"),
        &at("base-cli.oka"),
        &at("chain-cli.oka"),
        &at("keys.okadelta"),
    ]);
    let applied = line_keys::extras::apply_delta(&v1, &at("keys.okadelta")).unwrap();
    assert_eq!(applied.sha256(), v2.sha256());
}
