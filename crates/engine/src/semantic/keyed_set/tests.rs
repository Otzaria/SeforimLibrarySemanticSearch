//! Keyed sets end to end: install, search, crash, compact, retrain, scrub.

use super::*;
use crate::semantic::ivf::fixture::{keyed_vectors, Quantizer};
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::reader::Segment as OxvSegment;
use crate::semantic::oxv::testing::{key, spec, write_segment, Random, TempDir, TestBook};
use crate::semantic::segment_set::install::{Step, CRASH_AT};
use crate::semantic::segment_set::{
    InstallExpectation, ReleaseIvf, ReleaseManifest, ReleaseSegment,
};
use crate::semantic::versioning::{test_identity, test_provenance, StoreIdentity};
use std::collections::{BTreeMap, BTreeSet};

const DIM: usize = 32;
const NLIST: usize = 4;

fn identity() -> IndexVersion {
    let mut identity = test_identity();
    identity.model.embedding_dim = DIM as u32;
    identity.store = StoreIdentity {
        backend_id: crate::semantic::segment_set::STORE_BACKEND_ID.to_string(),
        store_format_version: 2,
        vector_precision: "i8-sym-vec".to_string(),
        vector_normalization: None,
    };
    identity
}

fn expectation() -> InstallExpectation {
    InstallExpectation {
        identity: identity(),
        published_manifest_sha256: None,
    }
}

fn vector_of(n: u64) -> Vec<f32> {
    Random(n.wrapping_mul(0x9E37_79B9) ^ 0xABCD).unit(DIM)
}

fn value(n: u64) -> u64 {
    key(n).column_value()
}

/// A release of the texts `keys` (one book, `id:1`), its index on `base`'s quantizer for a
/// delta: the manifest, and the index file.
struct Release {
    manifest: String,
    index: PathBuf,
}

fn release(
    dir: &TempDir,
    version: u32,
    from: Option<u32>,
    keys: &[u64],
    base: Option<&IvfLayout>,
) -> Release {
    let kind = if from.is_some() {
        PackageKind::Delta
    } else {
        PackageKind::Base
    };
    let mut book = TestBook::named("id:1");
    for (hint, &n) in keys.iter().enumerate() {
        book.primary.push((key(n), hint as u32, vector_of(n)));
    }
    let mut spec = spec(kind, from.unwrap_or(0), version);
    spec.identity_digest = identity().identity_digest();
    let path = dir.join(&format!("{kind}-{version}.oxv"));
    let written = write_segment(&path, spec, Codec::i8_sym_vec(DIM).unwrap(), &[book], &[]);
    let mut manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        Codec::i8_sym_vec(DIM).unwrap().params_sha256(),
        test_provenance(),
        "2026-10-02T00:00:00Z".to_string(),
    );
    let segment = OxvSegment::open(&path).unwrap();
    let items = keyed_vectors(&segment);
    let quantizer = match base {
        Some(base) => Quantizer::of(base),
        None => Quantizer::fit(
            &items.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>(),
            NLIST,
        ),
    };
    let index = dir.join(&format!("{}.ivf.faiss", manifest.segment_id));
    quantizer.write(&items, &index).unwrap();
    let bytes = std::fs::read(&index).unwrap();
    manifest.ivf = Some(ReleaseIvf {
        index: ReleaseSegment {
            sha256: files::sha256_hex(&bytes),
            size: bytes.len() as u64,
        },
        nlist: NLIST as u32,
        rotation: None,
        base_segment_id: None,
    });
    Release {
        manifest: manifest.to_json(),
        index,
    }
}

fn install_release(
    dir: &Path,
    release: &Release,
) -> Result<crate::semantic::segment_set::ApplyReport, SemanticSearchError> {
    install(
        dir,
        &release.manifest,
        &IvfFiles {
            index: &release.index,
            rotation: None,
            index_verified: false,
        },
        &expectation(),
        &CancellationToken::new(),
    )
}

/// Which texts the lines hold: key → `(book, window)`s.
#[derive(Clone, Default)]
struct Lines(BTreeMap<u64, Vec<(String, u8)>>);

impl Lines {
    fn of(keys: &[(u64, &str, u8)]) -> Self {
        let mut lines = Self::default();
        for &(n, book, window) in keys {
            lines
                .0
                .entry(value(n))
                .or_default()
                .push((book.to_string(), window));
        }
        lines
    }
}

/// A catalog over the set's own ids: every code's newest copy of a key some line holds is
/// live, ordered by key.
struct TestCatalog {
    lines: Lines,
    newest: BTreeMap<u64, u32>,
    order: BTreeMap<u64, u32>,
    positions: u32,
}

impl TestCatalog {
    fn new(set: &KeyedSet, lines: &Lines) -> Self {
        let mut newest = BTreeMap::new();
        for seg in 0..set.segments.len() {
            for position in 0..set.segments[seg].starts[set.segments[seg].starts.len() - 1] {
                let key = set.key_at(seg as u16, position).unwrap();
                newest.insert(key, set.bases[seg] + position);
            }
        }
        let order = lines
            .0
            .keys()
            .enumerate()
            .map(|(i, &k)| (k, i as u32))
            .collect();
        Self {
            lines: lines.clone(),
            newest,
            order,
            positions: set.positions(),
        }
    }

    fn key_of(&self, position: u32) -> Option<u64> {
        self.newest
            .iter()
            .find(|(_, &p)| p == position)
            .map(|(&k, _)| k)
    }
}

impl KeyCatalog for TestCatalog {
    fn role(&self, key: u64) -> Option<u8> {
        self.lines.0.get(&key)?.iter().map(|(_, w)| *w).min()
    }

    fn admit(&self, books: &BookSet) -> Arc<Admitted> {
        let mut pairs = Vec::new();
        for (key, lines) in &self.lines.0 {
            let Some(&position) = self.newest.get(key) else {
                continue;
            };
            if let Some(window) = lines
                .iter()
                .filter(|(b, _)| books.contains(b))
                .map(|(_, w)| *w)
                .min()
            {
                pairs.push((position, window));
            }
        }
        Arc::new(Admitted::new(pairs))
    }

    fn is_live(&self, position: u32) -> bool {
        position < self.positions
            && self
                .key_of(position)
                .is_some_and(|k| self.lines.0.contains_key(&k))
    }

    fn dead(&self) -> u64 {
        (0..self.positions).filter(|&p| !self.is_live(p)).count() as u64
    }

    fn ordinal(&self, position: u32) -> Option<u32> {
        self.key_of(position)
            .and_then(|k| self.order.get(&k).copied())
    }

    fn windows(&self) -> u64 {
        self.lines.0.len() as u64
    }

    fn key_file_sha256(&self) -> [u8; 32] {
        [7; 32]
    }

    fn books(&self) -> u32 {
        1
    }
}

struct TestSource(Lines);

impl KeyCatalogSource for TestSource {
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        Ok(Arc::new(TestCatalog::new(set, &self.0)))
    }
}

fn open(dir: &Path, lines: &Lines) -> KeyedSet {
    let mut set = KeyedSet::open(dir).unwrap();
    let catalog = TestSource(lines.clone()).catalog(&set).unwrap();
    set.attach(catalog);
    set
}

const PENALTIES: Penalties = Penalties {
    window: 0.04,
    alias: 0.05,
};

fn search(set: &KeyedSet, n: u64, books: Option<&BookSet>) -> Vec<VectorHit> {
    set.search(
        &vector_of(n),
        10,
        books,
        PENALTIES,
        &CancellationToken::new(),
    )
    .unwrap()
}

/// `key(n)` as a hit names it: its first 8 bytes.
fn narrow_key(n: u64) -> ChunkKey {
    narrow(value(n))
}

#[test]
fn a_base_and_a_delta_install_and_answer_by_key_through_the_catalog() {
    let dir = TempDir::new("keyed_base_delta");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=40).collect::<Vec<_>>(), None);
    let report = install_release(&set_dir, &base).unwrap();
    assert_eq!((report.library_version, report.segments), (30, 1));
    assert!(is_keyed(&set_dir));

    // Text 3 is gone from every line; text 5 is now a line's second window.
    let mut held: Vec<(u64, &str, u8)> = (1..=40)
        .filter(|&n| n != 3)
        .map(|n| (n, "id:1", 0))
        .collect();
    held.retain(|&(n, _, _)| n != 5);
    held.push((5, "id:1", 1));
    let lines = Lines::of(&held);
    let set = open(&set_dir, &lines);
    assert_eq!(search(&set, 7, None)[0].key, narrow_key(7));
    assert!(search(&set, 3, None)
        .iter()
        .all(|hit| hit.key != narrow_key(3)));
    let hit = search(&set, 5, None)
        .into_iter()
        .find(|hit| hit.key == narrow_key(5))
        .unwrap();
    assert_eq!((hit.window, hit.applied_penalty), (1, 0.04));
    assert!(set.decode(0, 0, ChunkKey([0; 16])).is_none());

    // A delta of new texts on the base's quantizer; text 9 shipped again.
    let delta = release(&dir, 31, Some(30), &[41, 42, 9], Some(set.layout(0)));
    drop(set);
    assert_eq!(install_release(&set_dir, &delta).unwrap().segments, 2);
    assert!(install_release(&set_dir, &delta).unwrap().already_applied);
    let mut held = held.clone();
    held.extend([(41, "id:2", 0), (42, "id:1", 0)]);
    let lines = Lines::of(&held);
    let set = open(&set_dir, &lines);
    assert_eq!(set.info().library_version, 31);
    let hits = search(&set, 41, None);
    assert_eq!(hits[0].key, narrow_key(41));
    let nine = search(&set, 9, None);
    assert_eq!(
        nine.iter().filter(|hit| hit.key == narrow_key(9)).count(),
        1
    );
    assert_eq!(nine[0].seg, 1, "the newest copy serves");

    // A filter reaches only its books' codes, at the scores the codes have.
    let books: BookSet = ["id:2"].into_iter().collect();
    let filtered = search(&set, 41, Some(&books));
    assert_eq!(
        filtered.iter().map(|hit| hit.key).collect::<Vec<_>>(),
        vec![narrow_key(41)]
    );
    assert!((filtered[0].score - hits[0].score).abs() < 1e-4);
    let (seg, position) = (filtered[0].seg, filtered[0].slot);
    let decoded = set.decode(seg, position, key(41)).unwrap();
    let dot: f32 = decoded.iter().zip(vector_of(41)).map(|(a, b)| a * b).sum();
    assert!(
        (dot - filtered[0].score).abs() < 1e-3,
        "{dot} {}",
        filtered[0].score
    );
}

/// Another process's installs collect the generation an open — or `info` — has just read
/// `CURRENT` for: it reads the generation `CURRENT` names then.
#[test]
fn a_read_meeting_flips_that_collect_its_generation_takes_the_new_one() {
    let dir = TempDir::new("keyed_flips_mid_read");
    let set_dir = dir.join("set");
    let keys: Vec<u64> = (1..=40).collect();
    install_release(&set_dir, &release(&dir, 30, None, &keys, None)).unwrap();
    let flips = |versions: [u32; 2]| {
        let releases = versions.map(|version| release(&dir, version, None, &keys, None));
        let set_dir = set_dir.clone();
        let collected = generation_path(
            &set_dir,
            read_pointer(&set_dir, CURRENT).unwrap().unwrap().generation,
        );
        BETWEEN_READS.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                for release in &releases {
                    install_release(&set_dir, release).unwrap();
                }
                assert!(!collected.exists());
            }))
        });
    };

    flips([31, 32]);
    let set = KeyedSet::open_without_recovery(&set_dir).unwrap();
    assert_eq!(set.library_version(), 32);
    drop(set);
    flips([33, 34]);
    assert_eq!(info(&set_dir).unwrap().unwrap().library_version, 34);
}

#[test]
fn a_delta_that_does_not_apply_is_refused_before_anything_changes() {
    let dir = TempDir::new("keyed_refused");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=20).collect::<Vec<_>>(), None);
    let orphan = release(&dir, 31, Some(30), &(21..=30).collect::<Vec<_>>(), None);
    let error = install_release(&set_dir, &orphan).unwrap_err().to_string();
    assert!(error.contains("no base"), "{error}");
    install_release(&set_dir, &base).unwrap();
    let before = files::read_pointer(&set_dir, CURRENT).unwrap();
    // Trained on its own vectors: another quantizer.
    let error = install_release(&set_dir, &orphan).unwrap_err().to_string();
    assert!(error.contains("quantizer"), "{error}");
    let layout = IvfLayout::open(&dir.join(&format!(
        "{}.ivf.faiss",
        serde_json::from_str::<ReleaseManifest>(&base.manifest).unwrap().segment_id
    )))
    .unwrap();
    let gap = release(&dir, 33, Some(32), &[31], Some(&layout));
    let error = install_release(&set_dir, &gap).unwrap_err().to_string();
    assert!(error.contains("stands at 30"), "{error}");
    assert_eq!(files::read_pointer(&set_dir, CURRENT).unwrap(), before);
}

#[test]
fn a_crash_at_any_step_leaves_the_old_generation_or_the_new() {
    for step in [
        Step::Staged,
        Step::Moved,
        Step::GenerationWritten,
        Step::PreviousWritten,
        Step::CurrentFlipped,
    ] {
        let dir = TempDir::new("keyed_crash");
        let set_dir = dir.join("set");
        let base = release(&dir, 30, None, &(1..=20).collect::<Vec<_>>(), None);
        install_release(&set_dir, &base).unwrap();
        let layout = IvfLayout::open(
            &set_dir.join(
                &KeyedSet::open(&set_dir).unwrap().document.segments[0]
                    .index
                    .file,
            ),
        )
        .unwrap();
        let delta = release(&dir, 31, Some(30), &[21, 22], Some(&layout));
        CRASH_AT.with(|crash| crash.set(Some(step)));
        assert!(install_release(&set_dir, &delta).is_err(), "{step:?}");
        CRASH_AT.with(|crash| crash.set(None));
        let version = KeyedSet::open(&set_dir).unwrap().library_version();
        assert_eq!(
            version,
            if step == Step::CurrentFlipped { 31 } else { 30 },
            "{step:?}"
        );
        let again = install_release(&set_dir, &delta).unwrap();
        assert_eq!(again.library_version, 31, "{step:?}");
        let set = KeyedSet::open(&set_dir).unwrap();
        assert_eq!(set.positions(), 22, "{step:?}");
    }
}

#[test]
fn compaction_keeps_the_live_codes_in_the_catalog_s_order_and_answers_alike() {
    let dir = TempDir::new("keyed_compact");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=40).collect::<Vec<_>>(), None);
    install_release(&set_dir, &base).unwrap();
    let layout = IvfLayout::open(
        &set_dir.join(
            &KeyedSet::open(&set_dir).unwrap().document.segments[0]
                .index
                .file,
        ),
    )
    .unwrap();
    install_release(
        &set_dir,
        &release(&dir, 31, Some(30), &[41, 42, 9], Some(&layout)),
    )
    .unwrap();
    drop(layout);
    let held: Vec<(u64, &str, u8)> = (1..=42)
        .filter(|n| n % 4 != 0)
        .map(|n| (n, "id:1", 0))
        .collect();
    let lines = Lines::of(&held);
    let before = open(&set_dir, &lines);
    let queries = [1u64, 9, 13, 41];
    let answers: Vec<Vec<(ChunkKey, f32)>> = queries
        .iter()
        .map(|&q| {
            search(&before, q, None)
                .iter()
                .map(|h| (h.key, h.score))
                .collect()
        })
        .collect();
    drop(before);
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    let report = compact(
        &set_dir,
        &policy,
        &TestSource(lines.clone()),
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(report.compacted);
    assert_eq!(
        (report.vectors_before, report.vectors_after),
        (43, held.len() as u64)
    );
    let after = open(&set_dir, &lines);
    assert_eq!(after.document.segments.len(), 1);
    assert_eq!(after.document.segments[0].kind, PackageKind::Compacted);
    for (q, answer) in queries.iter().zip(&answers) {
        let now: Vec<(ChunkKey, f32)> = search(&after, *q, None)
            .iter()
            .map(|h| (h.key, h.score))
            .collect();
        assert_eq!(now.len(), answer.len());
        for ((k1, s1), (k2, s2)) in now.iter().zip(answer) {
            assert_eq!(k1, k2, "query {q}");
            assert!((s1 - s2).abs() < 1e-5);
        }
    }
    // Each list's codes follow the catalog's order: by key here.
    let layout = after.layout(0);
    for list in 0..layout.nlist() {
        let ids: Vec<u64> = layout.ids(list).iter().map(|id| id as u64).collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "list {list}");
    }
}

/// A retrain release for the set at `set_dir`: its centroids negated, window `w` of `lines`
/// given list `w % NLIST`.
struct Retrain {
    json: String,
    centroid_bytes: Vec<u8>,
    centroids: PathBuf,
    assignment: PathBuf,
}

impl Retrain {
    fn of(dir: &TempDir, layout: &IvfLayout, lines: &Lines) -> Self {
        let centroid_bytes: Vec<u8> = (0..NLIST)
            .flat_map(|list| layout.centroid(list))
            .flat_map(|x| (-x).to_le_bytes())
            .collect();
        let windows = lines.0.len();
        let assignment: Vec<u8> = (0..windows)
            .flat_map(|w| ((w % NLIST) as u16).to_le_bytes())
            .collect();
        std::fs::write(dir.join("c.f32"), &centroid_bytes).unwrap();
        std::fs::write(dir.join("a.u16"), &assignment).unwrap();
        let manifest = RetrainManifest {
            format: RETRAIN_FORMAT.to_string(),
            format_version: RETRAIN_FORMAT_VERSION,
            retrain_id: "r1".to_string(),
            identity_digest: identity().identity_digest_hex(),
            library_version: 30,
            keys_sha256: crate::semantic::versioning::hex(&[7; 32]),
            windows: windows as u64,
            d: DIM,
            nlist: NLIST,
            codes: "sq8".to_string(),
            by_residual: false,
            rotated: false,
            sq_sha256: files::sha256_hex(&layout.sq_bytes()),
            centroids: RetrainFile {
                file: "c.f32".to_string(),
                sha256: files::sha256_hex(&centroid_bytes),
                size: centroid_bytes.len() as u64,
            },
            assignment: RetrainFile {
                file: "a.u16".to_string(),
                sha256: files::sha256_hex(&assignment),
                size: assignment.len() as u64,
            },
        };
        Self {
            json: serde_json::to_string(&manifest).unwrap(),
            centroid_bytes,
            centroids: dir.join("c.f32"),
            assignment: dir.join("a.u16"),
        }
    }

    fn install(
        &self,
        set_dir: &Path,
        lines: &Lines,
        cancel: &CancellationToken,
    ) -> Result<RetrainReport, SemanticSearchError> {
        install_retrain_within(
            set_dir,
            &RetrainFiles {
                manifest_json: &self.json,
                centroids: &self.centroids,
                assignment: &self.assignment,
            },
            None,
            &TestSource(lines.clone()),
            cancel,
            200,
        )
    }
}

#[test]
fn a_retrain_moves_every_live_code_to_the_list_its_first_window_is_given() {
    let dir = TempDir::new("keyed_retrain");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=40).collect::<Vec<_>>(), None);
    install_release(&set_dir, &base).unwrap();
    let held: Vec<(u64, &str, u8)> = (1..=40)
        .filter(|n| n % 5 != 0)
        .map(|n| (n, "id:1", 0))
        .collect();
    let lines = Lines::of(&held);
    let set = open(&set_dir, &lines);
    let layout = set.layout(0);
    let retrain = Retrain::of(&dir, layout, &lines);
    let codes: BTreeMap<u64, Vec<u8>> = (0..NLIST)
        .flat_map(|list| {
            let ids: Vec<i64> = layout.ids(list).iter().collect();
            ids.into_iter()
                .enumerate()
                .map(move |(at, id)| (id as u64, layout.code(list, at).to_vec()))
        })
        .collect();
    drop(set);
    let report = retrain
        .install(&set_dir, &lines, &CancellationToken::new())
        .unwrap();
    assert!(!report.already_applied);
    assert_eq!((report.vectors, report.dropped), (held.len() as u64, 8));
    let after = open(&set_dir, &lines);
    let layout = after.layout(0);
    assert_eq!(layout.all_centroid_bytes(), &retrain.centroid_bytes[..]);
    let order: BTreeMap<u64, usize> = lines.0.keys().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut seen = BTreeSet::new();
    for list in 0..NLIST {
        for (at, id) in layout.ids(list).iter().enumerate() {
            let key = id as u64;
            assert_eq!(order[&key] % NLIST, list);
            assert_eq!(layout.code(list, at), &codes[&key][..]);
            seen.insert(key);
        }
    }
    assert_eq!(seen.len(), held.len());
    drop(after);
    let again = retrain
        .install(&set_dir, &lines, &CancellationToken::new())
        .unwrap();
    assert!(again.already_applied);
}

#[test]
fn a_scrub_condemns_a_damaged_index_and_the_set_falls_back() {
    let dir = TempDir::new("keyed_scrub");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=20).collect::<Vec<_>>(), None);
    install_release(&set_dir, &base).unwrap();
    let file = set_dir.join(
        &KeyedSet::open(&set_dir).unwrap().document.segments[0]
            .index
            .file,
    );
    let layout = IvfLayout::open(&file).unwrap();
    let delta = release(&dir, 31, Some(30), &[21], Some(&layout));
    drop(layout);
    install_release(&set_dir, &delta).unwrap();
    assert!(scrub(&set_dir, &CancellationToken::new()).is_ok());
    let delta_file = set_dir.join(
        &KeyedSet::open(&set_dir).unwrap().document.segments[1]
            .index
            .file,
    );
    let mut bytes = std::fs::read(&delta_file).unwrap();
    let last = bytes.len() - 9;
    bytes[last] ^= 0xFF;
    std::fs::write(&delta_file, &bytes).unwrap();
    assert!(scrub(&set_dir, &CancellationToken::new()).is_err());
    let set = KeyedSet::open(&set_dir).unwrap();
    assert!(set.info().recovered_from_previous);
    assert_eq!(set.library_version(), 30);
}

/// The set's one index file, its bytes changed near the end.
fn damage(set_dir: &Path) -> PathBuf {
    let set = KeyedSet::open(set_dir).unwrap();
    let file = set_dir.join(&set.document.segments[0].index.file);
    drop(set);
    let mut bytes = std::fs::read(&file).unwrap();
    let last = bytes.len() - 9;
    bytes[last] ^= 0xFF;
    std::fs::write(&file, &bytes).unwrap();
    file
}

fn staged(set_dir: &Path) -> Vec<String> {
    std::fs::read_dir(set_dir.join(files::STAGING_DIR))
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

/// A base of texts 1..=40, every fifth held by no line.
fn a_base(dir: &TempDir) -> (PathBuf, Release, Lines) {
    let set_dir = dir.join("set");
    let base = release(dir, 30, None, &(1..=40).collect::<Vec<_>>(), None);
    install_release(&set_dir, &base).unwrap();
    let held: Vec<(u64, &str, u8)> = (1..=40)
        .filter(|n| n % 5 != 0)
        .map(|n| (n, "id:1", 0))
        .collect();
    (set_dir, base, Lines::of(&held))
}

fn forced() -> CompactionPolicy {
    CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    }
}

/// The repair of a condemned index is its own release again: it opens.
#[test]
fn the_release_of_a_condemned_index_installed_again_opens() {
    let dir = TempDir::new("keyed_scrub_repair");
    let (set_dir, base, _) = a_base(&dir);
    damage(&set_dir);
    assert!(scrub(&set_dir, &CancellationToken::new()).is_err());
    assert!(KeyedSet::open(&set_dir).is_err());
    install_release(&set_dir, &base).unwrap();
    assert_eq!(KeyedSet::open(&set_dir).unwrap().library_version(), 30);
    assert_eq!(info(&set_dir).unwrap().unwrap().library_version, 30);
    scrub(&set_dir, &CancellationToken::new()).unwrap();
}

#[test]
fn a_compaction_or_a_retrain_of_a_damaged_index_is_refused() {
    let dir = TempDir::new("keyed_damaged_source");
    let (set_dir, _, lines) = a_base(&dir);
    let set = open(&set_dir, &lines);
    let retrain = Retrain::of(&dir, set.layout(0), &lines);
    drop(set);
    damage(&set_dir);
    let before = read_pointer(&set_dir, CURRENT).unwrap();
    let damaged = |error: SemanticSearchError| {
        assert!(
            matches!(
                error,
                SemanticSearchError::VectorStore(VectorStoreError::Corrupted { .. })
            ),
            "{error}"
        );
    };
    damaged(
        retrain
            .install(&set_dir, &lines, &CancellationToken::new())
            .unwrap_err(),
    );
    damaged(
        compact(
            &set_dir,
            &forced(),
            &TestSource(lines.clone()),
            &CancellationToken::new(),
        )
        .unwrap_err(),
    );
    assert_eq!(read_pointer(&set_dir, CURRENT).unwrap(), before);
}

/// A source whose catalogs cancel `token` at the first code whose order is asked for: while
/// the new index is written.
struct Cancelling(Lines, CancellationToken);

struct CancellingCatalog(TestCatalog, CancellationToken);

impl KeyCatalogSource for Cancelling {
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        Ok(Arc::new(CancellingCatalog(
            TestCatalog::new(set, &self.0),
            self.1.clone(),
        )))
    }
}

impl KeyCatalog for CancellingCatalog {
    fn role(&self, key: u64) -> Option<u8> {
        self.0.role(key)
    }
    fn admit(&self, books: &BookSet) -> Arc<Admitted> {
        self.0.admit(books)
    }
    fn is_live(&self, position: u32) -> bool {
        self.0.is_live(position)
    }
    fn dead(&self) -> u64 {
        self.0.dead()
    }
    fn ordinal(&self, position: u32) -> Option<u32> {
        self.1.cancel();
        self.0.ordinal(position)
    }
    fn windows(&self) -> u64 {
        self.0.windows()
    }
    fn key_file_sha256(&self) -> [u8; 32] {
        self.0.key_file_sha256()
    }
    fn books(&self) -> u32 {
        self.0.books()
    }
}

#[test]
fn a_compaction_stopped_while_it_writes_leaves_nothing_and_a_full_disk_says_so() {
    let dir = TempDir::new("keyed_stopped");
    let (set_dir, _, lines) = a_base(&dir);
    let before = read_pointer(&set_dir, CURRENT).unwrap();
    let token = CancellationToken::new();
    let error = compact(
        &set_dir,
        &forced(),
        &Cancelling(lines.clone(), token.clone()),
        &token,
    )
    .unwrap_err();
    assert!(matches!(error, SemanticSearchError::Cancelled), "{error}");
    assert_eq!(staged(&set_dir), Vec::<String>::new());

    let full = || crate::semantic::ivf::merge::DISK_FULL.with(|full| full.set(true));
    let told = |error: SemanticSearchError| {
        assert!(
            matches!(
                error,
                SemanticSearchError::Artifact(ArtifactError::InsufficientSpace { .. })
            ),
            "{error}"
        );
    };
    full();
    told(
        compact(
            &set_dir,
            &forced(),
            &TestSource(lines.clone()),
            &CancellationToken::new(),
        )
        .unwrap_err(),
    );
    let set = open(&set_dir, &lines);
    let retrain = Retrain::of(&dir, set.layout(0), &lines);
    drop(set);
    full();
    told(
        retrain
            .install(&set_dir, &lines, &CancellationToken::new())
            .unwrap_err(),
    );
    assert_eq!(staged(&set_dir), Vec::<String>::new());
    assert_eq!(read_pointer(&set_dir, CURRENT).unwrap(), before);
}

/// The new index's name is durable before a pointer names its generation.
#[cfg(unix)]
#[test]
fn a_compaction_and_a_retrain_flush_the_indexes_before_the_pointers_name_them() {
    use files::{Durable, JOURNAL};
    let dir = TempDir::new("keyed_durable");
    let (set_dir, _, lines) = a_base(&dir);
    let set = open(&set_dir, &lines);
    let retrain = Retrain::of(&dir, set.layout(0), &lines);
    drop(set);
    let segments = set_dir.join(SEGMENTS_DIR);
    let in_order = || {
        let steps = JOURNAL.with(|journal| journal.take());
        let named = |step: &Durable, wanted: &dyn Fn(&Path) -> bool| match step {
            Durable::Renamed(_, to) => wanted(to),
            _ => false,
        };
        let placed = steps
            .iter()
            .position(|step| {
                named(step, &|to| {
                    to.parent() == Some(segments.as_path())
                        && to.extension().is_some_and(|extension| extension == "faiss")
                })
            })
            .expect("an index is placed");
        let flushed = placed
            + steps[placed..]
                .iter()
                .position(|step| matches!(step, Durable::Dir(at) if *at == segments))
                .expect("segments/ is flushed after it");
        let flipped = steps
            .iter()
            .position(|step| named(step, &|to| to == set_dir.join(CURRENT)))
            .expect("CURRENT is flipped");
        assert!(flushed < flipped, "{steps:?}");
    };
    JOURNAL.with(|journal| journal.take());
    retrain
        .install(&set_dir, &lines, &CancellationToken::new())
        .unwrap();
    in_order();
    compact(
        &set_dir,
        &forced(),
        &TestSource(lines),
        &CancellationToken::new(),
    )
    .unwrap();
    in_order();
}

/// The codes no line holds take places among the candidates; live ones past them are found.
#[test]
fn dead_codes_nearest_the_query_do_not_crowd_out_the_live_ones() {
    let dir = TempDir::new("keyed_dead_nearest");
    let set_dir = dir.join("set");
    let keys: Vec<u64> = (1..=200).collect();
    install_release(&set_dir, &release(&dir, 30, None, &keys, None)).unwrap();
    let all: Vec<(u64, &str, u8)> = keys.iter().map(|&n| (n, "id:1", 0)).collect();
    let set = open(&set_dir, &Lines::of(&all));
    let ranked: Vec<ChunkKey> = set
        .search(
            &vector_of(7),
            200,
            None,
            PENALTIES,
            &CancellationToken::new(),
        )
        .unwrap()
        .iter()
        .map(|hit| hit.key)
        .collect();
    assert_eq!(ranked.len(), 200);
    drop(set);
    // k = 10 asks for 74 candidates: the nearest 100 are all dead.
    let held: Vec<(u64, &str, u8)> = all
        .into_iter()
        .filter(|&(n, _, _)| !ranked[..100].contains(&narrow_key(n)))
        .collect();
    let set = open(&set_dir, &Lines::of(&held));
    let found: Vec<ChunkKey> = search(&set, 7, None).iter().map(|hit| hit.key).collect();
    assert_eq!(found, ranked[100..110]);
}

/// A wide filter's codes, taken from the probed lists, are the ones a narrow filter scores,
/// when every list is probed.
#[test]
fn a_wide_filter_over_every_list_finds_what_an_exact_one_does() {
    let dir = TempDir::new("keyed_wide_filter");
    let (set_dir, _, _) = a_base(&dir);
    let layout = IvfLayout::open(
        &set_dir.join(
            &KeyedSet::open(&set_dir).unwrap().document.segments[0]
                .index
                .file,
        ),
    )
    .unwrap();
    let delta = release(&dir, 31, Some(30), &[41, 42, 43, 44], Some(&layout));
    drop(layout);
    install_release(&set_dir, &delta).unwrap();
    let held: Vec<(u64, &str, u8)> = (1..=44)
        .map(|n| (n, if n % 3 == 0 { "id:2" } else { "id:1" }, 0))
        .collect();
    let set = open(&set_dir, &Lines::of(&held));
    let books: BookSet = ["id:2"].into_iter().collect();
    let admitted = set.catalog().unwrap().admit(&books);
    let found = |exact_max: usize| -> Vec<(u64, u16, u32, f32)> {
        set.search_admitted(
            &vector_of(9),
            &admitted,
            PENALTIES,
            exact_max,
            &CancellationToken::new(),
        )
        .unwrap()
        .iter()
        .map(|found| (found.key, found.seg, found.position, found.score))
        .collect()
    };
    let exact = found(EXACT_FILTER_MAX);
    assert_eq!(exact.len(), (1..=44).filter(|n| n % 3 == 0).count());
    assert_eq!(found(0), exact);
}

/// A download the host has verified is not read again to hash it: only its size is checked.
#[test]
fn an_index_the_host_verified_is_checked_by_its_size() {
    let dir = TempDir::new("keyed_verified");
    let set_dir = dir.join("set");
    let base = release(&dir, 30, None, &(1..=20).collect::<Vec<_>>(), None);
    let incoming = set_dir.join(files::INCOMING_DIR);
    std::fs::create_dir_all(&incoming).unwrap();
    let index = incoming.join("index");
    let install_verified = |index_verified: bool| {
        install(
            &set_dir,
            &base.manifest,
            &IvfFiles {
                index: &index,
                rotation: None,
                index_verified,
            },
            &expectation(),
            &CancellationToken::new(),
        )
    };
    let mut bytes = std::fs::read(&base.index).unwrap();
    bytes.push(0);
    std::fs::write(&index, &bytes).unwrap();
    assert!(install_verified(true).is_err(), "a byte too many");
    // The last code's id changed: only a read of the bytes tells.
    bytes.pop();
    let last = bytes.len() - 9;
    bytes[last] ^= 0x01;
    std::fs::write(&index, &bytes).unwrap();
    assert!(install_verified(false).is_err());
    install_verified(true).unwrap();
}

#[test]
fn info_counts_the_dead_codes_it_is_told_of() {
    let dir = TempDir::new("keyed_info_dead");
    let (set_dir, _, lines) = a_base(&dir);
    let told = info_counting(&set_dir, &|generation, vectors| {
        assert!(generation.join(SET_FILE).exists());
        assert_eq!(vectors, 40);
        Some(8)
    })
    .unwrap()
    .unwrap();
    assert_eq!(&told, open(&set_dir, &lines).info());
    assert!(told.needs_compaction);
}

/// Damage is what an install repairs: a file gone, cut short, or not an index. A file the
/// system will not open says nothing of what is installed.
#[cfg(unix)]
#[test]
fn a_file_the_system_refuses_is_not_damage() {
    let dir = TempDir::new("keyed_refused_file");
    let (set_dir, _, _) = a_base(&dir);
    let set = KeyedSet::open(&set_dir).unwrap();
    let index = set_dir.join(&set.document.segments[0].index.file);
    let document = set_dir.join(&set.pointer.set);
    drop(set);
    let failure = || KeyedSet::open_without_recovery(&set_dir).err().unwrap();
    // A link to itself: neither missing nor readable, whoever asks.
    let refuse = |path: &Path| {
        std::fs::remove_file(path).unwrap();
        std::os::unix::fs::symlink(path, path).unwrap();
    };
    let restore = |path: &Path, bytes: &[u8]| {
        let _ = std::fs::remove_file(path);
        std::fs::write(path, bytes).unwrap();
    };
    let refused = |error: SemanticSearchError| {
        assert!(!error.is_damage(), "{error}");
        assert!(
            matches!(
                error,
                SemanticSearchError::Artifact(ArtifactError::Io { .. })
            ),
            "{error}"
        );
    };

    let whole = std::fs::read(&index).unwrap();
    refuse(&index);
    refused(failure());
    std::fs::remove_file(&index).unwrap();
    assert!(failure().is_damage(), "missing");
    restore(&index, &whole[..whole.len() - 1]);
    assert!(failure().is_damage(), "cut short");
    restore(&index, &vec![b'x'; whole.len()]);
    assert!(failure().is_damage(), "not an index");
    restore(&index, &whole);
    KeyedSet::open_without_recovery(&set_dir).unwrap();

    for path in [document, set_dir.join(CURRENT)] {
        let whole = std::fs::read(&path).unwrap();
        refuse(&path);
        refused(failure());
        refused(info(&set_dir).unwrap_err());
        restore(&path, b"{}");
        assert!(failure().is_damage());
        assert!(info(&set_dir).unwrap_err().is_damage());
        restore(&path, &whole);
        KeyedSet::open_without_recovery(&set_dir).unwrap();
    }
}

/// A source whose kept catalog lost a line's code, as one over a damaged file does; the
/// checked one has it.
struct Damaged(Lines, Lines);

impl KeyCatalogSource for Damaged {
    fn catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        TestSource(self.0.clone()).catalog(set)
    }

    fn checked_catalog(&self, set: &KeyedSet) -> Result<Arc<dyn KeyCatalog>, String> {
        TestSource(self.1.clone()).catalog(set)
    }
}

#[test]
fn a_compaction_drops_only_what_the_checked_catalog_calls_dead() {
    let dir = TempDir::new("keyed_checked_catalog");
    let (set_dir, _, lines) = a_base(&dir);
    let mut fewer = lines.clone();
    fewer.0.remove(&value(7)).unwrap();
    let source = Damaged(fewer, lines.clone());
    let report = compact(&set_dir, &forced(), &source, &CancellationToken::new()).unwrap();
    assert_eq!(report.vectors_after, lines.0.len() as u64);
    let set = open(&set_dir, &lines);
    assert_eq!(search(&set, 7, None)[0].key, narrow_key(7));
}

/// A retrain needs room for the indexes it writes, and none when it is already applied.
#[test]
fn a_retrain_without_room_is_refused_unless_it_is_already_applied() {
    use crate::semantic::segment_set::space::set_available_for_tests;
    let dir = TempDir::new("keyed_retrain_space");
    let (set_dir, _, lines) = a_base(&dir);
    let set = open(&set_dir, &lines);
    let retrain = Retrain::of(&dir, set.layout(0), &lines);
    let size = set.document.segments[0].index.size;
    drop(set);
    let install = || retrain.install(&set_dir, &lines, &CancellationToken::new());
    set_available_for_tests(Some(size - 1));
    let error = install().unwrap_err();
    assert!(
        matches!(
            error,
            SemanticSearchError::Artifact(ArtifactError::InsufficientSpace { needed, available })
                if needed == size && available == size - 1
        ),
        "{error}"
    );
    assert_eq!(staged(&set_dir), Vec::<String>::new());
    set_available_for_tests(None);
    assert!(!install().unwrap().already_applied);
    set_available_for_tests(Some(0));
    let again = install();
    set_available_for_tests(None);
    assert!(again.unwrap().already_applied);
}
