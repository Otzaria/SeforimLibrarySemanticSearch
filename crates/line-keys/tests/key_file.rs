//! The key file, its deltas, the key directory and the resolver over a small fixture library,
//! end to end: two library versions written by the server's writer, the delta between them
//! built and applied, a generation's directory built over them, and a scan's hits resolved.

use line_keys::directory::{self, KeyDirectory, Source, ALIAS, NONE};
use line_keys::{delta, Extras, KeyFile, KeyFileResolver, KeyFileWriter};
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
use otzaria_semantic_search::semantic::ivf::fixture::Quantizer;
use otzaria_semantic_search::semantic::ivf::layout::IvfLayout;
use otzaria_semantic_search::semantic::keyed_set::KeyCatalog;
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, ResolvedLine, VectorHit,
};
use otzaria_semantic_search::semantic::types::SearchFilters;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "line-keys-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A line: its windows as `(ordinal, key)`.
type Line = Vec<(u8, u64)>;

fn write(path: &Path, version: u32, books: &[(i64, Vec<Line>)]) -> line_keys::KeyFileSummary {
    let mut w = KeyFileWriter::create(path, version).unwrap();
    for (id, lines) in books {
        let counts: Vec<u8> = lines.iter().map(|l| l.len() as u8).collect();
        let keys: Vec<u64> = lines.iter().flatten().map(|w| w.1).collect();
        let ordinals: Vec<u8> = lines.iter().flatten().map(|w| w.0).collect();
        w.add_book(*id, version, &counts, &keys, &ordinals).unwrap();
    }
    w.finish().unwrap()
}

/// A line of one window keyed `k`, of `n` windows from `k`, or no window.
fn one(k: u64) -> Line {
    vec![(0, k)]
}

fn many(k: u64, n: u8) -> Line {
    (0..n).map(|w| (w, k + u64::from(w))).collect()
}

fn key(v: u64) -> ChunkKey {
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&v.to_be_bytes());
    ChunkKey(k)
}

fn hit(k: u64, score: f32) -> VectorHit {
    VectorHit {
        window_penalty: 0.05,
        applied_penalty: 0.0,
        score,
        key: key(k),
        records: Vec::new(),
        window: 0,
        seg: 0,
        slot: 0,
    }
}

/// An index of `ids`, in this order, at `dir/name`.
fn index(dir: &Dir, name: &str, ids: &[u64]) -> IvfLayout {
    let items: Vec<(i64, Vec<f32>)> = ids
        .iter()
        .map(|&id| {
            let x = (id % 97) as f32 / 97.0;
            (id as i64, vec![x, 1.0 - x, 0.5, x * x])
        })
        .collect();
    let mut quantizer =
        Quantizer::fit(&items.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>(), 2);
    quantizer.centroids = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let path = dir.at(name);
    quantizer.write(&items, &path).unwrap();
    IvfLayout::open(&path).unwrap()
}

/// The directory of `segments` (each its ids) over the key file at `keys` and `extras`.
fn directory(dir: &Dir, keys: &Path, extras: &Extras, segments: &[Vec<u64>]) -> Arc<KeyDirectory> {
    let layouts: Vec<IvfLayout> = segments
        .iter()
        .enumerate()
        .map(|(seg, ids)| index(dir, &format!("seg{seg}.ivf.faiss"), ids))
        .collect();
    let names: Vec<String> = (0..segments.len())
        .map(|seg| format!("{seg:032x}"))
        .collect();
    let sources: Vec<Source<'_>> = layouts
        .iter()
        .zip(&names)
        .map(|(layout, id)| Source { id, layout })
        .collect();
    let file = Arc::new(KeyFile::open(keys).unwrap());
    let out = dir.at("keys.okd");
    let _ = std::fs::remove_file(&out);
    Arc::new(KeyDirectory::open_or_build(&out, file, extras, &sources).unwrap())
}

/// Every key the key file at `path` holds, each once.
fn all_keys(path: &Path) -> Vec<u64> {
    let file = KeyFile::open(path).unwrap();
    let mut keys: Vec<u64> = (0..file.books().len())
        .flat_map(|b| file.block(b).keys.to_vec())
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

fn places(lines: &[ResolvedLine]) -> Vec<(u32, String, u64, u8)> {
    lines
        .iter()
        .map(|l| (l.hit, l.file_path.clone(), l.segment, l.window))
        .collect()
}

fn library_v1() -> Vec<(i64, Vec<Line>)> {
    vec![
        (1, (0..200).map(|i| one(1000 + i)).collect()),
        (
            2,
            vec![
                one(2000),
                vec![],
                many(2100, 3),
                one(2001),
                one(1005),
                one(2002),
            ],
        ),
        (3, (0..50).map(|i| one(3000 + i)).collect()),
        (7, vec![]),
    ]
}

fn library_v2() -> Vec<(i64, Vec<Line>)> {
    let mut b1: Vec<Line> = (0..200).map(|i| one(1000 + i)).collect();
    // Lines 50..60 move to the end, two lines are edited and three inserted.
    let moved: Vec<Line> = b1.drain(50..60).collect();
    b1.extend(moved);
    b1[10] = one(9010);
    b1[120] = many(9120, 4);
    b1.splice(5..5, [one(9001), vec![], one(9002)]);
    vec![
        (1, b1),
        (
            2,
            vec![
                one(2000),
                vec![],
                many(2100, 3),
                one(2001),
                one(1005),
                one(2002),
            ],
        ),
        // Book 3 is removed, book 4 added with a text of book 1.
        (4, vec![one(4000), one(1150), one(4001)]),
        (7, vec![]),
    ]
}

#[test]
fn the_file_reads_back_what_was_written() {
    let dir = Dir::new("roundtrip");
    let path = dir.at("v1.olk");
    let summary = write(&path, 41, &library_v1());
    let file = KeyFile::open(&path).unwrap();
    file.verify().unwrap();
    assert_eq!(file.sha256(), summary.sha256);
    assert_eq!(file.library_version(), 41);
    assert_eq!(file.books().len(), 4);
    assert_eq!(file.lines(), 200 + 6 + 50);
    assert_eq!(file.windows(), 200 + 7 + 50);
    let b2 = file.block(file.find(2).unwrap());
    assert_eq!(b2.windows(2), 1..4);
    assert_eq!(b2.windows(1), 1..1);
    assert_eq!(b2.window_of(2, 2102), Some(2));
    assert_eq!(b2.first_key(1), None);
    assert_eq!(b2.first_key(3), Some(2001));
    let b1 = file.block(file.find(1).unwrap());
    assert_eq!(b1.windows(130), 130..131);
    assert_eq!(b1.window_of(199, 1199), Some(0));
    assert!(file.find(5).is_none());
    assert_eq!(file.block(file.find(7).unwrap()).lines(), 0);
}

#[test]
fn a_damaged_file_is_refused() {
    let dir = Dir::new("damaged");
    let path = dir.at("v1.olk");
    write(&path, 41, &library_v1());
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[40] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(KeyFile::open(&path).unwrap().verify().is_err());
    // A table that does not end at the footer is refused at open; a count that disagrees
    // with its windows empties its book and fails verification.
    let len = bytes.len();
    let mut table = bytes.clone();
    table[len - 64] ^= 0x40;
    std::fs::write(&path, &table).unwrap();
    assert!(KeyFile::open(&path).is_err());
    let at = 16 + 200 * 8 + 4 * 4;
    bytes[at] = 2;
    let len = bytes.len();
    let _ = len;
    std::fs::write(&path, &bytes).unwrap();
    let file = KeyFile::open(&path).unwrap();
    assert_eq!(file.block(0).lines(), 0);
    assert_eq!(file.block(1).lines(), 6);
    assert!(file.verify().is_err());
    let writer = KeyFileWriter::create(&dir.at("bad.olk"), 1).unwrap();
    let mut writer = writer;
    writer.add_book(5, 1, &[1], &[1], &[0]).unwrap();
    assert!(writer.add_book(5, 1, &[], &[], &[]).is_err());
    assert!(writer.add_book(6, 1, &[2], &[1], &[0]).is_err());
    assert!(writer.add_book(7, 2, &[], &[], &[]).is_err());
}

fn library_v3() -> Vec<(i64, Vec<Line>)> {
    let mut books = library_v2();
    books[2].1.push(one(4002));
    books.push((9, vec![one(9900)]));
    books
}

/// Publishes `books` as library `version` against the previous published file.
fn publish(
    dir: &Dir,
    name: &str,
    version: u32,
    books: &[(i64, Vec<Line>)],
    previous: Option<&str>,
) -> delta::Published {
    let fresh = dir.at(&format!("{name}.fresh"));
    write(&fresh, version, books);
    let fresh = KeyFile::open(&fresh).unwrap();
    let previous = previous.map(|p| KeyFile::open(&dir.at(p)).unwrap());
    delta::publish(previous.as_ref(), &fresh, &dir.at(name)).unwrap()
}

fn bytes(dir: &Dir, name: &str) -> Vec<u8> {
    std::fs::read(dir.at(name)).unwrap()
}

#[test]
fn a_delta_turns_one_release_into_the_next_byte_for_byte() {
    let dir = Dir::new("delta");
    let p1 = publish(&dir, "k41", 41, &library_v1(), None);
    assert_eq!(
        (p1.unchanged, p1.changed, p1.added, p1.removed),
        (0, 0, 4, 0)
    );
    let p2 = publish(&dir, "k42", 42, &library_v2(), Some("k41"));
    assert_eq!(
        (p2.unchanged, p2.changed, p2.added, p2.removed),
        (2, 1, 1, 1)
    );
    let p3 = publish(&dir, "k43", 43, &library_v3(), Some("k42"));
    assert_eq!(
        (p3.unchanged, p3.changed, p3.added, p3.removed),
        (3, 1, 1, 0)
    );
    let open = |name: &str| KeyFile::open(&dir.at(name)).unwrap();
    let release = |f: &KeyFile, id| f.books()[f.find(id).unwrap()].release;
    let k42 = open("k42");
    k42.verify().unwrap();
    assert_eq!(
        (
            release(&k42, 1),
            release(&k42, 2),
            release(&k42, 4),
            release(&k42, 7)
        ),
        (42, 41, 42, 41)
    );

    let s = delta::build(&open("k41"), &k42, &dir.at("d42")).unwrap();
    assert_eq!((s.removed, s.added, s.changed), (1, 1, 1));
    // Only the inserted and edited lines of book 1, and book 4, carry keys.
    assert_eq!(s.new_lines, 3 + 2 + 3);
    assert_eq!(s.new_windows, 2 + 1 + 4 + 3);
    assert_eq!(s.copied_lines, 200 - 2);
    assert_eq!(s.bytes, bytes(&dir, "d42").len() as u64);
    assert_eq!(s.sha256, delta::sha256_of(&dir.at("d42")).unwrap());
    assert!(s.bytes < 300, "{s:?}");
    let a = delta::apply(&dir.at("k41"), &dir.at("d42"), &dir.at("a42")).unwrap();
    assert_eq!(
        (a.library_version, a.copied_books, a.rebuilt_books),
        (42, 2, 2)
    );
    assert_eq!(bytes(&dir, "a42"), bytes(&dir, "k42"));

    // A chain: the applied file takes the next delta.
    delta::build(&k42, &open("k43"), &dir.at("d43")).unwrap();
    delta::apply(&dir.at("a42"), &dir.at("d43"), &dir.at("a43")).unwrap();
    assert_eq!(bytes(&dir, "a43"), bytes(&dir, "k43"));

    // Only between consecutive published files, and only forward.
    assert!(delta::build(&open("k41"), &open("k43"), &dir.at("x")).is_err());
    assert!(delta::build(&k42, &open("k41"), &dir.at("x")).is_err());
    // An unpublished file is all new books: a valid, larger delta.
    let fresh = KeyFile::open(&dir.at("k43.fresh")).unwrap();
    let all = delta::build(&k42, &fresh, &dir.at("d43-fresh")).unwrap();
    assert_eq!(all.changed + all.added, 5);
    delta::apply(&dir.at("k42"), &dir.at("d43-fresh"), &dir.at("a43-fresh")).unwrap();
    assert_eq!(bytes(&dir, "a43-fresh"), bytes(&dir, "k43.fresh"));

    // Not onto another file, and not from a damaged delta; neither leaves a file behind.
    assert!(delta::apply(&dir.at("k42"), &dir.at("d42"), &dir.at("bad")).is_err());
    let mut damaged = bytes(&dir, "d42");
    let at = damaged.len() - 40;
    damaged[at] ^= 1;
    std::fs::write(dir.at("d42"), &damaged).unwrap();
    assert!(delta::apply(&dir.at("k41"), &dir.at("d42"), &dir.at("bad")).is_err());
    assert!(!dir.at("bad").exists() && !dir.at("bad.tmp").exists());
}

#[test]
fn an_unchanged_library_has_an_empty_delta() {
    let dir = Dir::new("same");
    publish(&dir, "a", 41, &library_v1(), None);
    let p = publish(&dir, "b", 42, &library_v1(), Some("a"));
    assert_eq!(p.unchanged, 4);
    let (a, b) = (
        KeyFile::open(&dir.at("a")).unwrap(),
        KeyFile::open(&dir.at("b")).unwrap(),
    );
    let s = delta::build(&a, &b, &dir.at("d")).unwrap();
    assert_eq!(s.bytes, 88 + 32);
    delta::apply(&dir.at("a"), &dir.at("d"), &dir.at("c")).unwrap();
    assert_eq!(bytes(&dir, "c"), bytes(&dir, "b"));
}

fn resolver(dir: &Dir) -> KeyFileResolver {
    let path = dir.at("v2");
    write(&path, 42, &library_v2());
    let keys = all_keys(&path);
    let extras = Extras::new(42, Vec::new(), Vec::new());
    KeyFileResolver::new(directory(dir, &path, &extras, &[keys]), 5)
}

#[test]
fn a_hit_resolves_to_every_line_that_holds_its_key_in_the_admitted_books() {
    let dir = Dir::new("resolve");
    let r = resolver(&dir);
    assert_eq!(r.library_version(), 42);
    let cancel = CancellationToken::new();
    let hits = vec![
        hit(1007, 0.9),
        // In book 1, and in book 4 since.
        hit(1150, 0.7),
        // A later window of a line.
        hit(2101, 0.6),
        // Nowhere any more.
        hit(3007, 0.5),
    ];
    let lines = r.resolve(&hits, None, &cancel).unwrap();
    assert_eq!(
        places(&lines),
        vec![
            (0, "id:1".into(), 10, 0),
            (1, "id:1".into(), 150 - 10 + 3, 0),
            (1, "id:4".into(), 1, 0),
            (2, "id:2".into(), 2, 1),
        ]
    );
    assert_eq!(lines[0].line_id, 1 << 32 | 10);
    assert_eq!(lines[0].line_hash, 1007);
    // Under a filter, only its books.
    let filters = SearchFilters {
        book_paths: Some(vec!["id:4".into()]),
        ..SearchFilters::default()
    };
    let lines = r.resolve(&hits, Some(&filters), &cancel).unwrap();
    assert_eq!(places(&lines), vec![(1, "id:4".into(), 1, 0)]);
    let admitted = r.admissible_books(Some(&filters)).unwrap().unwrap();
    assert!(admitted.contains("id:4") && admitted.len() == 1);
    // Facets are the host's.
    let facets = SearchFilters {
        facets: Some(vec!["/x".into()]),
        ..SearchFilters::default()
    };
    assert!(r.resolve(&hits, Some(&facets), &cancel).is_err());
    let r = r.with_admission(Box::new(|_| Ok(Some(vec![1]))));
    let lines = r.resolve(&hits[..2], Some(&facets), &cancel).unwrap();
    assert_eq!(lines.len(), 2);
}

/// Book 1: key 5 on lines 0, 3, 9 and every line from 20 to 79; lines 4 and 30 hold short
/// text 77, whose vector is 88's (line 5).
fn repeats(dir: &Dir) -> (PathBuf, Extras) {
    let path = dir.at("lib");
    let mut b1: Vec<Line> = (0..80).map(|i| one(100 + i)).collect();
    for i in [0usize, 3, 9] {
        b1[i] = one(5);
    }
    for line in b1.iter_mut().skip(20) {
        *line = one(5);
    }
    b1[4] = one(77);
    b1[5] = one(88);
    b1[30] = one(77);
    write(&path, 1, &[(1, b1), (2, vec![one(5), many(300, 2)])]);
    (path, Extras::new(1, vec![(77, 88)], vec![(1, 11)]))
}

#[test]
fn repeats_aliases_and_dedupe_follow_todays_rules() {
    let dir = Dir::new("repeats");
    let (path, extras) = repeats(&dir);
    let keys: Vec<u64> = all_keys(&path).into_iter().filter(|&k| k != 77).collect();
    let r = KeyFileResolver::new(directory(&dir, &path, &extras, &[keys]), 1);
    let cancel = CancellationToken::new();

    // A line of each book first, then the books' other lines; 32 at most.
    let lines = r.resolve(&[hit(5, 0.9)], None, &cancel).unwrap();
    assert_eq!(lines.len(), 32);
    assert_eq!(
        lines[..3]
            .iter()
            .map(|l| (l.file_path.as_str(), l.segment))
            .collect::<Vec<_>>(),
        vec![("id:1", 0), ("id:2", 0), ("id:1", 3)]
    );

    // The short lines resolve through their owner; beside the owner one is left out.
    let lines = r.resolve(&[hit(88, 0.9)], None, &cancel).unwrap();
    assert_eq!(
        places(&lines),
        vec![
            (0, "id:1".into(), 5, 0),
            (0, "id:1".into(), 30, ALIAS_WINDOW)
        ]
    );

    // A line two hits resolve to stands once, for the better score.
    let lines = r
        .resolve(&[hit(5, 0.5), hit(5, 0.7)], None, &cancel)
        .unwrap();
    let first = lines.iter().find(|l| l.segment == 0).unwrap();
    assert_eq!(first.hit, 1);
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.segment == 0 && l.file_path == "id:1")
            .count(),
        1
    );
}

#[test]
fn the_directory_names_each_window_s_code_and_each_dead_code() {
    let dir = Dir::new("directory");
    let (path, extras) = repeats(&dir);
    // The base: every key but 77 (a short line's) and 301 (arrived since), and 999, which
    // no line holds; the delta ships 300 again.
    let mut base: Vec<u64> = all_keys(&path)
        .into_iter()
        .filter(|&k| k != 77 && k != 301)
        .collect();
    base.push(999);
    let delta = vec![300u64];
    let d = directory(&dir, &path, &extras, &[base.clone(), delta]);
    let n = base.len() as u32;
    assert_eq!(d.role(5), Some(0));
    assert_eq!(d.role(301), Some(1));
    assert_eq!(d.role(88), Some(0));
    assert_eq!(d.role(999), None);
    // A code per position: base's then the delta's.
    let position_of = |key: u64| -> u32 {
        let codes = d.codes();
        let file = d.key_file();
        (0..codes.len())
            .find(|&w| {
                let (b, at) = d.book_of(w as u32);
                file.block(b).keys[at] == key
            })
            .map(|w| codes[w])
            .unwrap()
    };
    assert_eq!(position_of(300), n, "the newest copy");
    assert_eq!(position_of(301), NONE);
    let short = d.line_code(0, 4).unwrap();
    assert_eq!(Some(short), d.line_code(0, 5));
    let owner_window = (0..d.codes().len())
        .find(|&w| d.place(w as u32) == Some((0, 4, 0)))
        .unwrap();
    assert_eq!(d.codes()[owner_window] & ALIAS, ALIAS);
    let dead: Vec<u32> = (0..=n).filter(|&p| !d.is_live(p)).collect();
    assert_eq!(dead.len(), 2, "999, and the base's copy of 300");
    assert!(dead.iter().all(|&p| d.ordinal(p).is_none()));
    assert!(d.ordinal(n).is_some());
    assert_eq!(d.aliases_of(88).len(), 2);
    // What a filter admits: its books' codes, short lines at the alias role.
    let books: BookSet = ["id:1"].into_iter().collect();
    let admitted = d.admit(&books);
    let at = admitted.positions().binary_search(&short).unwrap();
    assert_eq!(admitted.roles()[at], 0, "line 5 holds 88 itself");
}

#[test]
fn a_build_in_any_budget_writes_the_same_directory_and_other_inputs_rebuild_it() {
    let dir = Dir::new("budgets");
    let path = dir.at("v2");
    write(&path, 42, &library_v2());
    let keys = all_keys(&path);
    let file = KeyFile::open(&path).unwrap();
    let layout = index(&dir, "one.ivf.faiss", &keys);
    let id = format!("{:032x}", 1);
    let sources = [Source {
        id: &id,
        layout: &layout,
    }];
    let extras = Extras::new(42, vec![(9001, 1007)], vec![]);
    let mut outputs = Vec::new();
    for budget in [1usize, 512, 1 << 20, directory::DEFAULT_BUDGET] {
        let out = dir.at(&format!("b{budget}.okd"));
        let summary = directory::build(&file, &extras, &sources, &out, budget).unwrap();
        assert_eq!(summary.windows, file.windows());
        outputs.push(std::fs::read(&out).unwrap());
    }
    assert!(outputs.windows(2).all(|pair| pair[0] == pair[1]));
    let out = dir.at("b1.okd");
    let file = Arc::new(file);
    assert!(KeyDirectory::open(&out, Arc::clone(&file), &extras, &sources).is_ok());
    let other = Extras::new(42, Vec::new(), vec![]);
    assert!(KeyDirectory::open(&out, Arc::clone(&file), &other, &sources).is_err());
    KeyDirectory::open_or_build(&out, Arc::clone(&file), &other, &sources).unwrap();
    assert!(KeyDirectory::open(&out, Arc::clone(&file), &other, &sources).is_ok());

    // A folder that refuses the directory gets one built in memory, with nothing written
    // anywhere else (the host chooses every folder), and the same as the one in a file. The
    // index leaves out 9001, so the short line takes 1007's vector: an odd count of alias
    // windows, whose directory length is no whole number of words.
    let without_short: Vec<u64> = keys.iter().copied().filter(|&k| k != 9001).collect();
    let layout = index(&dir, "no-short.ivf.faiss", &without_short);
    let sources = [Source {
        id: &id,
        layout: &layout,
    }];
    let on_disk_path = dir.at("no-short.okd");
    directory::build(
        &file,
        &extras,
        &sources,
        &on_disk_path,
        directory::DEFAULT_BUDGET,
    )
    .unwrap();
    let on_disk = KeyDirectory::open(&on_disk_path, Arc::clone(&file), &extras, &sources).unwrap();
    let aliases = on_disk.aliases_of(1007).len();
    assert_eq!(aliases % 2, 1, "{aliases} alias windows");
    assert_ne!(std::fs::metadata(&on_disk_path).unwrap().len() % 8, 0);
    let nowhere = dir.at("no-such-folder").join("keys.okd");
    let in_memory = KeyDirectory::open_or_build(&nowhere, file, &extras, &sources).unwrap();
    assert!(!dir.at("no-such-folder").exists());
    assert_eq!(in_memory.codes(), on_disk.codes());
    assert_eq!(in_memory.aliases_of(1007), on_disk.aliases_of(1007));
    for key in &keys {
        assert_eq!(
            in_memory.windows_of(*key).collect::<Vec<_>>(),
            on_disk.windows_of(*key).collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_cancelled_resolve_says_so() {
    let dir = Dir::new("cancel");
    let r = resolver(&dir);
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(r.resolve(&[hit(1007, 0.9)], None, &cancel).is_err());
}
