use super::*;
use crate::semantic::ivf::layout::tests::Spec;
use crate::semantic::oxv::testing::{Random, TempDir};

const DIM: usize = 6;
const NLIST: usize = 4;

/// The key of the `n`th vector of index `seed`: an arbitrary 64-bit value.
fn key(seed: u64, n: u32) -> i64 {
    (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(n).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        as i64
        & i64::MAX
}

/// `count` vectors on `quantizer`, ids their keys, dealt across the lists.
fn index(dir: &TempDir, name: &str, quantizer: &Spec, count: u32, seed: u64) -> IvfLayout {
    let mut random = Random(seed);
    let mut index = quantizer.clone();
    index.lists = vec![Vec::new(); NLIST];
    for n in 0..count {
        let list = (random.next() % NLIST as u64) as usize;
        let code = (0..DIM).map(|_| (random.next() >> 56) as u8).collect();
        index.lists[list].push((code, key(seed, n)));
    }
    index.sparse = false;
    IvfLayout::open(&index.write(dir, name)).unwrap()
}

/// Every code of `layout` in position order: `(position, list, id, code)`.
fn codes(layout: &IvfLayout) -> Vec<(u32, usize, i64, Vec<u8>)> {
    let mut out = Vec::new();
    for list in 0..layout.nlist() {
        for (at, id) in layout.ids(list).iter().enumerate() {
            let code = layout.codes(list)[at * DIM..(at + 1) * DIM].to_vec();
            out.push((out.len() as u32, list, id, code));
        }
    }
    out
}

/// What the merge must write: each list's kept codes ordered by their order.
fn reference(
    sources: &[&IvfLayout],
    head: Vec<u8>,
    place: impl Fn(usize, u32, usize, i64) -> Placement,
) -> Vec<u8> {
    let first = sources[0];
    let (nlist, size) = (first.nlist(), first.code_size());
    let mut lists: Vec<Vec<(u32, i64, Vec<u8>)>> = vec![Vec::new(); nlist];
    for (seg, source) in sources.iter().enumerate() {
        for (position, list, id, code) in codes(source) {
            if let Some((order, to)) = place(seg, position, list, id) {
                lists[to].push((order, id, code));
            }
        }
    }
    let mut out = head;
    out.extend_from_slice(b"ilar");
    out.extend_from_slice(&(nlist as u64).to_le_bytes());
    out.extend_from_slice(&(size as u64).to_le_bytes());
    out.extend_from_slice(b"full");
    out.extend_from_slice(&(nlist as u64).to_le_bytes());
    for list in &lists {
        out.extend_from_slice(&(list.len() as u64).to_le_bytes());
    }
    for entries in &mut lists {
        entries.sort_by_key(|entry| entry.0);
        for (_, _, code) in entries.iter() {
            out.extend_from_slice(code);
        }
        for (_, id, _) in entries.iter() {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    out
}

/// Budgets of a record or a few — many ranges, a buffer flushed many times in each — up to
/// the default.
const BUDGETS: [usize; 5] = [1, (DIM + 16) * 3, (DIM + 16) * 40, 4096, DEFAULT_BUDGET];

#[test]
fn a_merge_in_any_budget_keeps_what_it_is_told_in_the_order_it_is_told() {
    let dir = TempDir::new("ivf_merge_budget");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 300, 2);
    let delta = index(&dir, "delta.ivf.faiss", &quantizer, 70, 3);
    // Some of each, ordered backwards across both sources.
    let place = |seg: usize, position: u32, list: usize, _: i64| -> Placement {
        let global = if seg == 0 { position } else { 300 + position };
        (global % 5 != 2).then_some((10_000 - global, list))
    };
    let kept = (0..370u32).filter(|g| g % 5 != 2).count() as u64;
    let expected = reference(&[&base, &delta], base.head_bytes(kept).unwrap(), place);
    for budget in BUDGETS {
        let out = dir.join(&format!("merged-{budget}.ivf.faiss"));
        let count = write_merged_within(
            &[&base, &delta],
            |s, p, l, i| Ok(place(s, p, l, i)),
            &out,
            budget,
            &CancellationToken::new(),
        )
        .unwrap();
        assert_eq!(count, kept);
        assert_eq!(std::fs::read(&out).unwrap(), expected, "budget {budget}");
    }
    let merged = IvfLayout::open(&dir.join("merged-1.ivf.faiss")).unwrap();
    assert_eq!(merged.ntotal(), kept);
    assert_ne!(merged.fingerprint(), base.fingerprint());
}

#[test]
fn indexes_on_two_quantizers_are_not_merged() {
    let dir = TempDir::new("ivf_merge_two");
    let base = index(
        &dir,
        "base.ivf.faiss",
        &Spec::random(&mut Random(1), DIM, &[0; NLIST]),
        20,
        2,
    );
    let other = index(
        &dir,
        "other.ivf.faiss",
        &Spec::random(&mut Random(9), DIM, &[0; NLIST]),
        5,
        3,
    );
    let error = write_merged(
        &[&base, &other],
        |_, p, l, _| Ok(Some((p, l))),
        &dir.join("x"),
        &CancellationToken::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("one quantizer"), "{error}");
}

/// `quantizer` with other centroids, as a retrain leaves it.
fn retrained(quantizer: &Spec) -> Spec {
    let mut other = quantizer.clone();
    other
        .centroids
        .iter_mut()
        .for_each(|value| *value = -*value);
    other
}

fn non_residual(quantizer: &Spec) -> Spec {
    let mut spec = quantizer.clone();
    spec.by_residual = false;
    spec
}

#[test]
fn a_relist_in_any_budget_moves_every_kept_code_unchanged_into_its_new_list() {
    let dir = TempDir::new("ivf_relist_budget");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let base = index(&dir, "base.ivf.faiss", &quantizer, 500, 2);
    let new = retrained(&quantizer);
    let centroids: Vec<u8> = new.centroids.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Lists 1 and 3 left empty; most codes in list 0; every seventh dropped.
    let place = |position: u32, _: usize, _: i64| -> Placement {
        (position % 7 != 3).then_some((
            position.wrapping_mul(2_654_435_761) >> 8,
            if position.is_multiple_of(4) { 2 } else { 0 },
        ))
    };
    let kept = (0..500u32).filter(|p| p % 7 != 3).count() as u64;
    let mut head = base.head_bytes(kept).unwrap();
    head[base.centroids_range()].copy_from_slice(&centroids);
    let expected = reference(&[&base], head, |_, p, l, i| place(p, l, i));
    for budget in BUDGETS {
        let out = dir.join(&format!("relisted-{budget}.ivf.faiss"));
        let count = write_relisted(
            &base,
            &centroids,
            |p, l, i| Ok(place(p, l, i)),
            &out,
            budget,
            &CancellationToken::new(),
        )
        .unwrap();
        assert_eq!(count, kept);
        assert_eq!(std::fs::read(&out).unwrap(), expected, "budget {budget}");
        let relisted = IvfLayout::open(&out).unwrap();
        assert_eq!((relisted.list_len(1), relisted.list_len(3)), (0, 0));
        assert_eq!(relisted.all_centroid_bytes(), &centroids[..]);
        assert!(relisted.same_codes(&base) && !relisted.same_quantizer(&base));
    }
}

#[test]
fn an_index_of_empty_lists_is_relisted_to_one() {
    let dir = TempDir::new("ivf_relist_empty");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let empty = index(&dir, "empty.ivf.faiss", &quantizer, 0, 2);
    let centroids: Vec<u8> = retrained(&quantizer)
        .centroids
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let out = dir.join("out.ivf.faiss");
    let count = write_relisted(
        &empty,
        &centroids,
        |p, l, _| Ok(Some((p, l))),
        &out,
        1,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(count, 0);
    let relisted = IvfLayout::open(&out).unwrap();
    assert_eq!(
        (relisted.ntotal(), relisted.all_centroid_bytes()),
        (0, &centroids[..])
    );
}

#[test]
fn a_relist_refuses_residual_codes_other_centroids_and_lists_past_the_last() {
    let dir = TempDir::new("ivf_relist_refused");
    let residual = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let quantizer = non_residual(&residual);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 10, 2);
    let centroids = vec![0u8; DIM * NLIST * 4];
    let out = dir.join("out.ivf.faiss");
    let zero = |p: u32, _: usize, _: i64| Ok(Some((p, 0)));
    let cancel = CancellationToken::new();

    let old = index(&dir, "residual.ivf.faiss", &residual, 10, 2);
    let error = write_relisted(&old, &centroids, zero, &out, 64, &cancel).unwrap_err();
    assert!(error.to_string().contains("non-residually"), "{error}");

    let error = write_relisted(&base, &centroids[4..], zero, &out, 64, &cancel).unwrap_err();
    assert!(error.to_string().contains("bytes of centroids"), "{error}");

    let past = |p: u32, _: usize, _: i64| Ok(Some((p, NLIST)));
    let error = write_relisted(&base, &centroids, past, &out, 64, &cancel).unwrap_err();
    assert!(error.to_string().contains("past the last"), "{error}");
}

#[test]
fn faiss_s_empty_id_is_refused() {
    let dir = TempDir::new("ivf_merge_ids");
    let mut spec = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    spec.lists = vec![Vec::new(); NLIST];
    spec.lists[0] = vec![(vec![1; DIM], 7), (vec![2; DIM], -1)];
    spec.sparse = false;
    let layout = IvfLayout::open(&spec.write(&dir, "empty-id.ivf.faiss")).unwrap();
    let error = write_merged(
        &[&layout],
        |_, p, l, _| Ok(Some((p, l))),
        &dir.join("x"),
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("empty id"), "{error}");
}

/// A cancel is seen while the codes are read, in either pass, not only once all is written.
#[test]
fn a_cancelled_merge_stops_where_it_is() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let dir = TempDir::new("ivf_merge_cancel");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 400, 2);
    // The first code of a pass over the ids, then of the pass over the codes.
    for at in [1u32, 401] {
        let cancel = CancellationToken::new();
        let asked = AtomicU32::new(0);
        let error = write_merged(
            &[&base],
            |_, p, l, _| {
                if asked.fetch_add(1, Ordering::Relaxed) + 1 == at {
                    cancel.cancel();
                }
                Ok(Some((p, l)))
            },
            &dir.join("cancelled"),
            &cancel,
        )
        .unwrap_err();
        assert!(matches!(error, VectorStoreError::Cancelled), "{error}");
        // The list being read is finished, and no other begun.
        assert!(asked.load(Ordering::Relaxed) < at + 399, "{at}");
    }
}

#[test]
fn a_full_disk_is_its_own_error() {
    let dir = TempDir::new("ivf_merge_full");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 40, 2);
    DISK_FULL.with(|full| full.set(true));
    let error = write_merged(
        &[&base],
        |_, p, l, _| Ok(Some((p, l))),
        &dir.join("full"),
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(
        matches!(error, VectorStoreError::StorageFull { needed, .. } if needed > 0),
        "{error}"
    );
}
