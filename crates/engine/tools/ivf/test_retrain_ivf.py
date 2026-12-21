"""tools/ivf/retrain_ivf.py: the retrain rule, and a release that moves a set's codes to new
lists exactly as a server build on the new centroids places them.

Run with `python -m pytest tools/ivf`; needs numpy and faiss-cpu==1.16.1.
"""

import hashlib
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


helpers = _load("test_build_ivf", "test_build_ivf.py")
ivf = helpers.ivf  # the module retrain_ivf imports, so its BuildError is this one
retrain = _load("retrain_ivf", "retrain_ivf.py")

D, NLIST = 16, 16


def segment(path, shas, records, flags, segment_id):
    keys = np.frombuffer(b"".join(shas[r][:8] for r in records), np.uint8).reshape(-1, 8)
    return helpers.write_oxv(path, format_version=3, codec_id=ivf.CODEC_F32, dim=D, keys=keys,
                             params=helpers.f32_params(D), vectors=np.zeros((len(keys), D), np.float32),
                             flags=flags, segment_id=segment_id)


def drifted_warehouse(tmp_path, n_base=3000, n_delta=1500, reshipped=0):
    """A warehouse, a base of spread vectors and a delta crowded round one direction — new
    books on one topic — whose first `reshipped` slots ship base keys again."""
    rng = np.random.default_rng(7)
    spread = helpers.unit(rng, n_base, D)
    topic = helpers.unit(rng, 1, D)
    crowd = topic + 0.05 * rng.standard_normal((n_delta, D)).astype(np.float32)
    crowd /= np.linalg.norm(crowd, axis=1, keepdims=True)
    vectors = np.concatenate([spread, crowd]).astype(np.float32)
    shas = [helpers.sha(i, "r") for i in range(len(vectors))]
    wh = helpers.write_warehouse(tmp_path / "wh", shas, vectors)
    base = segment(tmp_path / "base.oxv", shas, np.arange(n_base), ivf.FLAG_BASE, b"\x01" * 16)
    delta_records = np.concatenate([np.arange(reshipped), np.arange(n_base + reshipped, n_base + n_delta)])
    delta = segment(tmp_path / "delta.oxv", shas, delta_records, ivf.FLAG_DELTA, b"\x02" * 16)
    return wh, base, delta, vectors


def build(*argv):
    assert ivf.main([str(a) for a in argv]) == 0


def indexed(tmp_path, *extra, reshipped=0):
    """The drifted set, its base indexed non-residually and its delta on the base's quantizer."""
    wh, base, delta, vectors = drifted_warehouse(tmp_path, reshipped=reshipped)
    build("--segment", base, "--warehouse", wh, "--nlist", NLIST, "--no-residual", *extra, "--out-dir", tmp_path)
    build("--segment", delta, "--warehouse", wh, "--base-index", tmp_path / "base.ivf.faiss", "--out-dir", tmp_path)
    return wh, base, delta, vectors


def check(*argv):
    return retrain.check(retrain.parse(["check", *map(str, argv)]))


def write_key_file(path, version, books):
    """A key file of `books` — `(book id, [key per line])`, one window a line — as
    `line_keys::KeyFileWriter` writes one."""
    body = bytearray(b"OTZKEYS\0" + struct.pack("<II", 1, version))
    entries, lines_total, windows_total = [], 0, 0
    for book, keys in books:
        offset, n = len(body), len(keys)
        body += np.asarray(keys, "<u8").tobytes()
        body += np.arange(0, n, 64, dtype="<u4").tobytes()
        body += bytes([1]) * n + bytes(n)
        body += bytes(-len(body) % 8)
        entries.append(struct.pack("<qQIIII", book, offset, n, n, version, 0))
        lines_total += n
        windows_total += n
    table = len(body)
    body += b"".join(entries)
    body += struct.pack("<QQQII", table, lines_total, windows_total, len(books), version)
    path.write_bytes(bytes(body) + hashlib.sha256(bytes(body)).digest())
    return path


def window_keys(segments):
    """Every slot's key of `segments`, as the windows of one book each."""
    return [(i + 1, ivf.key_ids(ivf.Segment(seg).slot_keys()).view(np.uint64).tolist())
            for i, seg in enumerate(segments)]


def release(tmp_path, wh, *segments, out="release", books=None, extras=None):
    keys = write_key_file(tmp_path / f"{out}.olk", 2, books or window_keys(segments))
    argv = ["release", "--segments", *map(str, segments), "--index", str(tmp_path / "base.ivf.faiss"),
            "--keys", str(keys), "--warehouse", str(wh), "--out-dir", str(tmp_path / out),
            "--created-at", "2026-12-20T00:00:00Z"]
    if extras is not None:
        argv += ["--extras", str(extras)]
    return retrain.release(retrain.parse(argv))


def server_lists(index_path):
    """Each key's list in an index a server built."""
    index = faiss.read_index(str(index_path))
    return {int(key): list_no for list_no, ids in enumerate(ivf.list_ids(faiss, index))
            for key in ids.view(np.uint64)}


# ── the rule ──


def test_a_freshly_trained_set_needs_no_retrain(tmp_path):
    wh, base, _, _ = drifted_warehouse(tmp_path)
    build("--segment", base, "--warehouse", wh, "--nlist", NLIST, "--no-residual", "--out-dir", tmp_path)
    decision = check(tmp_path / "base.ivf.faiss")
    assert decision["retrain"] is False and decision["reasons"] == []
    assert decision["lists"]["ntotal"] == 3000 and decision["lists"]["max_over_mean"] < 3


def test_a_drifted_set_needs_a_retrain_and_says_why(tmp_path):
    indexed(tmp_path)
    decision = check(tmp_path / "base.ivf.faiss", tmp_path / "delta.ivf.faiss")
    assert decision["retrain"] is True and decision["lists"]["ntotal"] == 4500
    assert decision["reasons"]
    loose = check(tmp_path / "base.ivf.faiss", tmp_path / "delta.ivf.faiss",
                  "--max-over-mean", 100, "--max-imbalance", 100)
    assert loose["retrain"] is False


def test_the_rule_counts_the_codes_queries_probe(tmp_path):
    _, _, _, vectors = indexed(tmp_path)
    queries = tmp_path / "q.f32"
    vectors[-200:].astype("<f4").tofile(queries)  # on the crowded topic
    decision = check(tmp_path / "base.ivf.faiss", tmp_path / "delta.ivf.faiss", "--queries", queries,
                     "--nprobe", 2, "--max-over-mean", 100, "--max-imbalance", 100)
    probed = decision["lists"]["probed"]
    assert probed["queries"] == 200 and probed["nprobe"] == 2
    assert probed["p95_over_balanced"] > 1.35 and decision["retrain"] is True


def test_the_rule_refuses_indexes_on_other_centroids(tmp_path):
    wh, base, delta, _ = drifted_warehouse(tmp_path)
    build("--segment", base, "--warehouse", wh, "--nlist", NLIST, "--no-residual", "--out-dir", tmp_path)
    build("--segment", delta, "--warehouse", wh, "--nlist", NLIST, "--no-residual", "--out-dir", tmp_path)
    with pytest.raises(ivf.BuildError, match="not on"):
        check(tmp_path / "base.ivf.faiss", tmp_path / "delta.ivf.faiss")


# ── the release ──


def test_each_window_takes_the_list_a_server_build_puts_its_code_in(tmp_path):
    wh, base, delta, _ = indexed(tmp_path)
    manifest = release(tmp_path, wh, base, delta)
    out = tmp_path / "release"
    quantizer = out / f"{manifest['retrainId']}.quantizer.ivf.faiss"
    lists = np.fromfile(out / manifest["assignment"]["file"], "<u2").astype(np.int64)
    assert len(lists) == 4500 and lists.max() < NLIST
    centroids = np.fromfile(out / manifest["centroids"]["file"], "<f4").reshape(NLIST, D)
    np.testing.assert_array_equal(retrain.centroids_of(faiss, faiss.read_index(str(quantizer))), centroids)
    at = 0
    for seg in (base, delta):
        build("--segment", seg, "--warehouse", wh, "--base-index", quantizer, "--out-dir", tmp_path / "server")
        placed = server_lists(tmp_path / "server" / (seg.name.removesuffix(".oxv") + ".ivf.faiss"))
        keys = ivf.key_ids(ivf.Segment(seg).slot_keys()).view(np.uint64)
        assert [placed[int(k)] for k in keys] == lists[at:at + len(keys)].tolist()
        at += len(keys)


def test_a_short_line_takes_its_owner_s_list(tmp_path):
    wh, base, delta, _ = indexed(tmp_path)
    keys = window_keys([base, delta])
    short, owner = 0xABCDEF, keys[0][1][7]
    books = keys + [(9, [short])]
    extras = tmp_path / "extras.oka"
    pairs = np.array([[short, owner]], "<u8")
    extras.write_bytes(b"OTZKEXT\0" + struct.pack("<IIQQ", 1, 2, 1, 0) + pairs.tobytes() + bytes(32))
    manifest = release(tmp_path, wh, base, delta, books=books, extras=extras)
    lists = np.fromfile(tmp_path / "release" / manifest["assignment"]["file"], "<u2")
    assert manifest["windows"] == 4501 and lists[-1] == lists[7]


def test_a_window_with_no_slot_and_no_owner_is_refused(tmp_path):
    wh, base, delta, _ = indexed(tmp_path)
    books = window_keys([base, delta]) + [(9, [0xABCDEF, 0xABCDF0])]
    with pytest.raises(ivf.BuildError, match="2 of 4502 windows .*needs --extras"):
        release(tmp_path, wh, base, delta, books=books)
    assert not (tmp_path / "release").exists()


def test_a_release_names_what_it_applies_to(tmp_path):
    wh, base, delta, _ = indexed(tmp_path)
    before = check(tmp_path / "base.ivf.faiss", tmp_path / "delta.ivf.faiss")["lists"]
    manifest = release(tmp_path, wh, base, delta)
    assert manifest["format"] == "otzaria-ivf-retrain" and manifest["formatVersion"] == 2
    assert manifest["byResidual"] is False and manifest["nlist"] == NLIST and manifest["d"] == D
    assert manifest["lists"]["before"]["max"] == before["max"]
    # What k-means makes of a toy set says little; on the real library a retrain takes
    # max/mean from 11.4 back to 3.7. The stats are the assignment's.
    lists = np.fromfile(tmp_path / "release" / manifest["assignment"]["file"], "<u2")
    assert manifest["lists"]["after"] == retrain.list_stats(np.bincount(lists, minlength=NLIST))
    assert manifest["windows"] == 4500
    assert manifest["keysSha256"] == hashlib.sha256((tmp_path / "release.olk").read_bytes()[:-32]).hexdigest()
    assert manifest["assignment"]["size"] == 2 * 4500 and manifest["centroids"]["size"] == 4 * NLIST * D
    base_index = faiss.read_index(str(tmp_path / "base.ivf.faiss"))
    assert manifest["sqSha256"] == hashlib.sha256(retrain.sq_bytes(faiss, base_index)).hexdigest()
    assert all(manifest["shipped"][key]["size"] > 0 for key in ("centroids.f32", "assign.u16"))
    assert release(tmp_path, wh, base, delta, out="again")["retrainId"] == manifest["retrainId"]


def test_a_delta_built_after_the_retrain_lands_on_its_lists(tmp_path):
    wh, base, delta, _ = indexed(tmp_path)
    manifest = release(tmp_path, wh, base, delta)
    quantizer = tmp_path / "release" / f"{manifest['retrainId']}.quantizer.ivf.faiss"
    build("--segment", delta, "--warehouse", wh, "--base-index", quantizer, "--out-dir", tmp_path / "next")
    meta = json.loads((tmp_path / "next/delta.ivf.json").read_text())
    assert meta["by_residual"] is False and meta["training"]["base_segment"]["segment_id"] == "01" * 16


def test_training_skips_slots_a_later_segment_ships_again(tmp_path):
    wh, base, delta, _ = indexed(tmp_path, reshipped=200)
    manifest = release(tmp_path, wh, base, delta)
    assert manifest["training"]["live_slots"] == 4500 - 200
    masks = retrain.live_masks([ivf.Segment(base), ivf.Segment(delta)])
    assert not masks[0][:200].any() and masks[0][200:].all() and masks[1].all()


def test_a_rotated_set_keeps_its_rotation_under_the_new_centroids(tmp_path):
    wh, base, delta, _ = indexed(tmp_path, "--rotate", 5)
    manifest = release(tmp_path, wh, base, delta)
    assert manifest["rotated"] is True
    out = tmp_path / "release"
    quantizer = out / f"{manifest['retrainId']}.quantizer.ivf.faiss"
    matrix, nlist, crc = ivf.read_rot(ivf.rot_path(quantizer), D)
    assert nlist == NLIST and crc == zlib.crc32((out / manifest["centroids"]["file"]).read_bytes())
    np.testing.assert_array_equal(matrix, ivf.read_rot(tmp_path / "base.ivf.rot", D)[0])
    lists = np.fromfile(out / manifest["assignment"]["file"], "<u2").astype(np.int64)
    build("--segment", base, "--warehouse", wh, "--base-index", quantizer, "--out-dir", tmp_path / "server")
    placed = server_lists(tmp_path / "server/base.ivf.faiss")
    keys = ivf.key_ids(ivf.Segment(base).slot_keys()).view(np.uint64)
    assert [placed[int(k)] for k in keys] == lists[:3000].tolist()


def test_a_residual_index_or_a_broken_chain_is_refused(tmp_path):
    wh, base, delta, _ = drifted_warehouse(tmp_path)
    build("--segment", base, "--warehouse", wh, "--nlist", NLIST, "--out-dir", tmp_path)
    with pytest.raises(ivf.BuildError, match="residuals"):
        release(tmp_path, wh, base, delta)
    with pytest.raises(ivf.BuildError, match="cannot start a set"):
        release(tmp_path, wh, delta, base)
