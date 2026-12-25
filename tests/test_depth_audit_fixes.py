"""Regression tests for the depth benchmark admission audit.

Each test pins a confirmed finding and would fail on the audited
behavior: cache identity, causal persistence, exact Wasserstein,
extraction edge cases, prefix invariance with a noncausal negative
control, gate enforcement, missing support, physical consistency,
export provenance, and publication safety.
"""

import json
import os
import subprocess

import numpy as np
import pytest

from flowforge.bench.baselines import (
    causal_persistence_windows, causal_retrieval_windows,
    oracle_first_target_state_persistence_windows)
from flowforge.bench.data import (
    FEATURE_NAMES, load_manifest, load_split_windows,
    make_causal_windows_with_meta, session_features_with_meta,
    validate_manifest)
from flowforge.bench.gate import (aggregate_seed_results, evaluate_gate,
                                  validate_comparison_identity)
from flowforge.bench.metrics import (conditional_score,
                                     physical_consistency,
                                     projection_report, score_windows,
                                     wasserstein1)
from flowforge.depth_models.data import physical_projection

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _manifest(**over):
    manifest = {
        "rule": "test",
        "splits": {
            "train": [{"symbol": "BTCUSDT", "session": "s-train",
                       "start_utc": "2026-12-17T06:00:00+00:00"}],
            "val": [{"symbol": "BTCUSDT", "session": "s-val",
                     "start_utc": "2026-12-21T00:00:00+00:00"}],
            "test": [{"symbol": "BTCUSDT", "session": "s-test",
                      "start_utc": "2026-12-22T00:00:00+00:00"}],
        },
        "quarantined": [{"symbol": "BTCUSDT", "session": "s-q",
                         "start_utc": "2026-12-24T00:00:00+00:00"}],
        "invalid": [],
    }
    manifest.update(over)
    return manifest


# --- P0.1 manifest and cache identity -------------------------------

def test_reject_duplicate_session_across_splits():
    manifest = _manifest()
    manifest["splits"]["val"][0]["session"] = "s-train"
    with pytest.raises(ValueError, match="session-disjoint"):
        validate_manifest(manifest)


def test_reject_wrong_utc_split_date():
    manifest = _manifest()
    manifest["splits"]["val"][0]["start_utc"] = \
        "2026-12-20T00:00:00+00:00"
    with pytest.raises(ValueError, match="outside frozen"):
        validate_manifest(manifest)


def test_reject_quarantined_session():
    manifest = _manifest()
    manifest["splits"]["train"].append(
        {"symbol": "BTCUSDT", "session": "s-q",
         "start_utc": "2026-12-17T07:00:00+00:00"})
    with pytest.raises(ValueError, match="quarantined"):
        validate_manifest(manifest)


def _write_session(root, symbol, session, t0, n_seconds=200,
                   crossed_at=None):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = root / symbol / session
    (path / "journal").mkdir(parents=True)
    records = [("snapshot", 0, {
        "kind": "snapshot", "last_update_id": 1,
        "bids": [[100.0, 2.0]], "asks": [[101.0, 1.0]]})]
    for k in range(n_seconds):
        bid, ask = (102.0, 101.0) if k == crossed_at else (100.0, 101.0)
        records.append(("depth", t0 + k * 1000, {
            "kind": "depth", "time_ms": t0 + k * 1000,
            "u_first": k + 2, "u_last": k + 2,
            "bids": [[bid, 2.0]], "asks": [[ask, 1.0]]}))
    table = pa.table({
        "seq": list(range(len(records))),
        "session_id": ["fixture"] * len(records),
        "kind": [r[0] for r in records],
        "time_ms": [r[1] for r in records],
        "checksum": [0] * len(records),
        "payload": [json.dumps(r[2]) for r in records],
    })
    pq.write_table(table, path / "journal" / "seg-000000.parquet")
    trades = pa.table({"time": [t0 + 500], "price": [100.5],
                       "qty": [0.5], "is_buyer_maker": [False]})
    pq.write_table(trades, path / "trades.parquet")
    return path


def _epoch_ms(iso):
    import datetime as dt
    return int(dt.datetime.fromisoformat(iso).timestamp() * 1000)


def _fixture_manifest_and_data(tmp_path):
    _write_session(tmp_path, "BTCUSDT", "s-train",
                   _epoch_ms("2026-12-17T06:00:00+00:00"))
    _write_session(tmp_path, "BTCUSDT", "s-val",
                   _epoch_ms("2026-12-21T00:00:00+00:00"))
    return _manifest()


def test_cache_identity_enforced(tmp_path):
    manifest = _fixture_manifest_and_data(tmp_path)
    cache = str(tmp_path / "train-w60-causal.npz")
    windows, meta = load_split_windows(
        str(tmp_path), manifest, "train", cache_path=cache)
    assert len(windows["BTCUSDT"]) == 2
    assert meta["provenance"]["split"] == "train"
    # Cached read with identical identity works.
    again, meta2 = load_split_windows(
        str(tmp_path), manifest, "train", cache_path=cache)
    assert np.array_equal(again["BTCUSDT"], windows["BTCUSDT"])
    assert meta2["cached"] is True
    # Validation request against the training cache is rejected.
    with pytest.raises(ValueError, match="provenance mismatch"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_validation_cache_as_training(tmp_path):
    manifest = _fixture_manifest_and_data(tmp_path)
    val_cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val",
                       cache_path=val_cache)
    with pytest.raises(ValueError, match="provenance mismatch"):
        load_split_windows(str(tmp_path), manifest, "train",
                           cache_path=val_cache)


def test_reject_cache_from_other_manifest(tmp_path):
    manifest = _fixture_manifest_and_data(tmp_path)
    cache = str(tmp_path / "train-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "train",
                       cache_path=cache)
    other = _manifest(rule="different rule, different hash")
    with pytest.raises(ValueError, match="manifest_sha256"):
        load_split_windows(str(tmp_path), other, "train",
                           cache_path=cache)


def test_reject_stale_extraction_protocol(tmp_path):
    manifest = _fixture_manifest_and_data(tmp_path)
    cache = str(tmp_path / "train-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "train",
                       cache_path=cache)
    with np.load(cache) as blob:
        payload = {k: blob[k] for k in blob.files}
    prov = json.loads(bytes(payload["__provenance_json"]).decode())
    prov["extraction_revision"] = "depth-extract-v1"
    payload["__provenance_json"] = np.frombuffer(
        json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(cache, **payload)
    with pytest.raises(ValueError, match="extraction_revision"):
        load_split_windows(str(tmp_path), manifest, "train",
                           cache_path=cache)


def test_reject_tampered_cache_array(tmp_path):
    manifest = _fixture_manifest_and_data(tmp_path)
    cache = str(tmp_path / "train-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "train",
                       cache_path=cache)
    with np.load(cache) as blob:
        payload = {k: blob[k] for k in blob.files}
    payload["BTCUSDT"] = payload["BTCUSDT"] + 1.0
    np.savez_compressed(cache, **payload)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_split_windows(str(tmp_path), manifest, "train",
                           cache_path=cache)


def test_reject_target_crossing_utc_boundary():
    # History plus target straddling the split end bound is excluded
    # and counted, never retained.
    feats = np.zeros((360, len(FEATURE_NAMES)))
    feats[:, 1] = 1.0
    t0 = _epoch_ms("2026-12-21T23:57:00+00:00")
    times = t0 + np.arange(360) * 1000
    bounds = (_epoch_ms("2026-12-21T00:00:00+00:00"),
              _epoch_ms("2026-12-22T00:00:00+00:00"))
    out = make_causal_windows_with_meta(feats, times,
                                        date_bounds_ms=bounds)
    rec = out["reconciliation"]
    assert rec["windows_excluded_utc_boundary"] >= 1
    assert (rec["potential_windows_before_segmentation"]
            == rec["retained_windows"]
            + rec["windows_excluded_for_history"]
            + rec["windows_lost_to_segmentation"]
            + rec["windows_excluded_utc_boundary"])
    for end in out["target_end_ms"]:
        assert end < bounds[1]


def test_reject_regime_window_identity_mismatch(tmp_path):
    # A cache whose regime rows were permuted fails its digest.
    manifest = _fixture_manifest_and_data(tmp_path)
    cache = str(tmp_path / "train-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "train",
                       cache_path=cache)
    with np.load(cache) as blob:
        payload = {k: blob[k] for k in blob.files}
    payload["BTCUSDT__regime"] = payload["BTCUSDT__regime"][::-1] + 0.5
    np.savez_compressed(cache, **payload)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_split_windows(str(tmp_path), manifest, "train",
                           cache_path=cache)


# --- P0.2 causal persistence -----------------------------------------

def test_causal_persistence_ignores_target_mutation():
    rng = np.random.default_rng(0)
    last_states = rng.standard_normal((5, len(FEATURE_NAMES)))
    last_states[:, 1] = np.abs(last_states[:, 1]) + 0.5
    gen = causal_persistence_windows(last_states, steps=60)
    # Mutating any target observation cannot change the output:
    # the function never receives the target. The retired oracle
    # version does move, proving the distinction.
    target = rng.standard_normal((5, 60, len(FEATURE_NAMES)))
    oracle_a = oracle_first_target_state_persistence_windows(target)
    oracle_b = oracle_first_target_state_persistence_windows(
        target * 100 + 7)
    assert not np.array_equal(oracle_a, oracle_b)
    assert np.array_equal(gen, causal_persistence_windows(
        last_states, steps=60))
    assert np.all(gen[:, :, 0] == 0.0)  # no-change return
    assert np.allclose(gen[:, :, 1], last_states[:, None, 1])


# --- P0.4 exact Wasserstein ------------------------------------------

def _w1_reference(a, b):
    # Independent reference: optimal transport via quantile
    # functions on the merged breakpoint grid of both ECDFs.
    a, b = np.sort(a), np.sort(b)
    qs = np.unique(np.concatenate([
        np.linspace(0, 1, len(a) + 1), np.linspace(0, 1, len(b) + 1)]))
    mid = (qs[:-1] + qs[1:]) / 2
    qa = a[np.minimum((mid * len(a)).astype(int), len(a) - 1)]
    qb = b[np.minimum((mid * len(b)).astype(int), len(b) - 1)]
    return float(np.sum(np.abs(qa - qb) * np.diff(qs)))


def test_wasserstein_exact_counterexample():
    # The audit counterexample: exact 2/3, old approximation 0.75.
    assert wasserstein1([0, 0], [0, 1, 1]) == pytest.approx(2 / 3)


def test_wasserstein_known_answers_and_reference():
    assert wasserstein1([1, 1, 1], [1, 1]) == pytest.approx(0.0)
    assert wasserstein1([0, 0, 0, 10], [0]) == pytest.approx(2.5)
    assert wasserstein1([-5, 5], [0, 0]) == pytest.approx(5.0)
    rng = np.random.default_rng(3)
    for n, m in ((7, 13), (100, 37), (50, 50), (3, 200)):
        a = np.round(rng.standard_normal(n) * 2)  # repeats
        b = rng.standard_normal(m) * 3 + 1
        if n == 3:
            a = np.array([0.0, 0.0, 1000.0])  # outlier
        assert wasserstein1(a, b) == pytest.approx(
            _w1_reference(a, b), abs=1e-10)


# --- P0.5 extraction edge cases --------------------------------------

def _write_custom_session(root, records, trades):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = root / "BTCUSDT" / "s-custom"
    (path / "journal").mkdir(parents=True)
    table = pa.table({
        "seq": list(range(len(records))),
        "session_id": ["fixture"] * len(records),
        "kind": [r[0] for r in records],
        "time_ms": [r[1] for r in records],
        "checksum": [0] * len(records),
        "payload": [json.dumps(r[2]) for r in records],
    })
    pq.write_table(table, path / "journal" / "seg-000000.parquet")
    pq.write_table(pa.table(trades), path / "trades.parquet")
    return path


def _snap(bid=100.0, ask=101.0, uid=1):
    return {"kind": "snapshot", "last_update_id": uid,
            "bids": [[bid, 2.0]], "asks": [[ask, 1.0]]}


def _depth(t, bid_qty=2.0, ask_qty=1.0, u=2, bid=100.0, ask=101.0):
    return {"kind": "depth", "time_ms": t, "u_first": u, "u_last": u,
            "bids": [[bid, bid_qty]], "asks": [[ask, ask_qty]]}


def test_all_equal_timestamp_updates_included_at_boundary(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    # Two updates at the first boundary: the second changes bid
    # quantity; the boundary sample must already reflect it.
    records.append(("depth", t0, _depth(t0, bid_qty=2.0, u=2)))
    records.append(("depth", t0, _depth(t0, bid_qty=8.0, u=3)))
    records.append(("depth", t0 + 1000, _depth(t0 + 1000, u=4)))
    trades = {"time": [t0 - 5000], "price": [100.5], "qty": [0.5],
              "is_buyer_maker": [False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, times, _seg, validity = session_features_with_meta(str(path))
    assert validity["equal_timestamp_updates"] == 1
    # imbalance5 with bid 8 ask 1 is 7/9, not (2-1)/3.
    assert feats[0, 4] == pytest.approx(7 / 9)
    # Depth update count at the boundary includes both updates.
    assert feats[0, 11] == pytest.approx(np.log1p(2))


def test_multiple_equal_timestamp_events_at_session_start(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    for j in range(3):
        records.append(("depth", t0, _depth(t0, bid_qty=2.0 + j,
                                            u=2 + j)))
    records.append(("depth", t0 + 1000, _depth(t0 + 1000, u=5)))
    trades = {"time": [t0 - 5000], "price": [100.5], "qty": [0.5],
              "is_buyer_maker": [False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, _t, _s, validity = session_features_with_meta(str(path))
    assert validity["equal_timestamp_updates"] == 2
    assert feats[0, 11] == pytest.approx(np.log1p(3))
    assert feats[0, 4] == pytest.approx((4.0 - 1.0) / 5.0)


def test_invalid_sample_resets_midpoint_and_breaks_history(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    # Valid at 100.5 mid, crossed at second 1, valid at 200.5 mid.
    records.append(("depth", t0, _depth(t0, u=2)))
    records.append(("depth", t0 + 1000,
                    _depth(t0 + 1000, u=3, bid=102.0, ask=101.0)))
    records.append(("depth", t0 + 2000, {
        "kind": "depth", "time_ms": t0 + 2000, "u_first": 4,
        "u_last": 4, "bids": [[100.0, 0.0], [102.0, 0.0],
                              [200.0, 2.0]],
        "asks": [[101.0, 0.0], [201.0, 1.0]]}))
    records.append(("depth", t0 + 3000,
                    _depth(t0 + 3000, u=5, bid=200.0, ask=201.0)))
    trades = {"time": [t0 - 5000], "price": [100.5], "qty": [0.5],
              "is_buyer_maker": [False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, times, segments, validity = session_features_with_meta(
        str(path))
    assert validity["invalid_seconds"] == 1
    # First valid sample after the invalid second has zero return,
    # not a cross-gap jump from 100.5 to 200.5.
    after = feats[times == t0 + 2000]
    assert after[0, 0] == 0.0
    assert segments[times == t0 + 2000][0] != \
        segments[times == t0][0]


def test_depth_update_count_respects_boundary(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap()),
               ("depth", t0, _depth(t0, u=2)),
               ("depth", t0 + 1000, _depth(t0 + 1000, u=3)),
               ("depth", t0 + 1000, _depth(t0 + 1000, u=4)),
               ("depth", t0 + 2000, _depth(t0 + 2000, u=5))]
    trades = {"time": [t0 - 5000], "price": [100.5], "qty": [0.5],
              "is_buyer_maker": [False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, _t, _s, _v = session_features_with_meta(str(path))
    counts = np.expm1(feats[:, 11]).round().astype(int)
    assert counts.tolist() == [1, 2, 1]


def test_first_post_recovery_trade_interval_clamped(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    for k in range(3):
        records.append(("depth", t0 + k * 1000,
                        _depth(t0 + k * 1000, u=2 + k)))
    # Recovery at t0+10s; a trade 200ms before recovery must not
    # enter the first post-recovery sample.
    records.append(("snapshot", t0 + 10_000, _snap(200.0, 201.0, 99)))
    records.append(("depth", t0 + 10_000,
                    _depth(t0 + 10_000, u=100, bid=200.0, ask=201.0)))
    records.append(("depth", t0 + 11_000,
                    _depth(t0 + 11_000, u=101, bid=200.0, ask=201.0)))
    trades = {"time": [t0 + 9_800, t0 + 10_500],
              "price": [100.5, 200.5], "qty": [5.0, 1.0],
              "is_buyer_maker": [False, False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, times, segments, _v = session_features_with_meta(str(path))
    first = feats[times == t0 + 10_000][0]
    assert first[8] == 0.0  # log trade count: no pre-recovery trade
    second = feats[times == t0 + 11_000][0]
    assert second[8] == pytest.approx(np.log1p(1))


def test_sequence_gap_clears_book_until_snapshot(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    records.append(("depth", t0, _depth(t0, u=2)))
    records.append(("depth", t0 + 1000, _depth(t0 + 1000, u=3)))
    # Sequence jump: updates 4..49 lost. Book must be refused.
    records.append(("depth", t0 + 2000, _depth(t0 + 2000, u=50)))
    records.append(("depth", t0 + 3000, _depth(t0 + 3000, u=51)))
    records.append(("snapshot", t0 + 4000, _snap(200.0, 201.0, 60)))
    records.append(("depth", t0 + 4000,
                    _depth(t0 + 4000, u=61, bid=200.0, ask=201.0)))
    records.append(("depth", t0 + 5000,
                    _depth(t0 + 5000, u=62, bid=200.0, ask=201.0)))
    trades = {"time": [t0 - 5000], "price": [100.5], "qty": [0.5],
              "is_buyer_maker": [False]}
    path = _write_custom_session(tmp_path, records, trades)
    feats, times, _s, validity = session_features_with_meta(str(path))
    assert validity["sequence_breaks"] == 1
    assert validity["dropped_unsynced_updates"] >= 2
    assert t0 + 2000 not in times.tolist()
    assert t0 + 4000 in times.tolist()


def test_nonmonotonic_trades_rejected(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap()),
               ("depth", t0, _depth(t0, u=2))]
    trades = {"time": [t0 + 500, t0 + 100], "price": [100.5, 100.5],
              "qty": [0.5, 0.5], "is_buyer_maker": [False, False]}
    path = _write_custom_session(tmp_path, records, trades)
    with pytest.raises(ValueError, match="not monotonic"):
        session_features_with_meta(str(path))


# --- P1.1 prefix invariance with negative control --------------------

def _batch_matcher(train_windows, train_regimes, query_regimes,
                   block=4):
    """Retired offline behavior: jointly match blocks of rows."""
    scale = train_regimes.std(axis=0) + 1e-12
    train_z = train_regimes / scale
    query_z = query_regimes / scale
    chosen = np.empty(len(query_z), dtype=np.int64)
    for lo in range(0, len(query_z), block):
        rows = query_z[lo:lo + block]
        best, best_cost = None, np.inf
        for start in range(len(train_z) - len(rows) + 1):
            cost = float(((train_z[start:start + len(rows)] - rows)
                          ** 2).sum())
            if cost < best_cost:
                best, best_cost = start, cost
        chosen[lo:lo + len(rows)] = np.arange(best, best + len(rows))
    return train_windows[chosen], chosen


def _prefix_fixture(n_train=300, n_query=260, seed=0):
    rng = np.random.default_rng(seed)
    train_windows = rng.standard_normal((n_train, 60, 12))
    train_regimes = rng.standard_normal((n_train, 4)) * 3
    query_regimes = train_regimes[:n_query].copy()
    query_regimes += rng.standard_normal((n_query, 4)) * 0.01
    return train_windows, train_regimes, query_regimes


@pytest.mark.parametrize("i", [0, 1, 2, 3, 4, 5, 6, 254, 255, 256, 257])
@pytest.mark.parametrize("k", [1, 8])
@pytest.mark.parametrize("seed", [0, 7])
def test_prefix_invariance_parameterized(i, k, seed):
    train_w, train_r, query_r = _prefix_fixture(seed=seed)
    if i + 1 > len(query_r):
        pytest.skip("prefix beyond fixture")
    mutated = query_r.copy()
    mutated[i + 1:] = mutated[i + 1:] * -50 + 100
    gen, idx = causal_retrieval_windows(train_w, train_r, query_r,
                                        seed=seed, k=k)
    gen2, idx2 = causal_retrieval_windows(train_w, train_r, mutated,
                                          seed=seed, k=k)
    assert np.array_equal(idx[:i + 1], idx2[:i + 1])
    assert np.array_equal(gen[:i + 1], gen2[:i + 1])
    gen_p, idx_p = causal_retrieval_windows(
        train_w, train_r, query_r[:i + 1], seed=seed, k=k)
    assert np.array_equal(idx[:i + 1], idx_p)
    assert np.array_equal(gen[:i + 1], gen_p)


def test_prefix_invariance_negative_control_batch_matcher_fails():
    # Adversarial: suffix rows pull the joint block choice, so the
    # retired 4-row batch matcher changes early indices. The old
    # i=3 test passed this implementation; this fixture must not.
    rng = np.random.default_rng(1)
    train_w = rng.standard_normal((40, 60, 12))
    train_r = np.zeros((40, 4))
    train_r[:, 0] = np.arange(40) * 10.0
    query_r = np.zeros((8, 4))
    query_r[:, 0] = [0, 10, 20, 30, 100, 110, 120, 130]
    _g, idx = _batch_matcher(train_w, train_r, query_r)
    # Mutate after i=1, inside the first jointly matched block:
    # the block choice, and therefore indices 0..1, must move.
    mutated = query_r.copy()
    mutated[2:, 0] = [1000, 1010, 1020, 1030, 1040, 1050]
    _g2, idx2 = _batch_matcher(train_w, train_r, mutated)
    assert not np.array_equal(idx[:2], idx2[:2]), \
        "negative control must violate prefix invariance"
    # Causal retrieval on the same fixture is invariant.
    _g3, idx3 = causal_retrieval_windows(train_w, train_r, query_r)
    _g4, idx4 = causal_retrieval_windows(train_w, train_r, mutated)
    assert np.array_equal(idx3[:2], idx4[:2])


# --- P1.2 gate --------------------------------------------------------

def _score(composite, conditional=0.02, temporal=0.02):
    return {"composite": composite, "marginal": composite,
            "temporal": temporal, "conditional": conditional,
            "validity": 0.0, "estimable": True,
            "metric_revision": "depth-metrics-v2",
            "n_real_windows": 1380, "n_gen_windows": 1380}


def _identity(mode="official", split="val"):
    tag = "1" if split == "val" else "2"
    return {"manifest_sha256": "a" * 64, "split": split,
            "metric_revision": "depth-metrics-v2",
            "extraction_revision": "depth-extract-v3",
            "symbols": ["BTCUSDT", "ETHUSDT"],
            "scoring_mode": mode,
            "ordered_window_ids_hash": {"BTCUSDT": tag * 64,
                                        "ETHUSDT": "3" * 64},
            "conditioning_hash": {"BTCUSDT": "4" * 64,
                                  "ETHUSDT": "5" * 64},
            "target_array_hash": {"BTCUSDT": "6" * 64,
                                  "ETHUSDT": "7" * 64},
            "windows_per_symbol": {"BTCUSDT": 1380,
                                   "ETHUSDT": 1380}}


def _baselines():
    return {
        "chunk_copy": {"BTCUSDT": _score(0.03), "ETHUSDT": _score(0.08)},
        "persistence": {"BTCUSDT": _score(1.5), "ETHUSDT": _score(1.1)},
        "causal_regime_retrieval": {
            "BTCUSDT": _score(0.02), "ETHUSDT": _score(0.07)},
    }


def _candidate_report(scores, seed=0, identity=None, **sidecar_over):
    """Complete scorer-schema candidate report fixture.

    Distinct experiment/lineage/attempt/checkpoint per training
    seed by default; campaign_hash and selection_digest are
    stamped by _stamp_evidence once a campaign exists.
    """
    from flowforge.bench.campaign import default_experiment
    identity = identity if identity is not None else _identity()
    arch = sidecar_over.get("arch", "flow")
    config_hash = default_experiment(arch, seed)["config_hash"] \
        if isinstance(seed, int) and not isinstance(seed, bool) \
        else "8" * 64
    sidecar = {
        "schema": "flowforge-depth-generated-v4",
        "condition_source": "val",
        "input_mode": "official", "export_input_mode": "official",
        "training_manifest_sha256": identity.get("manifest_sha256"),
        "manifest_sha256": identity.get("manifest_sha256"),
        "training_seed": seed, "sampling_seed": 123,
        "checkpoint_role": "best", "fixture": False,
        "tiled_conditioning": False,
        "symbols": ["BTCUSDT", "ETHUSDT"],
        "ordered_window_ids_hash": identity.get("ordered_window_ids_hash"),
        "conditioning_hash": identity.get("conditioning_hash"),
        "experiment_id": f"exp-{seed}",
        "attempt_id": f"attempt-{seed}",
        "lineage_id": f"lin-{seed}",
        "checkpoint_sha256": f"{seed + 1:064x}"
        if isinstance(seed, int) and not isinstance(seed, bool)
        else "b" * 64,
        "checkpoint_step": 8000,
        "generator_config_hash": "9" * 64,
        "config_hash": config_hash,
        "campaign_hash": "0" * 64,
        "selection_digest": "0" * 64,
        "data_fingerprint": {"train": "b" * 64, "val": "c" * 64,
                             "normalizer": "d" * 64},
        "gen_steps": 20,
        "number_of_windows": {"BTCUSDT": 1380, "ETHUSDT": 1380},
        "array_digests": {"BTCUSDT": "e" * 64, "ETHUSDT": "f" * 64},
        "projection_report": {"BTCUSDT": {}, "ETHUSDT": {}},
        "metric_revision": "depth-metrics-v2",
        "extraction_revision": "depth-extract-v3",
        "arch": arch}
    sidecar.update(sidecar_over)
    return {"benchmark": "flowforge-depth-v1",
            "scoring_mode": "official", "split": "val",
            "seed": sidecar.get("sampling_seed"),
            "metric_revision": "depth-metrics-v2",
            "extraction_revision": "depth-extract-v3",
            "identity": identity,
            "train_identity": _identity("official", split="train"),
            "campaign_hash": "0" * 64,
            "export_receipt_digest": "a1" * 32,
            "synthetic_sidecar": sidecar,
            "results": {symbol: {"synthetic": score}
                        for symbol, score in scores.items()}}


def _baseline_report(baselines=None, identity=None):
    baselines = baselines if baselines is not None else _baselines()
    identity = identity if identity is not None else _identity("baselines")
    return {"benchmark": "flowforge-depth-v1",
            "scoring_mode": "baselines", "split": "val", "seed": 0,
            "metric_revision": "depth-metrics-v2",
            "extraction_revision": "depth-extract-v3",
            "identity": identity,
            "train_identity": _identity("baselines", split="train"),
            "campaign_hash": None,
            "synthetic_sidecar": None,
            "results": {symbol: {method: baselines[method][symbol]
                                 for method in baselines}
                        for symbol in ("BTCUSDT", "ETHUSDT")}}


def _stamp_evidence(reports, baseline, seeds, sampling_seed=123,
                    arch="flow"):
    """Build campaign, selections, ledger matching the reports.

    Mutates reports in place to stamp campaign_hash and
    selection_digest, exactly as training, export, and scoring
    would. Attack tests stamp first, then mutate one artifact.
    """
    from flowforge.bench.campaign import (
        CAMPAIGN_SCHEMA, LEDGER_SCHEMA, SELECTION_SCHEMA,
        array_fingerprint, campaign_hash, default_experiment,
        protocol_hash, report_digest, selection_digest)
    reports = reports if isinstance(reports, list) else [reports]
    first = reports[0] if reports and isinstance(reports[0], dict) \
        else {}
    identity = first.get("identity") or _identity()
    train_identity = first.get("train_identity") \
        or _identity("official", split="train")

    def fingerprint(ident):
        try:
            return array_fingerprint(ident)
        except (KeyError, TypeError):
            return "0" * 64

    campaign = {
        "schema": CAMPAIGN_SCHEMA,
        "protocol_hash": protocol_hash(),
        "split_manifest_sha256": identity.get(
            "manifest_sha256") or "a" * 64,
        "train_array_fingerprint": fingerprint(train_identity),
        "val_array_fingerprint": fingerprint(identity),
        "baseline_report_sha256": "1" * 64,
        "baseline_report_digest": report_digest(baseline)
        if isinstance(baseline, dict) else "0" * 64,
        "registered_seeds": list(seeds),
        "sampling_seed": sampling_seed,
        "candidate_archs": [arch],
        "experiments": [default_experiment(arch, seed)
                        for seed in seeds],
    }
    approved = campaign_hash(campaign)
    selections, ledger = [], []
    for report in reports:
        if not isinstance(report, dict):
            continue
        sidecar = report.get("synthetic_sidecar") or {}
        if "campaign_hash" in report:
            report["campaign_hash"] = approved
        if "campaign_hash" in sidecar:
            sidecar["campaign_hash"] = approved
        selection = {
            "schema": SELECTION_SCHEMA,
            "experiment_id": sidecar.get("experiment_id"),
            "attempt_id": sidecar.get("attempt_id"),
            "lineage_id": sidecar.get("lineage_id"),
            "training_seed": sidecar.get("training_seed"),
            "arch": sidecar.get("arch"),
            "input_mode": sidecar.get("input_mode"),
            "training_manifest_sha256":
                sidecar.get("training_manifest_sha256"),
            "data_fingerprint": sidecar.get("data_fingerprint"),
            "config_hash": sidecar.get("config_hash"),
            "campaign_hash": approved,
            "selected_step": sidecar.get("checkpoint_step"),
            "selected_checkpoint_sha256":
                sidecar.get("checkpoint_sha256"),
            "checkpoint_role": sidecar.get("checkpoint_role"),
        }
        if "selection_digest" in sidecar:
            sidecar["selection_digest"] = \
                selection_digest(selection)
        selections.append(selection)
        ledger.append({
            "schema": LEDGER_SCHEMA,
            "campaign_hash": approved,
            "report_digest": report_digest(report),
            "export_receipt_digest":
                report.get("export_receipt_digest"),
            "experiment_id": sidecar.get("experiment_id"),
            "attempt_id": sidecar.get("attempt_id"),
            "lineage_id": sidecar.get("lineage_id"),
            "training_seed": sidecar.get("training_seed"),
            "arch": sidecar.get("arch"),
            "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
            "selected_step": sidecar.get("checkpoint_step"),
            "selection_digest": sidecar.get("selection_digest"),
            "config_hash": sidecar.get("config_hash"),
            "sampling_seed": sampling_seed,
        })
    return campaign, ledger, selections


def _gate_call(reports, baseline, seeds, candidate_method="flow",
               registered_sampling_seed=123):
    """Gate through a stamped campaign matching the fixtures.

    Test convenience only: production evaluate_gate derives the
    panel and sampling seed from the campaign manifest and has
    no such caller arguments.
    """
    import copy
    reports = copy.deepcopy(reports)
    baseline = copy.deepcopy(baseline)
    campaign, ledger, selections = _stamp_evidence(
        reports, baseline, seeds,
        sampling_seed=registered_sampling_seed,
        arch=candidate_method if candidate_method in
        ("flow", "transformer") else "flow")
    return evaluate_gate(reports, baseline, campaign, ledger,
                         selections,
                         candidate_method=candidate_method)


def test_gate_pass_and_fail_paths():
    good = {"BTCUSDT": _score(0.018), "ETHUSDT": _score(0.06)}
    decision = _gate_call(
        [_candidate_report(good)], _baseline_report(), [0],
        candidate_method="flow", registered_sampling_seed=123)
    assert decision["passed"] and decision["decision"] == "scale"
    assert decision["official"] is True
    # 0.0195 beats retrieval but not by 5 percent on BTC.
    weak = {"BTCUSDT": _score(0.0195), "ETHUSDT": _score(0.06)}
    decision = _gate_call(
        [_candidate_report(weak)], _baseline_report(), [0],
        candidate_method="flow", registered_sampling_seed=123)
    assert not decision["passed"]
    failed = [c["criterion"] for c in decision["criteria"]
              if not c["passed"]]
    assert any("5pct" in name for name in failed)


def test_gate_rejects_oracle_and_diagnostics():
    good = {"BTCUSDT": _score(0.018), "ETHUSDT": _score(0.06)}
    with pytest.raises(ValueError, match="diagnostic"):
        _gate_call([_candidate_report(good)], _baseline_report(),
                      [0],
                      candidate_method="oracle_regime_chunk_copy",
                      registered_sampling_seed=123)
    # Detached score dicts are not an official input at all.
    with pytest.raises(ValueError, match="complete"):
        _gate_call(good, _baselines(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_identity_and_seed_aggregation():
    identity = _identity()
    assert validate_comparison_identity(identity, dict(identity)) == []
    assert validate_comparison_identity({}, {})
    assert validate_comparison_identity(None, None)
    other = dict(identity, split="test")
    assert validate_comparison_identity(identity, other)
    entry = lambda seed, comp: {"seed": seed, "scores": {
        "BTCUSDT": _score(comp), "ETHUSDT": _score(0.07)}}
    agg = aggregate_seed_results([entry(0, 0.02), entry(1, 0.04)],
                                 [0, 1])
    assert agg["BTCUSDT"]["composite"] == pytest.approx(0.03)
    assert agg["BTCUSDT"]["n_seeds"] == 2
    bad = _score(0.02)
    bad["estimable"] = False
    bad["composite"] = float("nan")
    agg = aggregate_seed_results(
        [entry(0, 0.02),
         {"seed": 1, "scores": {"BTCUSDT": bad,
                                "ETHUSDT": _score(0.07)}}], [0, 1])
    assert agg["BTCUSDT"]["estimable"] is False


# --- P1.4 missing support ---------------------------------------------

def _windows(n=40, seed=0, vol_scale=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 60, len(FEATURE_NAMES)))
    x[:, :, 0] *= vol_scale
    x[:, :, 1] = np.abs(x[:, :, 1]) + 0.5
    x[:, :, 4] = np.tanh(x[:, :, 4])
    x[:, :, 7] = np.tanh(x[:, :, 7])
    x[:, :, 9] = np.tanh(x[:, :, 9]) * 0.9
    for i in (2, 3, 5, 6, 8, 10, 11):
        x[:, :, i] = np.abs(x[:, :, i]) + 1.0
    return x


def test_conditional_missing_generated_tercile_inestimable():
    real = _windows(vol_scale=5.0)
    gen = _windows(seed=1, vol_scale=0.001)  # no high-vol seconds
    score, per = conditional_score(real, gen)
    assert np.isfinite(score)  # scoring convention, never zero
    assert per["estimable"] is False
    assert any(m["side"] == "generated"
               for m in per["missing_support"])
    full = score_windows(real, gen)
    assert full["estimable"] is False
    assert np.isfinite(full["composite"])


def test_responsiveness_missing_support_not_zero():
    real = _windows()
    gen = _windows(seed=2)
    gen[:, :, 9] = 0.0  # never top-decile signed volume
    _score_val, per = conditional_score(real, gen)
    assert per["responsiveness_proxy"] > 0
    assert per["estimable"] is False
    assert any(m["component"] == "responsiveness_proxy"
               for m in per["missing_support"])


def test_nonfinite_generated_inestimable():
    real = _windows()
    gen = _windows(seed=3)
    gen[0, 0, 0] = np.inf
    score = score_windows(real, gen)
    assert score["estimable"] is False
    assert score["validity"] > 0


# --- P1.5 physical consistency ----------------------------------------

def test_physical_consistency_and_projection_report():
    gen = _windows(seed=4)
    # Make depth and imbalance mutually consistent.
    bid = np.expm1(gen[:, :, 2])
    ask = np.expm1(gen[:, :, 3])
    gen[:, :, 4] = (bid - ask) / (bid + ask)
    gen[:, :, 5] = np.log1p(np.expm1(gen[:, :, 5]) + bid)
    gen[:, :, 6] = np.log1p(np.expm1(gen[:, :, 6]) + ask)
    bid20 = np.expm1(gen[:, :, 5])
    ask20 = np.expm1(gen[:, :, 6])
    gen[:, :, 7] = (bid20 - ask20) / (bid20 + ask20)
    consistency = physical_consistency(gen)
    assert consistency["imbalance5_residual_mean"] < 1e-9
    assert consistency["nested_bid_violation_rate"] == 0.0
    raw = gen.copy()
    raw[:, :, 1] = -np.abs(raw[:, :, 1])  # invalid spread
    report = projection_report(raw, physical_projection(raw))
    assert report["raw_validity"] > 0
    assert report["projected_validity"] == 0.0
    assert report["per_feature"]["spread_bps"]["changed_rate"] == 1.0


# --- publication safety ------------------------------------------------

def test_tracked_artifact_policy():
    out = subprocess.run(
        ["git", "-C", ROOT, "ls-files"], capture_output=True,
        text=True, check=True).stdout.splitlines()
    banned_suffixes = (".pt", ".pth", ".ckpt", ".safetensors",
                       ".parquet", ".npy", ".arrow", ".feather",
                       ".pkl", ".joblib")
    reviewed_exceptions = {"demo/demo.npz"}
    offenders = [f for f in out
                 if f.endswith(banned_suffixes)
                 or (f.endswith(".npz")
                     and f not in reviewed_exceptions)
                 or f.startswith(("depth-cache/", "recordings/",
                                  "checkpoints/", "depth-private/",
                                  "depth-exports/"))]
    assert offenders == []


def test_gitignore_covers_depth_artifacts():
    with open(os.path.join(ROOT, ".gitignore")) as fh:
        ignore = fh.read()
    for pattern in ("*.npy", "*.arrow", "*.feather", "*.pkl",
                    "*.joblib", "depth-private/", "depth-exports/",
                    "depth-cache/", "*.parquet", "*.safetensors"):
        assert pattern in ignore


# --- symbol isolation integration and normalization -------------------

def test_symbol_isolation_benchmark_integration(tmp_path):
    # BTC and ETH libraries are deliberately distinguishable by
    # spread level. If the benchmark caller crossed pools, the
    # retrieval marginal error would explode; same-symbol retrieval
    # stays near the real distribution.
    from flowforge.bench.cli import run_benchmark

    def write(symbol, session, iso, bid, ask):
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        path = tmp_path / symbol / session
        (path / "journal").mkdir(parents=True)
        t0 = _epoch_ms(iso)
        records = [("snapshot", 0, {
            "kind": "snapshot", "last_update_id": 1,
            "bids": [[bid, 2.0]], "asks": [[ask, 1.0]]})]
        for k in range(200):
            records.append(("depth", t0 + k * 1000, {
                "kind": "depth", "time_ms": t0 + k * 1000,
                "u_first": k + 2, "u_last": k + 2,
                "bids": [[bid, 2.0 + 0.001 * k]],
                "asks": [[ask, 1.0]]}))
        pq.write_table(pa.table({
            "seq": list(range(len(records))),
            "session_id": ["f"] * len(records),
            "kind": [r[0] for r in records],
            "time_ms": [r[1] for r in records],
            "checksum": [0] * len(records),
            "payload": [json.dumps(r[2]) for r in records],
        }), path / "journal" / "seg-000000.parquet")
        pq.write_table(pa.table({
            "time": [t0 + 500], "price": [(bid + ask) / 2],
            "qty": [0.5], "is_buyer_maker": [False]}),
            path / "trades.parquet")

    write("BTCUSDT", "s-btc-train", "2026-12-17T06:00:00+00:00",
          100.0, 101.0)   # spread about 99 bps
    write("BTCUSDT", "s-btc-val", "2026-12-21T00:00:00+00:00",
          100.0, 101.0)
    write("ETHUSDT", "s-eth-train", "2026-12-17T06:00:00+00:00",
          100.0, 100.1)   # spread about 10 bps
    write("ETHUSDT", "s-eth-val", "2026-12-21T00:00:00+00:00",
          100.0, 100.1)
    manifest = {"rule": "test", "splits": {
        "train": [
            {"symbol": "BTCUSDT", "session": "s-btc-train",
             "start_utc": "2026-12-17T06:00:00+00:00"},
            {"symbol": "ETHUSDT", "session": "s-eth-train",
             "start_utc": "2026-12-17T06:00:00+00:00"}],
        "val": [
            {"symbol": "BTCUSDT", "session": "s-btc-val",
             "start_utc": "2026-12-21T00:00:00+00:00"},
            {"symbol": "ETHUSDT", "session": "s-eth-val",
             "start_utc": "2026-12-21T00:00:00+00:00"}],
    }, "quarantined": [], "invalid": []}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    report = run_benchmark(str(tmp_path), str(manifest_path),
                           split="val")
    for symbol in ("BTCUSDT", "ETHUSDT"):
        retrieval = report["results"][symbol][
            "causal_regime_retrieval"]
        assert retrieval["marginal"] < 0.5, symbol
    assert report["identity"]["ordered_window_ids_hash"]


def test_normalization_std_and_loading_pipeline(tmp_path):
    from flowforge.depth_models.data import (Normalizer, fixture_windows,
                                             load_train_val)
    train_split, val_split = fixture_windows(n=32, seed=6)
    normalizer = Normalizer.fit(train_split)
    pooled = np.concatenate(
        [e["windows"].reshape(-1, 12) for e in train_split.values()])
    assert np.allclose(normalizer.std, pooled.std(0) + 1e-8)
    regimes = np.concatenate([e["regimes"] for e in train_split.values()])
    assert np.allclose(normalizer.regime_std, regimes.std(0) + 1e-8)
    # Mutating validation through the actual loading pipeline shape
    # cannot move fitted statistics.
    for entry in val_split.values():
        entry["windows"] *= 1000.0
        entry["regimes"] *= 1000.0
    refit = Normalizer.fit(train_split)
    assert np.array_equal(refit.std, normalizer.std)
    assert np.array_equal(refit.regime_std, normalizer.regime_std)


def test_official_scoring_requires_paired_sidecar(tmp_path):
    from flowforge.bench.cli import run_benchmark
    manifest = _fixture_manifest_and_data(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    gen_path = str(tmp_path / "gen.npz")
    np.savez_compressed(gen_path, BTCUSDT=np.zeros((2, 60, 12)))
    # No campaign admission: official scoring refuses before
    # any sidecar is trusted; exploratory labels itself.
    with pytest.raises(ValueError, match="campaign manifest"):
        run_benchmark(str(tmp_path), str(manifest_path), split="val",
                      synthetic_npz=gen_path, official=True)
    report = run_benchmark(str(tmp_path), str(manifest_path),
                           split="val", synthetic_npz=gen_path)
    assert report["scoring_mode"] == "exploratory"
    # Sidecar claiming train conditioning is rejected officially.
    sidecar = {"condition_source": "train",
               "manifest_sha256": report["identity"]["manifest_sha256"],
               "ordered_window_ids_hash":
                   report["identity"]["ordered_window_ids_hash"],
               "conditioning_hash":
                   report["identity"]["conditioning_hash"]}
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError, match="campaign manifest"):
        run_benchmark(str(tmp_path), str(manifest_path), split="val",
                      synthetic_npz=gen_path, official=True)
