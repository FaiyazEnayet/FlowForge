"""Regression tests for the Dec 24 2026 re-audit (FIX FIRST again).

Theme: safeguards that reported success without establishing the
guarantee. Every test here closes a fail-open path: official
scoring binding, gate identity, cache digest completeness,
snapshot timing causality, checkpoint-selection eligibility,
strict JSON, the zero-trade precedence bug, CUDA RNG device
conversion, experiment identity, and preflight honesty.
"""

import itertools
import json
import os

import numpy as np
import pytest
import torch

from flowforge.bench.data import (
    FEATURE_NAMES, array_digest, load_split_windows,
    make_causal_windows_with_meta, manifest_sha256,
    session_features_with_meta)
from flowforge.bench.gate import (
    aggregate_seed_results, evaluate_gate, evaluate_gate_numerical,
    validate_comparison_identity)
from flowforge.bench.metrics import physical_consistency, score_windows
from flowforge.bench.strict_json import dumps_strict, loads_strict
from flowforge.depth_models import train as train_mod
from flowforge.depth_models.data import fixture_windows
from flowforge.depth_models.train import DEFAULTS, export_npz, train
from tests.test_depth_audit_fixes import (
    _baseline_report, _baselines, _candidate_report, _gate_call,
    _epoch_ms, _identity, _manifest, _score,
    _windows, _write_session)

ROOT = os.path.join(os.path.dirname(__file__), "..")
TINY = {"channels": 32, "blocks": 2, "cond_dim": 32}


def _cfg(**over):
    cfg = dict(DEFAULTS, arch="flow", max_steps=2, eval_every=1,
               eval_windows=0, batch_size=4, checkpoint_minutes=0.0,
               patience=10)
    cfg.update(over)
    return cfg


# --- P0.2 gate identity ------------------------------------------------

def _good():
    return {"BTCUSDT": _score(0.018), "ETHUSDT": _score(0.06)}


def test_gate_rejects_missing_both_identities():
    with pytest.raises(ValueError, match="complete|identity"):
        _gate_call(_good(), _baselines(), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    report = _candidate_report(_good())
    del report["identity"]
    with pytest.raises(ValueError, match="identity"):
        _gate_call([report], _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_empty_identities():
    report = _candidate_report(_good(), identity={})
    with pytest.raises(ValueError, match="identity"):
        _gate_call([report], _baseline_report(identity={}), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    assert validate_comparison_identity({}, {})
    assert validate_comparison_identity(None, None)


def test_gate_rejects_single_asset_official_comparison():
    report = _candidate_report({"BTCUSDT": _score(0.018)})
    with pytest.raises(ValueError, match="registered"):
        _gate_call([report], _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_conditioning_hash_mismatch():
    baseline = _identity("baselines")
    baseline["conditioning_hash"] = {"BTCUSDT": "other",
                                     "ETHUSDT": "c2"}
    with pytest.raises(ValueError, match="conditioning_hash"):
        _gate_call([_candidate_report(_good())],
                      _baseline_report(identity=baseline), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_wrong_protocol_revision():
    candidate = _identity()
    candidate["metric_revision"] = "depth-metrics-v1"
    with pytest.raises(ValueError, match="metric_revision"):
        _gate_call(
            [_candidate_report(_good(), identity=candidate)],
            _baseline_report(), [0], candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_exploratory_candidate():
    report = _candidate_report(_good(),
                               identity=_identity("exploratory"))
    report["scoring_mode"] = "exploratory"
    with pytest.raises(ValueError, match="exploratory|official"):
        _gate_call([report], _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_missing_estimable_flag_is_not_true():
    good = _good()
    del good["BTCUSDT"]["estimable"]
    # Complete scorer schema: a missing estimable flag is a
    # malformed report and is rejected, never treated as True.
    with pytest.raises(ValueError, match="estimable"):
        _gate_call(
            [_candidate_report(good)], _baseline_report(), [0],
            candidate_method="flow", registered_sampling_seed=123)
    # Retrieval itself inestimable also blocks the gate.
    baselines = _baselines()
    baselines["causal_regime_retrieval"]["BTCUSDT"]["estimable"] = False
    good["BTCUSDT"]["estimable"] = True
    decision = _gate_call(
        [_candidate_report(good)],
        _baseline_report(baselines=baselines), [0],
        candidate_method="flow", registered_sampling_seed=123)
    assert not decision["passed"]
    # Persistence auxiliary exception: inestimable but numeric is
    # allowed, missing flag is not.
    baselines = _baselines()
    baselines["persistence"]["BTCUSDT"]["estimable"] = False
    decision = _gate_call(
        [_candidate_report(good)],
        _baseline_report(baselines=baselines), [0],
        candidate_method="flow", registered_sampling_seed=123)
    assert decision["passed"]
    del baselines["persistence"]["BTCUSDT"]["estimable"]
    with pytest.raises(ValueError, match="estimable"):
        _gate_call(
            [_candidate_report(good)],
            _baseline_report(baselines=baselines), [0],
            candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_duplicate_seed_results():
    entry = lambda seed: {"seed": seed, "scores": {
        "BTCUSDT": _score(0.02), "ETHUSDT": _score(0.07)}}
    agg = aggregate_seed_results([entry(0), entry(1)],
                                 registered_seeds=[0, 1])
    assert agg["BTCUSDT"]["n_seeds"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_seed_results([entry(0), entry(0)],
                               registered_seeds=[0, 1])
    with pytest.raises(ValueError, match="does not match"):
        aggregate_seed_results([entry(0)], registered_seeds=[0, 1])
    with pytest.raises(ValueError, match="training seed"):
        aggregate_seed_results(
            [{"BTCUSDT": _score(0.02), "ETHUSDT": _score(0.07)}],
            registered_seeds=[0])


# --- P1 metrics: zero-trade truth table, strict JSON, degeneracy ------

def test_zero_trade_consistency_truth_table():
    # Exhaustive over zero_count / zero_vol / zero_signed flags.
    rows = []
    expected = []
    for zero_count, zero_vol, zero_signed in itertools.product(
            [True, False], repeat=3):
        row = np.zeros(len(FEATURE_NAMES))
        row[8] = 0.0 if zero_count else 1.0    # log_trade_count
        row[10] = 0.0 if zero_vol else 1.0     # log_trade_volume
        row[9] = 0.0 if zero_signed else 0.5   # signed_volume_ratio
        rows.append(row)
        expected.append((zero_count != zero_vol)
                        or (zero_count and not zero_signed))
    gen = np.asarray(rows).reshape(-1, 1, len(FEATURE_NAMES))
    rate = physical_consistency(gen)["zero_trade_inconsistency_rate"]
    assert rate == pytest.approx(np.mean(expected))
    # The audit fixture: count 0, volume 0, signed ratio 1.
    row = np.zeros((1, 1, len(FEATURE_NAMES)))
    row[0, 0, 9] = 1.0
    assert physical_consistency(row)[
        "zero_trade_inconsistency_rate"] == 1.0


def test_strict_json_no_infinity_tokens():
    assert loads_strict(dumps_strict({"a": float("inf"),
                                      "b": float("nan")})) == \
        {"a": None, "b": None}
    with pytest.raises(ValueError, match="non-strict"):
        loads_strict('{"a": Infinity}')
    # Missing-support bins serialize open ends as null.
    real = _windows(vol_scale=5.0)
    gen = _windows(seed=1, vol_scale=0.001)
    score = score_windows(real, gen)
    text = dumps_strict(score)
    parsed = loads_strict(text)
    bins = [m["bin"] for m in parsed["detail"]
            ["conditional_components"]["missing_support"]
            if m["component"] == "spread_by_vol_tercile"]
    assert bins and all(b[0] is None or b[1] is None
                        or isinstance(b[0], float) for b in bins)


def test_committed_benchmark_report_is_strict_json():
    path = os.path.join(
        ROOT, "examples", "depth_benchmark_val_results.json")
    with open(path) as fh:
        report = loads_strict(fh.read())
    assert report["metric_revision"] == "depth-metrics-v2"
    incidence_path = os.path.join(
        ROOT, "examples", "depth_incidence_report.json")
    with open(incidence_path) as fh:
        incidence = loads_strict(fh.read())
    assert incidence["manifest_sha256"]
    assert incidence["extraction_revision"] == "depth-extract-v3"


def test_degenerate_generated_series_recorded_and_inestimable():
    real = _windows()
    gen = _windows(seed=5)
    gen[:, :, 4] = 0.25  # constant imbalance5
    score = score_windows(real, gen)
    assert score["estimable"] is False
    assert any("degenerate" in r for r in score["inestimable_reasons"])
    degenerate = score["detail"]["temporal_per_series"][
        "degenerate_correlations"]
    assert any(d["generated_degenerate"] and not d["real_degenerate"]
               for d in degenerate)


# --- P0.3 cache digest completeness ------------------------------------

def _two_symbol_fixture(tmp_path):
    manifest = {"rule": "test", "quarantined": [], "invalid": [],
                "splits": {"train": [], "val": [], "test": []}}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for split, iso in (("train", "2026-12-17T06:00:00+00:00"),
                           ("val", "2026-12-21T01:00:00+00:00")):
            session = f"s-{symbol[:3].lower()}-{split}"
            _write_session(tmp_path, symbol, session, _epoch_ms(iso))
            manifest["splits"][split].append(
                {"symbol": symbol, "session": session,
                 "start_utc": iso})
        manifest["splits"]["test"].append(
            {"symbol": symbol,
             "session": f"s-{symbol[:3].lower()}-test",
             "start_utc": "2026-12-22T00:00:00+00:00"})
    return manifest


def _mutate_cache(cache, mutate):
    with np.load(cache) as blob:
        payload = {k: blob[k] for k in blob.files}
    prov = json.loads(bytes(payload["__provenance_json"]).decode())
    mutate(payload, prov)
    payload["__provenance_json"] = np.frombuffer(
        json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(cache, **payload)


def _resign(payload, prov, key):
    prov["array_digests"][key] = array_digest(payload[key])


def test_reject_missing_array_digests(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val", cache_path=cache)

    def mutate(payload, prov):
        del prov["array_digests"]
        payload["BTCUSDT"] = payload["BTCUSDT"] + 1.0
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="array_digests"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_incomplete_array_digests(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val", cache_path=cache)

    def mutate(payload, prov):
        del prov["array_digests"]["BTCUSDT"]
        payload["BTCUSDT"] = payload["BTCUSDT"] + 1.0
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="array_digests"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_undeclared_cache_array(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val", cache_path=cache)

    def mutate(payload, prov):
        payload["EXTRA"] = np.zeros(3)
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="expected set"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_negative_session_index(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val", cache_path=cache)

    def mutate(payload, prov):
        idx = payload["BTCUSDT__session_idx"].copy()
        idx[0] = -1
        payload["BTCUSDT__session_idx"] = idx
        _resign(payload, prov, "BTCUSDT__session_idx")
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="out of bounds"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_duplicate_window_identity(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    windows, _ = load_split_windows(str(tmp_path), manifest, "val",
                                    cache_path=cache)
    assert len(windows["BTCUSDT"]) >= 2

    def mutate(payload, prov):
        for suffix in ("__session_idx", "__segment",
                       "__history_start_ms", "__target_start_ms",
                       "__target_end_ms"):
            arr = payload[f"BTCUSDT{suffix}"].copy()
            arr[1] = arr[0]
            payload[f"BTCUSDT{suffix}"] = arr
            _resign(payload, prov, f"BTCUSDT{suffix}")
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="duplicate window"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_wrong_symbol_session_reference(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    _, meta = load_split_windows(str(tmp_path), manifest, "val",
                                 cache_path=cache)
    eth_row = next(i for i, row in enumerate(
        meta["provenance"]["session_ids"]) if row[0] == "ETHUSDT")

    def mutate(payload, prov):
        idx = payload["BTCUSDT__session_idx"].copy()
        idx[:] = eth_row
        payload["BTCUSDT__session_idx"] = idx
        _resign(payload, prov, "BTCUSDT__session_idx")
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="owned by"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


def test_reject_reconciliation_disagreement(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val", cache_path=cache)

    def mutate(payload, prov):
        prov["reconciliation"]["BTCUSDT"]["retained_windows"] += 1
    _mutate_cache(cache, mutate)
    with pytest.raises(ValueError, match="reconciliation"):
        load_split_windows(str(tmp_path), manifest, "val",
                           cache_path=cache)


# --- P0.4 snapshot timing ----------------------------------------------

def _write_journal_session(root, records, segments=None):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    session = root / "BTCUSDT" / "session-x"
    (session / "journal").mkdir(parents=True)
    chunks = segments or [records]
    seq = 0
    for file_idx, chunk in enumerate(chunks):
        table = pa.table({
            "seq": list(range(seq, seq + len(chunk))),
            "session_id": ["fixture"] * len(chunk),
            "kind": [r[0] for r in chunk],
            "time_ms": [r[1] for r in chunk],
            "checksum": [0] * len(chunk),
            "payload": [json.dumps(r[2]) for r in chunk],
        })
        seq += len(chunk)
        pq.write_table(
            table, session / "journal" / f"seg-{file_idx:06d}.parquet")
    trades = pa.table({"time": [records[0][1] + 500], "price": [100.5],
                       "qty": [0.5], "is_buyer_maker": [False]})
    pq.write_table(trades, session / "trades.parquet")
    return session


def _snap(last_id=1, bid=100.0, ask=101.0):
    return {"kind": "snapshot", "last_update_id": last_id,
            "bids": [[bid, 2.0]], "asks": [[ask, 1.0]]}


def _depth(t, u, bid=100.0, ask=101.0):
    return {"kind": "depth", "time_ms": t, "u_first": u,
            "u_last": u, "bids": [[bid, 2.0]], "asks": [[ask, 1.0]]}


def test_snapshot_after_first_depth_timestamp_rejected(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", t0 + 3000, _snap())] + [
        ("depth", t0 + k * 1000, _depth(t0 + k * 1000, k + 2))
        for k in range(10)]
    session = _write_journal_session(tmp_path, records)
    with pytest.raises(ValueError, match="book state declared later"):
        session_features_with_meta(str(session))


def test_recovery_snapshot_cannot_initialize_earlier_grid(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    records += [("depth", t0 + k * 1000, _depth(t0 + k * 1000, k + 2))
                for k in range(10)]
    records.append(("snapshot", t0 + 70_000, _snap(999, 200.0, 201.0)))
    records += [("depth", t0 + 69_000 + k * 1000,
                 _depth(t0 + 69_000 + k * 1000, 1000 + k,
                        200.0, 201.0)) for k in range(5)]
    session = _write_journal_session(tmp_path, records)
    with pytest.raises(ValueError, match="book state declared later"):
        session_features_with_meta(str(session))
    # Valid recovery: grid restarts at or after the snapshot as-of.
    records[-5:] = [("depth", t0 + 70_000 + k * 1000,
                     _depth(t0 + 70_000 + k * 1000, 1000 + k,
                            200.0, 201.0)) for k in range(5)]
    session = _write_journal_session(tmp_path / "ok", records)
    _, times, segments, _ = session_features_with_meta(str(session))
    post = times[segments == segments.max()]
    assert post.min() >= t0 + 70_000


def test_cross_file_journal_sequence_regression_rejected(tmp_path):
    t0 = 1_700_000_000_000
    first = [("snapshot", 0, _snap())] + [
        ("depth", t0 + k * 1000, _depth(t0 + k * 1000, k + 2))
        for k in range(5)]
    second = [("depth", t0 + (5 + k) * 1000,
               _depth(t0 + (5 + k) * 1000, 7 + k)) for k in range(5)]
    session = _write_journal_session(tmp_path, first + second,
                                     segments=[first, second])
    # Rewrite second segment with restarted seq numbers.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({
        "seq": list(range(len(second))),
        "session_id": ["fixture"] * len(second),
        "kind": [r[0] for r in second],
        "time_ms": [r[1] for r in second],
        "checksum": [0] * len(second),
        "payload": [json.dumps(r[2]) for r in second],
    }), session / "journal" / "seg-000001.parquet")
    with pytest.raises(ValueError, match="across the full session"):
        session_features_with_meta(str(session))


def test_snapshot_timestamp_sentinel_documented_behavior(tmp_path):
    t0 = 1_700_000_000_000
    # Zero sentinel before depth: accepted initial synchronization.
    records = [("snapshot", 0, _snap())] + [
        ("depth", t0 + k * 1000, _depth(t0 + k * 1000, k + 2))
        for k in range(5)]
    session = _write_journal_session(tmp_path / "a", records)
    feats, _, _, _ = session_features_with_meta(str(session))
    assert len(feats) == 5
    # Zero sentinel recovery after depth: the recorder writes 0
    # for recovery snapshots too. Journal position plus update-ID
    # continuity establish availability; the segment breaks and
    # no sample uses the new book before the first depth after it.
    records.append(("snapshot", 0, _snap(999, 200.0, 201.0)))
    records += [("depth", t0 + 65_000 + k * 1000,
                 _depth(t0 + 65_000 + k * 1000, 1000 + k,
                        200.0, 201.0)) for k in range(5)]
    session = _write_journal_session(tmp_path / "b", records)
    feats, times, segments, validity = session_features_with_meta(
        str(session))
    assert validity["recovery_breaks"] == 1
    post = times[segments == segments.max()]
    assert post.min() == t0 + 65_000
    # Negative snapshot timestamp: rejected.
    bad = [("snapshot", -1, _snap())] + records[1:6]
    session = _write_journal_session(tmp_path / "c", bad)
    with pytest.raises(ValueError, match="negative"):
        session_features_with_meta(str(session))


def test_equal_timestamp_depth_grouping(tmp_path):
    t0 = 1_700_000_000_000
    # Separated by a trade marker: grouped, both updates land in
    # the boundary sample (depth_updates feature counts 2).
    records = [("snapshot", 0, _snap()),
               ("depth", t0, _depth(t0, 2)),
               ("trade", t0, {"kind": "trade"}),
               ("depth", t0, _depth(t0, 3, bid=100.5))]
    session = _write_journal_session(tmp_path / "a", records)
    feats, times, _, validity = session_features_with_meta(str(session))
    assert len(feats) == 1
    assert validity["equal_timestamp_updates"] == 1
    assert feats[0, 11] == pytest.approx(np.log1p(2))
    # Separated by a snapshot: rejected, never grouped across a
    # book change.
    records = [("snapshot", 0, _snap()),
               ("depth", t0, _depth(t0, 2)),
               ("snapshot", 0, _snap(2)),
               ("depth", t0, _depth(t0, 3))]
    session = _write_journal_session(tmp_path / "b", records)
    with pytest.raises(ValueError, match="separated by a snapshot"):
        session_features_with_meta(str(session))


def test_missing_sequence_fields_break_continuity(tmp_path):
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, _snap())]
    records += [("depth", t0 + k * 1000, _depth(t0 + k * 1000, k + 2))
                for k in range(5)]
    bad = _depth(t0 + 5000, 7)
    del bad["u_first"], bad["u_last"]
    records.append(("depth", t0 + 5000, bad))
    records += [("depth", t0 + (6 + k) * 1000,
                 _depth(t0 + (6 + k) * 1000, 8 + k))
                for k in range(5)]
    session = _write_journal_session(tmp_path, records)
    feats, times, _, validity = session_features_with_meta(str(session))
    assert validity["missing_sequence_records"] == 1
    assert validity["sequence_breaks"] == 1
    # No samples from the unverified record onward without a
    # resynchronizing snapshot.
    assert times.max() == t0 + 4000
    assert len(feats) == 5


def test_utc_boundary_no_preceding_partition_contribution():
    # First retained history sample must summarize only seconds
    # inside the partition: its trade interval and return
    # reference both lie at or after the boundary.
    feats = np.zeros((600, len(FEATURE_NAMES)))
    feats[:, 1] = 1.0
    lo = _epoch_ms("2026-12-21T00:00:00+00:00")
    times = lo - 120_000 + np.arange(600) * 1000
    out = make_causal_windows_with_meta(
        feats, times, date_bounds_ms=(lo, lo + 86_400_000))
    assert len(out["targets"]) >= 1
    assert out["history_start_ms"].min() > lo + 1000


# --- P0.5 checkpoint selection eligibility ------------------------------

def _fake_scores(composite, estimable=True):
    return {symbol: {"composite": composite, "marginal": composite,
                     "temporal": 0.02, "conditional": 0.02,
                     "validity": 0.0, "estimable": estimable,
                     "inestimable_reasons": [] if estimable
                     else ["missing support"],
                     "n_real_windows": 16}
            for symbol in ("BTCUSDT", "ETHUSDT")}


def test_inestimable_lower_composite_cannot_replace_best(
        tmp_path, monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=21)
    evaluations = iter([(0.01, _fake_scores(0.01, estimable=False)),
                        (0.05, _fake_scores(0.05))])
    monkeypatch.setattr(train_mod, "evaluate",
                        lambda *a, **k: next(evaluations))
    out = str(tmp_path / "run")
    summary = train(_cfg(max_steps=2), train_split, val_split, out,
                    model_overrides=TINY)
    assert summary["status"] == "completed"
    assert summary["best_step"] == 2
    assert summary["best_val_composite"] == pytest.approx(0.05)
    registry = [json.loads(line) for line in
                open(os.path.join(out, "registry.jsonl"))]
    assert any(r["event"] == "eval_ineligible" for r in registry)


def test_valid_checkpoint_survives_invalid_evaluation(
        tmp_path, monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=22)
    evaluations = iter([(0.05, _fake_scores(0.05)),
                        (0.01, _fake_scores(0.01, estimable=False))])
    monkeypatch.setattr(train_mod, "evaluate",
                        lambda *a, **k: next(evaluations))
    out = str(tmp_path / "run")
    summary = train(_cfg(max_steps=2), train_split, val_split, out,
                    model_overrides=TINY)
    assert summary["best_step"] == 1
    best = torch.load(os.path.join(out, "best.pt"),
                      weights_only=False)
    assert best["step"] == 1


def test_no_eligible_checkpoint_has_explicit_status(
        tmp_path, monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=23)
    monkeypatch.setattr(
        train_mod, "evaluate",
        lambda *a, **k: (0.01, _fake_scores(0.01, estimable=False)))
    out = str(tmp_path / "run")
    summary = train(_cfg(max_steps=2), train_split, val_split, out,
                    model_overrides=TINY)
    assert summary["status"] == "no_eligible_checkpoint"
    assert summary["best_val_composite"] is None
    assert summary["best_step"] is None
    assert not os.path.exists(os.path.join(out, "best.pt"))
    with open(os.path.join(out, "summary.json")) as fh:
        assert loads_strict(fh.read())["status"] == \
            "no_eligible_checkpoint"


def test_early_stopping_interruption_resume_extension(
        tmp_path, monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=24)
    monkeypatch.setattr(
        train_mod, "evaluate",
        lambda *a, **k: (0.05, _fake_scores(0.05)))
    out = str(tmp_path / "run")
    first = train(_cfg(max_steps=20, patience=2), train_split,
                  val_split, out, model_overrides=TINY)
    assert first["steps"] == 3  # best at 1, stale at 2 and 3
    resumed = train(_cfg(max_steps=6, patience=5), train_split,
                    val_split, out,
                    resume=os.path.join(out, "last.pt"),
                    model_overrides=TINY)
    assert resumed["steps"] == 6
    assert resumed["parent_experiment_id"] == first["experiment_id"]
    assert resumed["experiment_id"] != first["experiment_id"]
    assert resumed["lineage_id"] == first["lineage_id"]
    assert resumed["attempt_id"] != first["attempt_id"]


# --- P1 experiment identity, CUDA RNG conversion ------------------------

def test_experiment_identity_budget_and_fresh_dir(tmp_path):
    train_split, val_split = fixture_windows(n=32, seed=25)
    from flowforge.depth_models.models import build_model
    model_config = build_model("flow", **TINY).config()
    ids = {steps: train_mod.experiment_id(
        _cfg(max_steps=steps), train_split, val_split, model_config)
        for steps in (8000, 20000, 40000)}
    assert len(set(ids.values())) == 3
    lineages = {train_mod.lineage_id(
        _cfg(max_steps=steps), train_split, val_split, model_config,
        "cpu") for steps in (8000, 20000, 40000)}
    assert len(lineages) == 1
    out = tmp_path / "run"
    out.mkdir()
    (out / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="not empty"):
        train(_cfg(), train_split, val_split, str(out),
              model_overrides=TINY)


def test_rng_restore_converts_generator_state_to_cpu_bytes():
    # Simulate a checkpoint mapped onto CUDA: generator states
    # arriving as non-byte tensors must be converted before
    # torch.set_rng_state, which requires a CPU byte tensor.
    state = torch.get_rng_state()
    as_float = state.to(torch.float64)
    converted = train_mod._cpu_byte_tensor(as_float)
    assert converted.device.type == "cpu"
    assert converted.dtype == torch.uint8
    assert torch.equal(converted, state)
    train_split, _ = fixture_windows(n=16, seed=26)
    from flowforge.depth_models.data import Normalizer, WindowBatcher
    batcher = WindowBatcher(train_split, Normalizer.fit(train_split),
                            seed=0)
    rng_state = train_mod._rng_state(batcher)
    rng_state["torch_cpu"] = rng_state["torch_cpu"].to(torch.int64)
    train_mod._restore_rng(rng_state, batcher)
    assert torch.equal(torch.get_rng_state(),
                       train_mod._cpu_byte_tensor(
                           rng_state["torch_cpu"]))


def test_evaluate_unequal_symbol_populations_not_truncated():
    train_split, val_split = fixture_windows(n=32, seed=27)
    val_split["ETHUSDT"] = {
        "windows": val_split["ETHUSDT"]["windows"][:10],
        "regimes": val_split["ETHUSDT"]["regimes"][:10]}
    from flowforge.depth_models.data import Normalizer, WindowBatcher
    from flowforge.depth_models.models import build_model
    normalizer = Normalizer.fit(train_split)
    batcher = WindowBatcher(train_split, normalizer, seed=0)
    model = build_model("flow", **TINY)
    _, scores = train_mod.evaluate(
        model, batcher, normalizer, val_split, _cfg(), "cpu")
    assert scores["BTCUSDT"]["n_real_windows"] == 16
    assert scores["ETHUSDT"]["n_real_windows"] == 10


# --- P0.1 official scoring binding --------------------------------------


def _campaign_ctx(root, manifest_path, cache_dir, cfg, sampling_seed):
    """Approved-campaign fixture for a tiny registered run."""
    from flowforge.bench.campaign import (
        EXPERIMENT_CONFIG_KEYS, experiment_config_hash)
    from flowforge.bench.cli import run_benchmark
    from flowforge.bench.preflight import build_campaign_manifest
    from flowforge.depth_models.models import build_model
    baseline_path = str(root / "baseline.json")
    report = run_benchmark(str(root), str(manifest_path),
                           split="val", cache_dir=str(cache_dir))
    with open(baseline_path, "w") as fh:
        fh.write(dumps_strict(report, indent=2) + "\n")
    model_config = build_model("flow", **TINY).config()
    config = {k: cfg[k] for k in EXPERIMENT_CONFIG_KEYS}
    experiment = {
        "arch": "flow", "training_seed": cfg["seed"],
        "config": config, "grad_checkpointing": False,
        "model_config": model_config,
        "config_hash": experiment_config_hash(
            "flow", config, model_config)}
    campaign = build_campaign_manifest(
        str(manifest_path), str(cache_dir), baseline_path,
        [cfg["seed"]], sampling_seed=sampling_seed,
        candidate_archs=("flow",), experiments=[experiment])
    campaign_path = str(root / "campaign.json")
    with open(campaign_path, "w") as fh:
        fh.write(dumps_strict(campaign, indent=2) + "\n")
    return {"campaign": campaign, "campaign_path": campaign_path,
            "baseline_path": baseline_path,
            "baseline_report": report,
            "ledger_path": str(root / "evidence-ledger.jsonl")}


@pytest.fixture(scope="module")
def official_export(tmp_path_factory):
    from flowforge.bench.cli import run_benchmark
    from flowforge.depth_models.data import load_train_val
    root = tmp_path_factory.mktemp("official")
    manifest = _two_symbol_fixture(root)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = root / "cache"
    cache_dir.mkdir()
    for split in ("train", "val"):
        load_split_windows(
            str(root), manifest, split,
            cache_path=str(cache_dir / f"{split}-w60-causal.npz"))
    train_split, val_split = load_train_val(
        cache_dir=str(cache_dir), manifest_path=str(manifest_path))
    cfg = _cfg(max_steps=2)
    ctx = _campaign_ctx(root, manifest_path, cache_dir, cfg,
                        sampling_seed=123)
    out = str(root / "run")
    # Tiny constant-book fixture evaluations are inestimable, so
    # no best.pt would exist. Stub evaluation to an eligible
    # score so the fixture run genuinely selects a best
    # checkpoint through the registered path.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod, "evaluate",
                   lambda *a, **k: (0.05, _fake_scores(0.05)))
        train(cfg, train_split, val_split, out,
              model_overrides=TINY, campaign=ctx["campaign"])
    gen_path = str(root / "gen.npz")
    export_npz(os.path.join(out, "best.pt"), gen_path, seed=123,
               cache_dir=str(cache_dir),
               manifest_path=str(manifest_path),
               campaign=ctx["campaign"])
    return {"root": root, "manifest": manifest,
            "manifest_path": str(manifest_path),
            "cache_dir": str(cache_dir), "out": out,
            "gen_path": gen_path, "run_benchmark": run_benchmark,
            **ctx}


def _score_official(ctx, gen_path=None):
    return ctx["run_benchmark"](
        str(ctx["root"]), ctx["manifest_path"], split="val",
        cache_dir=ctx["cache_dir"],
        synthetic_npz=gen_path or ctx["gen_path"], official=True,
        campaign_manifest_path=ctx["campaign_path"],
        evidence_ledger_path=ctx["ledger_path"],
        export_registry_path=os.path.join(ctx["out"],
                                          "registry.jsonl"))


def _copy_export(ctx, tmp_path, mutate_arrays=None, mutate_sidecar=None):
    with np.load(ctx["gen_path"]) as blob:
        arrays = {k: blob[k] for k in blob.files}
    if mutate_arrays:
        mutate_arrays(arrays)
    gen_path = str(tmp_path / "gen.npz")
    np.savez_compressed(gen_path, **arrays)
    sidecar = json.loads(open(ctx["gen_path"] + ".manifest.json").read())
    if mutate_sidecar:
        mutate_sidecar(sidecar)
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    selection = json.loads(
        open(ctx["gen_path"] + ".selection.json").read())
    with open(gen_path + ".selection.json", "w") as fh:
        json.dump(selection, fh)
    return gen_path


def test_official_scoring_accepts_bound_export(official_export):
    report = _score_official(official_export)
    assert report["scoring_mode"] == "official"
    assert report["seed"] == 123  # sidecar sampling seed preserved
    assert report["identity"]["scoring_mode"] == "official"


def test_official_rejects_reordered_generated_arrays(
        official_export, tmp_path):
    gen = _copy_export(
        official_export, tmp_path,
        mutate_arrays=lambda a: a.update(
            BTCUSDT=a["BTCUSDT"][::-1].copy()))
    with pytest.raises(ValueError, match="digest mismatch"):
        _score_official(official_export, gen)


def test_official_rejects_modified_generated_value(
        official_export, tmp_path):
    def mutate(arrays):
        arrays["ETHUSDT"] = arrays["ETHUSDT"].copy()
        arrays["ETHUSDT"][0, 0, 0] += 1.0
    gen = _copy_export(official_export, tmp_path, mutate_arrays=mutate)
    with pytest.raises(ValueError, match="digest mismatch"):
        _score_official(official_export, gen)


def test_official_rejects_missing_checkpoint_identity(
        official_export, tmp_path):
    gen = _copy_export(
        official_export, tmp_path,
        mutate_sidecar=lambda s: s.pop("checkpoint_sha256"))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _score_official(official_export, gen)


def test_official_rejects_missing_experiment_identity(
        official_export, tmp_path):
    gen = _copy_export(
        official_export, tmp_path,
        mutate_sidecar=lambda s: s.pop("experiment_id"))
    with pytest.raises(ValueError, match="experiment_id"):
        _score_official(official_export, gen)


def test_official_rejects_fixture_or_tiled_export(
        official_export, tmp_path):
    gen = _copy_export(
        official_export, tmp_path,
        mutate_sidecar=lambda s: s.update(fixture=True))
    with pytest.raises(ValueError, match="fixture"):
        _score_official(official_export, gen)
    gen = _copy_export(
        official_export, tmp_path,
        mutate_sidecar=lambda s: s.update(tiled_conditioning=True))
    with pytest.raises(ValueError, match="tiled"):
        _score_official(official_export, gen)


def test_export_rejects_wrong_training_fingerprint(
        official_export, tmp_path):
    # Checkpoint trained on the fixture data, exported against
    # different supplied data: provenance must not transfer.
    blob = torch.load(
        os.path.join(official_export["out"], "last.pt"),
        weights_only=False)
    blob["data_fingerprint"] = dict(blob["data_fingerprint"],
                                    train="0" * 64)
    bad = str(tmp_path / "bad.pt")
    torch.save(blob, bad)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        export_npz(bad, str(tmp_path / "gen.npz"),
                   cache_dir=official_export["cache_dir"],
                   manifest_path=official_export["manifest_path"])


# --- P1 preflight honesty and test authorization ------------------------

def test_preflight_measurable_checks(official_export, monkeypatch):
    from flowforge.bench import preflight as preflight_mod
    from flowforge.bench.preflight import (
        build_campaign_manifest, run_preflight)
    monkeypatch.setattr(
        preflight_mod.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 10_000_000_000})())
    ctx = official_export
    baseline_path = str(ctx["root"] / "baseline.json")
    report = ctx["run_benchmark"](
        str(ctx["root"]), ctx["manifest_path"], split="val",
        cache_dir=ctx["cache_dir"])
    with open(baseline_path, "w") as fh:
        fh.write(dumps_strict(report, indent=2) + "\n")
    campaign = build_campaign_manifest(
        ctx["manifest_path"], ctx["cache_dir"], baseline_path, [0, 1])
    campaign_path = str(ctx["root"] / "campaign.json")
    with open(campaign_path, "w") as fh:
        fh.write(dumps_strict(campaign, indent=2) + "\n")
    result = run_preflight(
        ctx["manifest_path"], ctx["cache_dir"], campaign_path,
        baseline_path)
    failed = [c for c in result["checks"] if not c["passed"]]
    assert result["passed"], failed
    names = {c["check"] for c in result["checks"]}
    assert "test_seal" not in names
    assert "protocol_revisions" not in names
    assert "test_recordings_not_read_by_this_command" in names
    assert result["registered_seeds"] == [0, 1]
    # A campaign manifest that does not match the frozen anchors
    # fails closed; preflight never compares a value to itself.
    campaign["protocol_hash"] = "0" * 64
    with open(campaign_path, "w") as fh:
        fh.write(dumps_strict(campaign, indent=2) + "\n")
    result = run_preflight(
        ctx["manifest_path"], ctx["cache_dir"], campaign_path,
        baseline_path)
    assert not result["passed"]
    failed = {c["check"] for c in result["checks"] if not c["passed"]}
    assert "frozen_protocol_hash_matches" in failed


def test_test_split_requires_confirmation_authorization(
        official_export, tmp_path):
    ctx = official_export
    with pytest.raises(ValueError, match="sealed"):
        ctx["run_benchmark"](
            str(ctx["root"]), ctx["manifest_path"], split="test",
            cache_dir=ctx["cache_dir"])
    auth = {"authorization": "flowforge-depth-confirmation-v1",
            "split": "test", "manifest_sha256": "0" * 64,
            "metric_revision": "depth-metrics-v2",
            "extraction_revision": "depth-extract-v3"}
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps(auth))
    with pytest.raises(ValueError, match="authorization rejected"):
        ctx["run_benchmark"](
            str(ctx["root"]), ctx["manifest_path"], split="test",
            cache_dir=ctx["cache_dir"],
            confirmation_authorization=str(auth_path))
