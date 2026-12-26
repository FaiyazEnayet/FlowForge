"""Causality regression tests for depth benchmark conditioning.

These pin the corrected protocol from docs/depth-causal-correction.md:
regime vectors come from the 60 seconds strictly before each target
window, retrieval keys on both sides are causal, scaling is fit on
train only, and no history crosses a session or recovery boundary.
The future-mutation tests also run against the labeled oracle
diagnostic to show they would have caught the original flaw.
"""

import json

import numpy as np
import pytest

from flowforge.bench.baselines import (causal_retrieval_windows,
                                       oracle_regime_chunk_copy_windows)
from flowforge.bench.data import (FEATURE_NAMES, HISTORY, WINDOW,
                                  make_causal_windows, regime_summary,
                                  session_features_with_meta)
from flowforge.depth_models.data import Normalizer, fixture_windows


def _features(n=360, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, len(FEATURE_NAMES)))
    x[:, 1] = np.abs(x[:, 1]) + 0.5
    x[:, 4] = np.tanh(x[:, 4])
    x[:, 8] = np.abs(x[:, 8]) + 1.0
    return x


def test_future_mutation_leaves_causal_regime_unchanged():
    feats = _features()
    targets, regimes, excluded = make_causal_windows(feats)
    assert excluded == 1  # first aligned window has no history
    mutated = feats.copy()
    mutated[WINDOW:] = mutated[WINDOW:] * 100.0 + 7.0
    targets2, regimes2, _ = make_causal_windows(mutated)
    # First kept target starts at second 60; its regime reads only
    # seconds 0..59, so mutating everything from second 60 on must
    # leave it bit-identical while the target itself changes.
    assert np.array_equal(regimes[0], regimes2[0])
    assert not np.array_equal(targets[0], targets2[0])
    assert np.array_equal(
        regimes[0], regime_summary(feats[:HISTORY][None])[0])


def test_future_mutation_catches_oracle_diagnostic():
    # The same mutation moves the oracle summary, proving the test
    # above distinguishes causal from oracle conditioning.
    feats = _features()
    target = feats[WINDOW:2 * WINDOW][None]
    oracle_before = regime_summary(target)
    mutated = target * 100.0 + 7.0
    assert not np.allclose(oracle_before, regime_summary(mutated))


def test_retrieval_invariance_under_target_mutation():
    train_feats = _features(n=600, seed=1)
    train_windows, train_regimes, _ = make_causal_windows(train_feats)
    query_feats = _features(n=360, seed=2)
    _, query_regimes, _ = make_causal_windows(query_feats)
    _, idx = causal_retrieval_windows(train_windows, train_regimes,
                                      query_regimes, seed=0)
    # Mutate every query target; causal query regimes do not move,
    # so retrieval must return identical train indices.
    mutated = query_feats.copy()
    mutated[WINDOW:] *= -50.0
    _, query_regimes2, _ = make_causal_windows(mutated)
    assert np.array_equal(query_regimes[0], query_regimes2[0])
    _, idx2 = causal_retrieval_windows(train_windows, train_regimes,
                                       query_regimes2[:1], seed=0)
    assert idx2[0] == idx[0]
    # The oracle diagnostic does move under the same mutation.
    targets, _, _ = make_causal_windows(query_feats)
    _, oracle_idx = oracle_regime_chunk_copy_windows(
        train_windows, targets[:1])
    mutated_targets, _, _ = make_causal_windows(mutated)
    _, oracle_idx2 = oracle_regime_chunk_copy_windows(
        train_windows, mutated_targets[:1])
    assert oracle_idx[0] != oracle_idx2[0] or not np.array_equal(
        regime_summary(targets[:1]), regime_summary(mutated_targets[:1]))


def test_candidate_causality_key_ignores_continuation():
    feats = _features(n=600, seed=3)
    _, regimes, _ = make_causal_windows(feats)
    mutated = feats.copy()
    mutated[WINDOW:2 * WINDOW] *= 1000.0  # first kept continuation
    _, regimes2, _ = make_causal_windows(mutated)
    assert np.array_equal(regimes[0], regimes2[0])


def test_timestamp_boundary_history_ends_before_target():
    feats = _features(n=240, seed=4)
    times = np.arange(240, dtype=np.int64) * 1000
    targets, regimes, _ = make_causal_windows(feats, sample_times=times)
    # History is seconds [0, 60), target is [60, 120): the sample at
    # the boundary second 60 belongs to the target, not the history.
    assert np.array_equal(targets[0], feats[60:120])
    assert np.array_equal(regimes[0],
                          regime_summary(feats[0:60][None])[0])
    # A one-second hole inside the history excludes the target.
    holed = times.copy()
    holed[30:] += 1000
    _, _, excluded = make_causal_windows(feats, sample_times=holed)
    assert excluded == 1  # holed run contributes no target


def test_session_and_segment_isolation():
    feats = _features(n=360, seed=5)
    segments = np.zeros(360, dtype=np.int64)
    segments[150:] = 1  # recovery break inside the second target span
    targets, regimes, excluded = make_causal_windows(
        feats, segment_ids=segments)
    # Run 1 (seconds 0..149) keeps target 60 only. Run 2 restarts
    # alignment at 150 and keeps targets 210 and 270. No kept span
    # crosses the break at second 150.
    assert excluded == 2
    assert len(targets) == 3
    assert np.array_equal(targets[0], feats[60:120])
    assert np.array_equal(targets[1], feats[210:270])
    assert np.array_equal(targets[2], feats[270:330])


def test_training_only_scaling_isolation():
    train_split, val_split = fixture_windows(n=32, seed=6)
    normalizer = Normalizer.fit(train_split)
    mean_before = normalizer.mean.copy()
    regime_mean_before = normalizer.regime_mean.copy()
    # Mutating validation cannot move fitted statistics: fit reads
    # the train split only.
    for entry in val_split.values():
        entry["windows"] *= 100.0
        entry["regimes"] *= 100.0
    refit = Normalizer.fit(train_split)
    assert np.array_equal(refit.mean, mean_before)
    assert np.array_equal(refit.regime_mean, regime_mean_before)


def test_symbol_isolation_retrieval_pool():
    # Retrieval is per symbol by construction: the caller passes one
    # symbol's train pool, so indices can only address that pool.
    btc_feats = _features(n=600, seed=7)
    btc_windows, btc_regimes, _ = make_causal_windows(btc_feats)
    eth_query = _features(n=180, seed=8)
    _, eth_regimes, _ = make_causal_windows(eth_query)
    gen, idx = causal_retrieval_windows(btc_windows, btc_regimes,
                                        eth_regimes, seed=0)
    assert np.all(idx < len(btc_windows))
    for row, i in zip(gen, idx):
        assert np.array_equal(row, btc_windows[i])


def _write_recovery_session(root):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    session = root / "BTCUSDT" / "session-recovery"
    (session / "journal").mkdir(parents=True)
    t0 = 1_700_000_000_000
    records = [("snapshot", 0, {
        "kind": "snapshot", "last_update_id": 1,
        "bids": [[100.0, 2.0]], "asks": [[101.0, 1.0]]})]
    for k in range(130):
        records.append(("depth", t0 + k * 1000, {
            "kind": "depth", "time_ms": t0 + k * 1000,
            "u_first": k + 2, "u_last": k + 2,
            "bids": [[100.0, 2.0]], "asks": [[101.0, 1.0]]}))
    # Recovery snapshot after a 60 second silence, new book level.
    records.append(("snapshot", t0 + 190_000, {
        "kind": "snapshot", "last_update_id": 999,
        "bids": [[200.0, 2.0]], "asks": [[201.0, 1.0]]}))
    for k in range(130):
        records.append(("depth", t0 + 190_000 + k * 1000, {
            "kind": "depth", "time_ms": t0 + 190_000 + k * 1000,
            "u_first": 1000 + k, "u_last": 1000 + k,
            "bids": [[200.0, 2.0]], "asks": [[201.0, 1.0]]}))
    table = pa.table({
        "seq": list(range(len(records))),
        "session_id": ["fixture"] * len(records),
        "kind": [r[0] for r in records],
        "time_ms": [r[1] for r in records],
        "checksum": [0] * len(records),
        "payload": [json.dumps(r[2]) for r in records],
    })
    pq.write_table(table, session / "journal" / "seg-000000.parquet")
    trades = pa.table({
        "time": [t0 + 500], "price": [100.5], "qty": [0.5],
        "is_buyer_maker": [False],
    })
    pq.write_table(trades, session / "trades.parquet")
    return session


def test_recovery_snapshot_breaks_segment_no_backfill(tmp_path):
    session = _write_recovery_session(tmp_path)
    feats, times, segments, validity = session_features_with_meta(
        str(session))
    # No samples are fabricated for the silent minute, and the
    # post-recovery samples carry a new segment id.
    assert validity["segment_breaks"] == 1
    assert len(feats) == 260
    assert set(segments.tolist()) == {0, 1}
    gap = np.diff(times)
    assert gap.max() == 61_000
    # First post-recovery return is zero, not a jump across the gap.
    first_after = int(np.argmax(segments == 1))
    assert feats[first_after, 0] == 0.0
    # Causal windows exist on both sides but none crosses the break.
    targets, regimes, excluded = make_causal_windows(
        feats, sample_times=times, segment_ids=segments)
    assert len(targets) == 2
    assert excluded == 2


def test_retrieval_prefix_invariance_k1_and_k8():
    # Per-query retrieval: mutating conditioning rows after position
    # i must not change retrieved indices or outputs through i, and
    # a prefix batch must match the same rows of the full batch
    # under a fixed seed. The old offline batch matcher fails this
    # by construction; causal retrieval must not inherit it.
    train_feats = _features(n=1200, seed=11)
    train_windows, train_regimes, _ = make_causal_windows(train_feats)
    query_feats = _features(n=600, seed=12)
    _, query_regimes, _ = make_causal_windows(query_feats)
    i = 3
    mutated = query_regimes.copy()
    mutated[i + 1:] = mutated[i + 1:] * 100.0 + 50.0
    for k in (1, 8):
        gen, idx = causal_retrieval_windows(
            train_windows, train_regimes, query_regimes, seed=5, k=k)
        gen2, idx2 = causal_retrieval_windows(
            train_windows, train_regimes, mutated, seed=5, k=k)
        assert np.array_equal(idx[:i + 1], idx2[:i + 1])
        assert np.array_equal(gen[:i + 1], gen2[:i + 1])
        gen_prefix, idx_prefix = causal_retrieval_windows(
            train_windows, train_regimes, query_regimes[:i + 1],
            seed=5, k=k)
        assert np.array_equal(idx[:i + 1], idx_prefix)
        assert np.array_equal(gen[:i + 1], gen_prefix)
