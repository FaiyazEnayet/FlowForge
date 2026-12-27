"""Known-answer tests for the depth benchmark on synthetic fixtures."""

import json
import os

import numpy as np
import pytest

from flowforge.bench.baselines import (
    GaussianVARBaseline, causal_persistence_windows,
    causal_retrieval_windows, chunk_copy_windows,
    oracle_first_target_state_persistence_windows,
    oracle_regime_chunk_copy_windows)
from flowforge.bench.data import (FEATURE_NAMES, load_manifest,
                                 make_causal_windows, make_windows,
                                 regime_summary, session_features,
                                 split_sessions)
from flowforge.bench.metrics import score_windows, wasserstein1


def _windows(n=40, steps=60, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, steps, len(FEATURE_NAMES))) * scale
    # Plausible ranges: positive spread, imbalance inside [-1, 1].
    x[:, :, 1] = np.abs(x[:, :, 1]) + 0.5
    x[:, :, 4] = np.tanh(x[:, :, 4])
    x[:, :, 7] = np.tanh(x[:, :, 7])
    for i in (2, 3, 5, 6):
        x[:, :, i] = np.abs(x[:, :, i])
    return x


def test_wasserstein_known_answers():
    assert wasserstein1([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert wasserstein1([0.0], [2.0]) == pytest.approx(2.0)
    # Exact empirical W1 is 1.0 here; the retired quantile
    # approximation returned 0.5.
    assert wasserstein1([0.0, 2.0], [1.0]) == pytest.approx(1.0)


def test_identical_windows_score_near_zero():
    real = _windows()
    score = score_windows(real, real.copy())
    assert score["composite"] < 1e-9
    assert score["validity"] == 0.0


def test_shifted_windows_score_worse_than_copy():
    real = _windows()
    shifted = real + 2.0
    assert score_windows(real, shifted)["composite"] > \
        score_windows(real, real.copy())["composite"] + 0.5


def _zero_inflated_windows(n=200, steps=60, seed=11):
    """Real-like windows: about 65 percent exact-zero returns."""
    rng = np.random.default_rng(seed)
    x = _windows(n=n, steps=steps, seed=seed)
    returns = rng.standard_normal((n, steps))
    returns[rng.random((n, steps)) < 0.65] = 0.0
    x[:, :, 0] = returns
    # Spread widens with volatility so the conditional diagnostic
    # has structure to measure.
    x[:, :, 1] = 0.5 + np.abs(returns) + 0.05 * rng.random((n, steps))
    return x


def test_zero_inflated_terciles_admit_continuous_generator():
    # Regression for the Dec 24 2026 miniature-campaign find:
    # quantiles of all absolute returns put the first tercile edge
    # at exactly 0.0, so the first bin held exact zeros only and
    # no continuous generator could ever be eligible.
    real = _zero_inflated_windows()
    ret = np.abs(real[:, :, 0]).ravel()
    assert (ret == 0).mean() > 0.6
    assert np.quantile(ret, 1 / 3) == 0.0  # the old trap
    rng = np.random.default_rng(12)
    gen = _windows(n=200, seed=12)
    gen[:, :, 0] = rng.standard_normal((200, 60))
    gen[:, :, 1] = 0.5 + np.abs(gen[:, :, 0]) \
        + 0.05 * rng.random((200, 60))
    assert not np.any(gen[:, :, 0] == 0.0)
    score = score_windows(real, gen)
    cond = score["detail"]["conditional_components"]
    assert all(edge > 0 for edge in cond["tercile_edges"])
    assert not [m for m in cond["missing_support"]
                if m["component"] == "spread_by_vol_tercile"]
    assert score["estimable"]


def test_zero_inflated_real_copy_and_shifted_spread():
    real = _zero_inflated_windows()
    copy = score_windows(real, real.copy())
    assert copy["estimable"]
    assert copy["composite"] < 1e-9
    rng = np.random.default_rng(13)
    gen = _windows(n=200, seed=13)
    gen[:, :, 0] = rng.standard_normal((200, 60))
    gen[:, :, 1] = 0.5 + np.abs(gen[:, :, 0]) \
        + 0.05 * rng.random((200, 60))
    shifted = gen.copy()
    shifted[:, :, 1] += 2.0
    assert score_windows(real, shifted)["conditional"] > \
        score_windows(real, gen)["conditional"]


def test_generator_without_near_zero_returns_stays_ineligible():
    real = _zero_inflated_windows()
    rng = np.random.default_rng(14)
    gen = _windows(n=200, seed=14)
    gen[:, :, 0] = np.sign(rng.standard_normal((200, 60))) \
        * (5.0 + np.abs(rng.standard_normal((200, 60))))
    score = score_windows(real, gen)
    assert not score["estimable"]
    missing = score["detail"]["conditional_components"][
        "missing_support"]
    assert any(m["component"] == "spread_by_vol_tercile"
               and m["side"] == "generated" for m in missing)


def test_persistence_freezes_book_and_zeroes_flow():
    real = _windows(n=5)
    last_states = real[:, 0, :].copy()
    gen = causal_persistence_windows(last_states, steps=60)
    assert np.allclose(gen[:, :, 1], last_states[:, None, 1])
    assert np.all(gen[:, :, 0] == 0.0)
    assert np.all(gen[:, :, 9] == 0.0)
    # The retired oracle version reads the target's first second.
    oracle = oracle_first_target_state_persistence_windows(real)
    assert np.allclose(oracle[:, :, 1], real[:, :1, 1])


def test_chunk_copy_draws_only_from_train():
    train = _windows(n=10, seed=1)
    gen, idx = chunk_copy_windows(train, 25, seed=3)
    assert gen.shape == (25, 60, len(FEATURE_NAMES))
    for row, i in zip(gen, idx):
        assert np.array_equal(row, train[i])


def test_causal_retrieval_prefers_matching_history_regime():
    calm = _windows(n=20, seed=2, scale=0.1)
    wild = _windows(n=20, seed=3, scale=5.0)
    train = np.concatenate([calm, wild])
    train_regimes = regime_summary(train)
    query_regimes = regime_summary(calm[:5])
    gen, idx = causal_retrieval_windows(train, train_regimes,
                                        query_regimes, seed=0)
    assert np.all(idx < 20)
    # k=8 stochastic variant stays inside the calm block too.
    _, idx8 = causal_retrieval_windows(train, train_regimes,
                                       query_regimes, seed=0, k=8)
    assert np.all(idx8 < 20)


def test_oracle_diagnostic_is_labeled_and_exact():
    train = _windows(n=10, seed=6)
    gen, idx = oracle_regime_chunk_copy_windows(train, train[:3])
    assert np.array_equal(idx, [0, 1, 2])
    assert np.array_equal(gen, train[:3])


def test_gaussian_var_shapes_and_seed_reproducibility():
    train = _windows(n=30, seed=4)
    model = GaussianVARBaseline().fit(train)
    a = model.generate(7, 60, seed=5)
    b = model.generate(7, 60, seed=5)
    assert a.shape == (7, 60, len(FEATURE_NAMES))
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(a))


def test_make_windows_non_overlapping():
    feats = np.arange(200 * 3).reshape(200, 3).astype(float)
    windows = make_windows(feats, window=60)
    assert windows.shape == (3, 60, 3)
    assert windows[1, 0, 0] == 180.0


def test_split_sessions_sorted_and_capped(tmp_path):
    manifest = {"quarantined": [], "invalid": [], "splits": {"val": [
        {"symbol": "ETHUSDT", "session": "s2",
         "start_utc": "2026-12-21T01:00:00+00:00"},
        {"symbol": "BTCUSDT", "session": "s1",
         "start_utc": "2026-12-21T00:00:00+00:00"},
        {"symbol": "BTCUSDT", "session": "s3",
         "start_utc": "2026-12-21T02:00:00+00:00"},
    ]}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    loaded = load_manifest(path)
    rows = split_sessions(loaded, "val", max_per_symbol=1)
    assert [r["session"] for r in rows] == ["s1", "s2"]
    with pytest.raises(ValueError):
        split_sessions(loaded, "test")


def _write_session(root):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    session = root / "BTCUSDT" / "session-fixture"
    (session / "journal").mkdir(parents=True)
    t0 = 1_700_000_000_000
    records = [
        ("session_start", 0, {"kind": "session_start",
                              "symbol": "BTCUSDT"}),
        ("snapshot", 0, {"kind": "snapshot", "last_update_id": 1,
                         "bids": [[100.0, 2.0], [99.0, 3.0]],
                         "asks": [[101.0, 1.0], [102.0, 4.0]]}),
    ]
    for k in range(130):
        records.append(("depth", t0 + k * 1000, {
            "kind": "depth", "time_ms": t0 + k * 1000,
            "u_first": k + 2, "u_last": k + 2,
            "bids": [[100.0, 2.0 + 0.01 * k]],
            "asks": [[101.0, 1.0]]}))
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
        "time": [t0 + 500, t0 + 1500],
        "price": [100.5, 100.5],
        "qty": [0.5, 0.25],
        "is_buyer_maker": [False, True],
    })
    pq.write_table(trades, session / "trades.parquet")
    return session


def test_session_features_reconstructs_fixture_book(tmp_path):
    session = _write_session(tmp_path)
    feats, validity = session_features(str(session))
    assert feats.shape == (130, len(FEATURE_NAMES))
    assert validity["crossed_rate"] == 0.0
    # Spread 1.0 on mid 100.5 is about 99.5 bps.
    assert feats[0, 1] == pytest.approx(1e4 / 100.5, rel=1e-6)
    # Sample t covers trades in (t-1s, t]: the taker-buy at t0+500ms
    # lands in sample 1, the taker-sell at t0+1500ms in sample 2.
    assert feats[1, 9] == pytest.approx(1.0)
    assert feats[2, 9] == pytest.approx(-1.0)
    # Bid depth grows with k, so imbalance rises.
    assert feats[-1, 4] > feats[0, 4]
    assert os.path.basename(str(session)) == "session-fixture"
