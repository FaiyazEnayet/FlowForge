"""Stage 3 flowforge P01: temporal quality and coverage tests.

Known-answer fixtures, normal and adversarial: a clean synthetic
session must audit with exact counts, and a session with crossed
quotes, decreasing timestamps, disagreeing metadata, a wrong symbol,
and trades far outside the quote span must be refused, never
quietly accepted. Fixture numbers here are not comparable to
published real-data numbers.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                               "..")))

from flowforge.data import build_dataset, dataset_card
from flowforge.quality import (assert_quality, audit_session_frames,
                               audit_sessions, effective_coverage,
                               inventory_and_audit, mean_w1,
                               nested_train_plan, paired_block_ci,
                               windows_at_stride)

T0 = 1_700_000_000_000  # 2023-11-14T22:13:20Z


def _clean_frames(n_sec=300, t0_ms=T0):
    """Deterministic clean session: 10 Hz quotes, one trade per
    second printing exactly at the mid, so every audit measurement
    has a hand-computed value."""
    n_q = n_sec * 10
    times = t0_ms + np.arange(n_q) * 100
    mid = 100.0 + 0.001 * np.arange(n_q)
    q = pd.DataFrame({
        "time": times,
        "bid_px": mid - 0.05,
        "bid_sz": np.full(n_q, 1.0),
        "ask_px": mid + 0.05,
        "ask_sz": np.full(n_q, 2.0),
    })
    t = pd.DataFrame({
        "time": t0_ms + np.arange(n_sec) * 1000 + 500,
        "price": 100.0 + 0.001 * (np.arange(n_sec) * 10 + 5),
        "qty": np.full(n_sec, 0.5),
        "is_buyer_maker": np.zeros(n_sec, dtype=bool),
    })
    meta = {"symbol": "BTCUSDT", "n_quotes": n_q, "n_trades": n_sec,
            "t0_ms": t0_ms, "t1_ms": t0_ms + (n_q - 1) * 100}
    return q, t, meta


def _write_session(root, name, t0_ms, n_sec=300, symbol="BTCUSDT"):
    q, t, meta = _clean_frames(n_sec=n_sec, t0_ms=t0_ms)
    meta["symbol"] = symbol
    d = root / name
    d.mkdir(parents=True)
    q.to_parquet(d / "quotes.parquet")
    t.to_parquet(d / "trades.parquet")
    with open(d / "meta.json", "w") as fh:
        json.dump(meta, fh)
    return str(d)


def test_stage3_flowforge_01_p01_clean_session_known_answer():
    q, t, meta = _clean_frames()
    entry = audit_session_frames("s0", q, t, meta=meta,
                                 expected_symbol="BTCUSDT")
    assert entry["violations"] == []
    assert entry["utc_day"] == "2023-11-14"
    assert entry["unique_quote_seconds"] == 300
    assert entry["missing_seconds"] == 0
    assert entry["crossed_quotes"] == 0
    assert entry["locked_quotes"] == 0
    assert entry["n_quotes"] == 3000
    assert entry["n_trades"] == 300
    assert entry["volume"] == pytest.approx(150.0)
    assert entry["trades_per_second"] == pytest.approx(1.0)
    assert entry["outside_touch_rate"] == 0.0
    assert entry["trades_outside_quote_span"] == 0
    assert entry["usable_bar_seconds"] == 299  # first bar has no return


def test_stage3_flowforge_01_p01_adversarial_session_refused():
    q, t, meta = _clean_frames()
    q = q.copy()
    t = t.copy()
    q.loc[10, "bid_px"] = q.loc[10, "ask_px"] + 1.0   # crossed quote
    q.loc[20, "time"] = q.loc[19, "time"] - 1          # time decreases
    t.loc[0, "time"] = T0 - 120_000                    # 2 min early
    meta = dict(meta, symbol="ETHUSDT", n_trades=999)
    entry = audit_session_frames("bad", q, t, meta=meta,
                                 expected_symbol="BTCUSDT")
    text = " ".join(entry["violations"])
    assert "crossed" in text
    assert "not monotonic" in text
    assert "symbol" in text
    assert "n_trades" in text
    assert "beyond the quote span" in text
    with pytest.raises(ValueError, match="quality audit failed"):
        assert_quality({"violations": entry["violations"]})


def test_stage3_flowforge_01_p01_missingness_and_gaps_recorded():
    q, t, meta = _clean_frames()
    # Drop quotes for seconds 100..109: a ten-second recording gap.
    keep = ~((q["time"] >= T0 + 100_000) & (q["time"] < T0 + 110_000))
    q = q[keep].reset_index(drop=True)
    meta = dict(meta, n_quotes=len(q))
    entry = audit_session_frames("gap", q, t, meta=meta,
                                 expected_symbol="BTCUSDT")
    assert entry["violations"] == []
    assert entry["missing_seconds"] == 10
    assert entry["unique_quote_seconds"] == 290
    assert entry["segments"] == 2


def test_stage3_flowforge_01_p01_collection_overlap_and_mixed_symbol(tmp_path):
    day = 86_400_000
    a = _write_session(tmp_path, "a", T0)
    b = _write_session(tmp_path, "b", T0 + day)
    report = audit_sessions([a, b], expected_symbol="BTCUSDT")
    assert report["violations"] == []
    assert report["coverage"]["independent_sessions"] == 2
    assert report["coverage"]["distinct_days"] == 2
    assert report["coverage"]["unique_seconds"] == 600
    assert report["day_gaps_between_sessions"] == [1]
    assert_quality(report)

    overlapping = _write_session(tmp_path, "c", T0 + 60_000)
    report = audit_sessions([a, overlapping],
                            expected_symbol="BTCUSDT")
    assert any("overlap" in v for v in report["violations"])

    other = _write_session(tmp_path, "d", T0 + 2 * day,
                           symbol="ETHUSDT")
    report = audit_sessions([a, other])
    assert any("mix symbols" in v for v in report["violations"])


def test_stage3_flowforge_01_p01_inventory_failed_and_holdout(tmp_path):
    day = 86_400_000
    _write_session(tmp_path, "s1", T0)
    _write_session(tmp_path, "s2", T0 + day)
    (tmp_path / "failed").mkdir()
    report = inventory_and_audit(str(tmp_path),
                                 include_days=["2023-11-14"],
                                 expected_symbol="BTCUSDT")
    assert report["failed_folders_excluded"] == ["failed"]
    assert report["sessions_not_audited"] == ["s2"]
    assert report["coverage"]["independent_sessions"] == 1
    assert report["violations"] == []


def _fake_session(i, day):
    return {"session_id": f"s{i}", "utc_day": day,
            "t_min_ms": i * 86_400_000, "t_max_ms": i * 86_400_000 + 1,
            "unique_quote_seconds": 1800, "usable_bar_seconds": 1799,
            "missing_seconds": 0, "n_trades": 1000 * (i + 1),
            "n_quotes": 18000, "volume": 10.0,
            "trades_per_second": float(i + 1),
            "realized_vol_1s": 1e-4 * (i + 1),
            "mean_spread_bps": 0.01}


def test_stage3_flowforge_01_p01_nested_plan_discipline():
    days = [f"2026-10-{d:02d}" for d in range(1, 15)]
    sessions = [_fake_session(i, days[i]) for i in range(14)]
    plan = nested_train_plan(sessions,
                             {"small": 4, "medium": 7, "large": 10},
                             2, 2, excluded_days=["2026-12-09"])
    assert set(plan["arms"]["small"]) < set(plan["arms"]["medium"])
    assert set(plan["arms"]["medium"]) < set(plan["arms"]["large"])
    assert plan["val_days"] == days[10:12]
    assert plan["test_days"] == days[12:14]
    all_days = (plan["arm_days"]["large"] + plan["val_days"]
                + plan["test_days"])
    assert len(all_days) == len(set(all_days)) == 14
    assert plan["no_day_crosses_partitions"] is True

    with pytest.raises(ValueError, match="excluded holdout"):
        nested_train_plan(sessions,
                          {"small": 4, "medium": 7, "large": 10}, 2, 2,
                          excluded_days=[days[13]])
    with pytest.raises(ValueError, match="largest train arm"):
        nested_train_plan(sessions,
                          {"small": 4, "medium": 7, "large": 9}, 2, 2)
    same_day = [_fake_session(i, days[min(i, 12)]) for i in range(14)]
    with pytest.raises(ValueError):
        nested_train_plan(same_day,
                          {"small": 4, "medium": 7, "large": 10}, 2, 2)


def test_stage3_flowforge_01_p01_effective_coverage_known_answer():
    sessions = [_fake_session(i, f"2026-10-{i + 1:02d}")
                for i in range(4)]
    cov = effective_coverage(sessions, n_windows=600)
    assert cov["unique_seconds"] == 7200
    assert cov["independent_hours"] == pytest.approx(2.0)
    assert cov["window_seconds_claimed"] == 36_000
    assert cov["overlap_factor"] == pytest.approx(5.0)
    assert cov["approx_independent_windows"] == pytest.approx(120.0)
    assert cov["activity_trades_per_second"]["ratio_max_min"] == 4.0
    hist = cov["regime_histogram"]["activity"]
    assert sum(hist["counts_low_mid_high"]) == 4


def test_stage3_flowforge_01_p01_mean_w1_and_paired_ci_known_answer():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(50, 60, 7)).astype(np.float32)
    assert mean_w1(real, real) == 0.0
    assert mean_w1(real, real + 1.0) == pytest.approx(1.0)
    gens = {"perfect": [real.copy(), real.copy()],
            "shifted": [real + 1.0, real + 1.0]}
    out = paired_block_ci(real, gens, [("perfect", "shifted")],
                          block_len=10, n_boot=50, seed=0)
    assert out["point_mean_w1"]["perfect"] == 0.0
    assert out["point_mean_w1"]["shifted"] == pytest.approx(1.0)
    diff = out["diffs"]["perfect_minus_shifted"]
    assert diff["point"] == pytest.approx(-1.0)
    assert diff["ci95"] == [pytest.approx(-1.0), pytest.approx(-1.0)]
    assert diff["n_boot_pooled"] == 100


def test_stage3_flowforge_01_p01_windows_at_stride_counts(tmp_path):
    d = _write_session(tmp_path, "s", T0, n_sec=300)
    zeros7, ones7 = np.zeros(7), np.ones(7)
    zeros2, ones2 = np.zeros(2), np.ones(2)
    dense = windows_at_stride([d], 4, zeros7, ones7, zeros2, ones2)
    sparse = windows_at_stride([d], 10, zeros7, ones7, zeros2, ones2)
    # Bars: 299 usable seconds; starts run 60..238 step stride.
    assert len(sparse["x"]) == 18
    assert len(dense["x"]) == 45
    assert dense["x"].shape[1:] == (60, 7)
    assert np.isfinite(dense["x"]).all()
    # Same sessions, denser stride: more windows, same unique seconds.
    assert len(dense["x"]) > len(sparse["x"])


def test_stage3_flowforge_01_p01_dataset_card_updates_automatically(tmp_path):
    day = 86_400_000
    dirs = [_write_session(tmp_path, f"c{i}", T0 + i * day, n_sec=900)
            for i in range(4)]
    report = audit_sessions(dirs, expected_symbol="BTCUSDT")
    assert_quality(report)
    ds = build_dataset(dirs)
    card = dataset_card(ds, quality_report=report)
    assert "Temporal quality and effective coverage" in card
    assert "Independent sessions: 4 on 4 distinct UTC days" in card
    assert report["report_sha256"] in card
    assert "Quality violations: 0" in card
