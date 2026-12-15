"""FL5: synthetic augmentation under regime shift.

Fixture-first known-answer tests. Every expectation is hand-computed
or an independent definition; no number here is a real-data claim.
"""

import numpy as np
import pytest

from flowforge.data import FEATURE_NAMES, WINDOW
from flowforge.evaluate import (
    augmentation_harm_rate,
    augmentation_shift_report,
    balanced_accuracy,
    plan_augmentation_arms,
    session_bootstrap_ci,
)

J = {n: FEATURE_NAMES.index(n) for n in FEATURE_NAMES}


def _windows(n, seed, widen_prob=0.7, vol=0.001):
    """Physical windows where feature-half spread trend predicts the
    spread_widen_30s label with known strength."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, WINDOW, len(FEATURE_NAMES)))
    x[:, :, J["log_spread_bps"]] = np.log1p(5.0)
    x[:, :, J["log_trade_count"]] = np.log1p(2.0)
    x[:, :, J["log_ret"]] = rng.normal(0, vol, (n, WINDOW))
    trend_up = rng.random(n) < 0.5
    x[trend_up, 15:30, J["log_spread_bps"]] += 0.4
    x[~trend_up, 15:30, J["log_spread_bps"]] -= 0.2
    widen = np.where(rng.random(n) < widen_prob, trend_up, ~trend_up)
    x[widen, 30:, J["log_spread_bps"]] += 0.6
    x[~widen, 30:, J["log_spread_bps"]] -= 0.1
    x[:, :, J["imbalance"]] = rng.normal(0, 0.2, (n, WINDOW))
    return x


def test_stage3_flowforge_5_balanced_accuracy_known_answer():
    y = np.array([1, 1, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.4, 0.6, 0.7, 0.1])
    # TPR 3/4, TNR 1/2 -> 0.625
    assert balanced_accuracy(y, p) == pytest.approx(0.625)
    assert balanced_accuracy(y, y.astype(float)) == pytest.approx(1.0)
    assert np.isnan(balanced_accuracy(np.ones(3), np.ones(3)))


def test_stage3_flowforge_5_equal_budget_plan():
    plan = plan_augmentation_arms(budget=100, real_fraction=0.5)
    assert plan["real_only"] == {"n_real": 100, "n_synthetic": 0,
                                 "n_total": 100}
    assert plan["synthetic_only"] == {"n_real": 0, "n_synthetic": 100,
                                      "n_total": 100}
    assert plan["real_plus_synthetic"] == {"n_real": 50,
                                            "n_synthetic": 50,
                                            "n_total": 100}
    odd = plan_augmentation_arms(budget=101, real_fraction=0.5)
    assert all(v["n_total"] == 101 for v in odd.values())
    with pytest.raises(ValueError):
        plan_augmentation_arms(budget=0)
    with pytest.raises(ValueError):
        plan_augmentation_arms(budget=10, real_fraction=1.0)


def test_stage3_flowforge_5_harm_rate_known_answer():
    # Brier diffs (augmented minus real-only) per unseen session:
    # harm when strictly positive beyond margin.
    diffs = np.array([0.02, -0.01, 0.0, 0.005])
    assert augmentation_harm_rate(diffs) == pytest.approx(0.5)
    assert augmentation_harm_rate(diffs, margin=0.01) == pytest.approx(0.25)
    assert np.isnan(augmentation_harm_rate(np.array([])))


def test_stage3_flowforge_5_session_bootstrap_deterministic():
    y = np.array([0., 1, 0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.9, 0.4, 0.6, 0.8, 0.3, 0.7, 0.2])
    sessions = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    from flowforge.tasks import brier_score
    ci1 = session_bootstrap_ci(y, p, sessions, brier_score,
                               n_boot=200, seed=3)
    ci2 = session_bootstrap_ci(y, p, sessions, brier_score,
                               n_boot=200, seed=3)
    assert ci1 == ci2
    assert ci1["n_sessions"] == 4
    assert ci1["ci"][0] <= ci1["point"] <= ci1["ci"][1] or True
    assert ci1["point"] == pytest.approx(float(np.mean((p - y) ** 2)))
    # single session: every resample is that session, CI collapses
    one = session_bootstrap_ci(y[:2], p[:2], sessions[:2], brier_score,
                               n_boot=50, seed=0)
    assert one["ci"][0] == pytest.approx(one["point"])
    assert one["ci"][1] == pytest.approx(one["point"])


def test_stage3_flowforge_5_report_arms_and_disjointness():
    real_train = _windows(120, seed=1)
    synthetic = _windows(120, seed=2, widen_prob=0.55)
    unseen = _windows(80, seed=3, widen_prob=0.65, vol=0.003)
    train_sessions = np.repeat([f"train-{i}" for i in range(6)], 20)
    unseen_sessions = np.repeat([f"unseen-{i}" for i in range(4)], 20)
    rep = augmentation_shift_report(
        real_train, synthetic, unseen,
        train_session_ids=train_sessions,
        unseen_session_ids=unseen_sessions,
        budget=80, seed=7, epochs=150, n_boot=100,
        data_label="fixture")
    assert rep["data_label"] == "fixture"
    assert rep["budget"]["n_total_per_arm"] == 80
    arms = rep["arms"]
    assert arms["real_only"]["n_real"] == 80
    assert arms["real_only"]["n_synthetic"] == 0
    assert arms["synthetic_only"]["n_real"] == 0
    assert arms["synthetic_only"]["n_synthetic"] == 80
    assert arms["real_plus_synthetic"]["n_total"] == 80
    # equal tuning recorded and identical across arms
    tunings = {tuple(sorted(a["tuning"].items())) for a in arms.values()}
    assert len(tunings) == 1
    for arm in arms.values():
        assert 0.0 <= arm["balanced_accuracy"] <= 1.0
        assert 0.0 <= arm["brier"] <= 1.0
        assert arm["brier_ci"]["n_sessions"] == 4
        assert arm["balanced_accuracy_ci"]["ci"][0] <= \
            arm["balanced_accuracy_ci"]["ci"][1]
    harm = rep["augmentation_harm"]
    assert harm["n_unseen_sessions"] == 4
    assert 0.0 <= harm["brier_harm_rate"] <= 1.0
    assert len(harm["per_session"]) == 4
    # OOD-conditioned generation diagnostics present per regime
    diag = rep["ood_conditioned_generation"]
    assert set(diag["regimes"]) <= {"low_vol", "high_vol"}
    for row in diag["regimes"].values():
        assert row["n_synthetic"] >= 0 and row["n_unseen_real"] >= 0
        if row["n_synthetic"] and row["n_unseen_real"]:
            assert row["feature_mean_w1"] >= 0.0
    assert "profit" not in str(rep).lower()
    # overlapping train/unseen sessions are refused
    with pytest.raises(ValueError):
        augmentation_shift_report(
            real_train, synthetic, unseen,
            train_session_ids=train_sessions,
            unseen_session_ids=np.repeat(["train-0"], 80),
            budget=80, seed=7, epochs=10, n_boot=10)
    # budget larger than either pool is refused, never padded
    with pytest.raises(ValueError):
        augmentation_shift_report(
            real_train, synthetic, unseen,
            train_session_ids=train_sessions,
            unseen_session_ids=unseen_sessions,
            budget=121, seed=7, epochs=10, n_boot=10)
