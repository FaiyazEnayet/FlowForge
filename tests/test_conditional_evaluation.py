"""Known-answer and adversarial tests for conditional evaluation.

Fixtures here verify software correctness. They are not empirical
validation and carry no market claim.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from flowforge.evaluation import (
    block_summary, evaluate_conditional, exact_weighted_crps,
    exact_weighted_energy, fair_crps, fair_energy_scores,
    paired_stratified_bootstrap, pairing_destruction,
    reassignment_advantage, retrieval_scores, segment_aware_blocks,
    verify_evidence)


def test_point_mass_energy_and_crps():
    y = np.array([[0.0, 0.0]])
    x = np.zeros((1, 4, 2))
    assert fair_energy_scores(y, x)[0] == pytest.approx(0.0)
    np.testing.assert_allclose(fair_crps(y, x)[0], [0.0, 0.0])
    assert exact_weighted_energy(y[0], np.zeros((3, 2)),
                                 np.full(3, 1 / 3)) == pytest.approx(0.0)


def test_known_answer_two_point_distribution():
    # Support {-1, +1} equally, observation 0: E|X-y|=1, E|X-X'|=1.
    support = np.array([[-1.0], [1.0]])
    w = np.array([0.5, 0.5])
    assert exact_weighted_energy(np.array([0.0]), support, w) == pytest.approx(0.5)
    assert exact_weighted_crps(np.array([0.0]), support, w)[0] == pytest.approx(0.5)


def test_duplicated_supports_equal_combined_weight():
    y = np.array([0.25])
    dup = exact_weighted_energy(y, np.array([[0.0], [0.0], [2.0]]),
                                np.array([1 / 3, 1 / 3, 1 / 3]))
    merged = exact_weighted_energy(y, np.array([[0.0], [2.0]]),
                                   np.array([2 / 3, 1 / 3]))
    assert dup == pytest.approx(merged)
    # Hand value: matched 2/3*0.25+1/3*1.75=0.75; diversity
    # 2*(2/3)(1/3)*2=8/9; score 0.75-4/9=11/36.
    assert dup == pytest.approx(11 / 36)


def test_fair_estimator_removes_sample_count_bias():
    # Balanced samples from the two-point distribution: the fair
    # estimator is unbiased for the exact score 0.5 and converges to
    # it as the sample count grows, unlike the plug-in estimator.
    y = np.array([[0.0]])
    scores = []
    for m in (2, 4, 16, 64):
        x = np.tile(np.array([[-1.0], [1.0]]), (1, m // 2, 1))
        expected = 1.0 - 0.5 * m / (m - 1)
        scores.append(fair_energy_scores(y, x)[0])
        assert scores[-1] == pytest.approx(expected)
    assert abs(scores[-1] - 0.5) < abs(scores[0] - 0.5)


def test_fail_closed_inputs():
    y = np.array([[0.0]])
    with pytest.raises(ValueError):
        fair_energy_scores(y, np.array([[[np.nan], [1.0]]]))
    with pytest.raises(ValueError):
        fair_energy_scores(np.empty((0, 1)), np.empty((0, 2, 1)))
    with pytest.raises(ValueError):
        fair_energy_scores(y, np.zeros((1, 1, 1)))  # one sample
    with pytest.raises(ValueError):
        exact_weighted_energy(y[0], np.array([[0.0], [1.0]]),
                              np.array([0.5, 0.4]))  # weights do not sum to 1
    with pytest.raises(ValueError):
        exact_weighted_energy(y[0], np.array([[np.inf]]), np.array([1.0]))


def _conditional_fixture(n=40, seed=3):
    rng = np.random.default_rng(seed)
    history = rng.normal(size=(n, 2))
    y = history @ np.array([[1.0], [0.5]]) + rng.normal(scale=0.1, size=(n, 1))
    forecasts = y[:, None, :] + rng.normal(scale=0.1, size=(n, 8, 1))
    return history, y, forecasts


def test_pairing_destruction_preserves_collection_and_deteriorates():
    _, y, x = _conditional_fixture()
    rows = pairing_destruction(y, x, seed=1)
    assert rows[0]["relative_change"] == pytest.approx(0.0)
    assert rows[-1]["relative_change"] > 0.2
    energies = [r["energy"] for r in rows]
    assert energies[-1] > energies[0]


def test_unconditional_control_flat_under_reassignment():
    rng = np.random.default_rng(5)
    y = rng.normal(size=(60, 1))
    # Same forecast distribution for every query: assignment is meaningless.
    base = rng.normal(size=(16, 1))
    x = np.tile(base[None, :, :], (60, 1, 1))
    rows = pairing_destruction(y, x, seed=2)
    assert abs(rows[-1]["relative_change"]) < 0.05


def test_reassignment_advantage_sign():
    _, y, x = _conditional_fixture()
    perm = np.roll(np.arange(len(y)), 1)
    assert reassignment_advantage(y, x, perm).mean() > 0
    with pytest.raises(ValueError):
        reassignment_advantage(y, x, np.arange(len(y)))  # fixed points


def test_retrieval_future_rows_cannot_change_candidates():
    rng = np.random.default_rng(7)
    rc = rng.normal(size=(50, 2))
    ro = rc[:, :1] + rng.normal(scale=0.1, size=(50, 1))
    q = rng.normal(size=(5, 2))
    y = q[:, :1]
    kwargs = dict(ks=(1, 4, 8), query_times=np.full(5, 100.0),
                  reference_end_times=np.arange(50.0))
    before = retrieval_scores(q, y, rc, ro, **kwargs)
    rc2 = np.vstack([rc, q])          # perfect future matches
    ro2 = np.vstack([ro, y])
    kwargs2 = dict(ks=(1, 4, 8), query_times=np.full(5, 100.0),
                   reference_end_times=np.concatenate([np.arange(50.0),
                                                       np.full(5, 200.0)]))
    after = retrieval_scores(q, y, rc2, ro2, **kwargs2)
    for k in (1, 4, 8):
        assert after[k]["energy"] == pytest.approx(before[k]["energy"])


def test_retrieval_insufficient_causal_rows_fails():
    with pytest.raises(ValueError):
        retrieval_scores(np.zeros((1, 2)), np.zeros((1, 1)),
                         np.random.default_rng(0).normal(size=(4, 2)),
                         np.zeros((4, 1)), ks=(8,),
                         query_times=np.array([0.0]),
                         reference_end_times=np.arange(4.0))


def test_segment_aware_blocks_split_at_discontinuities():
    ts = np.arange(6) * 60_000.0
    seg = np.array(["a", "a", "a", "b", "b", "b"])
    keys = segment_aware_blocks(ts, seg, block_minutes=60)
    assert len(set(keys.tolist())) == 2
    summary = block_summary(keys)
    assert summary["n_blocks"] == 2 and summary["min_queries"] == 3


def test_bootstrap_one_block_per_stratum_zero_width():
    strata = [
        {"blocks": np.zeros(4, dtype=int), "generator": np.ones(4),
         "comparators": {"k8": np.full(4, 2.0)}},
        {"blocks": np.zeros(3, dtype=int), "generator": np.full(3, 3.0),
         "comparators": {"k8": np.full(3, 4.0)}},
    ]
    out = paired_stratified_bootstrap(strata, reps=50, seed=0)
    # Equal stratum weight: (0.5 + 0.25) / 2, no resampling variation.
    assert out["k8"]["point"] == pytest.approx(0.375)
    assert out["k8"]["ci95"] == pytest.approx([0.375, 0.375])


def test_bootstrap_empty_stratum_fails_closed():
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(
            [{"blocks": np.array([], dtype=int), "generator": np.array([]),
              "comparators": {"k8": np.array([])}}], reps=10)


def test_evaluate_conditional_report():
    history, y, x = _conditional_fixture()
    rng = np.random.default_rng(11)
    rc = rng.normal(size=(80, 2))
    ro = rc @ np.array([[1.0], [0.5]])
    report = evaluate_conditional(
        y, x, history=history,
        reference={"conditions": rc, "outcomes": ro},
        retrieval_k=(1, 8, 32))
    assert report["conditional_energy"] > 0
    assert [r["k"] for r in report["saturation"]] == [1, 8, 32]
    assert report["pairing_destruction"][-1]["relative_change"] > 0


def test_published_evidence_recomputes():
    path = (Path(__file__).resolve().parents[1] / "docs" / "evidence"
            / "validation-aggregate.json")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    result = verify_evidence(evidence)
    assert result["gate_a"] is True
    assert result["gate_b_numeric"] is False
    assert result["positive_seeds"] == 10
    assert result["improvements"]["retrieval_k8"] == pytest.approx(0.0823, abs=5e-4)
    # Descriptive chunk-copy comparison, no significance claim.
    assert result["improvements"]["chunk_copy"] == pytest.approx(0.0721, abs=5e-4)
    assert result["ranking_best_first"][0] == "retrieval_k128"
    assert math.isfinite(result["wider_reversal"])
