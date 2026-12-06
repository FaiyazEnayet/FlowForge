"""Stage 3 FF-R09: known-ground-truth market-state generative oracle.

Every numeric expectation below is a hand-computed known answer, a
reproducibility check, or an independent recomputation; none of it
shares code with the module under test beyond the public API. The
numbers here are synthetic-fixture results and are not comparable to
published real-data metrics.
"""

import json

import numpy as np
import pytest

from flowforge.data import FEATURE_NAMES, WINDOW
from flowforge.oracles import (
    ORACLE_FAMILIES,
    detect,
    estimate_imbalance_residual,
    estimate_leadlag,
    estimate_liquidity,
    estimate_volatility_ratio,
    evaluate,
    generate,
    generate_imbalance,
    generate_imbalance_control,
    generate_leadlag,
    generate_leadlag_control,
    generate_liquidity,
    generate_liquidity_control,
    generate_volatility,
    generate_volatility_control,
    make_split,
    negative_control,
    recovery_error,
    run_challenge,
    sweep_family,
)

J_RET = FEATURE_NAMES.index("log_ret")
J_SPR = FEATURE_NAMES.index("log_spread_bps")
J_BID = FEATURE_NAMES.index("log_bid_sz")
J_ASK = FEATURE_NAMES.index("log_ask_sz")
J_IMB = FEATURE_NAMES.index("imbalance")
J_FLOW = FEATURE_NAMES.index("signed_flow")

N = 200
SEED = 0


def _blank(shape=(2, WINDOW, len(FEATURE_NAMES))):
    w = np.zeros(shape, dtype=np.float64)
    w[:, :, J_SPR] = 0.0
    w[:, :, J_BID] = np.log(100.0)
    w[:, :, J_ASK] = np.log(100.0)
    return w


# ------------------------------------------------------------ volatility

def test_volatility_truth_values_and_shape():
    windows, truth = generate_volatility(seed=SEED, n_windows=N)
    assert windows.shape == (N, WINDOW, len(FEATURE_NAMES))
    assert np.isfinite(windows).all()
    assert truth["sigma_lo"] == 0.001
    assert truth["sigma_hi"] == 0.004
    assert truth["ratio"] == 4.0
    assert truth["switch"] == 30


def test_volatility_reproducible_same_seed_and_seed_sensitive():
    w1, _ = generate_volatility(seed=SEED, n_windows=N)
    w2, _ = generate_volatility(seed=SEED, n_windows=N)
    w3, _ = generate_volatility(seed=SEED + 1, n_windows=N)
    np.testing.assert_array_equal(w1, w2)
    assert not np.array_equal(w1, w3)


def test_volatility_ratio_recovered():
    windows, truth = generate_volatility(seed=SEED, n_windows=N)
    est = estimate_volatility_ratio(windows)
    assert abs(est["log_ratio"] - np.log(4.0)) < 0.25
    assert abs(est["rv_lo"] - 0.001) / 0.001 < 0.20
    assert abs(est["rv_hi"] - 0.004) / 0.004 < 0.20


def test_volatility_rv_known_answer():
    w = _blank()
    w[:, :30, J_RET] = 0.002
    w[:, 30:, J_RET] = 0.008
    est = estimate_volatility_ratio(w)
    assert est["ratio"] == pytest.approx(4.0)
    assert est["rv_lo"] == pytest.approx(0.002)
    assert est["rv_hi"] == pytest.approx(0.008)


def test_volatility_control_flat_and_marginals_matched():
    windows, _ = generate_volatility(seed=SEED, n_windows=N)
    control, _ = generate_volatility_control(seed=SEED + 1_000_000, n_windows=N)
    est_c = estimate_volatility_ratio(control)
    assert abs(est_c["log_ratio"]) < np.log(1.25)
    var_o = float(np.var(windows[:, :, J_RET]))
    var_c = float(np.var(control[:, :, J_RET]))
    assert abs(var_c - var_o) / var_o < 0.10


def test_volatility_control_detected():
    windows, truth = generate_volatility(seed=SEED, n_windows=N)
    control, _ = generate_volatility_control(seed=SEED + 1_000_000, n_windows=N)
    assert detect("volatility", estimate_volatility_ratio(windows),
                  estimate_volatility_ratio(control), truth)


# ------------------------------------------------------------ liquidity

def test_liquidity_truth_values_and_shape():
    windows, truth = generate_liquidity(seed=SEED, n_windows=N)
    assert windows.shape == (N, WINDOW, len(FEATURE_NAMES))
    assert np.isfinite(windows).all()
    assert set(np.unique(truth["states"])).issubset({0, 1})
    assert len(truth["states"]) == N * WINDOW
    assert truth["stationary_wide_share"] == 0.5
    assert 10.0 < truth["mean_dwell"] < 40.0  # 1 / (1 - 0.95) = 20


def test_liquidity_reproducible():
    w1, t1 = generate_liquidity(seed=SEED, n_windows=N)
    w2, t2 = generate_liquidity(seed=SEED, n_windows=N)
    np.testing.assert_array_equal(w1, w2)
    np.testing.assert_array_equal(t1["states"], t2["states"])


def test_liquidity_states_recovered():
    windows, truth = generate_liquidity(seed=SEED, n_windows=N)
    est = estimate_liquidity(windows)
    assert est["acf1"] > 0.5
    assert abs(est["wide_share"] - 0.5) < 0.15
    classified = (windows[:, :, J_SPR].ravel() > est["threshold"]).astype(int)
    accuracy = float(np.mean(classified == truth["states"]))
    assert accuracy > 0.98


def test_liquidity_control_has_no_persistence():
    control, _ = generate_liquidity_control(seed=SEED + 1_000_000, n_windows=N)
    est_c = estimate_liquidity(control)
    assert est_c["acf1"] < 0.2
    assert est_c["mean_dwell"] < 5.0


def test_liquidity_control_detected():
    windows, truth = generate_liquidity(seed=SEED, n_windows=N)
    control, _ = generate_liquidity_control(seed=SEED + 1_000_000, n_windows=N)
    assert detect("liquidity", estimate_liquidity(windows),
                  estimate_liquidity(control), truth)


# ------------------------------------------------------------ lead-lag

def test_leadlag_lag_and_beta_recovered():
    windows, truth = generate_leadlag(seed=SEED, n_windows=N)
    assert truth["lag"] == 3 and truth["beta"] == 0.5
    est = estimate_leadlag(windows)
    assert est["lag"] == 3
    assert abs(est["beta"] - 0.5) < 0.15
    assert est["xcorr_at_lag"] > 0.3


def test_leadlag_known_answer_single_impulse():
    w = _blank(shape=(1, WINDOW, len(FEATURE_NAMES)))
    w[0, 10, J_FLOW] = 1.0
    w[0, 13, J_RET] = 0.5
    est = estimate_leadlag(w, max_lag=6)
    assert est["lag"] == 3
    assert est["xcorrs"][3] > 0.9
    assert est["xcorrs"][3] == max(est["xcorrs"])
    assert abs(est["beta"] - 0.5) < 0.05


def test_leadlag_control_flat_and_marginals_matched():
    windows, _ = generate_leadlag(seed=SEED, n_windows=N)
    control, _ = generate_leadlag_control(seed=SEED + 1_000_000, n_windows=N)
    est_c = estimate_leadlag(control)
    assert max(abs(c) for c in est_c["xcorrs"]) < 0.15
    assert abs(est_c["beta"]) < 0.15
    var_o = float(np.var(windows[:, :, J_RET]))
    var_c = float(np.var(control[:, :, J_RET]))
    assert abs(var_c - var_o) / var_o < 0.10


def test_leadlag_control_detected():
    windows, truth = generate_leadlag(seed=SEED, n_windows=N)
    control, _ = generate_leadlag_control(seed=SEED + 1_000_000, n_windows=N)
    assert detect("leadlag", estimate_leadlag(windows),
                  estimate_leadlag(control), truth)


# ------------------------------------------------------------ imbalance

def test_imbalance_exact_by_construction():
    windows, _ = generate_imbalance(seed=SEED, n_windows=N)
    est = estimate_imbalance_residual(windows)
    assert est["mean_abs_residual"] == 0.0
    assert est["max_abs_residual"] == 0.0
    assert est["violation_rate"] == 0.0


def test_imbalance_handcrafted_known_answer():
    w = _blank(shape=(1, WINDOW, len(FEATURE_NAMES)))
    w[:, :, J_BID] = np.log(3.0)
    w[:, :, J_ASK] = np.log(1.0)
    w[:, :, J_IMB] = 0.5  # (3 - 1) / (3 + 1)
    # exp(log(3)) round-trips through float64 with ~1e-16 dust.
    assert estimate_imbalance_residual(w)["mean_abs_residual"] < 1e-12
    w[:, :, J_IMB] = 0.0
    assert estimate_imbalance_residual(w)["mean_abs_residual"] == pytest.approx(0.5)


def test_imbalance_control_detected():
    windows, truth = generate_imbalance(seed=SEED, n_windows=N)
    control, _ = generate_imbalance_control(seed=SEED + 1_000_000, n_windows=N)
    est_c = estimate_imbalance_residual(control)
    assert est_c["mean_abs_residual"] > 0.1
    assert detect("imbalance", estimate_imbalance_residual(windows),
                  est_c, truth)


# ------------------------------------------------------------ registry

def test_registry_covers_all_four_families():
    assert tuple(ORACLE_FAMILIES) == ("volatility", "liquidity",
                                      "leadlag", "imbalance")
    for family in ORACLE_FAMILIES:
        windows, truth = generate(family, seed=SEED, n_windows=50)
        control, _ = negative_control(family, seed=SEED + 1_000_000,
                                      n_windows=50)
        assert windows.shape == (50, WINDOW, len(FEATURE_NAMES))
        assert detect(family, evaluate(family, windows),
                      evaluate(family, control), truth)


def test_invalid_inputs_refused():
    with pytest.raises(ValueError):
        generate("no_such_family")
    with pytest.raises(ValueError):
        generate("volatility", n_windows=0)
    with pytest.raises(ValueError):
        generate("volatility", seed=1.5)
    with pytest.raises(ValueError):
        make_split(1)
    with pytest.raises(ValueError):
        estimate_volatility_ratio(np.zeros((2, 10, 3)))
    with pytest.raises(ValueError):
        generate_leadlag(lag=WINDOW)


# ------------------------------------------------------------ splits / leakage

def test_split_is_disjoint_chronological_and_complete():
    fit, score = make_split(N)
    assert len(set(fit.tolist()) & set(score.tolist())) == 0
    assert len(fit) + len(score) == N
    assert fit.max() < score.min()


def test_no_leakage_fit_threshold_ignores_score_half():
    windows, _ = generate_liquidity(seed=SEED, n_windows=N)
    fit_idx, score_idx = make_split(N)
    threshold = estimate_liquidity(windows[fit_idx])["threshold"]
    perturbed = windows.copy()
    shift = np.random.default_rng(123).normal(0.0, 1.0,
                                              size=(len(score_idx), WINDOW))
    perturbed[score_idx, :, J_SPR] += shift  # move every scored spread
    assert estimate_liquidity(perturbed[fit_idx])["threshold"] == threshold
    est = estimate_liquidity(perturbed[score_idx], threshold=threshold)
    assert est["threshold"] == threshold


def test_recovery_error_is_zero_for_exact_estimates():
    windows, truth = generate_imbalance(seed=SEED, n_windows=N)
    assert recovery_error("imbalance",
                          estimate_imbalance_residual(windows), truth) == 0.0
    windows, truth = generate_volatility(seed=SEED, n_windows=N)
    est = estimate_volatility_ratio(windows)
    assert recovery_error("volatility",
                          {"log_ratio": np.log(truth["ratio"])}, truth) == 0.0


# ------------------------------------------------------------ sweeps

def test_sweep_recovery_improves_with_sample_size():
    for family in ("volatility", "leadlag"):
        errors = {n: [] for n in (25, 400)}
        for seed in (0, 1, 2):
            for row in sweep_family(family, n_windows_list=(25, 400), seed=seed):
                errors[row["n_windows"]].append(row["recovery_error"])
        assert float(np.mean(errors[400])) < float(np.mean(errors[25]))


def test_sweep_final_errors_within_tolerance():
    tolerances = {"volatility": 0.10, "liquidity": 0.20,
                  "leadlag": 0.15, "imbalance": 1e-9}
    for family, tol in tolerances.items():
        rows = sweep_family(family, n_windows_list=(25, 50, 100, 200, 400),
                            seed=SEED)
        assert [r["n_windows"] for r in rows] == [25, 50, 100, 200, 400]
        assert all(np.isfinite(r["recovery_error"]) for r in rows)
        assert rows[-1]["recovery_error"] < tol


# ------------------------------------------------------------ challenge

def test_challenge_detects_all_four_controls():
    record = run_challenge(seed=SEED, n_windows=N)
    assert record["n_families"] == 4
    assert record["n_detected"] == 4
    assert record["all_detected"] is True
    assert set(record["families"]) == set(ORACLE_FAMILIES)
    for family in ORACLE_FAMILIES:
        assert record["families"][family]["detected"] is True


def test_challenge_reproducible_and_json_serializable():
    r1 = run_challenge(seed=SEED, n_windows=N)
    r2 = run_challenge(seed=SEED, n_windows=N)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    r3 = run_challenge(seed=SEED + 1, n_windows=N)
    assert json.dumps(r1, sort_keys=True) != json.dumps(r3, sort_keys=True)
