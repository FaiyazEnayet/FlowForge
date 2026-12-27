"""Pre-registered depth benchmark metrics. Lower is better throughout.

Headline composite: mean of marginal, temporal, conditional, and
validity components. Metric revision depth-metrics-v3 (Dec 24 2026
miniature-campaign correction): spread-by-volatility tercile edges
are quantiles of the nonzero absolute returns, with the exact-zero
mass joining the lowest stratum. Under depth-metrics-v2 the edges
were quantiles of all absolute returns; with over 60 percent exact
zeros in real validation data the first edge was 0.0 and the first
bin held exact zeros only, which continuous generators cannot
populate, so every neural checkpoint was structurally ineligible.
The miniature campaign caught this before any official training;
no official results are affected. Earlier revisions: v2 exact
empirical Wasserstein-1 and missing-support reporting. Results
under previous revisions are preserved in
docs/depth-causal-correction.md and are not comparable
point-for-point.
"""

from __future__ import annotations

import numpy as np

from . import data as data_mod

METRIC_REVISION = "depth-metrics-v3"
SCORE_COMPONENTS = ("composite", "marginal", "temporal",
                    "conditional", "validity")
ACF_SERIES = ("log_mid_return_bps", "spread_bps", "imbalance5")
ACF_LAGS = (1, 5, 10)
MIN_RESPONSE_OBS = 10


def _feature_index(name):
    # Resolved per call from the authoritative feature
    # order; a captured index dict could drift from it
    # without changing the frozen protocol hash.
    return data_mod.FEATURE_NAMES.index(name)


def _flat(windows):
    return np.asarray(windows, dtype=np.float64).reshape(
        -1, windows.shape[-1])


def wasserstein1(a, b):
    """Exact empirical 1D Wasserstein-1 distance.

    Integrates the absolute CDF difference over the combined sorted
    support: sum_i |F_a(z_i) - F_b(z_i)| * (z_{i+1} - z_i). Exact
    for unequal counts, repeats, and discrete distributions.
    """
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    if len(a) == 0 or len(b) == 0:
        raise ValueError("wasserstein1 needs non-empty samples")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("wasserstein1 needs finite samples")
    support = np.union1d(a, b)
    if len(support) == 1:
        return 0.0
    cdf_a = np.searchsorted(a, support, side="right") / len(a)
    cdf_b = np.searchsorted(b, support, side="right") / len(b)
    widths = np.diff(support)
    return float(np.sum(np.abs(cdf_a[:-1] - cdf_b[:-1]) * widths))


def marginal_score(real, gen):
    """Mean per-feature exact W1 normalized by the real feature std."""
    r, g = _flat(real), _flat(gen)
    scale = r.std(axis=0) + 1e-12
    per = {name: wasserstein1(r[:, i], g[:, i]) / scale[i]
           for i, name in enumerate(data_mod.FEATURE_NAMES)}
    return float(np.mean(list(per.values()))), per


def _acf(windows, idx, lag, absolute=False):
    """(correlation, degenerate). A constant series has no defined
    correlation; the numeric placeholder is 0.0 and degenerate is
    True so callers record it instead of treating it as an
    estimated zero dependence."""
    x = np.asarray(windows, dtype=np.float64)[:, :, idx]
    if absolute:
        x = np.abs(x)
    a = x[:, :-lag].ravel()
    b = x[:, lag:].ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0, True
    return float(np.corrcoef(a, b)[0, 1]), False


def temporal_score(real, gen):
    """Mean absolute ACF error over headline series and lags.

    Degenerate (constant-series) correlations are recorded in
    per["degenerate_correlations"] with the side that collapsed;
    score_windows marks a generated-side collapse against a
    non-degenerate real series inestimable.
    """
    errs, per, degenerate = [], {}, []
    for name in ACF_SERIES:
        for absolute in (False, True) if name == "log_mid_return_bps" \
                else (False,):
            label = f"abs_{name}" if absolute else name
            for lag in ACF_LAGS:
                real_acf, real_deg = _acf(real, _feature_index(name), lag, absolute)
                gen_acf, gen_deg = _acf(gen, _feature_index(name), lag, absolute)
                err = abs(real_acf - gen_acf)
                errs.append(err)
                per[f"{label}_lag{lag}"] = err
                if real_deg or gen_deg:
                    degenerate.append({
                        "series": label, "lag": lag,
                        "real_degenerate": bool(real_deg),
                        "generated_degenerate": bool(gen_deg)})
    per["degenerate_correlations"] = degenerate
    return float(np.mean(errs)), per


def _corr_pairs(windows, x_idx, y_idx, lag):
    """(correlation, degenerate); see _acf for the convention."""
    x = np.asarray(windows, dtype=np.float64)
    a = x[:, :-lag, x_idx].ravel() if lag else x[:, :, x_idx].ravel()
    b = x[:, lag:, y_idx].ravel() if lag else x[:, :, y_idx].ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0, True
    return float(np.corrcoef(a, b)[0, 1]), False


def _bin_bound(value):
    """Strict-JSON bin bound: open ends are null, never Infinity."""
    return None if not np.isfinite(value) else float(value)


def conditional_score(real, gen):
    """Conditional structure a marginal-matching copy can still miss.

    Missing-support policy (registered in docs/depth-benchmark.md):
    a volatility tercile with real support but no generated support,
    or a responsiveness estimate with fewer than MIN_RESPONSE_OBS
    qualifying seconds on either side, is recorded as missing
    support and score_windows marks the method inestimable, which
    makes it ineligible for the gate as a candidate. The numeric
    component uses a deterministic missing-support scoring
    convention, never a silent zero: a missing tercile is charged
    the distance from the real
    bin mean to the nearest occupied generated bin mean, and a
    missing responsiveness estimate is charged the full real
    response magnitude. Baselines such as frozen persistence, whose
    missing support is definitional, therefore keep a numeric
    composite for comparison while remaining flagged. Tied tercile
    edges collapse bins deterministically and are recorded.

    Zero-mass handling (depth-metrics-v3): real one-second returns
    are zero-inflated (over 60 percent exact zeros on validation),
    so tercile edges are the 1/3 and 2/3 quantiles of the nonzero
    absolute returns and the exact-zero mass joins the lowest
    stratum. Every edge is therefore positive whenever any nonzero
    return exists, and a continuous generator populates the lowest
    stratum with its near-zero returns instead of needing exact
    zeros. A generator with no near-zero returns still misses the
    lowest stratum or pays for it in the marginal return
    distribution; it is never silently rewarded. With no nonzero
    real returns there are no edges and a single bin is scored.
    """
    r, g = _flat(real), _flat(gen)
    ret_r = np.abs(r[:, _feature_index("log_mid_return_bps")])
    ret_g = np.abs(g[:, _feature_index("log_mid_return_bps")])
    nonzero_r = ret_r[ret_r > 0]
    edges = np.unique(np.quantile(nonzero_r, [1 / 3, 2 / 3])) \
        if len(nonzero_r) else np.empty(0)
    bounds = [-np.inf, *edges.tolist(), np.inf]
    spread_scale = r[:, _feature_index("spread_bps")].std() + 1e-12
    tercile_errs, missing = [], []
    bin_rows = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        mask_r = (ret_r > lo) & (ret_r <= hi)
        mask_g = (ret_g > lo) & (ret_g <= hi)
        bin_rows.append((lo, hi, mask_r, mask_g))
    occupied_gen_means = [
        g[mask_g, _feature_index("spread_bps")].mean()
        for _lo, _hi, _mr, mask_g in bin_rows if mask_g.sum()]
    for lo, hi, mask_r, mask_g in bin_rows:
        if mask_r.sum() == 0:
            missing.append({"component": "spread_by_vol_tercile",
                            "bin": [_bin_bound(lo), _bin_bound(hi)],
                            "side": "real", "real_n": 0,
                            "gen_n": int(mask_g.sum())})
            continue
        real_mean = r[mask_r, _feature_index("spread_bps")].mean()
        if mask_g.sum() == 0:
            missing.append({"component": "spread_by_vol_tercile",
                            "bin": [_bin_bound(lo), _bin_bound(hi)],
                            "side": "generated",
                            "real_n": int(mask_r.sum()), "gen_n": 0})
            nearest = min(occupied_gen_means,
                          key=lambda m: abs(m - real_mean)) \
                if occupied_gen_means else real_mean
            tercile_errs.append(abs(real_mean - nearest)
                                / spread_scale)
            continue
        tercile_errs.append(abs(
            real_mean - g[mask_g, _feature_index("spread_bps")].mean())
            / spread_scale)
    spread_err = float(np.mean(tercile_errs)) if tercile_errs \
        else float("nan")

    lead_errs, degenerate = [], []
    for x_name, lag in (("imbalance5", 1), ("signed_volume_ratio", 0),
                        ("signed_volume_ratio", 1)):
        real_corr, real_deg = _corr_pairs(
            real, _feature_index(x_name), _feature_index("log_mid_return_bps"), lag)
        gen_corr, gen_deg = _corr_pairs(
            gen, _feature_index(x_name), _feature_index("log_mid_return_bps"), lag)
        lead_errs.append(abs(real_corr - gen_corr))
        if real_deg or gen_deg:
            degenerate.append({
                "series": x_name, "lag": lag,
                "real_degenerate": bool(real_deg),
                "generated_degenerate": bool(gen_deg)})

    def response(windows, threshold):
        x = np.asarray(windows, dtype=np.float64)
        sv = x[:, :-5, _feature_index("signed_volume_ratio")]
        fwd = np.stack([x[:, k + 1:k + 6,
                          _feature_index("log_mid_return_bps")].sum(1)
                        for k in range(x.shape[1] - 5)], axis=1)
        mask = np.abs(sv) >= threshold
        if mask.sum() < MIN_RESPONSE_OBS:
            return None, int(mask.sum())
        return float((np.sign(sv[mask]) * fwd[mask]).mean()), \
            int(mask.sum())

    threshold = float(np.quantile(
        np.abs(r[:, _feature_index("signed_volume_ratio")]), 0.9))
    ret_scale = r[:, _feature_index("log_mid_return_bps")].std() + 1e-12
    resp_r, n_r = response(real, threshold)
    resp_g, n_g = response(gen, threshold)
    if resp_r is None or resp_g is None:
        missing.append({"component": "responsiveness_proxy",
                        "side": "real" if resp_r is None else "generated",
                        "real_n": n_r, "gen_n": n_g,
                        "min_obs": MIN_RESPONSE_OBS})
        # Scoring convention: absent generated response is charged
        # the full real response magnitude, never scored as zero.
        resp_err = (abs(resp_r) / ret_scale if resp_r is not None
                    else float("nan"))
    else:
        resp_err = abs(resp_r - resp_g) / ret_scale
    per = {"spread_by_vol_tercile": spread_err,
           "lead_correlations": float(np.mean(lead_errs)),
           "responsiveness_proxy": float(resp_err),
           "missing_support": missing,
           "degenerate_correlations": degenerate,
           "tercile_edges": [float(e) for e in edges]}
    values = [per["spread_by_vol_tercile"], per["lead_correlations"],
              per["responsiveness_proxy"]]
    per["estimable"] = not any(
        m["side"] == "generated" for m in missing) \
        and bool(np.isfinite(values).all())
    score = float(np.mean(values)) if np.isfinite(values).all() \
        else float("nan")
    return score, per


def validity_score(gen):
    """Physical validity violations in generated feature windows."""
    g = _flat(gen)
    rates = {
        "nonpositive_spread_rate": float(
            np.mean(g[:, _feature_index("spread_bps")] <= 0)),
        "imbalance_out_of_range_rate": float(np.mean(
            (np.abs(g[:, _feature_index("imbalance5")]) > 1)
            | (np.abs(g[:, _feature_index("imbalance20")]) > 1))),
        "negative_depth_rate": float(np.mean(
            (g[:, _feature_index("log_bid_depth5")] < 0)
            | (g[:, _feature_index("log_ask_depth5")] < 0)
            | (g[:, _feature_index("log_bid_depth20")] < 0)
            | (g[:, _feature_index("log_ask_depth20")] < 0))),
        "nonfinite_rate": float(np.mean(~np.isfinite(g))),
    }
    return float(np.mean(list(rates.values()))), rates


def physical_consistency(gen):
    """Cross-feature physical consistency diagnostics (not composite).

    Depth features are log1p of quantity, so physical depth is
    expm1. Reports imbalance-versus-depth residuals for top 5 and
    top 20, nested-depth violations (B20 >= B5, A20 >= A5), and
    zero-trade consistency (zero count exactly when zero volume and
    zero signed ratio).
    """
    g = _flat(gen)
    out = {}
    for level in (5, 20):
        bid = np.expm1(g[:, _feature_index(f"log_bid_depth{level}")])
        ask = np.expm1(g[:, _feature_index(f"log_ask_depth{level}")])
        implied = (bid - ask) / (bid + ask + 1e-12)
        resid = np.abs(g[:, _feature_index(f"imbalance{level}")] - implied)
        out[f"imbalance{level}_residual_mean"] = float(resid.mean())
        out[f"imbalance{level}_residual_p95"] = float(
            np.quantile(resid, 0.95))
    bid5 = np.expm1(g[:, _feature_index("log_bid_depth5")])
    ask5 = np.expm1(g[:, _feature_index("log_ask_depth5")])
    bid20 = np.expm1(g[:, _feature_index("log_bid_depth20")])
    ask20 = np.expm1(g[:, _feature_index("log_ask_depth20")])
    out["nested_bid_violation_rate"] = float(np.mean(bid20 < bid5))
    out["nested_ask_violation_rate"] = float(np.mean(ask20 < ask5))
    out["nested_bid_shortfall_mean"] = float(
        np.maximum(bid5 - bid20, 0).mean())
    out["nested_ask_shortfall_mean"] = float(
        np.maximum(ask5 - ask20, 0).mean())
    zero_count = g[:, _feature_index("log_trade_count")] == 0
    zero_vol = g[:, _feature_index("log_trade_volume")] == 0
    zero_signed = g[:, _feature_index("signed_volume_ratio")] == 0
    out["zero_trade_inconsistency_rate"] = float(np.mean(
        (zero_count != zero_vol) | (zero_count & ~zero_signed)))
    return out


def projection_report(raw, projected):
    """How much a physical projection changed generated windows."""
    r, p = _flat(raw), _flat(projected)
    if r.shape != p.shape:
        raise ValueError(f"shape mismatch raw {r.shape} vs {p.shape}")
    delta = np.abs(p - r)
    per_feature = {}
    for i, name in enumerate(data_mod.FEATURE_NAMES):
        changed = delta[:, i] > 0
        per_feature[name] = {
            "changed_rate": float(changed.mean()),
            "mean_abs_correction": float(delta[:, i].mean()),
            "p95_abs_correction": float(np.quantile(delta[:, i], 0.95)),
        }
    raw_validity, raw_rates = validity_score(raw)
    proj_validity, proj_rates = validity_score(projected)
    return {
        "changed_cell_rate": float(np.mean(delta > 0)),
        "per_feature": per_feature,
        "raw_validity": raw_validity,
        "raw_validity_rates": raw_rates,
        "projected_validity": proj_validity,
        "projected_validity_rates": proj_rates,
        "raw_consistency": physical_consistency(raw),
        "projected_consistency": physical_consistency(projected),
    }


def score_windows(real, gen):
    """Full headline score for one symbol. All components lower-better.

    Nonfinite generated values or inestimable conditional
    diagnostics mark the composite inestimable (NaN) with the
    reason recorded; such a score cannot pass the gate.
    """
    real = np.asarray(real, dtype=np.float64)
    gen = np.asarray(gen, dtype=np.float64)
    if real.ndim != 3 or gen.ndim != 3:
        raise ValueError("windows must be (n, steps, features)")
    if real.shape[1:] != gen.shape[1:]:
        raise ValueError(
            f"shape mismatch real {real.shape} vs gen {gen.shape}")
    if len(real) == 0:
        raise ValueError("real windows are empty")
    if not np.isfinite(real).all():
        raise ValueError("real windows contain nonfinite values")
    if len(gen) == 0:
        nan = float("nan")
        return {"composite": nan, "marginal": nan, "temporal": nan,
                "conditional": nan, "validity": nan,
                "estimable": False,
                "inestimable_reasons": ["no generated windows"],
                "metric_revision": METRIC_REVISION,
                "detail": {}, "n_real_windows": int(len(real)),
                "n_gen_windows": 0}
    validity, validity_per = validity_score(gen)
    consistency = physical_consistency(gen) \
        if np.isfinite(gen).all() else {}
    if not np.isfinite(gen).all():
        nan = float("nan")
        return {
            "composite": nan, "marginal": nan, "temporal": nan,
            "conditional": nan, "validity": validity,
            "estimable": False,
            "inestimable_reasons": ["nonfinite generated values"],
            "metric_revision": METRIC_REVISION,
            "detail": {"validity_rates": validity_per,
                       "physical_consistency": consistency},
            "n_real_windows": int(len(real)),
            "n_gen_windows": int(len(gen)),
        }
    marginal, marginal_per = marginal_score(real, gen)
    temporal, temporal_per = temporal_score(real, gen)
    conditional, conditional_per = conditional_score(real, gen)
    reasons = []
    if conditional_per.get("estimable") is not True:
        reasons.append("conditional diagnostic missing generated "
                       "support recorded in detail; numeric "
                       "composite follows the registered "
                       "missing-support scoring convention and the "
                       "method is gate-ineligible as a candidate")
    collapsed = [
        d for d in temporal_per.get("degenerate_correlations", [])
        + conditional_per.get("degenerate_correlations", [])
        if d["generated_degenerate"] and not d["real_degenerate"]]
    if collapsed:
        reasons.append(
            "generated series degenerate (constant) where the real "
            f"series is not: {collapsed}; placeholder zero "
            "correlations are not estimates")
    composite = float(np.mean([marginal, temporal, conditional,
                               validity]))
    return {
        "composite": composite,
        "marginal": marginal,
        "temporal": temporal,
        "conditional": conditional,
        "validity": validity,
        "estimable": not reasons,
        "inestimable_reasons": reasons,
        "metric_revision": METRIC_REVISION,
        "detail": {
            "marginal_per_feature": marginal_per,
            "temporal_per_series": temporal_per,
            "conditional_components": conditional_per,
            "validity_rates": validity_per,
            "physical_consistency": consistency,
        },
        "n_real_windows": int(len(real)),
        "n_gen_windows": int(len(gen)),
    }
