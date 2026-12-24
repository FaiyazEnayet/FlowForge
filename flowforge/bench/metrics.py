"""Pre-registered depth benchmark metrics. Lower is better throughout.

Headline composite (frozen in docs/depth-benchmark.md before any depth
model exists): mean of marginal, temporal, conditional, and validity
components, each normalized so a perfect generator scores near zero
and the persistence control scores well above one.
"""

from __future__ import annotations

import numpy as np

from .data import FEATURE_NAMES

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
ACF_SERIES = ("log_mid_return_bps", "spread_bps", "imbalance5")
ACF_LAGS = (1, 5, 10)


def _flat(windows):
    return np.asarray(windows, dtype=np.float64).reshape(-1, windows.shape[-1])


def wasserstein1(a, b):
    """Exact 1D W1 for unequal sample sizes via quantile integration."""
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    qs = np.linspace(0.0, 1.0, 2001)
    return float(np.trapezoid(
        np.abs(np.quantile(a, qs) - np.quantile(b, qs)), qs))


def marginal_score(real, gen):
    """Mean per-feature W1 normalized by the real feature std."""
    r, g = _flat(real), _flat(gen)
    scale = r.std(axis=0) + 1e-12
    per = {name: wasserstein1(r[:, i], g[:, i]) / scale[i]
           for i, name in enumerate(FEATURE_NAMES)}
    return float(np.mean(list(per.values()))), per


def _acf(windows, idx, lag, absolute=False):
    x = np.asarray(windows, dtype=np.float64)[:, :, idx]
    if absolute:
        x = np.abs(x)
    a = x[:, :-lag].ravel()
    b = x[:, lag:].ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def temporal_score(real, gen):
    """Mean absolute ACF error over headline series and lags."""
    errs, per = [], {}
    for name in ACF_SERIES:
        for absolute in (False, True) if name == "log_mid_return_bps" \
                else (False,):
            label = f"abs_{name}" if absolute else name
            for lag in ACF_LAGS:
                err = abs(_acf(real, IDX[name], lag, absolute)
                          - _acf(gen, IDX[name], lag, absolute))
                errs.append(err)
                per[f"{label}_lag{lag}"] = err
    return float(np.mean(errs)), per


def _corr_pairs(windows, x_idx, y_idx, lag):
    x = np.asarray(windows, dtype=np.float64)
    a = x[:, :-lag, x_idx].ravel() if lag else x[:, :, x_idx].ravel()
    b = x[:, lag:, y_idx].ravel() if lag else x[:, :, y_idx].ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def conditional_score(real, gen):
    """Conditional structure a marginal-matching copy can still miss.

    Components: spread level by real |return| tercile, imbalance and
    signed-volume lead correlations with returns, and a responsiveness
    proxy: mean 5s forward return after top-decile signed-volume
    seconds (threshold from real data), normalized by real return std.
    The proxy is a gate, not an impact claim: generated windows carry
    no agent orders, so true responsiveness needs the simulator phase.
    """
    r, g = _flat(real), _flat(gen)
    ret_r = np.abs(r[:, IDX["log_mid_return_bps"]])
    edges = np.quantile(ret_r, [1 / 3, 2 / 3])
    spread_scale = r[:, IDX["spread_bps"]].std() + 1e-12
    tercile_errs = []
    for lo, hi in ((-np.inf, edges[0]), (edges[0], edges[1]),
                   (edges[1], np.inf)):
        mask_r = (ret_r > lo) & (ret_r <= hi)
        ret_g = np.abs(g[:, IDX["log_mid_return_bps"]])
        mask_g = (ret_g > lo) & (ret_g <= hi)
        if mask_r.sum() and mask_g.sum():
            tercile_errs.append(abs(
                r[mask_r, IDX["spread_bps"]].mean()
                - g[mask_g, IDX["spread_bps"]].mean()) / spread_scale)
    lead_errs = []
    for x_name, lag in (("imbalance5", 1), ("signed_volume_ratio", 0),
                        ("signed_volume_ratio", 1)):
        lead_errs.append(abs(
            _corr_pairs(real, IDX[x_name], IDX["log_mid_return_bps"], lag)
            - _corr_pairs(gen, IDX[x_name], IDX["log_mid_return_bps"], lag)))

    def response(windows, threshold):
        x = np.asarray(windows, dtype=np.float64)
        sv = x[:, :-5, IDX["signed_volume_ratio"]]
        fwd = np.stack([x[:, k + 1:k + 6, IDX["log_mid_return_bps"]].sum(1)
                        for k in range(x.shape[1] - 5)], axis=1)
        mask = np.abs(sv) >= threshold
        if mask.sum() < 10:
            return 0.0
        return float((np.sign(sv[mask]) * fwd[mask]).mean())

    threshold = float(np.quantile(
        np.abs(r[:, IDX["signed_volume_ratio"]]), 0.9))
    ret_scale = r[:, IDX["log_mid_return_bps"]].std() + 1e-12
    resp_err = abs(response(real, threshold)
                   - response(gen, threshold)) / ret_scale
    per = {"spread_by_vol_tercile": float(np.mean(tercile_errs)),
           "lead_correlations": float(np.mean(lead_errs)),
           "responsiveness_proxy": float(resp_err)}
    return float(np.mean(list(per.values()))), per


def validity_score(gen):
    """Physical validity violations in generated feature windows."""
    g = _flat(gen)
    rates = {
        "nonpositive_spread_rate": float(
            np.mean(g[:, IDX["spread_bps"]] <= 0)),
        "imbalance_out_of_range_rate": float(np.mean(
            (np.abs(g[:, IDX["imbalance5"]]) > 1)
            | (np.abs(g[:, IDX["imbalance20"]]) > 1))),
        "negative_depth_rate": float(np.mean(
            (g[:, IDX["log_bid_depth5"]] < 0)
            | (g[:, IDX["log_ask_depth5"]] < 0)
            | (g[:, IDX["log_bid_depth20"]] < 0)
            | (g[:, IDX["log_ask_depth20"]] < 0))),
        "nonfinite_rate": float(np.mean(~np.isfinite(g))),
    }
    return float(np.mean(list(rates.values()))), rates


def score_windows(real, gen):
    """Full headline score for one symbol. All components lower-better."""
    real = np.asarray(real, dtype=np.float64)
    gen = np.asarray(gen, dtype=np.float64)
    if real.ndim != 3 or gen.ndim != 3:
        raise ValueError("windows must be (n, steps, features)")
    if real.shape[1:] != gen.shape[1:]:
        raise ValueError(
            f"shape mismatch real {real.shape} vs gen {gen.shape}")
    marginal, marginal_per = marginal_score(real, gen)
    temporal, temporal_per = temporal_score(real, gen)
    conditional, conditional_per = conditional_score(real, gen)
    validity, validity_per = validity_score(gen)
    composite = float(np.mean([marginal, temporal, conditional, validity]))
    return {
        "composite": composite,
        "marginal": marginal,
        "temporal": temporal,
        "conditional": conditional,
        "validity": validity,
        "detail": {
            "marginal_per_feature": marginal_per,
            "temporal_per_series": temporal_per,
            "conditional_components": conditional_per,
            "validity_rates": validity_per,
        },
        "n_real_windows": int(len(real)),
        "n_gen_windows": int(len(gen)),
    }
