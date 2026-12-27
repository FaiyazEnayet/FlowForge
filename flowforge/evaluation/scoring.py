"""Conditional scoring: fair sampled and exact weighted estimators.

Energy score for forecast distribution F and observation y:
    ES(F, y) = E||X - y|| - 0.5 * E||X - X'||
CRPS is the one-dimensional case applied per summary dimension.

Two estimators are kept distinct on purpose:
- Fair sampled: forecasts are Monte Carlo draws. The diversity term
  excludes self-pairs, which removes the finite-sample bias that would
  otherwise penalize methods scored with fewer samples.
- Exact weighted: the forecast is a finite weighted distribution (for
  example k retrieved historical outcomes with weight 1/k each). The
  diagonal is included because it is part of the stated distribution,
  not a sampling artifact. Duplicated support points therefore score
  exactly as their combined weight requires.
"""
from __future__ import annotations

import numpy as np

from .contracts import check_forecasts, check_observations, check_weights


def _pairwise_norms(a, b):
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def fair_energy_scores(observations, forecasts):
    """Per-query fair energy scores. forecasts: (n, m, dim)."""
    y = check_observations(observations)
    x = check_forecasts(forecasts, y.shape[0], y.shape[1])
    m = x.shape[1]
    matched = np.linalg.norm(x - y[:, None, :], axis=-1).mean(axis=1)
    diversity = np.empty(y.shape[0])
    for i in range(y.shape[0]):
        d = _pairwise_norms(x[i], x[i])
        diversity[i] = d.sum() / (m * (m - 1))
    return matched - 0.5 * diversity


def exact_weighted_energy(observation, support, weights):
    """Energy score of one finite weighted forecast distribution."""
    y = np.asarray(observation, dtype=float)
    s = np.asarray(support, dtype=float)
    if s.ndim != 2 or s.shape[0] == 0:
        raise ValueError("support must be a nonempty (n_support, dim) array")
    if y.ndim != 1 or y.shape[0] != s.shape[1]:
        raise ValueError("observation dimension must match support")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
        raise ValueError("observation and support must be finite")
    w = check_weights(weights, s.shape[0])
    matched = float(w @ np.linalg.norm(s - y[None, :], axis=1))
    diversity = float(w @ _pairwise_norms(s, s) @ w)
    return matched - 0.5 * diversity


def fair_crps(observations, forecasts):
    """Per-query, per-dimension fair CRPS. Returns (n, dim)."""
    y = check_observations(observations)
    x = check_forecasts(forecasts, y.shape[0], y.shape[1])
    m = x.shape[1]
    matched = np.abs(x - y[:, None, :]).mean(axis=1)
    diversity = np.empty_like(y)
    for i in range(y.shape[0]):
        d = np.abs(x[i][:, None, :] - x[i][None, :, :])
        diversity[i] = d.sum(axis=(0, 1)) / (m * (m - 1))
    return matched - 0.5 * diversity


def exact_weighted_crps(observation, support, weights):
    """Per-dimension CRPS of one finite weighted distribution."""
    y = np.asarray(observation, dtype=float)
    s = np.asarray(support, dtype=float)
    if s.ndim != 2 or s.shape[0] == 0:
        raise ValueError("support must be a nonempty (n_support, dim) array")
    if y.ndim != 1 or y.shape[0] != s.shape[1]:
        raise ValueError("observation dimension must match support")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
        raise ValueError("observation and support must be finite")
    w = check_weights(weights, s.shape[0])
    matched = w @ np.abs(s - y[None, :])
    diversity = np.einsum("i,ijd,j->d", w, np.abs(s[:, None, :] - s[None, :, :]), w)
    return matched - 0.5 * diversity


def reassignment_advantage(observations, forecasts, permutation):
    """Matched advantage over reassigned forecasts, per query.

    advantage = 1 - matched_distance / reassigned_distance, where the
    distances are mean sample-to-observation distances. A method that
    ignores its conditioning has advantage near zero under a random
    permutation; a conditioning-sensitive method is positive.
    """
    y = check_observations(observations)
    x = check_forecasts(forecasts, y.shape[0], y.shape[1])
    perm = np.asarray(permutation)
    if perm.shape != (y.shape[0],) or sorted(perm.tolist()) != list(range(y.shape[0])):
        raise ValueError("permutation must permute all query indices")
    if np.any(perm == np.arange(y.shape[0])):
        raise ValueError("permutation must have no fixed points (derangement)")
    matched = np.linalg.norm(x - y[:, None, :], axis=-1).mean(axis=1)
    reassigned = np.linalg.norm(x[perm] - y[:, None, :], axis=-1).mean(axis=1)
    if np.any(reassigned <= 0):
        raise ValueError("reassigned distance must be positive")
    return 1.0 - matched / reassigned
