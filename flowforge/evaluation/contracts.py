"""Strict input contracts for conditional evaluation.

Every public entry point fails closed: empty populations, nonfinite
values, mismatched dimensions, and malformed weights raise ValueError
instead of producing a score.
"""
from __future__ import annotations

import numpy as np


def as_finite_array(values, name, ndim=None):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {arr.ndim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def check_observations(observations):
    """Observations: (n_queries, dim)."""
    return as_finite_array(observations, "observations", ndim=2)


def check_forecasts(forecasts, n_queries, dim):
    """Sampled forecasts: (n_queries, n_samples, dim), at least 2 samples."""
    arr = as_finite_array(forecasts, "forecasts", ndim=3)
    if arr.shape[0] != n_queries or arr.shape[2] != dim:
        raise ValueError(
            f"forecasts shape {arr.shape} does not match "
            f"({n_queries}, samples, {dim})")
    if arr.shape[1] < 2:
        raise ValueError("fair sampled scoring requires at least 2 samples")
    return arr


def check_weights(weights, n_support):
    w = as_finite_array(weights, "weights", ndim=1)
    if w.shape[0] != n_support:
        raise ValueError("weights length must match support size")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative")
    total = float(w.sum())
    if total <= 0 or abs(total - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1, got {total}")
    return w


def check_probability(value, name):
    v = float(value)
    if not np.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return v
