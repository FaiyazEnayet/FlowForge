"""Causal historical retrieval and saturation analysis.

Retrieval is scored as an exact finite weighted distribution: the k
nearest reference outcomes under the conditioning metric, weight 1/k
each. Widening k changes both the neighborhood and the forecast
distribution, so a saturation grid (k = 1, 4, 8, 16, 32, 64, 128)
shows how much historical breadth a learned generator replaces.

Causality is enforced, not assumed: a reference row is eligible for a
query only when its outcome window ends at or before the query
conditioning time. Future observations cannot change the candidate
set for an earlier query.
"""
from __future__ import annotations

import numpy as np

from .contracts import as_finite_array, check_observations
from .scoring import exact_weighted_crps, exact_weighted_energy

DEFAULT_GRID = (1, 4, 8, 16, 32, 64, 128)


def _standardize(reference_conditions, query_conditions):
    center = reference_conditions.mean(axis=0)
    scale = reference_conditions.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("reference conditions need positive spread per dimension")
    return (reference_conditions - center) / scale, (query_conditions - center) / scale


def retrieval_scores(query_conditions, observations, reference_conditions,
                     reference_outcomes, ks=DEFAULT_GRID,
                     query_times=None, reference_end_times=None):
    """Mean exact energy and CRPS per k, with causal eligibility.

    query_times and reference_end_times are optional numeric timestamps.
    When supplied, reference row j can serve query i only if
    reference_end_times[j] <= query_times[i].
    """
    q = as_finite_array(query_conditions, "query_conditions", ndim=2)
    y = check_observations(observations)
    rc = as_finite_array(reference_conditions, "reference_conditions", ndim=2)
    ro = as_finite_array(reference_outcomes, "reference_outcomes", ndim=2)
    if q.shape[0] != y.shape[0] or q.shape[1] != rc.shape[1]:
        raise ValueError("query, observation, and reference shapes disagree")
    if rc.shape[0] != ro.shape[0] or ro.shape[1] != y.shape[1]:
        raise ValueError("reference outcomes must align with reference conditions")
    ks = tuple(int(k) for k in ks)
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must be positive integers")
    if (query_times is None) != (reference_end_times is None):
        raise ValueError("supply both query_times and reference_end_times")
    if query_times is not None:
        qt = as_finite_array(query_times, "query_times", ndim=1)
        rt = as_finite_array(reference_end_times, "reference_end_times", ndim=1)
        if qt.shape[0] != q.shape[0] or rt.shape[0] != rc.shape[0]:
            raise ValueError("timestamp lengths must match their populations")
    else:
        qt = rt = None
    max_k = max(ks)
    results = {k: {"energy": [], "crps": []} for k in ks}
    for i in range(q.shape[0]):
        eligible = np.arange(rc.shape[0])
        if qt is not None:
            eligible = eligible[rt <= qt[i]]
        if eligible.size < max_k:
            raise ValueError(
                f"query {i} has {eligible.size} causal reference rows, "
                f"fewer than max k {max_k}")
        # Standardization uses eligible reference rows only, so future
        # rows cannot change an earlier query through the transform.
        rc_z, q_z = _standardize(rc[eligible], q[i:i + 1])
        dist = np.linalg.norm(rc_z - q_z[0][None, :], axis=1)
        # Exact ties resolve to the lowest reference index.
        order = eligible[np.lexsort((eligible, dist))]
        for k in ks:
            support = ro[order[:k]]
            w = np.full(k, 1.0 / k)
            results[k]["energy"].append(exact_weighted_energy(y[i], support, w))
            results[k]["crps"].append(exact_weighted_crps(y[i], support, w).mean())
    return {
        k: {"energy": float(np.mean(v["energy"])),
            "crps": float(np.mean(v["crps"]))}
        for k, v in results.items()
    }


def saturation_table(generator_energy, retrieval):
    """Generator improvement against each retrieval breadth."""
    g = float(generator_energy)
    if not np.isfinite(g) or g <= 0:
        raise ValueError("generator_energy must be positive and finite")
    rows = []
    for k in sorted(retrieval):
        e = float(retrieval[k]["energy"])
        if not np.isfinite(e) or e <= 0:
            raise ValueError("retrieval energy must be positive and finite")
        rows.append({"k": k, "retrieval_energy": e,
                     "generator_improvement": 1.0 - g / e})
    return rows
