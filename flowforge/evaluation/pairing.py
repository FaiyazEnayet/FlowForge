"""Controlled assignment destruction (pairing destruction).

The generated collection is held fixed while its assignment to
conditioning histories is progressively corrupted. An aggregate
evaluation that pools generated samples cannot see this change by
construction. A conditional score should deteriorate for a method
that uses its conditioning, and stay flat for an unconditional
control. That contrast is the diagnostic.
"""
from __future__ import annotations

import numpy as np

from .contracts import check_forecasts, check_observations, check_probability
from .scoring import fair_energy_scores

DEFAULT_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def derangement(n, rng):
    if n < 2:
        raise ValueError("derangement requires at least 2 queries")
    for _ in range(1000):
        perm = rng.permutation(n)
        if np.all(perm != np.arange(n)):
            return perm
    # Deterministic fallback: rotate by one.
    return np.roll(np.arange(n), 1)


def pairing_destruction(observations, forecasts, fractions=DEFAULT_FRACTIONS,
                        seed=0):
    """Conditional energy as assignment is corrupted at each fraction.

    Returns a list of dicts with fraction, mean energy, and relative
    change against the uncorrupted assignment. The multiset of
    forecast distributions is identical at every fraction.
    """
    y = check_observations(observations)
    x = check_forecasts(forecasts, y.shape[0], y.shape[1])
    fracs = [check_probability(f, "fraction") for f in fractions]
    if not fracs or fracs[0] != 0.0:
        raise ValueError("fractions must start at 0.0")
    rng = np.random.default_rng(seed)
    perm = derangement(y.shape[0], rng)
    order = rng.permutation(y.shape[0])
    base = float(fair_energy_scores(y, x).mean())
    if base == 0:
        raise ValueError("base conditional energy must be nonzero")
    rows = []
    for f in fracs:
        k = int(round(f * y.shape[0]))
        corrupted = x.copy()
        idx = order[:k]
        corrupted[idx] = x[perm[idx]]
        energy = float(fair_energy_scores(y, corrupted).mean())
        rows.append({
            "fraction": f,
            "energy": energy,
            "relative_change": energy / base - 1.0,
        })
    return rows
