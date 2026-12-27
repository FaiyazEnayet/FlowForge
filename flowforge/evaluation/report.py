"""High-level conditional evaluation report.

Bring observed outcomes, sampled forecasts, and optionally a causal
reference population. The report separates three questions that
aggregate fidelity merges: whether the generator uses its
conditioning (pairing destruction), whether that conditioning
improves predictive accuracy (conditional energy and CRPS), and how
much historical breadth it replaces (retrieval saturation).
"""
from __future__ import annotations

import numpy as np

from .contracts import check_forecasts, check_observations
from .pairing import pairing_destruction
from .retrieval import DEFAULT_GRID, retrieval_scores, saturation_table
from .scoring import fair_crps, fair_energy_scores


def evaluate_conditional(observations, forecasts, history=None,
                         reference=None, retrieval_k=DEFAULT_GRID,
                         query_times=None, reference_end_times=None,
                         pairing_seed=0):
    """Evaluate sampled forecasts against observations.

    history: (n, cond_dim) conditioning summaries for the queries.
    reference: dict with "conditions" and "outcomes" arrays for the
    causal retrieval population. Both are required for saturation.
    """
    y = check_observations(observations)
    x = check_forecasts(forecasts, y.shape[0], y.shape[1])
    energy = fair_energy_scores(y, x)
    report = {
        "n_queries": int(y.shape[0]),
        "summary_dim": int(y.shape[1]),
        "samples_per_query": int(x.shape[1]),
        "conditional_energy": float(energy.mean()),
        "mean_crps": float(fair_crps(y, x).mean()),
        "pairing_destruction": pairing_destruction(
            y, x, seed=pairing_seed),
        "limitations": [
            "Intervals, when computed, are conditional on the observed "
            "recording period.",
            "Pairing destruction measures assignment sensitivity, not "
            "calibration or novelty.",
        ],
    }
    if (history is None) != (reference is None):
        raise ValueError("history and reference must be supplied together")
    if history is not None:
        retrieval = retrieval_scores(
            history, y, reference["conditions"], reference["outcomes"],
            ks=retrieval_k, query_times=query_times,
            reference_end_times=reference_end_times)
        report["retrieval"] = {str(k): v for k, v in retrieval.items()}
        report["saturation"] = saturation_table(
            report["conditional_energy"], retrieval)
    return report
