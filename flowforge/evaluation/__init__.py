"""Reusable conditional evaluation for generative forecast models.

Core mathematics depends only on NumPy. No market data, model
weights, or neural generation stack are required.
"""
from .bootstrap import (block_summary, paired_stratified_bootstrap,
                        segment_aware_blocks)
from .evidence import verify_evidence
from .pairing import pairing_destruction
from .report import evaluate_conditional
from .retrieval import retrieval_scores, saturation_table
from .scoring import (exact_weighted_crps, exact_weighted_energy,
                      fair_crps, fair_energy_scores, reassignment_advantage)

__all__ = [
    "block_summary",
    "evaluate_conditional",
    "exact_weighted_crps",
    "exact_weighted_energy",
    "fair_crps",
    "fair_energy_scores",
    "paired_stratified_bootstrap",
    "pairing_destruction",
    "reassignment_advantage",
    "retrieval_scores",
    "saturation_table",
    "segment_aware_blocks",
    "verify_evidence",
]
