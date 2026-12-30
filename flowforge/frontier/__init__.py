# SPDX-License-Identifier: Apache-2.0
"""Compute-matched architecture frontier benchmark for FlowForge.

Compares FlowForge's live sequence architectures under a single locked
FLOP budget, reporting depth-metrics-v3 fidelity against wall-clock
latency per 100-event rollout with bootstrap confidence intervals.
"""

from .adapters import (
    ARCHITECTURES,
    ArchitectureAdapter,
    build_adapter,
    decode_factorized_depth,
    encode_factorized_depth,
    list_architectures,
)
from .flops import (
    BudgetMatchResult,
    FlopBreakdown,
    estimate_model_forward_flops,
    estimate_rollout_flops,
    match_compute_budget,
)
from .metrics import (
    BootstrapCI,
    LatencyStats,
    bootstrap_ci,
    measure_rollout_latency,
    score_fidelity,
    verify_lob_eval_parity,
)
from .runner import (
    ArchitectureResult,
    FrontierConfig,
    FrontierReport,
    compute_pareto_frontier,
    format_markdown_report,
    run_frontier_benchmark,
    write_report_files,
)

__all__ = [
    "ARCHITECTURES",
    "ArchitectureAdapter",
    "ArchitectureResult",
    "BootstrapCI",
    "BudgetMatchResult",
    "FlopBreakdown",
    "FrontierConfig",
    "FrontierReport",
    "LatencyStats",
    "bootstrap_ci",
    "build_adapter",
    "compute_pareto_frontier",
    "decode_factorized_depth",
    "encode_factorized_depth",
    "estimate_model_forward_flops",
    "estimate_rollout_flops",
    "format_markdown_report",
    "list_architectures",
    "match_compute_budget",
    "measure_rollout_latency",
    "run_frontier_benchmark",
    "score_fidelity",
    "verify_lob_eval_parity",
    "write_report_files",
]
