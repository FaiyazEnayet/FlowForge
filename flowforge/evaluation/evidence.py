"""Independent verification of published aggregate evidence.

Recomputes pooled scores, per-asset and per-seed improvements,
comparator rankings, gate decisions, and confidence-bound decision
logic from aggregate artifacts alone. No model weights or raw market
recordings are required. Recomputing from aggregates verifies the
reported statistical calculation; it cannot establish that the
underlying windows or generated trajectories were produced correctly.

Run: python -m flowforge.evaluation.evidence docs/evidence/validation-aggregate.json
"""
from __future__ import annotations

import json
import math
import sys


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, name):
    v = float(value)
    _require(math.isfinite(v), f"{name} must be finite")
    return v


def verify_evidence(evidence):
    """Return recomputed headline values; raise on any inconsistency."""
    per_asset = evidence["per_asset"]
    _require(len(per_asset) >= 1, "per_asset must not be empty")
    methods = None
    for asset, scores in per_asset.items():
        names = set(scores)
        if methods is None:
            methods = names
        _require(names == methods, f"method set differs for {asset}")
        for name, value in scores.items():
            _require(_finite(value, f"{asset} {name}") > 0,
                     f"{asset} {name} must be positive")
    pooled = {m: sum(per_asset[a][m] for a in per_asset) / len(per_asset)
              for m in methods}
    gen = evidence["generator"]
    _require(gen in pooled, "generator missing from per_asset scores")
    improvements = {m: 1.0 - pooled[gen] / pooled[m]
                    for m in methods if m != gen}
    for name, reported in evidence["reported_improvements"].items():
        _require(abs(improvements[name] - _finite(reported, name)) < 5e-5,
                 f"reported improvement for {name} does not recompute")
    per_asset_improvement = {
        a: {m: 1.0 - per_asset[a][gen] / per_asset[a][m]
            for m in methods if m != gen}
        for a in per_asset}
    seeds = evidence["per_seed_improvement_primary"]
    _require(len(seeds) >= 1, "per-seed improvements must not be empty")
    positive_seeds = sum(1 for v in seeds.values() if _finite(v, "seed") > 0)
    primary = evidence["primary_comparator"]
    intervals = evidence["primary_intervals_by_block_minutes"]
    _require(len(intervals) >= 1, "primary intervals must not be empty")
    lower_bounds_positive = all(
        _finite(ci[0], "interval lower") > 0 for ci in intervals.values())
    gate = evidence["gate"]
    gate_a = (
        improvements[primary] >= 0.05
        and all(v[primary] > 0 for v in per_asset_improvement.values())
        and lower_bounds_positive
        and positive_seeds >= 8
        and abs(_finite(evidence["negative_control_advantage"], "control")) <= 0.02
        and all(_finite(v["near_copy_fraction"], "near copy")
                <= _finite(v["cap"], "cap")
                for v in evidence["trajectory"].values())
        and int(evidence["exact_duplicates"]) == 0)
    wider = [m for m in evidence["wider_comparators"]]
    strongest_wider = min(wider, key=lambda m: pooled[m])
    reversal = pooled[gen] / pooled[strongest_wider] - 1.0
    k32_interval = evidence["k32_interval"]
    gate_b_numeric = (
        improvements["retrieval_k32"] >= 0.03
        and _finite(k32_interval[0], "k32 lower") > 0
        and reversal <= 0.01
        and all(v["retrieval_k32"] >= -0.02
                for v in per_asset_improvement.values())
        and _finite(evidence["crps_deterioration_vs_k32"], "crps") <= 0.02)
    _require(gate_a == bool(gate["gate_a"]), "Gate A decision does not recompute")
    _require(gate_b_numeric == bool(gate["gate_b_numeric"]),
             "Gate B numeric decision does not recompute")
    ranking = sorted(methods, key=lambda m: pooled[m])
    digests = evidence["digests"]
    for name, digest in digests.items():
        _require(isinstance(digest, str) and len(digest) == 64
                 and all(c in "0123456789abcdef" for c in digest),
                 f"digest {name} is not a SHA-256 hex string")
    return {
        "pooled_energy": pooled,
        "improvements": improvements,
        "per_asset_improvement": per_asset_improvement,
        "positive_seeds": positive_seeds,
        "ranking_best_first": ranking,
        "strongest_wider_comparator": strongest_wider,
        "wider_reversal": reversal,
        "gate_a": gate_a,
        "gate_b_numeric": gate_b_numeric,
        "outcome": gate["outcome"],
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m flowforge.evaluation.evidence <aggregate.json>")
        return 2
    with open(argv[0], encoding="utf-8") as fh:
        evidence = json.load(fh)
    result = verify_evidence(evidence)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    print("EVIDENCE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
