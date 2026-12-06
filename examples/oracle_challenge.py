"""Run the known-ground-truth oracle challenge end to end.

For each of the four oracle families, generate the oracle and its
deliberately misspecified negative control, fit any data-dependent
evaluator quantity on the fit half of the windows only, score both on
the score half, and report whether the control was detected. The
challenge passes only when all four controls are detected (4/4).

Writes ``examples/oracle_challenge_results.json`` next to this script
unless ``--out`` points elsewhere. All numbers are synthetic-fixture
results: they validate the evaluators against known ground truth and
are not comparable to published real-data metrics. Synthetic evaluator
validation is not real market fidelity.

Usage:
    python examples/oracle_challenge.py [--seed 0] [--n-windows 200]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flowforge.oracles import ORACLE_FAMILIES, run_challenge  # noqa: E402

DEFAULT_SEED = 0
DEFAULT_N_WINDOWS = 200


def _fmt_estimate(family, estimate):
    if family == "volatility":
        return f"ratio {estimate['ratio']:.3f}"
    if family == "liquidity":
        return (f"acf1 {estimate['acf1']:.3f}, "
                f"wide share {estimate['wide_share']:.3f}, "
                f"dwell {estimate['mean_dwell']:.1f}")
    if family == "leadlag":
        return f"lag {estimate['lag']}, beta {estimate['beta']:.3f}"
    return f"mean |resid| {estimate['mean_abs_residual']:.2e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-windows", type=int, default=DEFAULT_N_WINDOWS)
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "oracle_challenge_results.json"))
    args = parser.parse_args()

    record = run_challenge(seed=args.seed, n_windows=args.n_windows)
    print(f"oracle challenge: seed {args.seed}, "
          f"{args.n_windows} windows per family")
    print(f"{'family':<12} {'oracle (score half)':<38} "
          f"{'control (score half)':<38} detected")
    for family in ORACLE_FAMILIES:
        fam = record["families"][family]
        print(f"{family:<12} {_fmt_estimate(family, fam['estimate']):<38} "
              f"{_fmt_estimate(family, fam['control_estimate']):<38} "
              f"{fam['detected']}")
    print(f"controls detected: {record['n_detected']}/"
          f"{record['n_families']}")
    print("Sample-size sweeps (recovery error by n_windows):")
    for family in ORACLE_FAMILIES:
        sweep = record["families"][family]["sweep"]
        errors = ", ".join(f"{s['n_windows']}: {s['recovery_error']:.4g}"
                           for s in sweep)
        print(f"  {family:<12} {errors}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
    print(f"wrote {args.out}")

    if not record["all_detected"]:
        print("CHALLENGE FAILED: not all negative controls were detected")
        return 1
    print("challenge passed: 4/4 negative controls detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
