# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for the compute-matched architecture frontier benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from .adapters import ARCHITECTURES
from .runner import FrontierConfig, format_markdown_report, run_frontier_benchmark, write_report_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FlowForge compute-matched architecture frontier benchmark."
    )
    parser.add_argument(
        "--budget-flops",
        type=int,
        default=40_000_000,
        help="Locked FLOP budget per 100-event rollout (default: 40000000).",
    )
    parser.add_argument(
        "--max-rel-error",
        type=float,
        default=0.30,
        help="Maximum allowed relative FLOP budget error (default: 0.30).",
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        default=list(ARCHITECTURES),
        choices=list(ARCHITECTURES),
        help="Architectures to include.",
    )
    parser.add_argument("--eval-windows", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--latency-repeats", type=int, default=6)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for JSON and Markdown summary files.",
    )
    parser.add_argument(
        "--check-lob-eval",
        action="store_true",
        help="Cross-check fidelity scores against Rust lob-eval if built.",
    )
    args = parser.parse_args(argv)

    cfg = FrontierConfig(
        target_flops_per_100=args.budget_flops,
        max_budget_rel_error=args.max_rel_error,
        architectures=tuple(args.archs),
        eval_windows=args.eval_windows,
        train_steps=args.train_steps,
        latency_repeats=args.latency_repeats,
        n_boot=args.n_boot,
        seed=args.seed,
        run_lob_eval_check=args.check_lob_eval,
    )
    report = run_frontier_benchmark(cfg)
    print(format_markdown_report(report), end="")
    if args.output_dir is not None:
        json_path, md_path = write_report_files(report, args.output_dir)
        print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
