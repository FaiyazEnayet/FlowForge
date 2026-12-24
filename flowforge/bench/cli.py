"""Run the depth benchmark: baselines or an external generator.

Examples:
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val --jobs 4 \
      --cache-dir /tmp/depth-cache --out report.json --md leaderboard.md
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val \
      --synthetic-npz gen.npz --out report.json

The synthetic npz holds one array per symbol of generated windows
with shape (n, 60, 12) in FEATURE_NAMES order. Raw recorded data is
read locally and never copied into outputs; reports carry aggregate
scores and counts only.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .baselines import (GaussianVARBaseline, causal_retrieval_windows,
                        chunk_copy_windows,
                        oracle_regime_chunk_copy_windows,
                        persistence_windows)
from .data import (FEATURE_NAMES, HISTORY, REGIME_NAMES, WINDOW,
                   load_manifest, load_split_windows)
from .metrics import score_windows

BASELINE_CONDITIONING = {
    "persistence": "first second of each target window (control)",
    "chunk_copy": "unconditional, train windows only",
    "causal_regime_retrieval": (
        "causal regime vector from the 60 seconds strictly before "
        "each target window; candidate keys are causal train "
        "history summaries, same symbol, exact nearest neighbor"),
    "causal_regime_retrieval_k8": (
        "same causal conditioning, uniform draw among the eight "
        "nearest train candidates, seeded"),
    "oracle_regime_chunk_copy_diagnostic": (
        "DIAGNOSTIC ONLY, retired oracle conditioning on the target "
        "window's own regime summary; never part of the gate"),
    "gaussian_var": "unconditional VAR(1), train windows only",
}


def run_benchmark(data_root, manifest_path, split="val", seed=0, jobs=1,
                  cache_dir=None, max_per_symbol=None,
                  synthetic_npz=None):
    manifest = load_manifest(manifest_path)
    started = time.time()

    def load(name):
        cache = None
        if cache_dir:
            suffix = f"-max{max_per_symbol}" if max_per_symbol else ""
            cache = os.path.join(cache_dir,
                                 f"{name}{suffix}-w{WINDOW}-causal.npz")
        return load_split_windows(data_root, manifest, name, jobs=jobs,
                                  max_per_symbol=max_per_symbol,
                                  cache_path=cache)

    real_by_symbol, real_meta = load(split)
    results = {}
    if synthetic_npz:
        blob = np.load(synthetic_npz)
        for symbol, real in real_by_symbol.items():
            if symbol not in blob.files:
                raise ValueError(f"synthetic npz missing {symbol}")
            results[symbol] = {"synthetic": score_windows(real,
                                                          blob[symbol])}
    else:
        train_by_symbol, train_meta = load("train")
        for symbol, real in real_by_symbol.items():
            train = train_by_symbol[symbol]
            train_regimes = train_meta["regimes"][symbol]
            query_regimes = real_meta["regimes"][symbol]
            n, steps = len(real), real.shape[1]
            generated = {
                "persistence": persistence_windows(real),
                "chunk_copy": chunk_copy_windows(train, n, seed)[0],
                "causal_regime_retrieval": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed)[0],
                "causal_regime_retrieval_k8": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed, k=8)[0],
                "oracle_regime_chunk_copy_diagnostic":
                    oracle_regime_chunk_copy_windows(
                        train, real, seed)[0],
                "gaussian_var": GaussianVARBaseline().fit(train).generate(
                    n, steps, seed),
            }
            results[symbol] = {name: score_windows(real, gen)
                               for name, gen in generated.items()}
    return {
        "benchmark": "flowforge-depth-v1",
        "protocol": "causal-conditioning correction, "
                    "docs/depth-causal-correction.md",
        "history_steps": HISTORY,
        "regime_features": list(REGIME_NAMES),
        "excluded_windows_no_clean_history": real_meta.get("excluded"),
        "split": split,
        "seed": seed,
        "window_steps": WINDOW,
        "step_seconds": 1,
        "features": list(FEATURE_NAMES),
        "manifest_rule": manifest.get("rule"),
        "conditioning": BASELINE_CONDITIONING,
        "results": results,
        "runtime_seconds": round(time.time() - started, 2),
    }


def leaderboard_markdown(report):
    lines = [
        f"Depth benchmark v1 (causal conditioning), split "
        f"`{report['split']}`, {report['window_steps']} one-second "
        f"steps, seed {report['seed']}. Lower is better on every "
        "column. The oracle row is a labeled diagnostic, not a "
        "gate baseline.",
        "",
        "| Symbol | Method | Composite | Marginal | Temporal | "
        "Conditional | Validity | Windows |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, methods in report["results"].items():
        for name, score in sorted(methods.items(),
                                  key=lambda kv: kv[1]["composite"]):
            lines.append(
                f"| {symbol} | {name} | {score['composite']:.4f} | "
                f"{score['marginal']:.4f} | {score['temporal']:.4f} | "
                f"{score['conditional']:.4f} | {score['validity']:.4f} | "
                f"{score['n_real_windows']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flowforge.bench")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-sessions-per-symbol", type=int)
    parser.add_argument("--synthetic-npz")
    parser.add_argument("--out")
    parser.add_argument("--md")
    args = parser.parse_args(argv)
    report = run_benchmark(
        args.data_root, args.manifest, split=args.split, seed=args.seed,
        jobs=args.jobs, cache_dir=args.cache_dir,
        max_per_symbol=args.max_sessions_per_symbol,
        synthetic_npz=args.synthetic_npz)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
    table = leaderboard_markdown(report)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(table)
    print(table)
    print(f"runtime_seconds={report['runtime_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
