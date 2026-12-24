"""Run the depth benchmark: baselines or an external generator.

Examples:
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val --jobs 4 \
      --cache-dir /tmp/depth-cache --out report.json --md leaderboard.md
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val \
      --synthetic-npz gen.npz --official --out report.json
  python -m flowforge.bench preflight --manifest split-manifest.json \
      --cache-dir depth-cache

Official synthetic scoring requires the sidecar manifest written
beside the generated npz (gen.npz.manifest.json) and rejects
unpaired or mismatched conditioning. Without --official, scoring
is exploratory and labeled as such in the report. Raw recorded
data is read locally and never copied into outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .baselines import (GaussianVARBaseline, causal_persistence_windows,
                        causal_retrieval_windows, chunk_copy_windows,
                        oracle_first_target_state_persistence_windows,
                        oracle_regime_chunk_copy_windows)
from .data import (EXTRACTION_REVISION, FEATURE_NAMES, HISTORY,
                   REGIME_NAMES, WINDOW, array_digest, load_manifest,
                   load_split_windows, manifest_sha256,
                   ordered_ids_hash, split_sessions, window_ids)
from .metrics import METRIC_REVISION, projection_report, score_windows

BASELINE_CONDITIONING = {
    "persistence": (
        "causal: last observable historical book state held frozen, "
        "flow features at no-change values; auxiliary sanity "
        "control, not information-parity rival"),
    "chunk_copy": "unconditional, train windows only",
    "causal_regime_retrieval": (
        "causal regime vector from the 60 seconds strictly before "
        "each target window; candidate keys are causal train "
        "history summaries, same symbol, exact nearest neighbor; "
        "primary gate comparator"),
    "causal_regime_retrieval_k8": (
        "same causal conditioning, uniform draw among the eight "
        "nearest train candidates, seeded; secondary comparator"),
    "oracle_regime_chunk_copy_diagnostic": (
        "DIAGNOSTIC ONLY, retired oracle conditioning on the target "
        "window's own regime summary; never part of the gate"),
    "oracle_first_target_state_persistence_diagnostic": (
        "DIAGNOSTIC ONLY, retired persistence reading the first "
        "target second; never part of the gate"),
    "gaussian_var": "unconditional VAR(1), train windows only, raw",
    "gaussian_var_projected_diagnostic": (
        "DIAGNOSTIC ONLY, VAR output after the neural generators' "
        "physical projection, for validity asymmetry accounting"),
}


def _identity(manifest, split, meta, windows, max_per_symbol=None):
    rows = split_sessions(manifest, split,
                          max_per_symbol=max_per_symbol)
    session_names = [r["session"] for r in rows]
    ids_hash, conditioning_hash = {}, {}
    for symbol in sorted(windows):
        wm = meta["window_meta"][symbol]
        sessions = [session_names[i] for i in wm["session_idx"]]
        ids_hash[symbol] = ordered_ids_hash(window_ids(
            symbol, sessions, wm["segment_ids"], wm["target_start_ms"]))
        conditioning_hash[symbol] = array_digest(
            meta["regimes"][symbol])
    return {
        "manifest_sha256": manifest_sha256(manifest),
        "split": split,
        "metric_revision": METRIC_REVISION,
        "extraction_revision": EXTRACTION_REVISION,
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
    }


def _score_synthetic(real_by_symbol, real_meta, identity,
                     synthetic_npz, official):
    sidecar_path = synthetic_npz + ".manifest.json"
    sidecar = None
    if os.path.exists(sidecar_path):
        with open(sidecar_path) as fh:
            sidecar = json.load(fh)
    if official:
        if sidecar is None:
            raise ValueError(
                f"official scoring requires sidecar manifest "
                f"{sidecar_path}; unpaired generated arrays are "
                "exploratory only")
        problems = []
        if sidecar.get("condition_source") != identity["split"]:
            problems.append(
                f"condition_source {sidecar.get('condition_source')!r} "
                f"is not the scored split {identity['split']!r}")
        if sidecar.get("manifest_sha256") \
                != identity["manifest_sha256"]:
            problems.append("manifest_sha256 mismatch")
        for symbol in sorted(real_by_symbol):
            if sidecar.get("ordered_window_ids_hash", {}).get(symbol) \
                    != identity["ordered_window_ids_hash"][symbol]:
                problems.append(
                    f"{symbol} ordered window ids do not match the "
                    "scored population")
            if sidecar.get("conditioning_hash", {}).get(symbol) \
                    != identity["conditioning_hash"][symbol]:
                problems.append(
                    f"{symbol} conditioning hash mismatch; generated "
                    "windows were not paired on these regimes")
        if problems:
            raise ValueError(
                "official scoring rejected: " + "; ".join(problems))
    with np.load(synthetic_npz) as blob:
        results = {}
        for symbol, real in real_by_symbol.items():
            if symbol not in blob.files:
                raise ValueError(f"synthetic npz missing {symbol}")
            gen = blob[symbol]
            if official and len(gen) != len(real):
                raise ValueError(
                    f"official scoring needs one generated window "
                    f"per real window; {symbol} has {len(gen)} "
                    f"generated vs {len(real)} real")
            results[symbol] = {"synthetic": score_windows(real, gen)}
    return results, sidecar


def run_benchmark(data_root, manifest_path, split="val", seed=0, jobs=1,
                  cache_dir=None, max_per_symbol=None,
                  synthetic_npz=None, official=False):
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
    identity = _identity(manifest, split, real_meta, real_by_symbol,
                         max_per_symbol)
    sidecar = None
    if synthetic_npz:
        results, sidecar = _score_synthetic(
            real_by_symbol, real_meta, identity, synthetic_npz, official)
        scoring_mode = "official" if official else "exploratory"
    else:
        from ..depth_models.data import physical_projection
        train_by_symbol, train_meta = load("train")
        results = {}
        for symbol, real in real_by_symbol.items():
            train = train_by_symbol[symbol]
            train_regimes = train_meta["regimes"][symbol]
            query_regimes = real_meta["regimes"][symbol]
            n, steps = len(real), real.shape[1]
            var_raw = GaussianVARBaseline().fit(train).generate(
                n, steps, seed)
            var_projected = physical_projection(var_raw)
            generated = {
                "persistence": causal_persistence_windows(
                    real_meta["last_history_state"][symbol], steps),
                "chunk_copy": chunk_copy_windows(train, n, seed)[0],
                "causal_regime_retrieval": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed)[0],
                "causal_regime_retrieval_k8": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed, k=8)[0],
                "oracle_regime_chunk_copy_diagnostic":
                    oracle_regime_chunk_copy_windows(
                        train, real, seed)[0],
                "oracle_first_target_state_persistence_diagnostic":
                    oracle_first_target_state_persistence_windows(real),
                "gaussian_var": var_raw,
                "gaussian_var_projected_diagnostic": var_projected,
            }
            results[symbol] = {name: score_windows(real, gen)
                               for name, gen in generated.items()}
            results[symbol]["gaussian_var"]["detail"][
                "projection_report"] = projection_report(
                    var_raw, var_projected)
        scoring_mode = "baselines"
    return {
        "benchmark": "flowforge-depth-v1",
        "protocol": "causal conditioning plus Dec 24 2026 audit "
                    "fixes; docs/depth-causal-correction.md",
        "metric_revision": METRIC_REVISION,
        "extraction_revision": EXTRACTION_REVISION,
        "scoring_mode": scoring_mode,
        "identity": identity,
        "history_steps": HISTORY,
        "regime_features": list(REGIME_NAMES),
        "excluded_windows_no_clean_history": real_meta.get("excluded"),
        "reconciliation": real_meta.get("reconciliation"),
        "split": split,
        "seed": seed,
        "window_steps": WINDOW,
        "step_seconds": 1,
        "features": list(FEATURE_NAMES),
        "manifest_rule": manifest.get("rule"),
        "conditioning": BASELINE_CONDITIONING,
        "synthetic_sidecar": sidecar,
        "results": results,
        "runtime_seconds": round(time.time() - started, 2),
    }


def leaderboard_markdown(report):
    lines = [
        f"Depth benchmark v1 (causal conditioning, "
        f"{report['metric_revision']}), split `{report['split']}`, "
        f"{report['window_steps']} one-second steps, seed "
        f"{report['seed']}. Lower is better on every column. Rows "
        "ending in _diagnostic are labeled diagnostics, not gate "
        "baselines. Persistence is causal (last historical state).",
        "",
        "| Symbol | Method | Composite | Marginal | Temporal | "
        "Conditional | Validity | Windows |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, methods in report["results"].items():
        for name, score in sorted(
                methods.items(),
                key=lambda kv: (kv[1]["composite"]
                                if np.isfinite(kv[1]["composite"])
                                else np.inf)):
            lines.append(
                f"| {symbol} | {name} | {score['composite']:.4f} | "
                f"{score['marginal']:.4f} | {score['temporal']:.4f} | "
                f"{score['conditional']:.4f} | {score['validity']:.4f} | "
                f"{score['n_real_windows']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "preflight":
        from .preflight import main as preflight_main
        return preflight_main(argv[1:])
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
    parser.add_argument("--official", action="store_true",
                        help="strict paired scoring with sidecar "
                             "manifest verification")
    parser.add_argument("--out")
    parser.add_argument("--md")
    args = parser.parse_args(argv)
    report = run_benchmark(
        args.data_root, args.manifest, split=args.split, seed=args.seed,
        jobs=args.jobs, cache_dir=args.cache_dir,
        max_per_symbol=args.max_sessions_per_symbol,
        synthetic_npz=args.synthetic_npz, official=args.official)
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
