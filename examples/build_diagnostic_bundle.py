"""Build the RTX 3070 bundle for the exploratory diagnostic queue.

Usage:
    python examples/build_diagnostic_bundle.py \
        --cache <train-w60-causal.npz> --out <bundle.tar.gz>

The bundle carries the flowforge package, the registration doc,
the diagnostic tests, the Dec 17-20 train cache only (no
validation or test arrays), a queue shell script, and a
preflight check. Weights and generated arrays never enter it.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUEUE_SH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m flowforge.depth_diag queue \\
  --cache fold-cache/train-w60-causal.npz \\
  --root runs-diagnostic
python -m flowforge.depth_diag pack \\
  --root runs-diagnostic \\
  --out runs-diagnostic-sendback.tar.gz
"""

PREFLIGHT = '''"""Bundle preflight: fold isolation and harness sanity."""
import json

import numpy as np

from flowforge import depth_diag as diag

cache_data, prov = diag.load_train_cache(
    "fold-cache/train-w60-causal.npz")
assert prov["split"] == "train"
for fold in diag.FOLDS:
    fold_data = diag.build_fold(cache_data, fold)
    populations = diag.fold_populations(fold_data)
    for symbol in diag.SYMBOLS:
        train_end = fold_data["train"][symbol][
            "target_end_ms"].max()
        eval_start = fold_data["eval"][symbol][
            "history_start_ms"].min()
        assert train_end <= eval_start, (fold, symbol)
        assert fold_data["eval"][symbol][
            "target_end_ms"].max() <= diag._day_ms("2026-12-21")
    print(fold, json.dumps(populations))
weights = diag.feature_weights()
assert abs(weights.mean() - 1.0) < 1e-12
ids = {diag.experiment_id("F1", c, 0, 8000) for c in diag.CONFIGS}
assert len(ids) == len(diag.CONFIGS)
try:
    import torch
    print("torch", torch.__version__,
          "cuda", torch.cuda.is_available())
except ImportError:
    print("torch not installed in this environment")
print("PREFLIGHT PASS")
'''

README = """FlowForge exploratory diagnostic bundle, Dec 25, 2026.

Official scaling is closed: flow and transformer both returned
do_not_scale in the official bake-off. This bundle runs the
separately registered exploratory diagnostic queue on
chronological folds inside Dec 17-20, 2026 only. It contains no
December 21 validation arrays and no test arrays.

Run:
  python preflight.py
  nohup bash diagnostic_queue.sh > diagnostic-queue.log 2>&1 &

Progress:
  tail -5 runs-diagnostic/queue.log

Send back runs-diagnostic-sendback.tar.gz when the queue
completes. Weights and generated arrays stay on this PC.
Registration: docs/depth-diagnostic-campaign.md
"""


def build(cache_path, out_path):
    staging = tempfile.mkdtemp(prefix="depth-diagnostic-bundle-")
    try:
        shutil.copytree(
            os.path.join(ROOT, "flowforge"),
            os.path.join(staging, "flowforge"),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        os.makedirs(os.path.join(staging, "docs"))
        for name in ("depth-diagnostic-campaign.md",
                     "depth-benchmark.md"):
            shutil.copy(os.path.join(ROOT, "docs", name),
                        os.path.join(staging, "docs", name))
        os.makedirs(os.path.join(staging, "tests"))
        shutil.copy(os.path.join(ROOT, "tests",
                                 "test_depth_diagnostic.py"),
                    os.path.join(staging, "tests",
                                 "test_depth_diagnostic.py"))
        os.makedirs(os.path.join(staging, "fold-cache"))
        shutil.copy(cache_path, os.path.join(
            staging, "fold-cache", "train-w60-causal.npz"))
        for name, text in (("diagnostic_queue.sh", QUEUE_SH),
                           ("preflight.py", PREFLIGHT),
                           ("BUNDLE-README.md", README)):
            with open(os.path.join(staging, name), "w") as fh:
                fh.write(text)
        with tarfile.open(out_path, "w:gz") as tar:
            for name in sorted(os.listdir(staging)):
                tar.add(os.path.join(staging, name), arcname=name)
    finally:
        shutil.rmtree(staging)
    digest = hashlib.sha256()
    with open(out_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return {"path": out_path, "sha256": digest.hexdigest(),
            "bytes": os.path.getsize(out_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(build(args.cache, args.out))


if __name__ == "__main__":
    main()
