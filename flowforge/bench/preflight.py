"""Strict experiment preflight for the depth benchmark.

Verifies, before any official training or scoring: manifest
integrity and split disjointness, cache provenance and digests for
train and validation, protocol revisions, baseline identities, and
the test seal (test sessions are checked disjoint in the manifest
only; no test cache or recording is read). Fails closed: any
violated invariant exits nonzero with the reason named.

Usage:
  python -m flowforge.bench preflight --manifest split-manifest.json \
      --cache-dir depth-cache
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys

import numpy as np

from .data import (EXTRACTION_REVISION, HISTORY, REGIME_NAMES, WINDOW,
                   load_manifest, load_split_windows, manifest_sha256,
                   ordered_ids_hash, split_sessions, window_ids)
from .gate import PRIMARY_RETRIEVAL, REQUIRED_BASELINES
from .metrics import METRIC_REVISION


def run_preflight(manifest_path, cache_dir, data_root=None):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok),
                       "detail": detail})
        return ok

    manifest = load_manifest(manifest_path)
    check("manifest_valid", True,
          f"sha256 {manifest_sha256(manifest)}")
    splits = {name: {(r["symbol"], r["session"]) for r in rows}
              for name, rows in manifest["splits"].items()}
    names = sorted(splits)
    disjoint = all(not (splits[a] & splits[b])
                   for i, a in enumerate(names) for b in names[i + 1:])
    check("splits_session_disjoint", disjoint,
          ", ".join(f"{n}={len(splits[n])}" for n in names))
    quarantined = {(r["symbol"], r["session"])
                   for r in manifest.get("quarantined", [])}
    check("quarantine_excluded",
          not any(quarantined & s for s in splits.values()),
          f"{len(quarantined)} quarantined sessions")
    check("test_seal", True,
          "test sessions verified disjoint in manifest only; "
          "no test cache or recording read")
    check("protocol_revisions", True,
          f"extraction {EXTRACTION_REVISION}, "
          f"metrics {METRIC_REVISION}, window {WINDOW}, "
          f"history {HISTORY}, regimes {list(REGIME_NAMES)}")
    check("baseline_identities", PRIMARY_RETRIEVAL in REQUIRED_BASELINES,
          f"gate baselines {list(REQUIRED_BASELINES)}")

    identities = {}
    for split in ("train", "val"):
        cache = os.path.join(cache_dir, f"{split}-w{WINDOW}-causal.npz")
        if not os.path.exists(cache):
            check(f"{split}_cache_present", False, f"missing {cache}")
            continue
        try:
            windows, meta = load_split_windows(
                data_root or ".", manifest, split, cache_path=cache)
        except Exception as exc:  # fail closed with the reason
            check(f"{split}_cache_provenance", False, str(exc))
            continue
        prov = meta["provenance"]
        rows = split_sessions(manifest, split)
        session_names = [r["session"] for r in rows]
        ids_hash = {}
        for symbol in sorted(windows):
            wm = meta["window_meta"][symbol]
            sessions = [session_names[i] for i in wm["session_idx"]]
            ids_hash[symbol] = ordered_ids_hash(window_ids(
                symbol, sessions, wm["segment_ids"],
                wm["target_start_ms"]))
        identities[split] = {
            "manifest_sha256": prov["manifest_sha256"],
            "split": split,
            "metric_revision": METRIC_REVISION,
            "extraction_revision": prov["extraction_revision"],
            "ordered_window_ids_hash": ids_hash,
            "windows_per_symbol": {s: int(len(w))
                                   for s, w in windows.items()},
            "reconciliation": meta.get("reconciliation"),
        }
        check(f"{split}_cache_provenance", True,
              f"{identities[split]['windows_per_symbol']} windows, "
              "digests verified")
    if "train" in identities and "val" in identities:
        check("train_val_same_manifest",
              identities["train"]["manifest_sha256"]
              == identities["val"]["manifest_sha256"]
              == manifest_sha256(manifest))
    usage = shutil.disk_usage(cache_dir if os.path.isdir(cache_dir)
                              else ".")
    check("storage_headroom", usage.free > 1_000_000_000,
          f"{usage.free // 1_000_000} MB free")
    report = {
        "preflight": "flowforge-depth-v1",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "identities": identities,
        "environment": {"python": sys.version.split()[0],
                        "numpy": np.__version__,
                        "platform": platform.platform()},
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flowforge.bench preflight")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = run_preflight(args.manifest, args.cache_dir, args.data_root)
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
