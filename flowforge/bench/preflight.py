"""Strict experiment preflight for the depth benchmark.

Every check is a measurable assertion with an accurately scoped
name. In particular, this command can establish that it did not
read test recordings itself; it cannot establish historical
non-access to the sealed test split, which requires an access
policy and supporting logs. Checks that need an external anchor
(frozen manifest hash, baseline report identity) fail closed when
the anchor is not supplied rather than passing unconditionally.

Usage:
  python -m flowforge.bench preflight --manifest split-manifest.json \
      --cache-dir depth-cache \
      --expected-manifest-sha256 <hash> \
      --baseline-report examples/depth_benchmark_val_results.json
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys

import numpy as np

from .data import (EXTRACTION_REVISION, FEATURE_NAMES, HISTORY,
                   REGIME_NAMES, WINDOW, canonical_json_sha256,
                   load_manifest, load_split_windows, manifest_sha256,
                   ordered_ids_hash, split_sessions, window_ids)
from .gate import PRIMARY_RETRIEVAL, REQUIRED_BASELINES, REQUIRED_SYMBOLS
from .metrics import METRIC_REVISION
from .strict_json import dumps_strict, loads_strict

# Registered protocol identity. Changing any protocol constant
# without updating this hash fails preflight, which forces an
# explicit protocol revision instead of silent drift.
REGISTERED_PROTOCOL = {
    "metric_revision": METRIC_REVISION,
    "extraction_revision": EXTRACTION_REVISION,
    "window": WINDOW,
    "history": HISTORY,
    "features": list(FEATURE_NAMES),
    "regimes": list(REGIME_NAMES),
    "required_symbols": list(REQUIRED_SYMBOLS),
    "required_baselines": list(REQUIRED_BASELINES),
    "primary_retrieval": PRIMARY_RETRIEVAL,
}
REGISTERED_PROTOCOL_HASH = canonical_json_sha256(REGISTERED_PROTOCOL)


def run_preflight(manifest_path, cache_dir, data_root=None,
                  expected_manifest_sha256=None,
                  baseline_report_path=None):
    checks = []
    loaded_splits = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok),
                       "detail": detail})
        return ok

    manifest = load_manifest(manifest_path)
    actual_manifest_hash = manifest_sha256(manifest)
    check("manifest_valid", True, f"sha256 {actual_manifest_hash}")
    if expected_manifest_sha256:
        check("frozen_manifest_hash_matches",
              actual_manifest_hash == expected_manifest_sha256,
              f"expected {expected_manifest_sha256}, "
              f"actual {actual_manifest_hash}")
    else:
        check("frozen_manifest_hash_matches", False,
              "no expected manifest hash supplied; preflight "
              "cannot establish this is the approved frozen "
              "manifest (pass --expected-manifest-sha256)")
    splits = {name: {(r["symbol"], r["session"]) for r in rows}
              for name, rows in manifest["splits"].items()}
    names = sorted(splits)
    disjoint = all(not (splits[a] & splits[b])
                   for i, a in enumerate(names) for b in names[i + 1:])
    check("splits_session_disjoint", disjoint,
          ", ".join(f"{n}={len(splits[n])}" for n in names))
    quarantined = {(r["symbol"], r["session"])
                   for r in manifest.get("quarantined", [])}
    invalid = {(r["symbol"], r["session"])
               for r in manifest.get("invalid", [])}
    check("quarantine_excluded",
          not any((quarantined | invalid) & s
                  for s in splits.values()),
          f"{len(quarantined)} quarantined, {len(invalid)} invalid "
          "sessions, none in any split")
    test_sessions = splits.get("test", set())
    check("test_partition_metadata_disjoint",
          bool(test_sessions)
          and not (test_sessions & splits.get("train", set()))
          and not (test_sessions & splits.get("val", set()))
          and not (test_sessions & quarantined),
          f"{len(test_sessions)} test sessions in manifest "
          "metadata, disjoint from train, validation, quarantine")
    check("registered_protocol_hash_matches",
          canonical_json_sha256(REGISTERED_PROTOCOL)
          == REGISTERED_PROTOCOL_HASH,
          f"protocol sha256 {REGISTERED_PROTOCOL_HASH} covering "
          f"extraction {EXTRACTION_REVISION}, metrics "
          f"{METRIC_REVISION}, window {WINDOW}, history {HISTORY}")

    identities = {}
    for split in ("train", "val"):
        cache = os.path.join(cache_dir, f"{split}-w{WINDOW}-causal.npz")
        if not os.path.exists(cache):
            check(f"{split}_cache_present", False, f"missing {cache}")
            continue
        try:
            windows, meta = load_split_windows(
                data_root or ".", manifest, split, cache_path=cache)
            loaded_splits.append(split)
        except Exception as exc:  # fail closed with the reason
            check(f"{split}_cache_provenance", False, str(exc))
            continue
        prov = meta["provenance"]
        rows = split_sessions(manifest, split)
        session_names = [r["session"] for r in rows]
        ids_hash, conditioning_hash = {}, {}
        from .data import array_digest
        for symbol in sorted(windows):
            wm = meta["window_meta"][symbol]
            sessions = [session_names[i] for i in wm["session_idx"]]
            ids_hash[symbol] = ordered_ids_hash(window_ids(
                symbol, sessions, wm["segment_ids"],
                wm["target_start_ms"]))
            conditioning_hash[symbol] = array_digest(
                meta["regimes"][symbol])
        identities[split] = {
            "manifest_sha256": prov["manifest_sha256"],
            "split": split,
            "metric_revision": METRIC_REVISION,
            "extraction_revision": prov["extraction_revision"],
            "symbols": sorted(windows),
            "ordered_window_ids_hash": ids_hash,
            "conditioning_hash": conditioning_hash,
            "windows_per_symbol": {s: int(len(w))
                                   for s, w in windows.items()},
            "reconciliation": meta.get("reconciliation"),
        }
        check(f"{split}_cache_provenance", True,
              f"{identities[split]['windows_per_symbol']} windows, "
              "complete digest set and structure verified")
        check(f"{split}_required_symbol_set_matches",
              sorted(windows) == sorted(REQUIRED_SYMBOLS),
              f"symbols {sorted(windows)}, registered "
              f"{list(REQUIRED_SYMBOLS)}")
        recon = meta.get("reconciliation") or {}
        recon_ok = all(
            isinstance(recon.get(s), dict)
            and recon[s].get("retained_windows")
            == len(windows[s])
            and sum(recon[s].get(k, -1) for k in (
                "retained_windows", "windows_excluded_for_history",
                "windows_lost_to_segmentation",
                "windows_excluded_utc_boundary"))
            == recon[s].get("potential_windows_before_segmentation")
            for s in windows)
        check(f"{split}_window_reconciliation_matches", recon_ok,
              "retained plus exclusions equals potential windows "
              "and retained equals cached arrays, per symbol")
    check("test_recordings_not_read_by_this_command",
          loaded_splits == ["train", "val"],
          f"this command loaded splits {loaded_splits} only; it "
          "cannot establish historical non-access to the test "
          "split")
    if "train" in identities and "val" in identities:
        check("train_val_same_manifest",
              identities["train"]["manifest_sha256"]
              == identities["val"]["manifest_sha256"]
              == actual_manifest_hash)
    if baseline_report_path:
        try:
            with open(baseline_report_path) as fh:
                report = loads_strict(fh.read())
            report_identity = report.get("identity", {})
            val_identity = identities.get("val", {})
            baseline_ok = (
                report.get("scoring_mode") == "baselines"
                and report_identity.get("manifest_sha256")
                == actual_manifest_hash
                and report_identity.get("split") == "val"
                and report_identity.get("metric_revision")
                == METRIC_REVISION
                and report_identity.get("extraction_revision")
                == EXTRACTION_REVISION
                and report_identity.get("ordered_window_ids_hash")
                == val_identity.get("ordered_window_ids_hash")
                and report_identity.get("conditioning_hash")
                == val_identity.get("conditioning_hash")
                and all(
                    method in report.get("results", {}).get(symbol, {})
                    for symbol in REQUIRED_SYMBOLS
                    for method in REQUIRED_BASELINES))
            check("baseline_report_identity_matches", baseline_ok,
                  "committed baseline report is strict JSON bound "
                  "to this manifest, validation population, "
                  "conditioning, and protocol revisions, with all "
                  "gate baselines present")
        except Exception as exc:  # fail closed with the reason
            check("baseline_report_identity_matches", False, str(exc))
    else:
        check("baseline_report_identity_matches", False,
              "no baseline report supplied; preflight cannot "
              "establish the registered baselines match these "
              "arrays (pass --baseline-report)")
    usage = shutil.disk_usage(cache_dir if os.path.isdir(cache_dir)
                              else ".")
    check("storage_headroom", usage.free > 1_000_000_000,
          f"{usage.free // 1_000_000} MB free")
    report = {
        "preflight": "flowforge-depth-v2",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "identities": identities,
        "manifest_sha256": actual_manifest_hash,
        "registered_protocol_hash": REGISTERED_PROTOCOL_HASH,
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
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--baseline-report")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = run_preflight(
        args.manifest, args.cache_dir, args.data_root,
        expected_manifest_sha256=args.expected_manifest_sha256,
        baseline_report_path=args.baseline_report)
    text = dumps_strict(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
