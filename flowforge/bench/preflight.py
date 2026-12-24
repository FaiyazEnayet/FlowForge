"""Strict experiment preflight for the depth benchmark.

Preflight validates the live manifest, caches, protocol, and
baseline report against a frozen campaign manifest: an
independently approved JSON artifact carrying the protocol hash,
split manifest SHA-256, train and validation array fingerprints,
approved baseline report SHA-256, and the registered training
seed panel. Nothing is compared against itself and no anchor is
optional: a missing or mismatched frozen value fails closed.

Generating a campaign manifest (build_campaign_manifest, or the
--write-campaign-manifest flag) produces a candidate. It becomes
the frozen registration only when approved and kept unchanged;
preflight establishes agreement with that artifact, not the
approval itself. This command also cannot establish historical
non-access to the sealed test split, which requires an access
policy and supporting logs.

Usage:
  python -m flowforge.bench preflight --manifest split-manifest.json \
      --cache-dir depth-cache \
      --campaign-manifest campaign-manifest.json \
      --baseline-report examples/depth_benchmark_val_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import shutil
import sys

import numpy as np

from .data import (EXTRACTION_REVISION, FEATURE_NAMES, HISTORY,
                   REGIME_NAMES, WINDOW, array_digest,
                   canonical_json_sha256, load_manifest,
                   load_split_windows, manifest_sha256,
                   ordered_ids_hash, split_sessions, window_ids)
from .gate import PRIMARY_RETRIEVAL, REQUIRED_BASELINES, REQUIRED_SYMBOLS
from .metrics import METRIC_REVISION
from .strict_json import dumps_strict, loads_strict

CAMPAIGN_SCHEMA = "flowforge-depth-campaign-v1"
CAMPAIGN_REQUIRED_FIELDS = (
    "schema", "protocol_hash", "split_manifest_sha256",
    "train_array_fingerprint", "val_array_fingerprint",
    "baseline_report_sha256", "registered_seeds",
)

# Registered protocol identity. The frozen campaign manifest
# carries the approved hash of this protocol; editing any
# constant changes the computed hash and fails preflight against
# the frozen value.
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


def protocol_hash():
    return canonical_json_sha256(REGISTERED_PROTOCOL)


def _split_identity(manifest, split, windows, meta):
    rows = split_sessions(manifest, split)
    session_names = [r["session"] for r in rows]
    ids_hash, conditioning_hash, target_hash = {}, {}, {}
    for symbol in sorted(windows):
        wm = meta["window_meta"][symbol]
        sessions = [session_names[i] for i in wm["session_idx"]]
        ids_hash[symbol] = ordered_ids_hash(window_ids(
            symbol, sessions, wm["segment_ids"],
            wm["target_start_ms"]))
        conditioning_hash[symbol] = array_digest(
            meta["regimes"][symbol])
        target_hash[symbol] = array_digest(windows[symbol])
    return {
        "manifest_sha256": manifest_sha256(manifest),
        "split": split,
        "metric_revision": METRIC_REVISION,
        "extraction_revision": meta["provenance"][
            "extraction_revision"],
        "symbols": sorted(windows),
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
        "target_array_hash": target_hash,
        "windows_per_symbol": {s: int(len(w))
                               for s, w in windows.items()},
        "reconciliation": meta.get("reconciliation"),
    }


def array_fingerprint(identity):
    """Fingerprint binding target values, ids, and conditioning."""
    return canonical_json_sha256({
        key: identity[key] for key in (
            "manifest_sha256", "split", "extraction_revision",
            "symbols", "ordered_window_ids_hash",
            "conditioning_hash", "target_array_hash",
            "windows_per_symbol")})


def _load_identities(manifest, cache_dir, data_root):
    identities, loaded, errors = {}, [], {}
    for split in ("train", "val"):
        cache = os.path.join(cache_dir, f"{split}-w{WINDOW}-causal.npz")
        if not os.path.exists(cache):
            errors[split] = f"missing {cache}"
            continue
        try:
            windows, meta = load_split_windows(
                data_root or ".", manifest, split, cache_path=cache)
        except Exception as exc:  # fail closed with the reason
            errors[split] = str(exc)
            continue
        loaded.append(split)
        identities[split] = _split_identity(
            manifest, split, windows, meta)
    return identities, loaded, errors


def build_campaign_manifest(manifest_path, cache_dir,
                            baseline_report_path, registered_seeds,
                            data_root=None):
    """Candidate campaign manifest from current approved inputs.

    The output is a candidate until approved and frozen
    unchanged. Preflight never generates its own anchors.
    """
    manifest = load_manifest(manifest_path)
    identities, loaded, errors = _load_identities(
        manifest, cache_dir, data_root)
    if loaded != ["train", "val"]:
        raise ValueError(
            f"cannot build campaign manifest; cache errors {errors}")
    with open(baseline_report_path, "rb") as fh:
        baseline_sha = hashlib.sha256(fh.read()).hexdigest()
    seeds = list(registered_seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(
            not isinstance(s, int) or isinstance(s, bool)
            for s in seeds):
        raise ValueError(
            f"registered seed panel {seeds!r} must be non-empty "
            "unique integers")
    return {
        "schema": CAMPAIGN_SCHEMA,
        "protocol_hash": protocol_hash(),
        "split_manifest_sha256": manifest_sha256(manifest),
        "train_array_fingerprint": array_fingerprint(
            identities["train"]),
        "val_array_fingerprint": array_fingerprint(
            identities["val"]),
        "baseline_report_sha256": baseline_sha,
        "registered_seeds": seeds,
    }


def _campaign_problems(campaign):
    if not isinstance(campaign, dict):
        return ["campaign manifest is not an object"]
    problems = [f"campaign manifest missing {field}"
                for field in CAMPAIGN_REQUIRED_FIELDS
                if field not in campaign]
    if problems:
        return problems
    if campaign["schema"] != CAMPAIGN_SCHEMA:
        problems.append(
            f"campaign schema {campaign['schema']!r} is not "
            f"{CAMPAIGN_SCHEMA!r}")
    for field in CAMPAIGN_REQUIRED_FIELDS[1:-1]:
        value = campaign[field]
        if not isinstance(value, str) or len(value) != 64:
            problems.append(f"campaign {field} is not a SHA-256")
    seeds = campaign["registered_seeds"]
    if not isinstance(seeds, list) or not seeds \
            or len(set(seeds)) != len(seeds) or any(
                not isinstance(s, int) or isinstance(s, bool)
                for s in seeds):
        problems.append(
            f"registered_seeds {seeds!r} must be a non-empty "
            "list of unique integers")
    return problems


def _baseline_body_problems(report, val_identity):
    """Required baseline score fields, complete and finite."""
    problems = []
    results = report.get("results")
    if not isinstance(results, dict):
        return ["baseline report results missing"]
    for symbol in REQUIRED_SYMBOLS:
        rows = results.get(symbol)
        if not isinstance(rows, dict):
            problems.append(f"baseline results[{symbol}] missing")
            continue
        for method in REQUIRED_BASELINES:
            row = rows.get(method)
            if not isinstance(row, dict) or not row:
                problems.append(
                    f"baseline results[{symbol}][{method}] is "
                    "missing or empty; method membership alone "
                    "establishes nothing")
                continue
            for key in ("composite", "marginal", "temporal",
                        "conditional", "validity"):
                value = row.get(key)
                if not isinstance(value, (int, float)) \
                        or not math.isfinite(float(value)):
                    problems.append(
                        f"baseline {symbol} {method} {key} is "
                        "missing or nonfinite")
            if not isinstance(row.get("estimable"), bool):
                problems.append(
                    f"baseline {symbol} {method} estimable flag "
                    "missing")
            if row.get("metric_revision") != METRIC_REVISION:
                problems.append(
                    f"baseline {symbol} {method} metric_revision "
                    f"is {row.get('metric_revision')!r}")
            expected_n = (val_identity or {}).get(
                "windows_per_symbol", {}).get(symbol)
            if expected_n is not None \
                    and row.get("n_real_windows") != expected_n:
                problems.append(
                    f"baseline {symbol} {method} n_real_windows "
                    f"{row.get('n_real_windows')!r} != validation "
                    f"population {expected_n}")
    return problems


def run_preflight(manifest_path, cache_dir, campaign_manifest_path,
                  baseline_report_path, data_root=None):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok),
                       "detail": detail})
        return ok

    manifest = load_manifest(manifest_path)
    actual_manifest_hash = manifest_sha256(manifest)
    check("manifest_valid", True, f"sha256 {actual_manifest_hash}")
    with open(campaign_manifest_path) as fh:
        campaign = loads_strict(fh.read())
    problems = _campaign_problems(campaign)
    check("campaign_manifest_valid", not problems,
          "; ".join(problems) or
          "frozen campaign manifest carries protocol, manifest, "
          "array fingerprints, baseline hash, and seed panel")
    if problems:
        campaign = {}
    check("frozen_protocol_hash_matches",
          protocol_hash() == campaign.get("protocol_hash"),
          f"computed {protocol_hash()}, frozen "
          f"{campaign.get('protocol_hash')}; editing protocol "
          "constants changes the computed side only")
    check("frozen_manifest_hash_matches",
          actual_manifest_hash
          == campaign.get("split_manifest_sha256"),
          f"expected {campaign.get('split_manifest_sha256')}, "
          f"actual {actual_manifest_hash}")
    check("registered_seed_panel_recorded",
          bool(campaign.get("registered_seeds")),
          f"registered training seeds "
          f"{campaign.get('registered_seeds')}")
    splits = {name: {(r["symbol"], r["session"]) for r in rows}
              for name, rows in manifest["splits"].items()}
    names = sorted(splits)
    disjoint = all(not (splits[a] & splits[b])
                   for i, a in enumerate(names) for b in names[i + 1:])
    check("splits_session_disjoint", disjoint,
          ", ".join(f"{n}={len(splits[n])}" for n in names))
    quarantined = {(r["symbol"], r["session"])
                   for r in manifest["quarantined"]}
    invalid = {(r["symbol"], r["session"])
               for r in manifest["invalid"]}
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

    identities, loaded_splits, errors = _load_identities(
        manifest, cache_dir, data_root)
    for split in ("train", "val"):
        if split in errors:
            check(f"{split}_cache_provenance", False, errors[split])
            continue
        identity = identities[split]
        check(f"{split}_cache_provenance", True,
              f"{identity['windows_per_symbol']} windows, "
              "complete digest set and structure verified")
        check(f"{split}_required_symbol_set_matches",
              identity["symbols"] == sorted(REQUIRED_SYMBOLS),
              f"symbols {identity['symbols']}, registered "
              f"{list(REQUIRED_SYMBOLS)}")
        recon = identity.get("reconciliation") or {}
        recon_ok = all(
            isinstance(recon.get(s), dict)
            and recon[s].get("retained_windows")
            == identity["windows_per_symbol"][s]
            and sum(recon[s].get(k, -1) for k in (
                "retained_windows", "windows_excluded_for_history",
                "windows_lost_to_segmentation",
                "windows_excluded_utc_boundary"))
            == recon[s].get("potential_windows_before_segmentation")
            for s in identity["symbols"])
        check(f"{split}_window_reconciliation_matches", recon_ok,
              "retained plus exclusions equals potential windows "
              "and retained equals cached arrays, per symbol")
        check(f"{split}_array_fingerprint_matches_frozen",
              array_fingerprint(identity)
              == campaign.get(f"{split}_array_fingerprint"),
              "target values, ordered window ids, and "
              "conditioning bound to the frozen fingerprint; "
              "changing targets while preserving ids and regimes "
              "fails here")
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
    try:
        with open(baseline_report_path, "rb") as fh:
            baseline_bytes = fh.read()
        baseline_sha = hashlib.sha256(baseline_bytes).hexdigest()
        check("baseline_report_sha256_matches_frozen",
              baseline_sha == campaign.get("baseline_report_sha256"),
              f"expected {campaign.get('baseline_report_sha256')}, "
              f"actual {baseline_sha}")
        report = loads_strict(baseline_bytes.decode())
        val_identity = identities.get("val", {})
        train_identity = identities.get("train", {})
        report_identity = report.get("identity") or {}
        report_train = report.get("train_identity") or {}
        identity_ok = (
            report.get("scoring_mode") == "baselines"
            and report_identity.get("scoring_mode") == "baselines"
            and all(report_identity.get(key) == val_identity.get(key)
                    for key in ("manifest_sha256", "split",
                                "metric_revision",
                                "extraction_revision", "symbols",
                                "ordered_window_ids_hash",
                                "conditioning_hash",
                                "target_array_hash"))
            and all(report_train.get(key) == train_identity.get(key)
                    for key in ("manifest_sha256", "split",
                                "extraction_revision", "symbols",
                                "ordered_window_ids_hash",
                                "conditioning_hash",
                                "target_array_hash")))
        body_problems = _baseline_body_problems(report, val_identity)
        check("baseline_report_identity_matches",
              identity_ok and not body_problems,
              "; ".join(body_problems) or
              "baseline report bound to this manifest, validation "
              "targets and conditioning, and training population, "
              "with complete finite score bodies")
    except Exception as exc:  # fail closed with the reason
        check("baseline_report_sha256_matches_frozen", False, str(exc))
        check("baseline_report_identity_matches", False, str(exc))
    usage = shutil.disk_usage(cache_dir if os.path.isdir(cache_dir)
                              else ".")
    check("storage_headroom", usage.free > 1_000_000_000,
          f"{usage.free // 1_000_000} MB free")
    return {
        "preflight": "flowforge-depth-v3",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "identities": identities,
        "manifest_sha256": actual_manifest_hash,
        "protocol_hash": protocol_hash(),
        "registered_seeds": campaign.get("registered_seeds"),
        "environment": {"python": sys.version.split()[0],
                        "numpy": np.__version__,
                        "platform": platform.platform()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flowforge.bench preflight")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--campaign-manifest")
    parser.add_argument("--baseline-report", required=True)
    parser.add_argument("--write-campaign-manifest",
                        help="write a candidate campaign manifest "
                             "and exit; it is frozen only once "
                             "approved and kept unchanged")
    parser.add_argument("--registered-seeds",
                        help="comma-separated training seeds, "
                             "required with "
                             "--write-campaign-manifest")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.write_campaign_manifest:
        if not args.registered_seeds:
            parser.error("--registered-seeds is required with "
                         "--write-campaign-manifest")
        campaign = build_campaign_manifest(
            args.manifest, args.cache_dir, args.baseline_report,
            [int(s) for s in args.registered_seeds.split(",")],
            data_root=args.data_root)
        with open(args.write_campaign_manifest, "w") as fh:
            fh.write(dumps_strict(campaign, indent=2) + "\n")
        print(dumps_strict(campaign, indent=2))
        return 0
    if not args.campaign_manifest:
        parser.error("--campaign-manifest is required; preflight "
                     "validates against frozen anchors only")
    report = run_preflight(
        args.manifest, args.cache_dir, args.campaign_manifest,
        args.baseline_report, data_root=args.data_root)
    text = dumps_strict(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
