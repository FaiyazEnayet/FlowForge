"""Multi-session OOD plan and measured experiment (C05).

Usage:
    PYTHONPATH=. python examples/ood_eval.py \
        --sessions-root ~/path/to/BTCUSDT \
        --write-manifest data/ood_manifest.json
    PYTHONPATH=. python examples/ood_eval.py \
        --check-manifest data/ood_manifest.json
    PYTHONPATH=. python examples/ood_eval.py \
        --sessions-root ~/path/to/BTCUSDT \
        --manifest data/ood_manifest.json \
        --run-experiment \
        --freeze-record runs/ood_freeze.json \
        --report examples/ood_experiment_results.json

The sessions root holds one folder per independent recording, each
with trades.parquet, quotes.parquet, and meta.json. Folders missing
those files are failed recordings: they are listed in the manifest
as excluded and never counted as sessions.

Part 1 inventories sessions and locks the day-disjoint
train/val/test/OOD split (latest days held out). Part 2 runs the
measured experiment under that frozen plan: the model/config hash
is recorded before any test or OOD window is built, the DDPM and
VAE train on train windows only, and full DDPM, VAE, and chunk-copy
rows (subgroup fidelity, nearest-neighbor memorization, tail
coverage, bootstrap intervals on every number) are reported on
test first and then on the OOD holdout. Raw recordings and
generated windows stay local; the manifest and the report JSON are
the small derived artifacts that are committed. Fixture numbers in
tests are not comparable to these real-data numbers.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flowforge.ood import (build_ood_manifest, inventory_sessions,
                           run_ood_experiment, verify_ood_manifest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default=None,
                    help="folder holding one subfolder per recording")
    ap.add_argument("--write-manifest", default=None,
                    help="write the OOD manifest JSON to this path")
    ap.add_argument("--check-manifest", default=None,
                    help="verify an existing OOD manifest and exit")
    ap.add_argument("--manifest", default="data/ood_manifest.json",
                    help="frozen OOD manifest for --run-experiment")
    ap.add_argument("--run-experiment", action="store_true",
                    help="run the frozen measured OOD experiment")
    ap.add_argument("--freeze-record", default="runs/ood_freeze.json",
                    help="where the pre-access config freeze is "
                         "recorded (local, not committed)")
    ap.add_argument("--report", default=None,
                    help="write the experiment report JSON here")
    args = ap.parse_args()

    if args.check_manifest:
        with open(args.check_manifest) as fh:
            manifest = json.load(fh)
        verify_ood_manifest(manifest)
        print(f"manifest OK: {manifest['n_sessions']} sessions, "
              f"{manifest['n_distinct_days']} distinct days "
              f"({manifest['first_day']} to {manifest['last_day']})")
        for name, split in manifest["split_plan"].items():
            print(f"{name}: {len(split['days'])} days, "
                  f"{len(split['session_ids'])} sessions "
                  f"({split['days'][0]} to {split['days'][-1]})")
        print(f"manifest SHA-256: {manifest['manifest_sha256']}")
        return

    if not args.sessions_root:
        ap.error("--sessions-root is required unless --check-manifest")

    if args.run_experiment:
        with open(args.manifest) as fh:
            manifest = json.load(fh)
        verify_ood_manifest(manifest)
        report = run_ood_experiment(
            os.path.expanduser(args.sessions_root), manifest,
            freeze_record_path=args.freeze_record)
        if args.report:
            with open(args.report, "w") as fh:
                json.dump(report, fh, indent=2, sort_keys=True)
                fh.write("\n")
            print(f"wrote {args.report}")
        return

    sessions, failed = inventory_sessions(
        os.path.expanduser(args.sessions_root))
    manifest = build_ood_manifest(sessions, failed)
    verify_ood_manifest(manifest)
    print(f"sessions: {manifest['n_sessions']} independent recordings "
          f"on {manifest['n_distinct_days']} distinct UTC days "
          f"({manifest['first_day']} to {manifest['last_day']})")
    if failed:
        print(f"failed folders excluded (never counted): {failed}")
    for name, split in manifest["split_plan"].items():
        print(f"{name}: {len(split['days'])} days, "
              f"{len(split['session_ids'])} sessions "
              f"({split['days'][0]} to {split['days'][-1]})")
    print(f"manifest SHA-256: {manifest['manifest_sha256']}")
    if args.write_manifest:
        with open(args.write_manifest, "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"wrote {args.write_manifest}")


if __name__ == "__main__":
    main()
