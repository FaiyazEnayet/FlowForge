"""Fix and verify the multi-session OOD plan (C05, part 1).

Usage:
    PYTHONPATH=. python examples/ood_eval.py \
        --sessions-root ~/path/to/BTCUSDT \
        --write-manifest data/ood_manifest.json
    PYTHONPATH=. python examples/ood_eval.py \
        --check-manifest data/ood_manifest.json

The sessions root holds one folder per independent recording, each
with trades.parquet, quotes.parquet, and meta.json. Folders missing
those files are failed recordings: they are listed in the manifest
as excluded and never counted as sessions.

This part only inventories sessions and locks the day-disjoint
train/val/test/OOD split (latest days held out, untouched until
model/config freeze). It trains nothing and reports no performance
number; the measured multi-session experiment is part 2. The
manifest is small (identifiers, counts, hashes) and is committed;
raw recordings stay local.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flowforge.ood import (build_ood_manifest, inventory_sessions,
                           verify_ood_manifest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default=None,
                    help="folder holding one subfolder per recording")
    ap.add_argument("--write-manifest", default=None,
                    help="write the OOD manifest JSON to this path")
    ap.add_argument("--check-manifest", default=None,
                    help="verify an existing OOD manifest and exit")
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
