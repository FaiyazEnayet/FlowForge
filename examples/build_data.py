"""Build the windowed dataset from toxicflow recordings.

Usage:
    PYTHONPATH=. .venv/bin/python examples/build_data.py \
        ~/workspace/toxicflow/data/chunk1 ... ~/workspace/toxicflow/data/chunk6

Writes data/book_windows.npz (gitignored; rebuild it yourself), plus
data/split_manifest.json (chunk hashes and session-disjoint split
assignment), data/dataset_card.md (sessions, hours, splits), and
data/quality_report.json (temporal quality audit and effective
coverage of the recordings). The manifest, card, and quality report
are committed: they are sanitized (chunk directories as basenames
only, no local paths) and contain hashes and counts, not raw data.
The audit runs automatically on every build and refuses crossed
quotes, non-monotonic timestamps, mixed symbols, metadata that
disagrees with the files, and overlapping sessions; the dataset
card's coverage section is written from the same report, so the
card always describes the recordings actually built from.

Splits are session-disjoint: whole recording sessions go to train, val,
or test, never split across them. By default the first 70% of sessions
(chronological) go to train, next 15% to val, remainder to test. Pass
--split train:0,1,2,3,4 val:5 test:6,7 to lock an explicit manifest
(chunk indices are chronological).
"""

import argparse
import os

from flowforge.data import (build_dataset, dataset_card, save_dataset,
                            write_manifest)
from flowforge.quality import assert_quality, audit_sessions

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "book_windows.npz")
MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data",
                        "split_manifest.json")
CARD = os.path.join(os.path.dirname(__file__), "..", "data", "dataset_card.md")
QUALITY = os.path.join(os.path.dirname(__file__), "..", "data",
                       "quality_report.json")


def parse_split(spec: str | None) -> dict[str, list[int]] | None:
    if not spec:
        return None
    out: dict[str, list[int]] = {}
    for part in spec.split():
        name, idxs = part.split(":")
        out[name.strip()] = [int(i) for i in idxs.split(",") if i.strip()]
    return out


def _code_sha() -> str | None:
    """Current repo HEAD commit, for the manifest's code SHA field.

    Returns None outside a git checkout (or when git fails): the field
    is recorded as null rather than invented.
    """
    import subprocess
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks", nargs="+", help="chunk directories")
    ap.add_argument("--split", default=None,
                    help='explicit manifest, e.g. "train:0,1,2,3,4 val:5 test:6,7"')
    args = ap.parse_args()
    # Temporal quality audit first: a recording that fails it never
    # reaches the dataset, and the card below is written from this
    # same report.
    quality = audit_sessions(args.chunks)
    assert_quality(quality)
    ds = build_dataset(args.chunks, session_split=parse_split(args.split),
                       code_sha=_code_sha())
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    save_dataset(ds, os.path.abspath(OUT))
    manifest = write_manifest(ds, os.path.abspath(MANIFEST))
    with open(os.path.abspath(CARD), "w") as f:
        f.write(dataset_card(ds, quality_report=quality))
    import json
    with open(os.path.abspath(QUALITY), "w") as f:
        json.dump(quality, f, indent=1, sort_keys=True)
        f.write("\n")
    for name in ("train", "val", "test"):
        s = getattr(ds, name)
        n_sess = len(set(s.session_ids.tolist()))
        print(f"{name}: {s.x.shape[0]} windows from {n_sess} sessions")
    print(f"seconds of book data: {ds.n_seconds}, chunks: {ds.n_chunks}")
    print(f"wrote {os.path.abspath(OUT)}")
    print(f"wrote {os.path.abspath(MANIFEST)}")
    print(f"wrote {os.path.abspath(CARD)}")
    print(f"wrote {os.path.abspath(QUALITY)}")
    cov = quality["coverage"]
    print(f"quality audit: {cov['independent_sessions']} sessions on "
          f"{cov['distinct_days']} distinct days, "
          f"{cov['unique_seconds']} unique seconds, "
          f"{len(quality['violations'])} violations")
    print("split manifest:", manifest["session_split"])
    print(f"split-manifest SHA-256: {ds.manifest_sha256}")


if __name__ == "__main__":
    main()
