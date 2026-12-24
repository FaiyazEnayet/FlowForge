"""Depth session loading, provenance, and book-state extraction.

Reads the toxicflow recorder layout (journal parquet segments plus
trades parquet) through a frozen split manifest, reconstructs the
aggregated book from snapshot plus depth diffs, and samples a fixed
feature vector once per second. Raw recorded data is read from a
local path supplied by the caller and is never written into this repo.

Identity discipline (audit fix, Dec 24 2026): a cache is accepted
only when its embedded provenance matches the manifest, split,
feature schema, extraction revision, session list, and per-array
digests exactly. Shape compatibility alone never establishes which
observations an array contains.
"""

from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import heapq
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

FEATURE_NAMES = (
    "log_mid_return_bps",
    "spread_bps",
    "log_bid_depth5",
    "log_ask_depth5",
    "imbalance5",
    "log_bid_depth20",
    "log_ask_depth20",
    "imbalance20",
    "log_trade_count",
    "signed_volume_ratio",
    "log_trade_volume",
    "log_depth_updates",
)
N_FEATURES = len(FEATURE_NAMES)
WINDOW = 60  # one-second steps, so a window spans one minute
HISTORY = 60  # causal history steps before each target window
REGIME_NAMES = ("mean_spread_bps", "mean_abs_log_mid_return_bps",
                "mean_log_trade_count", "mean_imbalance5")
MAX_EVENT_GAP_MS = 5000
# Bump on any change to extraction semantics. Caches written under a
# different revision are rejected, never silently reinterpreted.
EXTRACTION_REVISION = "depth-extract-v2"
PROVENANCE_SCHEMA = "flowforge-depth-cache-provenance-v1"
# Frozen official split dates (UTC session-start dates). A retained
# window's history and target must also lie inside these dates, so a
# session starting at 23:09 cannot leak next-day seconds into a
# held-out day split.
SPLIT_UTC_DATES = {
    "train": ("2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20"),
    "val": ("2026-12-21",),
    "test": ("2026-12-22", "2026-12-23"),
}


def _sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical_json_sha256(obj):
    return _sha256_bytes(json.dumps(
        obj, sort_keys=True, separators=(",", ":")).encode())


def feature_schema_hash():
    return canonical_json_sha256({
        "features": list(FEATURE_NAMES), "regimes": list(REGIME_NAMES),
        "window": WINDOW, "history": HISTORY})


def array_digest(array):
    arr = np.ascontiguousarray(array)
    head = json.dumps({"shape": list(arr.shape),
                       "dtype": str(arr.dtype)}).encode()
    return _sha256_bytes(head + arr.tobytes())


def regime_summary(history_windows):
    """Regime vectors from history windows, shape (n, 4), raw units.

    The input must be history strictly before each target window.
    Passing target windows here reproduces the retired oracle
    conditioning and is only for the labeled diagnostic baseline.
    """
    x = np.asarray(history_windows, dtype=np.float64)
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    return np.stack([
        x[:, :, idx["spread_bps"]].mean(1),
        np.abs(x[:, :, idx["log_mid_return_bps"]]).mean(1),
        x[:, :, idx["log_trade_count"]].mean(1),
        x[:, :, idx["imbalance5"]].mean(1),
    ], axis=1)


def _parse_start_utc(value, where):
    try:
        parsed = _dt.datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{where}: unparseable start_utc {value!r}") \
            from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{where}: start_utc {value!r} has no timezone")
    return parsed.astimezone(_dt.timezone.utc)


def validate_manifest(manifest):
    """Strict structural validation of a split manifest.

    Rejects duplicate session identities within or across splits,
    quarantined or invalid sessions appearing in any split, wrong
    UTC dates for the frozen official splits, duplicate session
    starts for one symbol, and malformed rows. Returns the manifest.
    """
    if not isinstance(manifest, dict) or "splits" not in manifest:
        raise ValueError("manifest has no 'splits' key")
    splits = manifest["splits"]
    if not isinstance(splits, dict) or not splits:
        raise ValueError("manifest 'splits' must be a non-empty mapping")
    seen = {}
    starts = {}
    for split, rows in splits.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"split {split!r} must be a non-empty list")
        for row in rows:
            for key in ("symbol", "session", "start_utc"):
                if key not in row:
                    raise ValueError(
                        f"split {split!r} row missing {key!r}: {row!r}")
            identity = (row["symbol"], row["session"])
            if identity in seen:
                raise ValueError(
                    f"duplicate session {identity} in splits "
                    f"{seen[identity]!r} and {split!r}; splits must "
                    "be session-disjoint")
            seen[identity] = split
            start = _parse_start_utc(
                row["start_utc"], f"split {split!r} {identity}")
            allowed = SPLIT_UTC_DATES.get(split)
            if allowed is not None \
                    and start.date().isoformat() not in allowed:
                raise ValueError(
                    f"session {identity} starts {start.date()} UTC, "
                    f"outside frozen {split!r} dates {allowed}")
            start_key = (row["symbol"], start)
            if start_key in starts:
                raise ValueError(
                    f"duplicate session start {start_key} for "
                    f"{starts[start_key]} and {identity}")
            starts[start_key] = identity
    for bucket in ("quarantined", "invalid"):
        for row in manifest.get(bucket, []) or []:
            identity = (row.get("symbol"), row.get("session"))
            if identity in seen:
                raise ValueError(
                    f"{bucket} session {identity} also appears in "
                    f"split {seen[identity]!r}")
    return manifest


def manifest_sha256(manifest):
    return canonical_json_sha256(manifest)


def load_manifest(path):
    with open(path) as fh:
        manifest = json.load(fh)
    return validate_manifest(manifest)


def split_sessions(manifest, split, symbols=None, max_per_symbol=None):
    """Deterministic session list for a split, sorted by symbol/start."""
    validate_manifest(manifest)
    if split not in manifest["splits"]:
        raise ValueError(
            f"unknown split {split!r}; have {sorted(manifest['splits'])}")
    rows = sorted(manifest["splits"][split],
                  key=lambda r: (r["symbol"], r["start_utc"], r["session"]))
    if symbols:
        rows = [r for r in rows if r["symbol"] in symbols]
    if max_per_symbol:
        kept, counts = [], {}
        for row in rows:
            n = counts.get(row["symbol"], 0)
            if n < max_per_symbol:
                kept.append(row)
                counts[row["symbol"]] = n + 1
        rows = kept
    return rows


def _split_date_bounds_ms(split):
    """[start_ms, end_ms) UTC bounds for a frozen official split."""
    dates = SPLIT_UTC_DATES.get(split)
    if not dates:
        return None
    first = _dt.date.fromisoformat(dates[0])
    last = _dt.date.fromisoformat(dates[-1]) + _dt.timedelta(days=1)
    epoch = _dt.date(1970, 1, 1)
    return ((first - epoch).days * 86_400_000,
            (last - epoch).days * 86_400_000)


def _apply(book, levels):
    for price, qty in levels:
        price = float(price)
        qty = float(qty)
        if qty == 0.0:
            book.pop(price, None)
        else:
            book[price] = qty


def session_features(session_dir):
    feats, _t, _s, validity = session_features_with_meta(session_dir)
    return feats, validity


def session_features_with_meta(session_dir):
    """Reconstruct one session with sample times and segment ids.

    Returns (features, sample_times_ms, segment_ids, validity).
    Sample t summarizes the second (t-1s, t] in exchange time: trade
    aggregates cover that interval and the book state includes every
    depth event with event time <= t (all equal-timestamp updates
    included) and none after t.

    Continuity rules: a recovery snapshot, a depth-event gap over
    MAX_EVENT_GAP_MS, an invalid (crossed/locked/empty) sample, or
    an unverified sequence discontinuity breaks the segment. Samples
    are never backfilled across a break, the first return of a
    segment is zero, and the first post-break trade interval is
    clamped to the segment start so pre-break trades never enter it.
    A silent gap with verified sequence continuity retains the book;
    a sequence gap clears it and depth events are refused until the
    next snapshot resynchronizes. Trade and journal ordering
    assumptions are validated and inconsistent inputs rejected.
    """
    import pyarrow.parquet as pq

    trades = pq.read_table(os.path.join(session_dir, "trades.parquet"))
    t_time = trades.column("time").to_numpy()
    t_qty = trades.column("qty").to_numpy()
    t_signed = np.where(trades.column("is_buyer_maker").to_numpy(),
                        -t_qty, t_qty)
    if len(t_time) > 1 and np.any(np.diff(t_time) < 0):
        raise ValueError(
            f"{session_dir}: trade timestamps are not monotonic; "
            "refusing to aggregate with searchsorted assumptions")

    # Load the whole journal first so equal-timestamp depth updates
    # can be grouped before any boundary sample is emitted, and so
    # ordering can be validated before reconstruction.
    journal_segments = sorted(glob.glob(os.path.join(
        session_dir, "journal", "*.parquet")))
    if not journal_segments:
        raise ValueError(f"no journal segments in {session_dir}")
    events = []  # (kind, time_ms, payload dict or None)
    for seg in journal_segments:
        schema_names = pq.read_schema(seg).names
        cols = ["kind", "time_ms", "payload"] + (
            ["seq"] if "seq" in schema_names else [])
        table = pq.read_table(seg, columns=cols)
        kinds = table.column("kind").to_pylist()
        event_times = table.column("time_ms").to_pylist()
        payloads = table.column("payload").to_pylist()
        if "seq" in table.column_names:
            seqs = table.column("seq").to_pylist()
            if any(b <= a for a, b in zip(seqs, seqs[1:])):
                raise ValueError(
                    f"{seg}: journal seq is not strictly increasing")
        for kind, time_ms, payload in zip(kinds, event_times, payloads):
            events.append((kind, int(time_ms), payload))
    depth_times = [t for kind, t, _ in events if kind == "depth"]
    if any(b < a for a, b in zip(depth_times, depth_times[1:])):
        raise ValueError(
            f"{session_dir}: depth event times are not monotonic")

    bids, asks = {}, {}
    rows, times, segments = [], [], []
    crossed = locked = empty = 0
    prev_mid = None
    grid_t = None
    segment_start_ms = None
    depth_updates = 0
    segment = 0
    last_depth_ms = None
    last_u_last = None
    synced = False
    breaks = {"recovery": 0, "event_gap": 0, "invalid": 0,
              "sequence": 0}
    dropped_unsynced = 0
    equal_timestamp_updates = 0

    def emit(sample_t):
        nonlocal prev_mid, depth_updates, crossed, locked, empty
        nonlocal segment
        row, state = _sample(bids, asks, prev_mid, sample_t,
                             t_time, t_qty, t_signed, depth_updates,
                             segment_start_ms)
        if row is not None:
            rows.append(row)
            times.append(sample_t)
            segments.append(segment)
            prev_mid = state
        else:
            if state == "crossed":
                crossed += 1
            elif state == "locked":
                locked += 1
            else:
                empty += 1
            # An invalid second breaks continuity: the next valid
            # return must not span it, and no update count may
            # carry across it.
            prev_mid = None
            segment += 1
            breaks["invalid"] += 1
        depth_updates = 0

    def break_segment(reason):
        nonlocal segment, grid_t, prev_mid, depth_updates
        nonlocal segment_start_ms
        segment += 1
        breaks[reason] += 1
        grid_t = None
        prev_mid = None
        depth_updates = 0
        segment_start_ms = None

    i = 0
    while i < len(events):
        kind, time_ms, payload = events[i]
        if kind == "snapshot":
            # Flush grid seconds strictly before the snapshot with
            # the pre-recovery book. A pending sample exactly at the
            # snapshot time is discarded: its book state is
            # ambiguous across the resync.
            if grid_t is not None and time_ms > 0 and (
                    last_depth_ms is None
                    or time_ms - last_depth_ms <= MAX_EVENT_GAP_MS):
                while grid_t < time_ms:
                    emit(grid_t)
                    grid_t += 1000
            if grid_t is not None or rows:
                break_segment("recovery")
            rec = json.loads(payload)
            bids, asks = {}, {}
            _apply(bids, rec["bids"])
            _apply(asks, rec["asks"])
            last_u_last = rec.get("last_update_id")
            synced = True
            i += 1
            continue
        if kind != "depth":
            i += 1
            continue
        # Group every depth update at this timestamp, in journal
        # order, before emitting a boundary sample at that time.
        group = []
        while i < len(events) and events[i][0] == "depth" \
                and events[i][1] == time_ms:
            group.append(json.loads(events[i][2]))
            i += 1
        if len(group) > 1:
            equal_timestamp_updates += len(group) - 1
        if not synced:
            dropped_unsynced += len(group)
            continue
        # Sequence continuity across the group.
        seq_gap = False
        apply_group = []
        for rec in group:
            u_first, u_last = rec.get("u_first"), rec.get("u_last")
            if u_first is not None and last_u_last is not None:
                if u_last is not None and u_last <= last_u_last:
                    continue  # duplicate redelivery, already applied
                if u_first > last_u_last + 1:
                    seq_gap = True
            apply_group.append(rec)
            if u_last is not None:
                last_u_last = max(last_u_last or u_last, u_last)
        gap_break = (last_depth_ms is not None and grid_t is not None
                     and time_ms - last_depth_ms > MAX_EVENT_GAP_MS)
        if seq_gap:
            # Unverified discontinuity: the retained book may be
            # corrupt. Clear it and refuse depth until a snapshot
            # resynchronizes.
            break_segment("sequence")
            bids, asks = {}, {}
            synced = False
            dropped_unsynced += len(group)
            last_depth_ms = time_ms
            continue
        if gap_break:
            # Verified sequence-contiguous inactivity (or no
            # sequence fields to contradict it): retain the book,
            # but samples and history never span the silence.
            break_segment("event_gap")
        last_depth_ms = time_ms
        if grid_t is None:
            for rec in apply_group:
                _apply(bids, rec["bids"])
                _apply(asks, rec["asks"])
            depth_updates += len(apply_group)
            grid_t = time_ms
            segment_start_ms = time_ms
            emit(grid_t)
            grid_t += 1000
            continue
        while grid_t < time_ms:
            emit(grid_t)
            grid_t += 1000
        for rec in apply_group:
            _apply(bids, rec["bids"])
            _apply(asks, rec["asks"])
        depth_updates += len(apply_group)
        if grid_t == time_ms:
            emit(grid_t)
            grid_t += 1000
    feats = np.asarray(rows, dtype=np.float64).reshape(
        -1, N_FEATURES) if rows else np.empty((0, N_FEATURES))
    invalid = crossed + locked + empty
    n = max(len(rows) + invalid, 1)
    validity = {
        "crossed_rate": crossed / n, "locked_rate": locked / n,
        "empty_rate": empty / n, "n_seconds": int(len(rows)),
        "invalid_seconds": int(invalid),
        "segment_breaks": int(sum(breaks.values())),
        "recovery_breaks": int(breaks["recovery"]),
        "event_gap_breaks": int(breaks["event_gap"]),
        "invalid_breaks": int(breaks["invalid"]),
        "sequence_breaks": int(breaks["sequence"]),
        "dropped_unsynced_updates": int(dropped_unsynced),
        "equal_timestamp_updates": int(equal_timestamp_updates),
    }
    return (feats, np.asarray(times, dtype=np.int64),
            np.asarray(segments, dtype=np.int64), validity)


def _sample(bids, asks, prev_mid, grid_t, t_time, t_qty, t_signed,
            depth_updates, segment_start_ms=None):
    if not bids or not asks:
        return None, "empty"
    bid_px = heapq.nlargest(20, bids)
    ask_px = heapq.nsmallest(20, asks)
    best_bid, best_ask = bid_px[0], ask_px[0]
    if best_bid > best_ask:
        return None, "crossed"
    if best_bid == best_ask:
        return None, "locked"
    mid = 0.5 * (best_bid + best_ask)
    bid5 = sum(bids[p] for p in bid_px[:5])
    ask5 = sum(asks[p] for p in ask_px[:5])
    bid20 = sum(bids[p] for p in bid_px)
    ask20 = sum(asks[p] for p in ask_px)
    # Trade interval (t-1s, t], clamped to the segment start so the
    # first post-recovery sample never includes pre-recovery trades.
    lo_bound = grid_t - 1000
    if segment_start_ms is not None:
        lo_bound = max(lo_bound, segment_start_ms)
    lo = np.searchsorted(t_time, lo_bound, side="right")
    hi = np.searchsorted(t_time, grid_t, side="right")
    if hi < lo:
        hi = lo
    vol = float(t_qty[lo:hi].sum())
    signed = float(t_signed[lo:hi].sum())
    ret = 0.0 if prev_mid is None else 1e4 * np.log(mid / prev_mid)
    row = [
        ret,
        1e4 * (best_ask - best_bid) / mid,
        np.log1p(bid5), np.log1p(ask5),
        (bid5 - ask5) / (bid5 + ask5 + 1e-12),
        np.log1p(bid20), np.log1p(ask20),
        (bid20 - ask20) / (bid20 + ask20 + 1e-12),
        np.log1p(hi - lo),
        signed / (vol + 1e-12),
        np.log1p(vol),
        np.log1p(depth_updates),
    ]
    return row, mid


def make_windows(features, window=WINDOW, stride=None):
    """Non-overlapping windows by default; deterministic order."""
    stride = stride or window
    starts = range(0, len(features) - window + 1, stride)
    if len(features) < window:
        return np.empty((0, window, features.shape[1]))
    return np.stack([features[s:s + window] for s in starts])


def make_causal_windows_with_meta(features, sample_times=None,
                                  segment_ids=None, window=WINDOW,
                                  history=HISTORY, date_bounds_ms=None):
    """Causal windows plus per-window provenance and reconciliation.

    A target is kept only when the `history` seconds immediately
    before it and the target itself lie inside one run of
    consecutive samples in one segment, and (when date_bounds_ms is
    given) the whole history plus target lies inside those UTC
    bounds. Alignment restarts after each break.

    Reconciliation identity, per session:
      floor(valid_seconds / window) = retained
        + history_exclusions + segmentation_losses
        + boundary_exclusions
    where boundary_exclusions counts aligned windows dropped only
    by the UTC date bounds.
    """
    feats = np.asarray(features, dtype=np.float64)
    n = len(feats)
    if sample_times is None:
        sample_times = np.arange(n, dtype=np.int64) * 1000
    if segment_ids is None:
        segment_ids = np.zeros(n, dtype=np.int64)
    sample_times = np.asarray(sample_times, dtype=np.int64)
    segment_ids = np.asarray(segment_ids, dtype=np.int64)
    if len(sample_times) != n or len(segment_ids) != n:
        raise ValueError("sample_times/segment_ids must match features")
    run_starts = [0] if n else []
    for i in range(1, n):
        if sample_times[i] - sample_times[i - 1] != 1000 \
                or segment_ids[i] != segment_ids[i - 1]:
            run_starts.append(i)
    run_starts.append(n)
    targets, histories, last_states = [], [], []
    seg_out, hist_start, target_start, target_end = [], [], [], []
    aligned_total = 0
    boundary_exclusions = 0
    for run_lo, run_hi in zip(run_starts[:-1], run_starts[1:]):
        run_len = run_hi - run_lo
        aligned_total += run_len // window
        start = run_lo + history
        while start + window <= run_hi:
            if date_bounds_ms is not None:
                lo_ms, hi_ms = date_bounds_ms
                if sample_times[start - history] < lo_ms \
                        or sample_times[start + window - 1] >= hi_ms:
                    boundary_exclusions += 1
                    start += window
                    continue
            histories.append(feats[start - history:start])
            targets.append(feats[start:start + window])
            last_states.append(feats[start - 1])
            seg_out.append(segment_ids[start])
            hist_start.append(sample_times[start - history])
            target_start.append(sample_times[start])
            target_end.append(sample_times[start + window - 1])
            start += window
    retained = len(targets)
    history_exclusions = aligned_total - retained - boundary_exclusions
    potential = n // window
    segmentation_losses = potential - aligned_total
    reconciliation = {
        "valid_seconds": int(n),
        "potential_windows_before_segmentation": int(potential),
        "aligned_windows": int(aligned_total),
        "windows_lost_to_segmentation": int(segmentation_losses),
        "windows_excluded_for_history": int(history_exclusions),
        "windows_excluded_utc_boundary": int(boundary_exclusions),
        "retained_windows": int(retained),
    }
    empty_w = np.empty((0, window, feats.shape[1] if n else N_FEATURES))
    return {
        "targets": np.stack(targets) if targets else empty_w,
        "regimes": (regime_summary(np.stack(histories)) if histories
                    else np.empty((0, len(REGIME_NAMES)))),
        "last_history_state": (np.stack(last_states) if last_states
                               else np.empty((0, N_FEATURES))),
        "segment_ids": np.asarray(seg_out, dtype=np.int64),
        "history_start_ms": np.asarray(hist_start, dtype=np.int64),
        "target_start_ms": np.asarray(target_start, dtype=np.int64),
        "target_end_ms": np.asarray(target_end, dtype=np.int64),
        "excluded": int(history_exclusions + boundary_exclusions),
        "reconciliation": reconciliation,
    }


def make_causal_windows(features, sample_times=None, segment_ids=None,
                        window=WINDOW, history=HISTORY):
    """(targets, regimes, excluded); see _with_meta for provenance."""
    out = make_causal_windows_with_meta(
        features, sample_times, segment_ids, window, history)
    return out["targets"], out["regimes"], out["excluded"]


def window_ids(symbol, session_ids, segment_ids, target_start_ms):
    return [f"{symbol}:{session}:{int(seg)}:{int(t)}"
            for session, seg, t in zip(session_ids, segment_ids,
                                       target_start_ms)]


def ordered_ids_hash(ids):
    return _sha256_bytes("\n".join(ids).encode())


def _one_session(args):
    data_root, row, window, split = args
    session_dir = os.path.join(data_root, row["symbol"], row["session"])
    feats, times, segments, validity = session_features_with_meta(
        session_dir)
    out = make_causal_windows_with_meta(
        feats, times, segments, window=window,
        date_bounds_ms=_split_date_bounds_ms(split))
    return row["symbol"], row["session"], out, validity


def _provenance(manifest, split, rows, symbols, max_per_symbol, window,
                payload, reconciliation):
    digests = {key: array_digest(value)
               for key, value in sorted(payload.items())
               if key != "__provenance_json"}
    return {
        "schema": PROVENANCE_SCHEMA,
        "extraction_revision": EXTRACTION_REVISION,
        "manifest_sha256": manifest_sha256(manifest),
        "split": split,
        "symbols": list(symbols) if symbols else None,
        "max_per_symbol": max_per_symbol,
        "window": int(window),
        "history": HISTORY,
        "feature_schema_hash": feature_schema_hash(),
        "features": list(FEATURE_NAMES),
        "regimes": list(REGIME_NAMES),
        "session_ids": [[r["symbol"], r["session"]] for r in rows],
        "array_digests": digests,
        "reconciliation": reconciliation,
    }


def _validate_cache(blob, cache_path, manifest, split, rows, symbols,
                    max_per_symbol, window):
    if "__provenance_json" not in blob.files:
        raise ValueError(
            f"cache {cache_path} has no provenance record; it cannot "
            "establish which observations it contains. Delete it and "
            "re-extract")
    prov = json.loads(bytes(blob["__provenance_json"]).decode())
    expected = {
        "schema": PROVENANCE_SCHEMA,
        "extraction_revision": EXTRACTION_REVISION,
        "manifest_sha256": manifest_sha256(manifest),
        "split": split,
        "symbols": list(symbols) if symbols else None,
        "max_per_symbol": max_per_symbol,
        "window": int(window),
        "history": HISTORY,
        "feature_schema_hash": feature_schema_hash(),
        "session_ids": [[r["symbol"], r["session"]] for r in rows],
    }
    for key, want in expected.items():
        if prov.get(key) != want:
            raise ValueError(
                f"cache {cache_path} provenance mismatch on {key}: "
                f"cache has {prov.get(key)!r}, requested {want!r}; "
                "refusing to read a cache of unverified identity")
    for key, digest in prov.get("array_digests", {}).items():
        if key not in blob.files:
            raise ValueError(
                f"cache {cache_path} is missing array {key}")
        if array_digest(blob[key]) != digest:
            raise ValueError(
                f"cache {cache_path} array {key} digest mismatch; "
                "the cache contents were altered after extraction")
    return prov


def _unpack_cache(blob, prov):
    windows, regimes, excluded, last_state = {}, {}, {}, {}
    meta_arrays = {}
    suffixes = ("__regime", "__excluded", "__last_state",
                "__session_idx", "__segment", "__history_start_ms",
                "__target_start_ms", "__target_end_ms")
    for key in blob.files:
        if key == "__provenance_json" or key.endswith(suffixes):
            continue
        windows[key] = blob[key]
        regimes[key] = blob[f"{key}__regime"]
        excluded[key] = int(blob[f"{key}__excluded"])
        last_state[key] = blob[f"{key}__last_state"]
        meta_arrays[key] = {
            "session_idx": blob[f"{key}__session_idx"],
            "segment_ids": blob[f"{key}__segment"],
            "history_start_ms": blob[f"{key}__history_start_ms"],
            "target_start_ms": blob[f"{key}__target_start_ms"],
            "target_end_ms": blob[f"{key}__target_end_ms"],
        }
    return windows, {
        "cached": True, "regimes": regimes, "excluded": excluded,
        "last_history_state": last_state, "window_meta": meta_arrays,
        "provenance": prov,
        "reconciliation": prov.get("reconciliation"),
    }


def load_split_windows(data_root, manifest, split, symbols=None,
                       max_per_symbol=None, window=WINDOW, jobs=1,
                       cache_path=None):
    """Causal windows for a split with enforced cache identity.

    Returns (windows_by_symbol, meta). Meta carries causal regimes,
    last historical state per window (for causal persistence),
    per-window session/segment/timestamp provenance, exclusion
    counts, aggregate reconciliation, and the provenance record.
    A cache is read only when its provenance matches the manifest,
    split, caps, schema, extraction revision, session list, and
    array digests exactly.
    """
    validate_manifest(manifest)
    rows = split_sessions(manifest, split, symbols, max_per_symbol)
    if cache_path and os.path.exists(cache_path):
        with np.load(cache_path) as blob:
            prov = _validate_cache(blob, cache_path, manifest, split,
                                   rows, symbols, max_per_symbol,
                                   window)
            return _unpack_cache(blob, prov)
    args = [(data_root, r, window, split) for r in rows]
    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_one_session, args))
    else:
        results = [_one_session(a) for a in args]
    session_index = {(r["symbol"], r["session"]): i
                     for i, r in enumerate(rows)}
    per_symbol = {}
    validity = []
    recon_totals = {}
    for symbol, session, out, val in results:
        bucket = per_symbol.setdefault(symbol, {
            "targets": [], "regimes": [], "last_state": [],
            "session_idx": [], "segment": [], "history_start": [],
            "target_start": [], "target_end": [], "excluded": 0})
        n = len(out["targets"])
        bucket["targets"].append(out["targets"])
        bucket["regimes"].append(out["regimes"])
        bucket["last_state"].append(out["last_history_state"])
        bucket["session_idx"].append(np.full(
            n, session_index[(symbol, session)], dtype=np.int64))
        bucket["segment"].append(out["segment_ids"])
        bucket["history_start"].append(out["history_start_ms"])
        bucket["target_start"].append(out["target_start_ms"])
        bucket["target_end"].append(out["target_end_ms"])
        bucket["excluded"] += out["excluded"]
        validity.append({"symbol": symbol, "session": session,
                         "excluded_windows": int(out["excluded"]),
                         **val})
        rec = recon_totals.setdefault(symbol, {
            "eligible_source_sessions": 0, "source_seconds": 0,
            "invalid_sample_seconds": 0, "recovery_breaks": 0,
            "event_gap_breaks": 0, "invalid_breaks": 0,
            "sequence_breaks": 0})
        rec["eligible_source_sessions"] += 1
        rec["source_seconds"] += val["n_seconds"] \
            + val["invalid_seconds"]
        rec["invalid_sample_seconds"] += val["invalid_seconds"]
        for key in ("recovery_breaks", "event_gap_breaks",
                    "invalid_breaks", "sequence_breaks"):
            rec[key] += val[key]
        for key, value in out["reconciliation"].items():
            rec[key] = rec.get(key, 0) + value
    windows, regimes, excluded, last_state, meta_arrays = {}, {}, {}, {}, {}
    payload = {}
    for symbol in sorted(per_symbol):
        bucket = per_symbol[symbol]
        windows[symbol] = np.concatenate(bucket["targets"])
        regimes[symbol] = np.concatenate(bucket["regimes"])
        last_state[symbol] = np.concatenate(bucket["last_state"])
        excluded[symbol] = int(bucket["excluded"])
        meta_arrays[symbol] = {
            "session_idx": np.concatenate(bucket["session_idx"]),
            "segment_ids": np.concatenate(bucket["segment"]),
            "history_start_ms": np.concatenate(bucket["history_start"]),
            "target_start_ms": np.concatenate(bucket["target_start"]),
            "target_end_ms": np.concatenate(bucket["target_end"]),
        }
        payload[symbol] = windows[symbol]
        payload[f"{symbol}__regime"] = regimes[symbol]
        payload[f"{symbol}__excluded"] = np.asarray(excluded[symbol])
        payload[f"{symbol}__last_state"] = last_state[symbol]
        payload[f"{symbol}__session_idx"] = \
            meta_arrays[symbol]["session_idx"]
        payload[f"{symbol}__segment"] = meta_arrays[symbol]["segment_ids"]
        payload[f"{symbol}__history_start_ms"] = \
            meta_arrays[symbol]["history_start_ms"]
        payload[f"{symbol}__target_start_ms"] = \
            meta_arrays[symbol]["target_start_ms"]
        payload[f"{symbol}__target_end_ms"] = \
            meta_arrays[symbol]["target_end_ms"]
    prov = _provenance(manifest, split, rows, symbols, max_per_symbol,
                       window, payload, recon_totals)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)),
                    exist_ok=True)
        payload["__provenance_json"] = np.frombuffer(
            json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
        tmp = cache_path + ".tmp.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, cache_path)
    return windows, {
        "sessions": validity, "regimes": regimes, "excluded": excluded,
        "last_history_state": last_state, "window_meta": meta_arrays,
        "provenance": prov, "reconciliation": recon_totals,
    }
