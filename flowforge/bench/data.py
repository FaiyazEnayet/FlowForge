"""Depth session loading and book-state feature extraction.

Reads the toxicflow recorder layout (journal parquet segments plus
trades/quotes parquet) through a frozen split manifest, reconstructs
the aggregated book from snapshot plus depth diffs, and samples a
fixed feature vector once per second. Raw recorded data is read from a
local path supplied by the caller and is never written into this repo.
"""

from __future__ import annotations

import glob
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
# Regime vector order, shared by baselines and depth models. A regime
# vector summarizes the HISTORY seconds strictly before a target
# window, never the target itself (see docs/depth-causal-correction.md).
REGIME_NAMES = ("mean_spread_bps", "mean_abs_log_mid_return_bps",
                "mean_log_trade_count", "mean_imbalance5")
# A depth-event gap longer than this breaks sample contiguity: samples
# are not backfilled across it and no history/target pair crosses it.
MAX_EVENT_GAP_MS = 5000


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


def load_manifest(path):
    with open(path) as fh:
        manifest = json.load(fh)
    if "splits" not in manifest:
        raise ValueError("manifest has no 'splits' key")
    return manifest


def split_sessions(manifest, split, symbols=None, max_per_symbol=None):
    """Deterministic session list for a split, sorted by symbol/start."""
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


def _apply(book, levels):
    for price, qty in levels:
        price = float(price)
        qty = float(qty)
        if qty == 0.0:
            book.pop(price, None)
        else:
            book[price] = qty


def session_features(session_dir):
    """Reconstruct one session; return (features, validity).

    Compatibility wrapper around session_features_with_meta.
    """
    feats, _times, _segments, validity = session_features_with_meta(
        session_dir)
    return feats, validity


def session_features_with_meta(session_dir):
    """Reconstruct one session with sample times and segment ids.

    Returns (features, sample_times_ms, segment_ids, validity).
    Sample t summarizes the second (t-1s, t] in exchange time: trade
    aggregates cover that interval and the book state includes depth
    events with event time <= t and none after t. A recovery snapshot
    or a depth-event gap over MAX_EVENT_GAP_MS starts a new segment;
    samples are never backfilled across a break, the first return of
    a segment is zero, and causal windows never cross segments.
    """
    import pyarrow.parquet as pq

    trades = pq.read_table(os.path.join(session_dir, "trades.parquet"))
    t_time = trades.column("time").to_numpy()
    t_qty = trades.column("qty").to_numpy()
    t_signed = np.where(trades.column("is_buyer_maker").to_numpy(),
                        -t_qty, t_qty)

    bids, asks = {}, {}
    rows, times, segments = [], [], []
    crossed = locked = empty = 0
    prev_mid = None
    grid_t = None
    depth_updates = 0
    segment = 0
    last_depth_ms = None
    breaks = 0
    journal_segments = sorted(glob.glob(os.path.join(
        session_dir, "journal", "*.parquet")))
    if not journal_segments:
        raise ValueError(f"no journal segments in {session_dir}")

    def emit(sample_t):
        nonlocal prev_mid, depth_updates, crossed, locked, empty
        row, state = _sample(bids, asks, prev_mid, sample_t,
                             t_time, t_qty, t_signed, depth_updates)
        if row is not None:
            rows.append(row)
            times.append(sample_t)
            segments.append(segment)
            prev_mid = state
        elif state == "crossed":
            crossed += 1
        elif state == "locked":
            locked += 1
        elif state == "empty":
            empty += 1
        depth_updates = 0

    def break_segment():
        nonlocal segment, grid_t, prev_mid, depth_updates, breaks
        segment += 1
        breaks += 1
        grid_t = None
        prev_mid = None
        depth_updates = 0

    for seg in journal_segments:
        table = pq.read_table(seg, columns=["kind", "time_ms", "payload"])
        kinds = table.column("kind").to_pylist()
        event_times = table.column("time_ms").to_pylist()
        payloads = table.column("payload").to_pylist()
        for kind, time_ms, payload in zip(kinds, event_times, payloads):
            if kind == "snapshot":
                if grid_t is not None or rows:
                    # Recovery snapshot: pre-recovery state must never
                    # enter post-recovery samples or history.
                    break_segment()
                rec = json.loads(payload)
                bids, asks = {}, {}
                _apply(bids, rec["bids"])
                _apply(asks, rec["asks"])
            elif kind == "depth":
                if (last_depth_ms is not None and grid_t is not None
                        and time_ms - last_depth_ms > MAX_EVENT_GAP_MS):
                    break_segment()
                last_depth_ms = time_ms
                if grid_t is None:
                    rec = json.loads(payload)
                    _apply(bids, rec["bids"])
                    _apply(asks, rec["asks"])
                    depth_updates += 1
                    grid_t = time_ms
                    emit(grid_t)
                    grid_t += 1000
                    continue
                # Emit every grid second strictly before this event
                # using the book as of that second, then apply it.
                while grid_t < time_ms:
                    emit(grid_t)
                    grid_t += 1000
                rec = json.loads(payload)
                _apply(bids, rec["bids"])
                _apply(asks, rec["asks"])
                depth_updates += 1
                if grid_t == time_ms:
                    emit(grid_t)
                    grid_t += 1000
    feats = np.asarray(rows, dtype=np.float64).reshape(
        -1, N_FEATURES) if rows else np.empty((0, N_FEATURES))
    n = max(len(rows) + crossed + locked + empty, 1)
    validity = {"crossed_rate": crossed / n, "locked_rate": locked / n,
                "empty_rate": empty / n, "n_seconds": int(len(rows)),
                "segment_breaks": int(breaks)}
    return (feats, np.asarray(times, dtype=np.int64),
            np.asarray(segments, dtype=np.int64), validity)


def _sample(bids, asks, prev_mid, grid_t, t_time, t_qty, t_signed,
            depth_updates):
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
    lo = np.searchsorted(t_time, grid_t - 1000, side="right")
    hi = np.searchsorted(t_time, grid_t, side="right")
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


def make_causal_windows(features, sample_times=None, segment_ids=None,
                        window=WINDOW, history=HISTORY):
    """Target windows paired with causal history regime vectors.

    Targets keep the original non-overlapping alignment within each
    run of consecutive samples (alignment restarts after a break).
    A target is kept only when the `history` seconds immediately
    before it and the target itself lie inside one run, so history
    never crosses a session boundary, a recovery snapshot, an event
    gap, or an invalid sample. The first window of each run has no
    history and is excluded.

    Returns (targets, regimes, excluded) where excluded counts the
    aligned target windows dropped for lack of clean history.
    """
    feats = np.asarray(features, dtype=np.float64)
    n = len(feats)
    if sample_times is None:
        sample_times = np.arange(n, dtype=np.int64) * 1000
    if segment_ids is None:
        segment_ids = np.zeros(n, dtype=np.int64)
    sample_times = np.asarray(sample_times)
    segment_ids = np.asarray(segment_ids)
    # Runs of consecutive one-second samples inside one segment.
    # Alignment restarts at each run, so a recovery break costs the
    # first window of the new run, not every later window.
    run_starts = [0] if n else []
    for i in range(1, n):
        if sample_times[i] - sample_times[i - 1] != 1000 \
                or segment_ids[i] != segment_ids[i - 1]:
            run_starts.append(i)
    run_starts.append(n)
    targets, histories = [], []
    aligned_total = 0
    for run_lo, run_hi in zip(run_starts[:-1], run_starts[1:]):
        run_len = run_hi - run_lo
        aligned_total += run_len // window
        start = run_lo + history
        while start + window <= run_hi:
            histories.append(feats[start - history:start])
            targets.append(feats[start:start + window])
            start += window
    excluded = aligned_total - len(targets)
    if not targets:
        return (np.empty((0, window, feats.shape[1])),
                np.empty((0, len(REGIME_NAMES))), excluded)
    return (np.stack(targets), regime_summary(np.stack(histories)),
            excluded)


def _one_session(args):
    data_root, row, window = args
    session_dir = os.path.join(data_root, row["symbol"], row["session"])
    feats, times, segments, validity = session_features_with_meta(
        session_dir)
    windows, regimes, excluded = make_causal_windows(
        feats, times, segments, window=window)
    return (row["symbol"], row["session"], windows, regimes,
            excluded, validity)


def load_split_windows(data_root, manifest, split, symbols=None,
                       max_per_symbol=None, window=WINDOW, jobs=1,
                       cache_path=None):
    """Causal windows for a split: dict symbol -> (n, window, features).

    The meta dict carries per-symbol causal regime vectors under
    "regimes" (history strictly before each target), per-symbol
    excluded-window counts under "excluded", and session validity.
    The optional npz cache lives outside the repo and stores windows
    under each symbol plus "<symbol>__regime" and
    "<symbol>__excluded"; a cache without regime arrays is rejected
    so stale pre-correction caches cannot be read silently. The
    cache key is the caller's responsibility and must match split
    and caps.
    """
    if cache_path and os.path.exists(cache_path):
        blob = np.load(cache_path)
        windows, regimes, excluded = {}, {}, {}
        for key in blob.files:
            if key.endswith("__regime") or key.endswith("__excluded"):
                continue
            if f"{key}__regime" not in blob.files:
                raise ValueError(
                    f"cache {cache_path} has no causal regime array "
                    f"for {key}; delete it and re-extract")
            windows[key] = blob[key]
            regimes[key] = blob[f"{key}__regime"]
            excluded[key] = int(blob[f"{key}__excluded"]) \
                if f"{key}__excluded" in blob.files else 0
        return windows, {"cached": True, "regimes": regimes,
                         "excluded": excluded}
    rows = split_sessions(manifest, split, symbols, max_per_symbol)
    args = [(data_root, r, window) for r in rows]
    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_one_session, args))
    else:
        results = [_one_session(a) for a in args]
    by_symbol, regimes_by_symbol, excluded_by_symbol = {}, {}, {}
    validity = []
    for symbol, session, windows, regimes, excluded, val in results:
        by_symbol.setdefault(symbol, []).append(windows)
        regimes_by_symbol.setdefault(symbol, []).append(regimes)
        excluded_by_symbol[symbol] = \
            excluded_by_symbol.get(symbol, 0) + excluded
        validity.append({"symbol": symbol, "session": session,
                         "excluded_windows": int(excluded), **val})
    out = {s: np.concatenate(ws) for s, ws in sorted(by_symbol.items())}
    regimes_out = {s: np.concatenate(rs)
                   for s, rs in sorted(regimes_by_symbol.items())}
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)),
                    exist_ok=True)
        payload = dict(out)
        for symbol in out:
            payload[f"{symbol}__regime"] = regimes_out[symbol]
            payload[f"{symbol}__excluded"] = np.asarray(
                excluded_by_symbol[symbol])
        np.savez_compressed(cache_path, **payload)
    return out, {"sessions": validity, "regimes": regimes_out,
                 "excluded": excluded_by_symbol}
