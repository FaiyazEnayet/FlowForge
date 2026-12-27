"""Temporal quality audit and effective-coverage accounting (P01).

The published dataset was built from a narrow recording span, so the
first question for any larger collection is not how many windows it
yields but how much genuinely independent market time it covers.
Overlapping windows carved from one recording reuse the same seconds;
counting them as fresh data overstates coverage. This module keeps
the two apart:

- ``audit_session_frames`` / ``audit_sessions`` validate each separate
  recording on its own terms: timestamp monotonicity, quote crossing,
  source-time alignment between trades, quotes and recorder metadata,
  missingness on the one-second grid, trade and quote consistency,
  and one fixed exchange symbol across the collection. Actual market
  dates and the gaps between sessions are recorded as observed;
  session independence is never invented by relabeling chunks.
- ``effective_coverage`` states coverage in unique seconds,
  independent sessions and days, traded volume, and a regime
  histogram, next to the window count and the overlap factor that
  relates the two.
- ``nested_train_plan`` fixes preregistered nested train subsets
  (small inside medium inside large) with validation and test days
  held constant, chronological, and day-disjoint from every train
  arm and from any excluded holdout days.
- ``paired_block_ci`` compares generated sets against the same real
  windows with a paired moving-block bootstrap, so an improvement
  claim always carries an interval that respects window overlap.

Hard violations (crossed quotes, non-monotonic time, mixed symbols,
metadata counts that disagree with the files, overlapping sessions)
are collected in the report and raised by ``assert_quality``.
Quantities that are expected to be nonzero in real recordings, such
as trades printing outside the last recorded touch between quote
snapshots, are reported as measurements, not failures.

Fixture numbers produced with this module in tests are not comparable
to published real-data numbers. Raw recordings stay local; audit
reports carry identifiers, counts, and hashes only.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from .data import FEATURE_NAMES, LOOKBACK, WINDOW, _bars_from_chunk, _load_chunk, _segments

QUALITY_SCHEMA = "flowforge-quality-report/1"

QUOTE_COLUMNS = ("time", "bid_px", "bid_sz", "ask_px", "ask_sz")
TRADE_COLUMNS = ("time", "price", "qty", "is_buyer_maker")

# Sanity bounds for source-time alignment. Recorder metadata stamps
# the session bounds when recording starts and stops, so they sit
# within about a second of the first and last market events; a
# disagreement beyond these bounds means the files and the metadata
# do not describe the same recording.
META_TIME_TOLERANCE_MS = 5_000
TRADE_EXCURSION_TOLERANCE_MS = 60_000
MAX_MISSING_FRACTION = 0.5


def _utc_day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%d")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit_session_frames(session_id: str, quotes: pd.DataFrame,
                         trades: pd.DataFrame, meta: dict | None = None,
                         expected_symbol: str | None = None) -> dict:
    """Audit one recording's quote and trade frames.

    Returns a JSON-ready dict of measurements plus a ``violations``
    list of hard failures (empty when the session is clean). The
    session's UTC day is derived from its first quote timestamp, so
    a recording cannot be relabeled onto another day.
    """
    violations: list[str] = []

    def fail(msg: str) -> None:
        violations.append(f"{session_id}: {msg}")

    for name, frame, cols in (("quotes", quotes, QUOTE_COLUMNS),
                              ("trades", trades, TRADE_COLUMNS)):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            fail(f"{name} missing columns {missing}")
        if len(frame) == 0:
            fail(f"{name} is empty")
    if violations:
        return {"session_id": session_id, "violations": violations}

    q = quotes.reset_index(drop=True)
    t = trades.reset_index(drop=True)
    q_time = q["time"].to_numpy(dtype=np.int64)
    t_time = t["time"].to_numpy(dtype=np.int64)

    for name, times in (("quotes", q_time), ("trades", t_time)):
        decreases = int(np.sum(np.diff(times) < 0))
        if decreases:
            fail(f"{name} timestamps decrease {decreases} times "
                 f"(not monotonic)")

    numeric_q = q[list(QUOTE_COLUMNS[1:])].to_numpy(dtype=np.float64)
    numeric_t = t[["price", "qty"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_q).all():
        fail("quotes contain non-finite values")
    if not np.isfinite(numeric_t).all():
        fail("trades contain non-finite values")

    bid_px = q["bid_px"].to_numpy(dtype=np.float64)
    ask_px = q["ask_px"].to_numpy(dtype=np.float64)
    bid_sz = q["bid_sz"].to_numpy(dtype=np.float64)
    ask_sz = q["ask_sz"].to_numpy(dtype=np.float64)
    crossed = int(np.sum(bid_px > ask_px))
    locked = int(np.sum(bid_px == ask_px))
    if crossed:
        fail(f"{crossed} crossed quotes (bid above ask)")
    if np.any(bid_px <= 0) or np.any(ask_px <= 0):
        fail("non-positive quote prices present")
    if np.any(bid_sz <= 0) or np.any(ask_sz <= 0):
        fail("non-positive quote sizes present")
    price = t["price"].to_numpy(dtype=np.float64)
    qty = t["qty"].to_numpy(dtype=np.float64)
    if np.any(price <= 0):
        fail("non-positive trade prices present")
    if np.any(qty <= 0):
        fail("non-positive trade quantities present")

    symbol = str(meta.get("symbol", "unknown")) if meta else "unknown"
    if expected_symbol is not None and symbol != expected_symbol:
        fail(f"symbol {symbol!r} does not match the fixed exchange "
             f"symbol {expected_symbol!r}")
    if meta:
        if "n_quotes" in meta and int(meta["n_quotes"]) != len(q):
            fail(f"meta n_quotes {meta['n_quotes']} != "
                 f"{len(q)} quote rows")
        if "n_trades" in meta and int(meta["n_trades"]) != len(t):
            fail(f"meta n_trades {meta['n_trades']} != "
                 f"{len(t)} trade rows")
        first_ms = int(min(q_time.min(), t_time.min()))
        last_ms = int(max(q_time.max(), t_time.max()))
        for key, ref in (("t0_ms", first_ms), ("t1_ms", last_ms)):
            if key in meta and abs(int(meta[key]) - ref) > \
                    META_TIME_TOLERANCE_MS:
                fail(f"meta {key} {meta[key]} disagrees with the "
                     f"recorded events by "
                     f"{abs(int(meta[key]) - ref)} ms")

    # Missingness on the one-second grid the bars are built on.
    quote_secs = np.unique(q_time // 1000)
    span_seconds = int(quote_secs.max() - quote_secs.min()) + 1
    missing_seconds = span_seconds - int(len(quote_secs))
    missing_fraction = missing_seconds / span_seconds
    if missing_fraction > MAX_MISSING_FRACTION:
        fail(f"missingness {missing_fraction:.2f} of session seconds "
             f"have no quote")

    # Source-time alignment: trades should print inside the quote
    # span, apart from a handful of events at the recording edges.
    outside_span = (t_time < q_time.min()) | (t_time > q_time.max())
    n_outside_span = int(np.sum(outside_span))
    excursion_ms = 0
    if n_outside_span:
        excursion_ms = int(max(q_time.min() - t_time.min(),
                               t_time.max() - q_time.max(), 0))
        if excursion_ms > TRADE_EXCURSION_TOLERANCE_MS:
            fail(f"trades extend {excursion_ms} ms beyond the quote "
                 f"span (source clocks disagree)")

    # Trade and quote consistency: how far trade prints sit from the
    # last recorded touch. Quotes are snapshots, so prints between
    # snapshots legitimately fall outside the previous touch when
    # the book moves; the rate and distance are reported, and only
    # the alignment bounds above are hard failures.
    idx = np.searchsorted(q_time, t_time, side="right") - 1
    has_prior = idx >= 0
    outside_touch_rate = None
    median_outside_bps = None
    if np.any(has_prior):
        prior_bid = bid_px[idx[has_prior]]
        prior_ask = ask_px[idx[has_prior]]
        prints = price[has_prior]
        outside = (prints < prior_bid) | (prints > prior_ask)
        outside_touch_rate = float(np.mean(outside))
        if np.any(outside):
            mid = (prior_bid[outside] + prior_ask[outside]) / 2.0
            dist = np.where(prints[outside] < prior_bid[outside],
                            prior_bid[outside] - prints[outside],
                            prints[outside] - prior_ask[outside])
            median_outside_bps = float(np.median(dist / mid * 1e4))

    bars = _bars_from_chunk(q, t)
    if len(bars):
        realized_vol = float(np.std(bars["log_ret"].to_numpy()))
        mean_spread_bps = float(np.mean(bars["spread_bps"].to_numpy()))
    else:
        realized_vol = 0.0
        mean_spread_bps = 0.0
        fail("no usable one-second bars")

    return {
        "session_id": session_id,
        "symbol": symbol,
        "utc_day": _utc_day(int(q_time.min())),
        "t_min_ms": int(q_time.min()),
        "t_max_ms": int(q_time.max()),
        "span_seconds": span_seconds,
        "unique_quote_seconds": int(len(quote_secs)),
        "missing_seconds": int(missing_seconds),
        "missing_fraction": float(missing_fraction),
        "usable_bar_seconds": int(len(bars)),
        "segments": int(len(_segments(bars))) if len(bars) else 0,
        "n_quotes": int(len(q)),
        "n_trades": int(len(t)),
        "trades_per_second": float(len(t) / span_seconds),
        "volume": float(np.sum(qty)),
        "crossed_quotes": crossed,
        "locked_quotes": locked,
        "duplicate_quote_timestamps": int(len(q_time)
                                          - len(np.unique(q_time))),
        "trades_outside_quote_span": n_outside_span,
        "trade_excursion_ms": excursion_ms,
        "outside_touch_rate": outside_touch_rate,
        "median_outside_touch_bps": median_outside_bps,
        "realized_vol_1s": realized_vol,
        "mean_spread_bps": mean_spread_bps,
        "violations": violations,
    }


def audit_session_dir(path: str,
                      expected_symbol: str | None = None) -> dict:
    """Audit one recording folder and attach per-file hashes."""
    session_id = os.path.basename(os.path.normpath(path))
    quotes, trades = _load_chunk(path)
    meta = None
    meta_path = os.path.join(path, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
    entry = audit_session_frames(session_id, quotes, trades, meta=meta,
                                 expected_symbol=expected_symbol)
    entry["file_sha256"] = {
        name: _sha256_file(os.path.join(path, name))
        for name in ("quotes.parquet", "trades.parquet", "meta.json")
        if os.path.isfile(os.path.join(path, name))
    }
    return entry


def _tercile_histogram(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    edges = [float(np.quantile(arr, 1 / 3)),
             float(np.quantile(arr, 2 / 3))]
    counts = [int(np.sum(arr <= edges[0])),
              int(np.sum((arr > edges[0]) & (arr <= edges[1]))),
              int(np.sum(arr > edges[1]))]
    return {"tercile_edges": edges, "counts_low_mid_high": counts}


def coverage_of(sessions: list[dict]) -> dict:
    """Effective coverage of a set of audited sessions.

    Unique seconds are the union of recorded quote seconds; sessions
    are required non-overlapping by ``audit_sessions``, so the union
    is the sum. The regime histogram bins sessions by realized
    volatility and activity terciles of the audited set itself.
    """
    if not sessions:
        raise ValueError("coverage needs at least one session")
    days = sorted({s["utc_day"] for s in sessions})
    activity = [s["trades_per_second"] for s in sessions]
    return {
        "independent_sessions": len(sessions),
        "distinct_days": len(days),
        "first_day": days[0],
        "last_day": days[-1],
        "unique_seconds": int(sum(s["unique_quote_seconds"]
                                  for s in sessions)),
        "independent_hours": float(
            sum(s["unique_quote_seconds"] for s in sessions) / 3600.0),
        "usable_bar_seconds": int(sum(s["usable_bar_seconds"]
                                      for s in sessions)),
        "missing_seconds": int(sum(s["missing_seconds"]
                                   for s in sessions)),
        "total_trades": int(sum(s["n_trades"] for s in sessions)),
        "total_quotes": int(sum(s["n_quotes"] for s in sessions)),
        "total_volume": float(sum(s["volume"] for s in sessions)),
        "activity_trades_per_second": {
            "min": float(min(activity)), "max": float(max(activity)),
            "ratio_max_min": float(max(activity) / min(activity))
            if min(activity) > 0 else None,
        },
        "regime_histogram": {
            "realized_vol_1s": _tercile_histogram(
                [s["realized_vol_1s"] for s in sessions]),
            "activity": _tercile_histogram(activity),
            "mean_spread_bps": _tercile_histogram(
                [s["mean_spread_bps"] for s in sessions]),
        },
    }


def audit_sessions(session_dirs: list[str],
                   expected_symbol: str | None = None) -> dict:
    """Audit a collection of recording folders as one dataset input.

    Sessions are sorted chronologically. Overlapping sessions, mixed
    symbols, and duplicate folders are hard violations: overlapping
    recordings are not independent sessions, and a collection that
    mixes instruments has changed its domain, which must be
    documented rather than pooled away.
    """
    if not session_dirs:
        raise ValueError("no session directories supplied")
    basenames = [os.path.basename(os.path.normpath(d))
                 for d in session_dirs]
    sessions = [audit_session_dir(d, expected_symbol=expected_symbol)
                for d in session_dirs]
    sessions.sort(key=lambda s: s.get("t_min_ms", 0))
    violations: list[str] = []
    if len(set(basenames)) != len(basenames):
        violations.append("duplicate session folder in the collection")
    symbols = sorted({s["symbol"] for s in sessions})
    if len(symbols) != 1:
        violations.append(
            f"sessions mix symbols {symbols}; the instrument mix "
            f"changed and must be documented, not pooled")
    for a, b in zip(sessions, sessions[1:]):
        if b["t_min_ms"] < a["t_max_ms"]:
            violations.append(
                f"sessions {a['session_id']} and {b['session_id']} "
                f"overlap in time; overlapping recordings are not "
                f"independent sessions")
    for s in sessions:
        violations.extend(s["violations"])
    days = [s["utc_day"] for s in sessions]
    gaps = [(date.fromisoformat(b) - date.fromisoformat(a)).days
            for a, b in zip(days, days[1:])]
    report = {
        "schema": QUALITY_SCHEMA,
        "symbol": symbols[0] if len(symbols) == 1 else symbols,
        "sessions": sessions,
        "session_days": days,
        "day_gaps_between_sessions": gaps,
        "coverage": coverage_of(sessions),
        "chronological_leakage": {
            "overlapping_session_pairs": int(sum(
                1 for a, b in zip(sessions, sessions[1:])
                if b["t_min_ms"] < a["t_max_ms"])),
            "distinct_days": len(set(days)),
            "sessions": len(sessions),
        },
        "violations": violations,
        "note": ("Sessions are separate recordings; actual market "
                 "dates and gaps are recorded as observed. Raw "
                 "recordings stay local; this report carries "
                 "identifiers, counts, and hashes only."),
    }
    report["report_sha256"] = report_sha256(report)
    return report


def inventory_and_audit(root: str, include_days: list[str] | None = None,
                        expected_symbol: str | None = None) -> dict:
    """Audit the recording folders under ``root``.

    Folders missing their files are failed recordings: listed under
    ``failed_folders_excluded`` and never counted. When
    ``include_days`` is given, only sessions whose derived UTC day
    is listed are audited; the remaining valid sessions are named
    under ``sessions_not_audited`` so a holdout can stay untouched
    while its existence is still on the record.
    """
    failed: list[str] = []
    chosen: list[str] = []
    not_audited: list[str] = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        needed = ("trades.parquet", "quotes.parquet", "meta.json")
        if not all(os.path.isfile(os.path.join(path, f))
                   for f in needed):
            failed.append(name)
            continue
        if include_days is not None:
            with open(os.path.join(path, "meta.json")) as fh:
                day = _utc_day(int(json.load(fh)["t0_ms"]))
            if day not in include_days:
                not_audited.append(name)
                continue
        chosen.append(path)
    report = audit_sessions(chosen, expected_symbol=expected_symbol)
    report["failed_folders_excluded"] = failed
    report["sessions_not_audited"] = not_audited
    report["report_sha256"] = report_sha256(report)
    return report


def report_sha256(report: dict) -> str:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def assert_quality(report: dict) -> None:
    """Raise on any hard violation recorded in an audit report."""
    if report.get("violations"):
        raise ValueError(
            "temporal quality audit failed: "
            + "; ".join(report["violations"]))


def nested_train_plan(sessions: list[dict], sizes: dict[str, int],
                      n_val: int, n_test: int,
                      excluded_days: list[str] | tuple = ()) -> dict:
    """Preregistered nested train subsets with constant val/test.

    ``sessions`` is the chronological pool of audited session entries
    the experiment may use. The last ``n_val + n_test`` sessions are
    the constant validation and test partitions; the train arms are
    nested prefixes of the remaining sessions, so every smaller arm
    is a strict subset of the next and the largest arm uses every
    train session. No UTC day appears in two partitions, train days
    precede validation days, which precede test days, and no
    partition touches ``excluded_days`` (for example a frozen OOD
    holdout). Any breach raises instead of quietly weakening the
    plan.
    """
    ordered = sorted(sessions, key=lambda s: s["t_min_ms"])
    pool_days = [s["utc_day"] for s in ordered]
    if len(set(pool_days)) != len(pool_days):
        raise ValueError(
            "the pool must hold one session per UTC day; two "
            "sessions sharing a day could straddle a partition "
            "boundary and put that day on both sides")
    names = sorted(sizes, key=lambda n: sizes[n])
    if len(names) < 2:
        raise ValueError("nested plan needs at least two train sizes")
    counts = [sizes[n] for n in names]
    if counts != sorted(set(counts)):
        raise ValueError("train sizes must be strictly increasing")
    n_train_pool = len(ordered) - n_val - n_test
    if n_train_pool < counts[-1]:
        raise ValueError(
            f"pool of {len(ordered)} sessions leaves {n_train_pool} "
            f"train sessions, fewer than the largest arm {counts[-1]}")
    if counts[-1] != n_train_pool:
        raise ValueError(
            "the largest train arm must use every train-pool session; "
            "unused sessions would make the plan ambiguous")
    if n_val < 1 or n_test < 1:
        raise ValueError("validation and test need at least one "
                         "session each")
    train_pool = ordered[:n_train_pool]
    val = ordered[n_train_pool:n_train_pool + n_val]
    test = ordered[n_train_pool + n_val:]
    partitions = {name: train_pool[:sizes[name]] for name in names}
    partitions["val"] = val
    partitions["test"] = test
    excluded = set(excluded_days)
    day_sets = {name: {s["utc_day"] for s in part}
                for name, part in partitions.items()}
    for name, days in day_sets.items():
        clash = days & excluded
        if clash:
            raise ValueError(
                f"partition {name} touches excluded holdout days "
                f"{sorted(clash)}")
    # Day disjointness is checked between the largest train arm and
    # val/test; smaller arms are subsets of it by construction.
    for other in ("val", "test"):
        shared = day_sets[names[-1]] & day_sets[other]
        if shared:
            raise ValueError(
                f"UTC days {sorted(shared)} appear in both train and "
                f"{other}")
    if day_sets["val"] & day_sets["test"]:
        raise ValueError("a UTC day appears in both val and test")
    if not (max(day_sets[names[-1]]) < min(day_sets["val"])
            < max(day_sets["val"]) < min(day_sets["test"])):
        raise ValueError("partitions are not chronological "
                         "(train, then val, then test)")
    for smaller, larger in zip(names, names[1:]):
        small_ids = {s["session_id"] for s in partitions[smaller]}
        large_ids = {s["session_id"] for s in partitions[larger]}
        if not small_ids < large_ids:
            raise ValueError(f"train arm {smaller} is not nested "
                             f"inside {larger}")
    return {
        "arms": {name: [s["session_id"] for s in partitions[name]]
                 for name in names},
        "arm_days": {name: sorted(day_sets[name]) for name in names},
        "val": [s["session_id"] for s in val],
        "val_days": sorted(day_sets["val"]),
        "test": [s["session_id"] for s in test],
        "test_days": sorted(day_sets["test"]),
        "excluded_days": sorted(excluded),
        "no_day_crosses_partitions": True,
    }


def effective_coverage(sessions: list[dict], n_windows: int,
                       window: int = WINDOW) -> dict:
    """Coverage of one train arm next to its window count.

    ``overlap_factor`` is the window-seconds claimed divided by the
    unique recorded seconds behind them: at stride 10 with 60-second
    windows it approaches 6, which is the reuse a denser stride
    inflates without adding a single new second of market time.
    """
    cov = coverage_of(sessions)
    claimed = int(n_windows) * int(window)
    cov.update({
        "n_windows": int(n_windows),
        "window_seconds_claimed": claimed,
        "overlap_factor": float(claimed / cov["unique_seconds"]),
        "approx_independent_windows": float(
            cov["unique_seconds"] / window),
    })
    return cov


def windows_at_stride(chunk_dirs: list[str], stride: int,
                      feature_mean: np.ndarray,
                      feature_std: np.ndarray,
                      regime_mean: np.ndarray,
                      regime_std: np.ndarray) -> dict:
    """Windows from recording folders at an arbitrary stride.

    Mirrors ``build_dataset`` window and regime construction exactly
    (same bars, segments, lookback, and standardization supplied by
    the caller), varying only the stride. This builds the overlap
    control arm: the same sessions sampled more densely, matching a
    larger arm's window count without adding independent seconds.
    """
    if stride < 1:
        raise ValueError("stride must be at least 1 second")
    xs, regimes, session_ids, segment_ids = [], [], [], []
    segment_counter = 0
    for ci, chunk_dir in enumerate(chunk_dirs):
        quotes, trades = _load_chunk(chunk_dir)
        bars = _bars_from_chunk(quotes, trades)
        for seg in _segments(bars):
            if len(seg) < LOOKBACK + WINDOW:
                continue
            segment_counter += 1
            arr = seg[FEATURE_NAMES].to_numpy(dtype=np.float64)
            mid = seg["mid"].to_numpy(dtype=np.float64)
            spread = seg["spread_bps"].to_numpy(dtype=np.float64)
            for start in range(LOOKBACK, len(seg) - WINDOW + 1, stride):
                lb_ret = np.diff(np.log(mid[start - LOOKBACK:start]))
                vol = float(np.std(lb_ret)) if len(lb_ret) else 0.0
                sp = float(np.mean(spread[start - LOOKBACK:start]))
                xs.append(arr[start:start + WINDOW])
                regimes.append([vol, sp])
                session_ids.append(ci)
                segment_ids.append(segment_counter)
    if not xs:
        raise ValueError("no windows built at this stride")
    x = (np.stack(xs) - feature_mean) / feature_std
    regime = (np.asarray(regimes, dtype=np.float64)
              - regime_mean) / regime_std
    return {
        "x": x.astype(np.float32),
        "regime": regime.astype(np.float32),
        "session_ids": np.asarray(session_ids, dtype=np.int64),
        "segment_ids": np.asarray(segment_ids, dtype=np.int64),
        "stride": int(stride),
    }


def mean_w1(real: np.ndarray, gen: np.ndarray) -> float:
    """Mean per-feature 1-Wasserstein distance, pooled over windows.

    Real and generated sets hold the same number of windows in every
    comparison here, so the exact distance is the mean absolute gap
    between sorted samples, feature by feature.
    """
    real = np.asarray(real, dtype=np.float64)
    gen = np.asarray(gen, dtype=np.float64)
    if real.shape != gen.shape or real.ndim != 3:
        raise ValueError("real and gen must be matching "
                         "(n, window, features) arrays")
    dists = []
    for c in range(real.shape[2]):
        a = np.sort(real[:, :, c].ravel())
        b = np.sort(gen[:, :, c].ravel())
        dists.append(float(np.mean(np.abs(a - b))))
    return float(np.mean(dists))


def _block_indices(n: int, block_len: int,
                   rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, size=int(np.ceil(n / block_len)))
    idx = (starts[:, None] + np.arange(block_len)[None, :]) % n
    return idx.ravel()[:n]


def paired_block_ci(real: np.ndarray,
                    gens_by_key: dict[str, list[np.ndarray]],
                    pairs: list[tuple[str, str]],
                    block_len: int = 10, n_boot: int = 200,
                    seed: int = 0) -> dict:
    """Paired moving-block bootstrap intervals for W1 differences.

    ``gens_by_key`` maps a comparison key to its generated sets, one
    per paired seed, each row-aligned with ``real`` through the
    conditioning regimes. Every bootstrap draw resamples the same
    blocks of real windows for every key, so differences are paired
    on identical evaluation windows; draws pool across seeds. A
    negative ``a_minus_b`` difference means ``a`` sits closer to the
    real windows than ``b``.
    """
    real = np.asarray(real)
    n = len(real)
    n_seeds = {len(v) for v in gens_by_key.values()}
    if len(n_seeds) != 1:
        raise ValueError("every key needs the same number of paired "
                         "seed generated sets")
    for key, gens in gens_by_key.items():
        for gen in gens:
            if np.asarray(gen).shape != real.shape:
                raise ValueError(f"generated set {key} does not match "
                                 f"the real window shape")
    point = {key: float(np.mean([mean_w1(real, g) for g in gens]))
             for key, gens in gens_by_key.items()}
    rng = np.random.default_rng(seed)
    boot_diffs: dict[str, list[float]] = {
        f"{a}_minus_{b}": [] for a, b in pairs}
    for s in range(n_seeds.pop()):
        for _ in range(n_boot):
            idx = _block_indices(n, block_len, rng)
            scores = {key: mean_w1(real[idx], gens[s][idx])
                      for key, gens in gens_by_key.items()}
            for a, b in pairs:
                boot_diffs[f"{a}_minus_{b}"].append(scores[a]
                                                    - scores[b])
    diffs = {}
    for a, b in pairs:
        vals = np.asarray(boot_diffs[f"{a}_minus_{b}"])
        diffs[f"{a}_minus_{b}"] = {
            "point": float(point[a] - point[b]),
            "ci95": [float(np.quantile(vals, 0.025)),
                     float(np.quantile(vals, 0.975))],
            "block_len": int(block_len),
            "n_boot_pooled": int(len(vals)),
        }
    return {"point_mean_w1": point, "diffs": diffs}


def quality_section_markdown(report: dict) -> str:
    """Dataset-card section summarizing an audit report."""
    cov = report["coverage"]
    act = cov["activity_trades_per_second"]
    lines = [
        "## Temporal quality and effective coverage",
        "",
        f"- Independent sessions: {cov['independent_sessions']} on "
        f"{cov['distinct_days']} distinct UTC days "
        f"({cov['first_day']} to {cov['last_day']})",
        f"- Unique recorded seconds: {cov['unique_seconds']} "
        f"({cov['independent_hours']:.2f} independent hours); "
        f"usable bar seconds: {cov['usable_bar_seconds']}; "
        f"missing seconds: {cov['missing_seconds']}",
        f"- Trades: {cov['total_trades']}; quotes: "
        f"{cov['total_quotes']}; traded volume: "
        f"{cov['total_volume']:.2f}",
        f"- Activity range: {act['min']:.2f} to {act['max']:.2f} "
        f"trades per second across sessions",
        f"- Quality violations: {len(report['violations'])}",
        f"- Quality report SHA-256: {report.get('report_sha256')}",
        "",
        "Sessions are separate recordings on the dates above; gaps "
        "between session days are recorded in the quality report "
        "rather than smoothed over, and no session is a chunk "
        "relabeled as independent.",
    ]
    return "\n".join(lines)
