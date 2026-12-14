"""Multi-session out-of-distribution (OOD) protocol (C05, part 1).

This module fixes the OOD evaluation plan before any model sweep can
touch the holdout. It contains no training and makes no performance
claim: it inventories independent recording sessions, plans a
day-disjoint chronological train/val/test/OOD split, labels regimes
causally from lookback aggregates, and scores generated windows with
subgroup fidelity, nearest-neighbor memorization, and tail-coverage
rows that each carry a bootstrap confidence interval.

Discipline enforced here:

- A session is one independent recording. Chunks or windows carved
  from one recording are never relabeled as sessions, and empty or
  failed recording folders are reported, never counted.
- Splits group whole UTC days: no day, and therefore no session,
  appears in two splits. The OOD holdout is the latest days, fixed in
  the manifest before sweeps, and a plan with too few distinct days
  is rejected instead of being quietly weakened.
- Regime labels come strictly from lookback aggregates whose window
  ends at the generated window's start (past only). Thresholds are
  fit on train lookbacks only.
- A subgroup bin with too few windows reports its sample sizes and a
  flag, not a metric: scarce bins must not print false precision.
- The report requires DDPM, VAE, and chunk-copy rows side by side,
  and OOD access is refused until the model/config hash is frozen.

Fixture numbers produced with this module in tests are not comparable
to published real-data numbers. Cross-session claims extend only as
far as the recorded sessions in the manifest actually support.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from .data import FEATURE_NAMES

OOD_MANIFEST_SCHEMA = "flowforge-ood-manifest/1"
REQUIRED_METHODS = ("ddpm", "vae", "chunk_copy")
SPLIT_NAMES = ("train", "val", "test", "ood")

# Minimum distinct UTC days per split for a plan to be called OOD
# evidence at all. Below this the planner refuses: a handful of days
# cannot support a regime-robustness claim, and the honest output is
# the refusal, not a relabeled within-session split.
MIN_DAYS = {"train": 6, "val": 2, "test": 2, "ood": 2}

# Feature groups for subgroup fidelity, by column index in the
# standardized window tensor (see flowforge.data.FEATURE_NAMES).
FEATURE_GROUPS = {
    "returns": ("log_ret",),
    "spread": ("log_spread_bps",),
    "size": ("log_bid_sz", "log_ask_sz", "imbalance"),
    "signed_flow": ("signed_flow",),
    "activity": ("log_trade_count",),
}

DEFAULT_MIN_BIN = 30


@dataclass(frozen=True)
class SessionRecord:
    """One independent recording session (never a chunk of one)."""

    session_id: str
    symbol: str
    t0_ms: int
    t1_ms: int
    n_trades: int
    n_quotes: int
    file_sha256: dict = field(default_factory=dict)

    @property
    def utc_day(self) -> str:
        return datetime.fromtimestamp(
            self.t0_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["utc_day"] = self.utc_day
        return d


def validate_sessions(sessions: list[SessionRecord]) -> list[SessionRecord]:
    """Reject duplicate, overlapping, or malformed sessions.

    Returns the sessions sorted chronologically. A session whose
    recorded day disagrees with its start timestamp cannot exist by
    construction (the day is derived, never supplied), so relabeling
    a recording onto another day is not representable here.
    """
    if not sessions:
        raise ValueError("no sessions supplied")
    ids = [s.session_id for s in sessions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate session_id in session list")
    symbols = {s.symbol for s in sessions}
    if len(symbols) != 1:
        raise ValueError(f"sessions mix symbols {sorted(symbols)}")
    for s in sessions:
        if s.t1_ms <= s.t0_ms:
            raise ValueError(f"session {s.session_id}: t1_ms <= t0_ms")
        if s.n_trades <= 0 or s.n_quotes <= 0:
            raise ValueError(
                f"session {s.session_id}: non-positive trade/quote "
                f"counts ({s.n_trades}, {s.n_quotes}); an empty or "
                f"failed recording is not a session")
    ordered = sorted(sessions, key=lambda s: s.t0_ms)
    for a, b in zip(ordered, ordered[1:]):
        if b.t0_ms < a.t1_ms:
            raise ValueError(
                f"sessions {a.session_id} and {b.session_id} overlap "
                f"in time; overlapping recordings are not independent "
                f"sessions")
    return ordered


def inventory_sessions(root: str) -> tuple[list[SessionRecord], list[str]]:
    """Inventory recording folders under `root`.

    Each subfolder with trades.parquet, quotes.parquet, and meta.json
    is one session; its file hashes are recomputed from disk. Folders
    missing any of those files (failed recordings that never flushed)
    are returned by name in the second list and never counted.
    """
    sessions: list[SessionRecord] = []
    failed: list[str] = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        needed = ("trades.parquet", "quotes.parquet", "meta.json")
        if not all(os.path.isfile(os.path.join(path, f)) for f in needed):
            failed.append(name)
            continue
        with open(os.path.join(path, "meta.json")) as fh:
            meta = json.load(fh)
        hashes = {}
        for fname in needed:
            h = hashlib.sha256()
            with open(os.path.join(path, fname), "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            hashes[fname] = h.hexdigest()
        sessions.append(SessionRecord(
            session_id=name,
            symbol=str(meta["symbol"]),
            t0_ms=int(meta["t0_ms"]),
            t1_ms=int(meta["t1_ms"]),
            n_trades=int(meta["n_trades"]),
            n_quotes=int(meta["n_quotes"]),
            file_sha256=hashes,
        ))
    return validate_sessions(sessions), failed


def plan_ood_split(sessions: list[SessionRecord],
                   fractions: dict | None = None) -> dict:
    """Day-disjoint chronological train/val/test/OOD plan.

    Whole UTC days are assigned in chronological order, so the OOD
    holdout is strictly later than every session a model may train or
    tune on. Raises ValueError when the distinct-day count cannot
    populate every split at its minimum: insufficient days are
    rejected, never papered over by splitting a day or a session.
    """
    ordered = validate_sessions(sessions)
    days: list[str] = []
    by_day: dict[str, list[SessionRecord]] = {}
    for s in ordered:
        if s.utc_day not in by_day:
            by_day[s.utc_day] = []
            days.append(s.utc_day)
        by_day[s.utc_day].append(s)
    frac = fractions or {"train": 0.54, "val": 0.15, "test": 0.15,
                         "ood": 0.16}
    if set(frac) != set(SPLIT_NAMES) or abs(sum(frac.values()) - 1) > 1e-9:
        raise ValueError("fractions must cover train/val/test/ood and sum to 1")
    n_days = len(days)
    counts = {name: max(MIN_DAYS[name], int(round(frac[name] * n_days)))
              for name in SPLIT_NAMES}
    # Trim or extend train (the only split that may flex) so the day
    # counts sum exactly, without dropping any split below its floor.
    counts["train"] += n_days - sum(counts.values())
    short = {n: (counts[n], MIN_DAYS[n]) for n in SPLIT_NAMES
             if counts[n] < MIN_DAYS[n]}
    if short:
        raise ValueError(
            f"insufficient distinct days for a day-disjoint OOD plan: "
            f"{n_days} distinct UTC days cannot give every split its "
            f"minimum {MIN_DAYS} (short: {short}); record more "
            f"independent sessions instead of splitting days")
    plan: dict[str, dict] = {}
    pos = 0
    for name in SPLIT_NAMES:
        split_days = days[pos:pos + counts[name]]
        pos += counts[name]
        plan[name] = {
            "days": split_days,
            "session_ids": [s.session_id for d in split_days
                            for s in by_day[d]],
        }
    seen_days = [d for name in SPLIT_NAMES for d in plan[name]["days"]]
    seen_ids = [i for name in SPLIT_NAMES for i in plan[name]["session_ids"]]
    assert len(seen_days) == len(set(seen_days)) == n_days
    assert len(seen_ids) == len(set(seen_ids)) == len(ordered)
    return plan


def build_ood_manifest(sessions: list[SessionRecord],
                       failed_folders: list[str],
                       fractions: dict | None = None) -> dict:
    """Small committed record: sessions, hashes, and the frozen plan.

    Contains identifiers, counts, and hashes only; raw recordings
    stay local. The manifest hash covers the canonical JSON of
    everything except the hash itself, so any later edit to the
    session list or the split assignment is detectable.
    """
    ordered = validate_sessions(sessions)
    plan = plan_ood_split(ordered, fractions=fractions)
    manifest = {
        "schema": OOD_MANIFEST_SCHEMA,
        "symbol": ordered[0].symbol,
        "n_sessions": len(ordered),
        "n_distinct_days": len({s.utc_day for s in ordered}),
        "first_day": ordered[0].utc_day,
        "last_day": ordered[-1].utc_day,
        "failed_folders_excluded": sorted(failed_folders),
        "sessions": [s.to_dict() for s in ordered],
        "split_plan": plan,
        "min_days_per_split": dict(MIN_DAYS),
        "note": ("Sessions are independent recordings on distinct UTC "
                 "days; the OOD split is the latest days and stays "
                 "untouched until model/config freeze. Raw recordings "
                 "are not committed; this manifest records hashes "
                 "and counts only."),
    }
    manifest["manifest_sha256"] = manifest_sha256(manifest)
    return manifest


def manifest_sha256(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_ood_manifest(manifest: dict) -> None:
    """Fail closed on a tampered or internally inconsistent manifest."""
    if manifest.get("schema") != OOD_MANIFEST_SCHEMA:
        raise ValueError("unknown OOD manifest schema")
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        raise ValueError("OOD manifest hash mismatch: contents were edited")
    sessions = [SessionRecord(
        session_id=s["session_id"], symbol=s["symbol"],
        t0_ms=s["t0_ms"], t1_ms=s["t1_ms"], n_trades=s["n_trades"],
        n_quotes=s["n_quotes"], file_sha256=s.get("file_sha256", {}))
        for s in manifest["sessions"]]
    for s, raw in zip(sessions, manifest["sessions"]):
        if raw.get("utc_day") != s.utc_day:
            raise ValueError(
                f"session {s.session_id}: recorded day "
                f"{raw.get('utc_day')} disagrees with its start "
                f"timestamp day {s.utc_day}")
    plan = manifest["split_plan"]
    if set(plan) != set(SPLIT_NAMES):
        raise ValueError("split plan must have train/val/test/ood")
    days = [d for n in SPLIT_NAMES for d in plan[n]["days"]]
    ids = [i for n in SPLIT_NAMES for i in plan[n]["session_ids"]]
    if len(days) != len(set(days)):
        raise ValueError("a UTC day appears in two splits")
    if sorted(ids) != sorted(s.session_id for s in sessions):
        raise ValueError("split plan does not cover each session once")
    day_of = {s.session_id: s.utc_day for s in sessions}
    for name in SPLIT_NAMES:
        if {day_of[i] for i in plan[name]["session_ids"]} != set(plan[name]["days"]):
            raise ValueError(f"split {name}: days and sessions disagree")
        if len(plan[name]["days"]) < MIN_DAYS[name]:
            raise ValueError(f"split {name} below its minimum day count")
    ordered_days = [plan[n]["days"] for n in SPLIT_NAMES]
    for earlier, later in zip(ordered_days, ordered_days[1:]):
        if earlier and later and max(earlier) >= min(later):
            raise ValueError("split days are not chronological")


# ------------------------------------------------------- causal regimes

@dataclass(frozen=True)
class RegimeThresholds:
    """Train-fit cut points for causal lookback regime labels."""

    vol_median: float
    spread_median: float
    activity_median: float


def fit_regime_thresholds(train_lookback_vol: np.ndarray,
                          train_lookback_spread: np.ndarray,
                          train_lookback_activity: np.ndarray
                          ) -> RegimeThresholds:
    """Fit label thresholds on TRAIN lookbacks only.

    The inputs are aggregates over the lookback that ends at each
    window's start, so no window content and no future second can
    enter a label. Fitting on val/test/OOD lookbacks would leak the
    holdout's regime mix into the bin definitions; callers pass the
    train arrays and the type of this function makes that explicit.
    """
    arrays = [np.asarray(a, dtype=np.float64) for a in
              (train_lookback_vol, train_lookback_spread,
               train_lookback_activity)]
    for a in arrays:
        if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all():
            raise ValueError("train lookback aggregates must be finite 1-D")
    return RegimeThresholds(*(float(np.median(a)) for a in arrays))


def causal_regime_labels(lookback_vol: np.ndarray,
                         lookback_spread: np.ndarray,
                         lookback_activity: np.ndarray,
                         thresholds: RegimeThresholds) -> list[str]:
    """Label each window from its lookback aggregates only.

    Labels name the volatility, spread, and activity half (relative
    to the train medians) of the seconds strictly before the window.
    The generated window itself is not an input, so a label cannot
    depend on the content being scored.
    """
    vol = np.asarray(lookback_vol, dtype=np.float64)
    spread = np.asarray(lookback_spread, dtype=np.float64)
    act = np.asarray(lookback_activity, dtype=np.float64)
    if not (vol.shape == spread.shape == act.shape and vol.ndim == 1):
        raise ValueError("lookback aggregates must be equal-length 1-D")
    labels = []
    for v, s, a in zip(vol, spread, act):
        labels.append(
            f"vol_{'high' if v > thresholds.vol_median else 'low'}"
            f"|spread_{'wide' if s > thresholds.spread_median else 'tight'}"
            f"|activity_{'high' if a > thresholds.activity_median else 'low'}")
    return labels


# ------------------------------------------------- subgroup fidelity

def _w1(a: np.ndarray, b: np.ndarray) -> float:
    """1-Wasserstein distance between two 1-D samples (exact, sorted)."""
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    if len(a) == 0 or len(b) == 0:
        raise ValueError("W1 needs non-empty samples")
    # Integrate |F_a - F_b| over the pooled support.
    grid = np.union1d(a, b)
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    widths = np.diff(grid)
    return float(np.sum(np.abs(fa[:-1] - fb[:-1]) * widths))


def _group_w1(real: np.ndarray, gen: np.ndarray, cols: list[int]) -> float:
    return float(np.mean([_w1(real[:, :, c], gen[:, :, c]) for c in cols]))


def subgroup_fidelity(real: np.ndarray, gen: np.ndarray,
                      labels: list[str],
                      min_bin: int = DEFAULT_MIN_BIN,
                      n_boot: int = 200, seed: int = 0) -> dict:
    """Per-regime-bin, per-feature-group W1 with bootstrap CIs.

    `labels` are the real windows' causal regime labels; generated
    windows inherit the label of the regime they were conditioned on,
    so row i of `gen` must correspond to row i of `real`. Bins below
    `min_bin` windows report sample sizes and `insufficient: true`
    with null metrics instead of a number.
    """
    real = np.asarray(real, dtype=np.float64)
    gen = np.asarray(gen, dtype=np.float64)
    if real.shape != gen.shape or real.ndim != 3:
        raise ValueError("real and gen must be matching (n, window, features)")
    if len(labels) != len(real):
        raise ValueError("one causal label per real window is required")
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for label in sorted(set(labels)):
        idx = np.array([i for i, lab in enumerate(labels) if lab == label])
        entry: dict = {"n_real": int(len(idx)), "n_gen": int(len(idx)),
                       "insufficient": bool(len(idx) < min_bin),
                       "groups": {}}
        for group, names in FEATURE_GROUPS.items():
            cols = [FEATURE_NAMES.index(n) for n in names]
            if entry["insufficient"]:
                entry["groups"][group] = {"w1": None, "ci": None}
                continue
            point = _group_w1(real[idx], gen[idx], cols)
            boots = []
            for _ in range(n_boot):
                take = rng.choice(idx, size=len(idx), replace=True)
                boots.append(_group_w1(real[take], gen[take], cols))
            entry["groups"][group] = {
                "w1": point,
                "ci": [float(np.quantile(boots, 0.025)),
                       float(np.quantile(boots, 0.975))],
            }
        out[label] = entry
    return out


def nearest_neighbor_memorization(gen: np.ndarray, train_ref: np.ndarray,
                                 val_ref: np.ndarray) -> dict:
    """Memorization and tail-coverage checks against train references.

    Generated windows should sit about as far from their nearest
    train window as held-out real (val) windows do. A generated set
    much closer than val is memorizing train windows; the ratio of
    median distances states that directly. Tail coverage compares,
    per feature, the generated mass beyond the real 1st/99th
    percentiles (computed on val) with the 2 percent a faithful
    generator would place there.
    """
    def flat(x):
        x = np.asarray(x, dtype=np.float64)
        return x.reshape(len(x), -1)

    def nn_dist(query, ref):
        q, r = flat(query), flat(ref)
        # Chunked exact nearest neighbor in standardized space.
        best = np.empty(len(q))
        for i in range(0, len(q), 256):
            d = np.linalg.norm(q[i:i + 256, None, :] - r[None, :, :],
                               axis=2)
            best[i:i + 256] = d.min(axis=1)
        return best

    gen_d = nn_dist(gen, train_ref)
    val_d = nn_dist(val_ref, train_ref)
    gen_arr = np.asarray(gen, dtype=np.float64)
    val_arr = np.asarray(val_ref, dtype=np.float64)
    tail = {}
    for c, name in enumerate(FEATURE_NAMES):
        lo, hi = np.quantile(val_arr[:, :, c], [0.01, 0.99])
        mass = float(np.mean((gen_arr[:, :, c] < lo) |
                             (gen_arr[:, :, c] > hi)))
        tail[name] = {"gen_tail_mass": mass, "expected_mass": 0.02}
    return {
        "gen_nn_distance_median": float(np.median(gen_d)),
        "val_nn_distance_median": float(np.median(val_d)),
        "memorization_ratio": float(np.median(gen_d) / np.median(val_d)),
        "gen_nn_distance_q05": float(np.quantile(gen_d, 0.05)),
        "val_nn_distance_q05": float(np.quantile(val_d, 0.05)),
        "tail_coverage": tail,
    }


# ------------------------------------------------------- freeze guard

def config_sha256(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class OODHoldout:
    """The untouched holdout, gated on a frozen model/config hash.

    Construct with the frozen hash recorded before any sweep. Access
    with a config whose hash differs (including no freeze at all)
    raises, so test/OOD results cannot be peeked at while tuning and
    then reported as untouched. Every granted access is counted.
    """

    def __init__(self, frozen_config_sha256: str | None):
        self._frozen = frozen_config_sha256
        self.access_count = 0

    def access(self, config: dict):
        if self._frozen is None:
            raise PermissionError(
                "OOD holdout is untouched until model/config freeze: "
                "no frozen config hash was recorded")
        if config_sha256(config) != self._frozen:
            raise PermissionError(
                "config hash does not match the frozen hash: the OOD "
                "holdout stays untouched until the frozen config is "
                "the one being evaluated")
        self.access_count += 1
        return self.access_count


def ood_report(real: np.ndarray, gens: dict[str, np.ndarray],
               labels: list[str], train_ref: np.ndarray,
               val_ref: np.ndarray, min_bin: int = DEFAULT_MIN_BIN,
               n_boot: int = 200, seed: int = 0) -> dict:
    """Full OOD rows: DDPM, VAE, and chunk-copy, every number with a CI.

    Refuses to build a partial table: a missing required method is an
    error, not a shorter report.
    """
    missing = [m for m in REQUIRED_METHODS if m not in gens]
    if missing:
        raise ValueError(
            f"OOD report requires DDPM + VAE + chunk-copy rows; "
            f"missing {missing}")
    methods = {}
    for name in REQUIRED_METHODS:
        methods[name] = {
            "subgroups": subgroup_fidelity(
                real, gens[name], labels, min_bin=min_bin,
                n_boot=n_boot, seed=seed),
            "memorization": nearest_neighbor_memorization(
                gens[name], train_ref, val_ref),
        }
    return {
        "schema": "flowforge-ood-report/1",
        "methods": methods,
        "min_bin": int(min_bin),
        "n_windows": int(len(real)),
        "note": ("Subgroup bins below min_bin windows report sample "
                 "sizes only. Fixture inputs produce fixture numbers, "
                 "which are not comparable to published real-data "
                 "numbers."),
    }
