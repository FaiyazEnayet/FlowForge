"""Multi-session out-of-distribution (OOD) protocol and experiment (C05).

Part 1 fixed the OOD evaluation plan before any model sweep could
touch the holdout: it inventories independent recording sessions,
plans a day-disjoint chronological train/val/test/OOD split, labels
regimes causally from lookback aggregates, and scores generated
windows with subgroup fidelity, nearest-neighbor memorization, and
tail-coverage rows that each carry a bootstrap confidence interval.

Part 2 (the second half of this module) runs the measured experiment
under that frozen plan: windows are built from the manifest sessions,
the model/config hash is recorded before any test or OOD window is
built, the DDPM and VAE train on train windows only, and full DDPM,
VAE, and chunk-copy rows are reported on test first and then, after
the freeze guard grants access, on the OOD holdout. No sweep or
tuning touches test or OOD days.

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
                                 val_ref: np.ndarray,
                                 n_boot: int = 200,
                                 seed: int = 0) -> dict:
    """Memorization and tail-coverage checks against train references.

    Generated windows should sit about as far from their nearest
    train window as held-out real (val) windows do. A generated set
    much closer than val is memorizing train windows; the ratio of
    median distances states that directly. Tail coverage compares,
    per feature, the generated mass beyond the real 1st/99th
    percentiles (computed on val) with the 2 percent a faithful
    generator would place there. Every reported number carries a
    bootstrap confidence interval (resampling windows; the distance
    arrays are computed once and resampled, so the interval is the
    sampling precision of the statistic, not a re-generation).
    """
    def flat(x):
        x = np.asarray(x, dtype=np.float64)
        return x.reshape(len(x), -1)

    def nn_dist(query, ref):
        q, r = flat(query), flat(ref)
        # Exact nearest neighbor in standardized space via the
        # squared-distance identity, chunked so the distance block
        # stays small however many train references there are.
        r_sq = np.sum(r * r, axis=1)
        best = np.empty(len(q))
        for i in range(0, len(q), 128):
            block = q[i:i + 128]
            d2 = (np.sum(block * block, axis=1)[:, None] + r_sq[None, :]
                  - 2.0 * (block @ r.T))
            nearest = np.argmin(d2, axis=1)
            # Exact distance to the nearest reference: the identity
            # above only locates it, so a verbatim copy reads exactly
            # 0 rather than cancellation noise.
            best[i:i + 128] = np.linalg.norm(
                block - r[nearest], axis=1)
        return best

    gen_d = nn_dist(gen, train_ref)
    val_d = nn_dist(val_ref, train_ref)
    gen_arr = np.asarray(gen, dtype=np.float64)
    val_arr = np.asarray(val_ref, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def boot_ci(values_fn, n):
        boots = [values_fn(rng.integers(0, n, size=n))
                 for _ in range(n_boot)]
        return [float(np.quantile(boots, 0.025)),
                float(np.quantile(boots, 0.975))]

    tail = {}
    for c, name in enumerate(FEATURE_NAMES):
        lo, hi = np.quantile(val_arr[:, :, c], [0.01, 0.99])
        # Per-window tail fraction; windows all have the same length,
        # so its mean is exactly the pooled tail mass, and resampling
        # windows gives the interval.
        per_window = np.mean((gen_arr[:, :, c] < lo) |
                             (gen_arr[:, :, c] > hi), axis=1)
        tail[name] = {
            "gen_tail_mass": float(per_window.mean()),
            "gen_tail_mass_ci": boot_ci(
                lambda idx, pw=per_window: float(pw[idx].mean()),
                len(per_window)),
            "expected_mass": 0.02,
        }
    ratio_boots = []
    for _ in range(n_boot):
        g = gen_d[rng.integers(0, len(gen_d), size=len(gen_d))]
        v = val_d[rng.integers(0, len(val_d), size=len(val_d))]
        ratio_boots.append(float(np.median(g) / np.median(v)))
    return {
        "gen_nn_distance_median": float(np.median(gen_d)),
        "gen_nn_distance_median_ci": boot_ci(
            lambda idx: float(np.median(gen_d[idx])), len(gen_d)),
        "val_nn_distance_median": float(np.median(val_d)),
        "val_nn_distance_median_ci": boot_ci(
            lambda idx: float(np.median(val_d[idx])), len(val_d)),
        "memorization_ratio": float(np.median(gen_d) / np.median(val_d)),
        "memorization_ratio_ci": [
            float(np.quantile(ratio_boots, 0.025)),
            float(np.quantile(ratio_boots, 0.975))],
        "gen_nn_distance_q05": float(np.quantile(gen_d, 0.05)),
        "gen_nn_distance_q05_ci": boot_ci(
            lambda idx: float(np.quantile(gen_d[idx], 0.05)), len(gen_d)),
        "val_nn_distance_q05": float(np.quantile(val_d, 0.05)),
        "val_nn_distance_q05_ci": boot_ci(
            lambda idx: float(np.quantile(val_d[idx], 0.05)), len(val_d)),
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
                gens[name], train_ref, val_ref, n_boot=n_boot,
                seed=seed),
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


# ------------------------------------- measured experiment (part 2)
#
# The config below is fixed in advance, before any test or OOD window
# is built: it reuses the published baseline DDPM shape (ch 96, 3
# blocks, 80 epochs, no EMA, the sweep's baseline arm) and the demo's
# VAE budget (25 epochs), with locked seeds. Nothing in it was chosen
# by looking at test or OOD days, and the runner records its hash
# before building windows, then refuses OOD scoring under any other
# config. A different config is a different experiment and needs its
# own freeze record before its own first test/OOD access.

OOD_EXPERIMENT_SCHEMA = "flowforge-ood-experiment/1"

DEFAULT_OOD_CONFIG = {
    "seed": 7,
    "window": 60,
    "stride": 10,
    "lookback": 60,
    "ddpm": {
        "ch": 96, "n_blocks": 3, "epochs": 80, "batch": 32,
        "lr": 0.0002, "t_steps": 100, "beta_start": 0.0001,
        "beta_end": 0.08, "ema_decay": None, "schedule": "linear",
        "objective": "epsilon",
    },
    "vae": {"epochs": 25, "batch": 64, "lr": 0.001, "latent_dim": 16},
    "chunk_copy": {"block_len": 4},
    "eval": {"min_bin": DEFAULT_MIN_BIN, "n_boot": 200},
}


def frozen_ood_config() -> dict:
    """A deep copy of the fixed experiment config (JSON round trip)."""
    return json.loads(json.dumps(DEFAULT_OOD_CONFIG))


def _validate_ood_config(config: dict) -> None:
    from .data import LOOKBACK, STRIDE, WINDOW
    if (config.get("window"), config.get("stride"),
            config.get("lookback")) != (WINDOW, STRIDE, LOOKBACK):
        raise ValueError(
            "config window/stride/lookback must match the data "
            f"pipeline constants ({WINDOW}/{STRIDE}/{LOOKBACK})")
    for section in ("ddpm", "vae", "chunk_copy", "eval"):
        if section not in config:
            raise ValueError(f"config is missing the {section!r} section")
    for section in ("ddpm", "vae"):
        if int(config[section]["epochs"]) <= 0:
            raise ValueError(f"config {section} epochs must be positive")
    if int(config["eval"]["n_boot"]) <= 0:
        raise ValueError("config eval n_boot must be positive")
    if int(config["eval"]["min_bin"]) <= 0:
        raise ValueError("config eval min_bin must be positive")


def record_config_freeze(config: dict, manifest: dict,
                         path: str | None = None) -> dict:
    """Record the frozen config hash before any test/OOD access.

    The record binds the config to the exact OOD manifest it will be
    evaluated under. Writing it to `path` is the timestamped local
    evidence that the freeze preceded window building; an existing
    record for a different config or manifest is refused rather than
    overwritten, so a freeze cannot be quietly re-issued after the
    holdout has been seen.
    """
    _validate_ood_config(config)
    verify_ood_manifest(manifest)
    record = {
        "schema": "flowforge-ood-freeze/1",
        "config": json.loads(json.dumps(config)),
        "config_sha256": config_sha256(config),
        "manifest_sha256": manifest["manifest_sha256"],
        "recorded_before_test_ood_access": True,
    }
    if path is not None:
        if os.path.exists(path):
            with open(path) as fh:
                existing = json.load(fh)
            if (existing.get("config_sha256") != record["config_sha256"]
                    or existing.get("manifest_sha256")
                    != record["manifest_sha256"]):
                raise ValueError(
                    "a freeze record for a different config or "
                    "manifest already exists at this path; refusing "
                    "to re-issue the freeze")
            return existing
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(record, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return record


def build_ood_windows(sessions_root: str, manifest: dict,
                      config: dict, frozen_config_sha256: str):
    """Windows for the four manifest splits, gated on the freeze.

    The config hash is checked against the frozen hash before any
    session folder is read, so test and OOD windows cannot be built
    under an unfrozen config. Windows come from the standard data
    pipeline over the manifest sessions in chronological order, with
    the manifest's train/val days as train/val and its test+OOD days
    as the pipeline's test pool, split back apart by session id.
    Standardization and regime statistics are therefore fit on the
    manifest train days only, exactly as the frozen plan requires,
    and no window crosses a session boundary. Returns
    (splits, dataset) where splits maps each split name to its
    SplitWindows and dataset carries the train-fit statistics.
    """
    verify_ood_manifest(manifest)
    _validate_ood_config(config)
    if config_sha256(config) != frozen_config_sha256:
        raise PermissionError(
            "test/OOD windows stay unbuilt until model/config "
            "freeze: the supplied config does not match the frozen "
            "config hash")
    from .data import SplitWindows, build_dataset

    sessions = manifest["sessions"]
    if [s["t0_ms"] for s in sessions] != sorted(
            s["t0_ms"] for s in sessions):
        raise ValueError("manifest sessions are not chronological")
    plan = manifest["split_plan"]
    index_of = {s["session_id"]: i for i, s in enumerate(sessions)}
    split_indices = {
        name: [index_of[i] for i in plan[name]["session_ids"]]
        for name in SPLIT_NAMES}
    chunk_dirs = [os.path.join(sessions_root, s["session_id"])
                  for s in sessions]
    for d in chunk_dirs:
        if not os.path.isdir(d):
            raise ValueError(f"manifest session folder missing: {d}")
    ds = build_dataset(chunk_dirs, session_split={
        "train": split_indices["train"],
        "val": split_indices["val"],
        "test": split_indices["test"] + split_indices["ood"],
    })
    built_ids = [os.path.basename(d) for d in ds.chunk_dirs]
    if built_ids != [s["session_id"] for s in sessions]:
        raise ValueError(
            "built dataset sessions do not match the manifest "
            "exactly (a session may have produced no usable bars); "
            "refusing to score a split the manifest did not lock")

    def subset(pool, keep_indices):
        mask = np.isin(pool.session_ids, np.asarray(keep_indices))
        return SplitWindows(
            x=pool.x[mask], regime=pool.regime[mask],
            t_start=pool.t_start[mask], t_end=pool.t_end[mask],
            session_ids=pool.session_ids[mask],
            past_activity=(None if pool.past_activity is None
                           else pool.past_activity[mask]),
            past_depth=(None if pool.past_depth is None
                        else pool.past_depth[mask]))

    splits = {
        "train": ds.train,
        "val": ds.val,
        "test": subset(ds.test, split_indices["test"]),
        "ood": subset(ds.test, split_indices["ood"]),
    }
    # Day/session disjointness, checked on the built windows
    # themselves, not only on the manifest.
    day_of = {index_of[s["session_id"]]: s["utc_day"] for s in sessions}
    seen_sessions, seen_days = set(), set()
    for name in SPLIT_NAMES:
        ids = {int(i) for i in np.unique(splits[name].session_ids)}
        days = {day_of[i] for i in ids}
        if ids & seen_sessions or days & seen_days:
            raise ValueError(f"split {name} overlaps an earlier split")
        if ids != set(split_indices[name]):
            raise ValueError(
                f"split {name} windows do not cover exactly its "
                f"manifest sessions")
        if days != set(plan[name]["days"]):
            raise ValueError(f"split {name} days disagree with manifest")
        seen_sessions |= ids
        seen_days |= days
    return splits, ds


def lookback_aggregates(split, regime_mean: np.ndarray,
                        regime_std: np.ndarray):
    """Raw causal lookback aggregates (vol, spread, activity).

    Vol and spread are the window's regime features un-standardized
    with the train-fit regime statistics; both were computed over
    the lookback ending at the window start. Activity is the total
    trade count over that same strictly past lookback.
    """
    if split.past_activity is None:
        raise ValueError("split windows carry no past_activity")
    vol = split.regime[:, 0].astype(np.float64) * regime_std[0] \
        + regime_mean[0]
    spread = split.regime[:, 1].astype(np.float64) * regime_std[1] \
        + regime_mean[1]
    activity = split.past_activity.astype(np.float64)
    return vol, spread, activity


def ood_labelings(split, regime_mean: np.ndarray,
                  regime_std: np.ndarray, thresholds: RegimeThresholds,
                  vol_tail_threshold: float) -> dict[str, list[str]]:
    """Causal subgroup labelings for one split's windows.

    Every label is a function of lookback aggregates only (the
    seconds strictly before each window), against thresholds fit on
    train lookbacks: the 8 conditional regime bins, high/low
    activity, volatility low/high/tail (tail above the train 90th
    percentile of lookback volatility), and tight/wide spread.
    """
    vol, spread, activity = lookback_aggregates(
        split, regime_mean, regime_std)
    return {
        "regime_bins": causal_regime_labels(
            vol, spread, activity, thresholds),
        "activity_bins": [
            "activity_high" if a > thresholds.activity_median
            else "activity_low" for a in activity],
        "volatility_bins": [
            "vol_tail" if v > vol_tail_threshold
            else "vol_high" if v > thresholds.vol_median
            else "vol_low" for v in vol],
        "spread_bins": [
            "spread_wide" if s > thresholds.spread_median
            else "spread_tight" for s in spread],
    }


def _mean_group_w1(real: np.ndarray, gen: np.ndarray) -> float:
    cols = [[FEATURE_NAMES.index(n) for n in names]
            for names in FEATURE_GROUPS.values()]
    return float(np.mean([_group_w1(real, gen, c) for c in cols]))


def ood_split_report(real: np.ndarray, gens: dict[str, np.ndarray],
                     labelings: dict[str, list[str]],
                     train_ref: np.ndarray, val_ref: np.ndarray,
                     min_bin: int = DEFAULT_MIN_BIN,
                     n_boot: int = 200, seed: int = 0) -> dict:
    """Full DDPM/VAE/chunk-copy rows for one eval split (test or OOD).

    Per method: overall per-group fidelity with a mean-group-W1
    headline, the four causal subgroup labelings, and memorization /
    tail coverage. Every number carries a bootstrap CI; scarce bins
    report sizes and a flag instead of a metric. A missing required
    method is an error, never a shorter table.
    """
    missing = [m for m in REQUIRED_METHODS if m not in gens]
    if missing:
        raise ValueError(
            f"OOD report requires DDPM + VAE + chunk-copy rows; "
            f"missing {missing}")
    methods = {}
    for mi, name in enumerate(REQUIRED_METHODS):
        gen = gens[name]
        rng = np.random.default_rng(seed + 7919 * mi)
        point = _mean_group_w1(real, gen)
        boots = []
        for _ in range(n_boot):
            take = rng.integers(0, len(real), size=len(real))
            boots.append(_mean_group_w1(real[take], gen[take]))
        entry = {
            "mean_group_w1": point,
            "mean_group_w1_ci": [float(np.quantile(boots, 0.025)),
                                 float(np.quantile(boots, 0.975))],
            "overall": subgroup_fidelity(
                real, gen, ["all"] * len(real), min_bin=1,
                n_boot=n_boot, seed=seed + 104729 * mi)["all"],
        }
        for li, (labeling, labels) in enumerate(labelings.items()):
            entry[labeling] = subgroup_fidelity(
                real, gen, labels, min_bin=min_bin, n_boot=n_boot,
                seed=seed + 104729 * mi + 1299709 * (li + 1))
        entry["memorization"] = nearest_neighbor_memorization(
            gen, train_ref, val_ref, n_boot=n_boot,
            seed=seed + 15485863 * (mi + 1))
        methods[name] = entry
    return {"n_windows": int(len(real)), "methods": methods}


def run_ood_experiment(sessions_root: str, manifest: dict,
                       config: dict | None = None,
                       freeze_record_path: str | None = None,
                       progress=print) -> dict:
    """Run the frozen multi-session OOD experiment end to end.

    Order is the protocol: verify the manifest, record the frozen
    config hash, only then build windows; train on train windows
    only; generate and score test; then ask the freeze guard for
    OOD access and score the holdout. The returned report is the
    small derived artifact that gets committed; raw recordings and
    generated windows stay local.
    """
    config = frozen_ood_config() if config is None else config
    freeze = record_config_freeze(config, manifest,
                                  path=freeze_record_path)
    frozen_hash = freeze["config_sha256"]
    progress(f"frozen config SHA-256: {frozen_hash} "
             f"(recorded before any test/OOD window was built)")
    holdout = OODHoldout(frozen_hash)

    splits, ds = build_ood_windows(sessions_root, manifest, config,
                                   frozen_hash)
    counts = {name: int(len(splits[name].x)) for name in SPLIT_NAMES}
    progress(f"windows per split: {counts}")

    train_vol, train_spread, train_activity = lookback_aggregates(
        splits["train"], ds.regime_mean, ds.regime_std)
    thresholds = fit_regime_thresholds(
        train_vol, train_spread, train_activity)
    vol_tail = float(np.quantile(train_vol, 0.90))

    import torch

    from .baselines import (RegimeMatchedChunkCopyBaseline,
                            segment_ids_from_windows)
    from .models import (BookDDPM, CondVAE, count_params, set_seed,
                         train_ddpm, train_vae)

    seed = int(config["seed"])
    set_seed(seed)
    x_train = torch.from_numpy(
        np.ascontiguousarray(splits["train"].x))
    r_train = torch.from_numpy(
        np.ascontiguousarray(splits["train"].regime))

    vae_cfg = config["vae"]
    vae = CondVAE(latent_dim=int(vae_cfg["latent_dim"]), seed=seed)
    vae_hist = train_vae(vae, x_train, r_train,
                         epochs=int(vae_cfg["epochs"]),
                         batch=int(vae_cfg["batch"]),
                         lr=float(vae_cfg["lr"]), seed=seed,
                         verbose=False)
    vae.eval()
    progress(f"vae trained: final loss {vae_hist[-1]:.4f}")

    ddpm_cfg = config["ddpm"]
    ddpm = BookDDPM(t_steps=int(ddpm_cfg["t_steps"]),
                    beta_start=float(ddpm_cfg["beta_start"]),
                    beta_end=float(ddpm_cfg["beta_end"]),
                    ch=int(ddpm_cfg["ch"]),
                    n_blocks=int(ddpm_cfg["n_blocks"]),
                    schedule=ddpm_cfg["schedule"],
                    objective=ddpm_cfg["objective"], seed=seed)
    ddpm_hist, _ema = train_ddpm(
        ddpm, x_train, r_train, epochs=int(ddpm_cfg["epochs"]),
        batch=int(ddpm_cfg["batch"]), lr=float(ddpm_cfg["lr"]),
        seed=seed, ema_decay=ddpm_cfg["ema_decay"], verbose=False)
    ddpm.eval()
    progress(f"ddpm trained: final loss {ddpm_hist[-1]:.4f}")

    seg_train = segment_ids_from_windows(
        splits["train"].session_ids, splits["train"].t_start,
        splits["train"].t_end)
    chunk_copy = RegimeMatchedChunkCopyBaseline(
        splits["train"].x, splits["train"].regime,
        block_len=int(config["chunk_copy"]["block_len"]),
        session_ids=splits["train"].session_ids,
        segment_ids=seg_train)

    # Generation seeds are fixed offsets from the config seed, so a
    # rerun of the frozen config draws the same generations.
    gen_seeds = {
        "test": {"vae": seed + 101, "ddpm": seed + 201,
                 "chunk_copy": seed + 301},
        "ood": {"vae": seed + 102, "ddpm": seed + 202,
                "chunk_copy": seed + 302},
    }

    def generate(split_name: str) -> dict[str, np.ndarray]:
        split = splits[split_name]
        regime = torch.from_numpy(np.ascontiguousarray(split.regime))
        seeds = gen_seeds[split_name]
        with torch.inference_mode():
            gen_vae = vae.generate(regime,
                                   seed=seeds["vae"]).numpy()
        gen_ddpm = ddpm.sample(regime, seed=seeds["ddpm"],
                               batch_size=32).numpy()
        gen_copy, _stats = chunk_copy.generate(
            len(split.x), split.regime, seed=seeds["chunk_copy"])
        return {"ddpm": gen_ddpm, "vae": gen_vae,
                "chunk_copy": gen_copy}

    eval_cfg = config["eval"]
    split_reports = {}
    for split_name in ("test", "ood"):
        if split_name == "ood":
            # The holdout opens only here, under the frozen config,
            # after test has been scored. Any other config raises.
            holdout.access(config)
            progress("OOD holdout access granted under the frozen "
                     "config; scoring the latest days")
        gens = generate(split_name)
        labelings = ood_labelings(
            splits[split_name], ds.regime_mean, ds.regime_std,
            thresholds, vol_tail)
        split_reports[split_name] = ood_split_report(
            splits[split_name].x, gens, labelings,
            splits["train"].x, splits["val"].x,
            min_bin=int(eval_cfg["min_bin"]),
            n_boot=int(eval_cfg["n_boot"]),
            seed=seed + (0 if split_name == "test" else 500000))
        for method in REQUIRED_METHODS:
            row = split_reports[split_name]["methods"][method]
            progress(
                f"{split_name} {method}: mean group W1 "
                f"{row['mean_group_w1']:.4f} "
                f"[{row['mean_group_w1_ci'][0]:.4f}, "
                f"{row['mean_group_w1_ci'][1]:.4f}], memorization "
                f"ratio "
                f"{row['memorization']['memorization_ratio']:.3f}")

    plan = manifest["split_plan"]
    return {
        "schema": OOD_EXPERIMENT_SCHEMA,
        "manifest_sha256": manifest["manifest_sha256"],
        "config": config,
        "config_sha256": frozen_hash,
        "freeze": {
            "recorded_before_test_ood_access": True,
            "ood_access_count": holdout.access_count,
            "order": ("config hash recorded, then windows built, "
                      "models trained on train only, test scored, "
                      "then OOD access granted and holdout scored"),
        },
        "generation_seeds": gen_seeds,
        "sessions": {
            "n_sessions": manifest["n_sessions"],
            "n_distinct_days": manifest["n_distinct_days"],
            "first_day": manifest["first_day"],
            "last_day": manifest["last_day"],
            "failed_folders_excluded":
                manifest["failed_folders_excluded"],
            "split_days": {n: plan[n]["days"] for n in SPLIT_NAMES},
            "split_session_ids": {
                n: plan[n]["session_ids"] for n in SPLIT_NAMES},
        },
        "windows_per_split": counts,
        "thresholds_train_fit": {
            "vol_median": thresholds.vol_median,
            "spread_median_bps": thresholds.spread_median,
            "activity_median_trades": thresholds.activity_median,
            "vol_q90_tail": vol_tail,
        },
        "training": {
            "train_windows": counts["train"],
            "vae_final_loss": float(vae_hist[-1]),
            "vae_params": int(count_params(vae)),
            "ddpm_final_loss": float(ddpm_hist[-1]),
            "ddpm_params": int(count_params(ddpm)),
            "torch_version": torch.__version__,
        },
        "eval": {
            "min_bin": int(eval_cfg["min_bin"]),
            "n_boot": int(eval_cfg["n_boot"]),
            "feature_groups": {k: list(v) for k, v in
                               FEATURE_GROUPS.items()},
            "units": ("W1 distances are in train-standardized feature "
                      "units, averaged over each group's features "
                      "and over window seconds"),
        },
        "splits": split_reports,
        "limitations": [
            "Four days per eval split: test and OOD numbers describe "
            "these recorded days, and cross-session claims extend "
            "only as far as 26 independent sessions support. No "
            "regime-robustness claim beyond that is made.",
            "Bootstrap intervals resample windows; windows overlap "
            "(60 s windows at a 10 s stride), so intervals state "
            "within-split sampling precision and understate "
            "day-to-day variability.",
            "Chunk-copy rows copy real train windows by construction, "
            "so their nearest-neighbor distance to train is zero; "
            "they are the copy-nearby-real-data control, not a "
            "generator.",
            "Generated windows are conditioned on each real window's "
            "causal regime features; subgroup rows inherit that "
            "window's lookback label.",
        ],
        "comparability": (
            "Real-data numbers from the 26 manifest sessions under "
            "the frozen day-disjoint split. They are a different "
            "population and split from the published 8-chunk "
            "dataset numbers and from any fixture number in tests; "
            "do not compare across those populations."),
    }
