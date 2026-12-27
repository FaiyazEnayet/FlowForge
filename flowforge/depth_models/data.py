"""Training data for the depth bake-off.

Windows come from the frozen benchmark splits only, each paired
with a causal regime vector computed from the 60 seconds strictly
before the target window. The train split fits normalization and
regime statistics; validation is used for model selection and its
causal regime vectors condition generation, so models and the
retrieval baseline face identical information; the test split is
refused here so no training path can tune on it. Raw recorded data
stays local: the loader reads either the extracted sessions through
the split manifest or the causal feature cache the benchmark CLI
writes. See docs/depth-causal-correction.md.

A split is a dict symbol -> {"windows": (n, 60, 12) array,
"regimes": (n, 4) causal regime array}.
"""

from __future__ import annotations

import os

import numpy as np

from ..bench import campaign as campaign_mod
from ..bench import data as bench_data_mod

__all__ = ["Normalizer", "physical_projection", "load_train_val",
           "fixture_windows", "WindowBatcher", "split_windows",
           "split_regimes"]


def split_windows(split):
    return {symbol: entry["windows"] for symbol, entry in split.items()}


def split_regimes(split):
    return {symbol: entry["regimes"] for symbol, entry in split.items()}


def split_fingerprint(split):
    """Content fingerprint of a split: array digests plus provenance.

    The ordered window id hash is recomputed from the actual
    window ids when they are present; a stored hash that
    disagrees with the ids is rejected rather than trusted,
    so mutating ids or conditioning after loading changes or
    breaks the fingerprint instead of riding on stale metadata.
    """
    payload = {}
    for symbol in sorted(split):
        entry = split[symbol]
        ids_hash = entry.get("ordered_window_ids_hash")
        if "window_ids" in entry:
            recomputed = bench_data_mod.ordered_ids_hash(entry["window_ids"])
            if ids_hash is not None and ids_hash != recomputed:
                raise ValueError(
                    f"{symbol} stored ordered_window_ids_hash "
                    "does not match its actual window ids")
            ids_hash = recomputed
        conditioning = bench_data_mod.array_digest(entry["regimes"])
        stored_conditioning = entry.get("conditioning_hash")
        if stored_conditioning is not None \
                and stored_conditioning != conditioning:
            raise ValueError(
                f"{symbol} stored conditioning_hash does not "
                "match its actual regime array")
        payload[symbol] = {
            "windows": bench_data_mod.array_digest(entry["windows"]),
            "regimes": conditioning,
            "provenance_manifest_sha256": entry.get(
                "provenance", {}).get("manifest_sha256"),
            "ordered_window_ids_hash": ids_hash,
        }
    return bench_data_mod.canonical_json_sha256(payload)


def split_ancestry(train_split, val_split):
    """Immutable (input_mode, manifest_sha256) for a train/val pair.

    Every entry must declare the same input mode; official mode
    additionally requires one identical verified manifest hash
    across both splits. Missing or mixed ancestry raises: a
    checkpoint must never acquire official status by omission.
    """
    modes = set()
    manifests = set()
    for split_name, split in (("train", train_split),
                              ("val", val_split)):
        for symbol, entry in split.items():
            mode = entry.get("input_mode")
            if mode not in ("official", "exploratory", "fixture"):
                raise ValueError(
                    f"{symbol} input_mode {mode!r} is missing or "
                    "unknown; training ancestry must be declared")
            modes.add(mode)
            manifests.add(entry.get("manifest_sha256"))
            if mode in ("official", "exploratory"):
                # Directly constructed dicts claiming official
                # ancestry, and reversed train/validation pairs,
                # are rejected: every entry must carry the
                # loader provenance for its own split position.
                provenance = entry.get("provenance")
                if not isinstance(provenance, dict) \
                        or provenance.get("split") != split_name \
                        or entry.get("split") != split_name:
                    raise ValueError(
                        f"{symbol} {split_name} entry lacks "
                        "loader provenance for its split "
                        "position; reversed or hand-assembled "
                        "official split dictionaries cannot "
                        "establish ancestry")
                if provenance.get("manifest_sha256") \
                        != entry.get("manifest_sha256"):
                    raise ValueError(
                        f"{symbol} provenance manifest does not "
                        "match its declared manifest")
    if len(modes) != 1:
        raise ValueError(
            f"mixed input modes {sorted(modes)} across train and "
            "validation; ancestry cannot be established")
    mode = modes.pop()
    if mode == "official":
        if len(manifests) != 1 or None in manifests:
            raise ValueError(
                "official training requires one verified manifest "
                f"hash across both splits; got {manifests}")
        return mode, manifests.pop()
    return mode, (manifests.pop() if len(manifests) == 1 else None)


def normalizer_fingerprint(normalizer):
    return bench_data_mod.canonical_json_sha256(normalizer.to_dict())


class Normalizer:
    """Train-only standardization for windows and regime vectors."""

    def __init__(self, mean, std, regime_mean, regime_std):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.regime_mean = np.asarray(regime_mean, dtype=np.float64)
        self.regime_std = np.asarray(regime_std, dtype=np.float64)

    @classmethod
    def fit(cls, train_split):
        """Fit on train windows and train causal regimes only."""
        pooled = np.concatenate(
            [e["windows"].reshape(-1, e["windows"].shape[-1])
             for e in train_split.values()])
        regimes = np.concatenate(
            [e["regimes"] for e in train_split.values()])
        return cls(pooled.mean(0), pooled.std(0) + 1e-8,
                   regimes.mean(0), regimes.std(0) + 1e-8)

    def transform(self, windows):
        return ((np.asarray(windows, dtype=np.float64) - self.mean)
                / self.std).astype(np.float32)

    def inverse(self, windows):
        return np.asarray(windows, dtype=np.float64) * self.std + self.mean

    def transform_regime(self, regimes):
        return ((np.asarray(regimes, dtype=np.float64) - self.regime_mean)
                / self.regime_std).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "regime_mean": self.regime_mean.tolist(),
                "regime_std": self.regime_std.tolist()}

    @classmethod
    def from_dict(cls, blob):
        return cls(blob["mean"], blob["std"],
                   blob["regime_mean"], blob["regime_std"])


def physical_projection(windows):
    """Project generated windows onto physically valid ranges.

    Spread stays positive, imbalances stay inside [-1, 1], and log
    depth/count features stay nonnegative. Returns and signed volume
    ratio are clipped to their definitional range where one exists.
    This is part of the generator definition, applied identically at
    every evaluation, never fitted to validation or test.
    """
    w = np.array(windows, dtype=np.float64, copy=True)
    idx = {name: i for i, name in enumerate(bench_data_mod.FEATURE_NAMES)}
    w[:, :, idx["spread_bps"]] = np.abs(w[:, :, idx["spread_bps"]]) + 1e-4
    for name in ("imbalance5", "imbalance20", "signed_volume_ratio"):
        w[:, :, idx[name]] = np.clip(w[:, :, idx[name]], -1.0, 1.0)
    for name in ("log_bid_depth5", "log_ask_depth5", "log_bid_depth20",
                 "log_ask_depth20", "log_trade_count", "log_trade_volume",
                 "log_depth_updates"):
        w[:, :, idx[name]] = np.maximum(w[:, :, idx[name]], 0.0)
    return w


def _check(split_data, split):
    if sorted(split_data) != sorted(campaign_mod.REQUIRED_SYMBOLS):
        raise ValueError(
            f"{split} symbols {sorted(split_data)} are not exactly "
            f"the registered {list(campaign_mod.REQUIRED_SYMBOLS)}; a missing asset "
            "cannot enter training or selection")
    for symbol, entry in split_data.items():
        w, r = entry["windows"], entry["regimes"]
        if w.ndim != 3 or w.shape[1] != bench_data_mod.WINDOW or w.shape[2] != len(bench_data_mod.FEATURE_NAMES):
            raise ValueError(
                f"{split} {symbol} windows shape {w.shape}, expected "
                f"(n, {bench_data_mod.WINDOW}, {len(bench_data_mod.FEATURE_NAMES)})")
        if r.shape != (len(w), len(bench_data_mod.REGIME_NAMES)):
            raise ValueError(
                f"{split} {symbol} regimes shape {r.shape}, expected "
                f"({len(w)}, {len(bench_data_mod.REGIME_NAMES)}) causal regimes")
        if not np.isfinite(w).all() or not np.isfinite(r).all():
            raise ValueError(f"{split} {symbol} contains nonfinite values")
    return split_data


def _attach_identity(split_data, manifest, split, meta):
    rows = bench_data_mod.split_sessions(manifest, split)
    session_names = [r["session"] for r in rows]
    for symbol, entry in split_data.items():
        wm = meta["window_meta"][symbol]
        sessions = [session_names[i] for i in wm["session_idx"]]
        entry["window_ids"] = bench_data_mod.window_ids(
            symbol, sessions, wm["segment_ids"], wm["target_start_ms"])
        entry["ordered_window_ids_hash"] = bench_data_mod.ordered_ids_hash(
            entry["window_ids"])
        entry["conditioning_hash"] = bench_data_mod.array_digest(entry["regimes"])
        entry["provenance"] = meta["provenance"]
        entry["input_mode"] = "official"
        entry["split"] = split
        entry["manifest_sha256"] = bench_data_mod.manifest_sha256(manifest)
        entry["last_history_state"] = meta["last_history_state"][symbol]
    return split_data


def load_train_val(cache_dir=None, data_root=None, manifest_path=None,
                   jobs=1, exploratory=False):
    """Return (train_split, val_split) with causal regimes.

    Cache mode reads train-w60-causal.npz / val-w60-causal.npz.
    Official loading requires the split manifest alongside the
    cache so provenance is checked against the frozen manifest
    through the single authoritative validation path. Manifest-
    free cache loading is explicitly exploratory only
    (exploratory=True): embedded provenance must still be complete
    and internally consistent, and train/validation caches must
    share one manifest hash with disjoint session lists, so a
    validation cache copied into the training slot is rejected.
    There is deliberately no test argument.
    """
    if exploratory and manifest_path:
        raise ValueError(
            "exploratory mode and a split manifest are "
            "contradictory: explicit exploratory loading never "
            "produces official ancestry, and manifest-backed "
            "loading is never exploratory. Pass one or the other")
    if cache_dir and not manifest_path and not exploratory:
        raise ValueError(
            "official cache loading requires --manifest alongside "
            "the cache; pass exploratory=True only for explicitly "
            "exploratory work that cannot enter the gate")
    if cache_dir:
        manifest = bench_data_mod.load_manifest(manifest_path) if manifest_path \
            else None
        out = []
        provenances = []
        for split in ("train", "val"):
            path = os.path.join(cache_dir, f"{split}-w{bench_data_mod.WINDOW}-causal.npz")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"missing causal feature cache {path}; run the "
                    "benchmark CLI with --cache-dir first, or pass "
                    "--data-root/--manifest")
            if manifest is not None:
                windows, meta = bench_data_mod.load_split_windows(
                    data_root or ".", manifest, split, cache_path=path)
                split_data = {
                    symbol: {"windows": windows[symbol],
                             "regimes": meta["regimes"][symbol]}
                    for symbol in windows}
                _attach_identity(split_data, manifest, split, meta)
            else:
                split_data, prov = _load_cache_without_manifest(
                    path, split)
                provenances.append(prov)
            out.append(_check(split_data, split))
        if manifest is None:
            train_prov, val_prov = provenances
            if train_prov["manifest_sha256"] \
                    != val_prov["manifest_sha256"]:
                raise ValueError(
                    "train and validation caches come from different "
                    "manifests; refusing unverified pairing")
            train_sessions = {tuple(x)
                              for x in train_prov["session_ids"]}
            val_sessions = {tuple(x) for x in val_prov["session_ids"]}
            if train_sessions & val_sessions:
                raise ValueError(
                    "train and validation caches share sessions; "
                    "refusing contaminated pairing")
        return out[0], out[1]
    if data_root and manifest_path:
        manifest = bench_data_mod.load_manifest(manifest_path)
        splits = []
        for split in ("train", "val"):
            windows, meta = bench_data_mod.load_split_windows(
                data_root, manifest, split, jobs=jobs)
            split_data = {
                symbol: {"windows": windows[symbol],
                         "regimes": meta["regimes"][symbol]}
                for symbol in windows}
            _attach_identity(split_data, manifest, split, meta)
            splits.append(_check(split_data, split))
        return splits[0], splits[1]
    raise ValueError("pass cache_dir, or data_root plus manifest_path")


def _load_cache_without_manifest(path, split):
    """Exploratory cache load when no manifest file is at hand.

    Uses the same fail-closed validation as the manifest path
    (complete digest set, structural checks, split dates from
    session names); only the manifest-hash comparison is absent,
    which is why this path is exploratory only.
    """
    with np.load(path) as blob:
        prov = bench_data_mod.validate_cache_blob(blob, path, split)
        split_data = {}
        session_names = [s for _sym, s in prov["session_ids"]]
        for key in sorted({row[0] for row in prov["session_ids"]}):
            entry = {"windows": blob[key],
                     "regimes": blob[f"{key}__regime"],
                     "provenance": prov,
                     "split": split,
                     "input_mode": "exploratory",
                     "manifest_sha256": prov["manifest_sha256"],
                     "last_history_state": blob[f"{key}__last_state"]}
            sessions = [session_names[i]
                        for i in blob[f"{key}__session_idx"]]
            entry["window_ids"] = bench_data_mod.window_ids(
                key, sessions, blob[f"{key}__segment"],
                blob[f"{key}__target_start_ms"])
            entry["ordered_window_ids_hash"] = bench_data_mod.ordered_ids_hash(
                entry["window_ids"])
            entry["conditioning_hash"] = bench_data_mod.array_digest(entry["regimes"])
            split_data[key] = entry
    return split_data, prov


def fixture_windows(n=64, seed=0):
    """Tiny synthetic train/val splits for CPU smoke runs only."""
    rng = np.random.default_rng(seed)
    out = {}
    for split, count in (("train", n), ("val", max(n // 2, 8))):
        by_symbol = {}
        for s_i, symbol in enumerate(campaign_mod.REQUIRED_SYMBOLS):
            t = np.arange(bench_data_mod.WINDOW)
            base = np.sin(t / 9.0 + s_i)[:, None]
            x = rng.standard_normal((count, bench_data_mod.WINDOW, len(bench_data_mod.FEATURE_NAMES))) * 0.4
            x = x + base * rng.standard_normal((count, 1, len(bench_data_mod.FEATURE_NAMES))) * 0.3
            x[:, :, 1] = np.abs(x[:, :, 1]) + 0.4 + 0.2 * s_i
            x[:, :, 4] = np.tanh(x[:, :, 4])
            x[:, :, 7] = np.tanh(x[:, :, 7])
            x[:, :, 9] = np.tanh(x[:, :, 9])
            for i in (2, 3, 5, 6, 8, 10, 11):
                x[:, :, i] = np.abs(x[:, :, i]) + 2.0
            history = rng.standard_normal(
                (count, bench_data_mod.WINDOW, len(bench_data_mod.FEATURE_NAMES))) * 0.4
            history[:, :, 1] = np.abs(history[:, :, 1]) + 0.4 + 0.2 * s_i
            history[:, :, 4] = np.tanh(history[:, :, 4])
            history[:, :, 8] = np.abs(history[:, :, 8]) + 2.0
            by_symbol[symbol] = {"windows": x,
                                 "regimes": bench_data_mod.regime_summary(history),
                                 "input_mode": "fixture",
                                 "manifest_sha256": None}
        out[split] = by_symbol
    return out["train"], out["val"]


class WindowBatcher:
    """Deterministic seeded batches over pooled symbols.

    Each batch carries standardized target windows, symbol ids, and
    the standardized causal regime vector of each window, computed
    from the 60 seconds strictly before the target. Generation for
    evaluation conditions on validation causal regimes (paired);
    sample_regimes remains for train-sampled generation.
    """

    def __init__(self, train_split, normalizer, seed=0):
        self.symbols = sorted(train_split)
        self.windows = []
        self.symbol_ids = []
        self.regimes = []
        for sid, symbol in enumerate(self.symbols):
            entry = train_split[symbol]
            self.windows.append(normalizer.transform(entry["windows"]))
            self.symbol_ids.append(
                np.full(len(entry["windows"]), sid, dtype=np.int64))
            self.regimes.append(
                normalizer.transform_regime(entry["regimes"]))
        self.windows = np.concatenate(self.windows)
        self.symbol_ids = np.concatenate(self.symbol_ids)
        self.regimes = np.concatenate(self.regimes)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.windows)

    def batch(self, size, return_idx=False):
        idx = self.rng.integers(0, len(self.windows), size=size)
        out = (self.windows[idx], self.symbol_ids[idx],
               self.regimes[idx])
        return (*out, idx) if return_idx else out

    def sample_regimes(self, symbol, size, seed):
        """Train causal regime vectors for one symbol, seeded."""
        rng = np.random.default_rng(seed)
        sid = self.symbols.index(symbol)
        pool = self.regimes[self.symbol_ids == sid]
        idx = rng.integers(0, len(pool), size=size)
        return pool[idx]
