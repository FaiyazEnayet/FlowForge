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

from ..bench.data import (EXTRACTION_REVISION, FEATURE_NAMES,
                          REGIME_NAMES, WINDOW, array_digest,
                          canonical_json_sha256, load_manifest,
                          load_split_windows, manifest_sha256,
                          ordered_ids_hash, regime_summary,
                          split_sessions, window_ids)

SYMBOLS = ("BTCUSDT", "ETHUSDT")
__all__ = ["SYMBOLS", "REGIME_NAMES", "regime_summary", "Normalizer",
           "physical_projection", "load_train_val", "fixture_windows",
           "WindowBatcher", "split_windows", "split_regimes"]


def split_windows(split):
    return {symbol: entry["windows"] for symbol, entry in split.items()}


def split_regimes(split):
    return {symbol: entry["regimes"] for symbol, entry in split.items()}


def split_fingerprint(split):
    """Content fingerprint of a split: array digests plus provenance."""
    payload = {}
    for symbol in sorted(split):
        entry = split[symbol]
        payload[symbol] = {
            "windows": array_digest(entry["windows"]),
            "regimes": array_digest(entry["regimes"]),
            "provenance_manifest_sha256": entry.get(
                "provenance", {}).get("manifest_sha256"),
            "ordered_window_ids_hash": entry.get(
                "ordered_window_ids_hash"),
        }
    return canonical_json_sha256(payload)


def normalizer_fingerprint(normalizer):
    return canonical_json_sha256(normalizer.to_dict())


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
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    w[:, :, idx["spread_bps"]] = np.abs(w[:, :, idx["spread_bps"]]) + 1e-4
    for name in ("imbalance5", "imbalance20", "signed_volume_ratio"):
        w[:, :, idx[name]] = np.clip(w[:, :, idx[name]], -1.0, 1.0)
    for name in ("log_bid_depth5", "log_ask_depth5", "log_bid_depth20",
                 "log_ask_depth20", "log_trade_count", "log_trade_volume",
                 "log_depth_updates"):
        w[:, :, idx[name]] = np.maximum(w[:, :, idx[name]], 0.0)
    return w


def _check(split_data, split):
    for symbol, entry in split_data.items():
        w, r = entry["windows"], entry["regimes"]
        if w.ndim != 3 or w.shape[1] != WINDOW or w.shape[2] != len(FEATURE_NAMES):
            raise ValueError(
                f"{split} {symbol} windows shape {w.shape}, expected "
                f"(n, {WINDOW}, {len(FEATURE_NAMES)})")
        if r.shape != (len(w), len(REGIME_NAMES)):
            raise ValueError(
                f"{split} {symbol} regimes shape {r.shape}, expected "
                f"({len(w)}, {len(REGIME_NAMES)}) causal regimes")
        if not np.isfinite(w).all() or not np.isfinite(r).all():
            raise ValueError(f"{split} {symbol} contains nonfinite values")
    return split_data


def _attach_identity(split_data, manifest, split, meta):
    rows = split_sessions(manifest, split)
    session_names = [r["session"] for r in rows]
    for symbol, entry in split_data.items():
        wm = meta["window_meta"][symbol]
        sessions = [session_names[i] for i in wm["session_idx"]]
        entry["window_ids"] = window_ids(
            symbol, sessions, wm["segment_ids"], wm["target_start_ms"])
        entry["ordered_window_ids_hash"] = ordered_ids_hash(
            entry["window_ids"])
        entry["conditioning_hash"] = array_digest(entry["regimes"])
        entry["provenance"] = meta["provenance"]
        entry["last_history_state"] = meta["last_history_state"][symbol]
    return split_data


def load_train_val(cache_dir=None, data_root=None, manifest_path=None,
                   jobs=1):
    """Return (train_split, val_split) with causal regimes.

    Cache mode reads train-w60-causal.npz / val-w60-causal.npz and
    enforces embedded provenance: split identity, extraction
    revision, feature schema, session list, and array digests.
    When manifest_path is also given, caches must match that exact
    manifest; without it, train and validation caches must still
    share one manifest hash and disjoint session lists, so a
    validation cache copied into the training slot is rejected.
    There is deliberately no test argument.
    """
    if cache_dir:
        manifest = load_manifest(manifest_path) if manifest_path \
            else None
        out = []
        provenances = []
        for split in ("train", "val"):
            path = os.path.join(cache_dir, f"{split}-w{WINDOW}-causal.npz")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"missing causal feature cache {path}; run the "
                    "benchmark CLI with --cache-dir first, or pass "
                    "--data-root/--manifest")
            if manifest is not None:
                windows, meta = load_split_windows(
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
        manifest = load_manifest(manifest_path)
        splits = []
        for split in ("train", "val"):
            windows, meta = load_split_windows(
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
    """Cache load when no manifest file is at hand (PC runbook).

    Provenance is still mandatory: split identity, revision, schema,
    session dates, and digests are verified from the embedded
    record, and the caller cross-checks train against validation.
    """
    import json as _json

    from ..bench.data import (PROVENANCE_SCHEMA, SPLIT_UTC_DATES,
                              feature_schema_hash)
    with np.load(path) as blob:
        if "__provenance_json" not in blob.files:
            raise ValueError(
                f"cache {path} has no provenance record; delete it "
                "and re-extract")
        prov = _json.loads(bytes(blob["__provenance_json"]).decode())
        checks = {
            "schema": PROVENANCE_SCHEMA,
            "extraction_revision": EXTRACTION_REVISION,
            "split": split,
            "window": WINDOW,
            "feature_schema_hash": feature_schema_hash(),
        }
        for key, want in checks.items():
            if prov.get(key) != want:
                raise ValueError(
                    f"cache {path} provenance mismatch on {key}: "
                    f"{prov.get(key)!r} vs {want!r}")
        for key, digest in prov.get("array_digests", {}).items():
            if key not in blob.files \
                    or array_digest(blob[key]) != digest:
                raise ValueError(
                    f"cache {path} array {key} digest mismatch")
        # Session ids encode start dates; verify split dates.
        allowed = SPLIT_UTC_DATES.get(split, ())
        for _symbol, session in prov["session_ids"]:
            stamp = session.split("-")[1] if "-" in session else ""
            if not (len(stamp) == 8 and stamp.isdigit()):
                continue
            date = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
            if allowed and date not in allowed:
                raise ValueError(
                    f"cache {path} session {session} date {date} "
                    f"outside frozen {split} dates")
        split_data = {}
        session_names = [s for _sym, s in prov["session_ids"]]
        for key in blob.files:
            if "__" in key:
                continue
            entry = {"windows": blob[key],
                     "regimes": blob[f"{key}__regime"],
                     "provenance": prov,
                     "last_history_state": blob[f"{key}__last_state"]}
            sessions = [session_names[i]
                        for i in blob[f"{key}__session_idx"]]
            entry["window_ids"] = window_ids(
                key, sessions, blob[f"{key}__segment"],
                blob[f"{key}__target_start_ms"])
            entry["ordered_window_ids_hash"] = ordered_ids_hash(
                entry["window_ids"])
            entry["conditioning_hash"] = array_digest(entry["regimes"])
            split_data[key] = entry
    return split_data, prov


def fixture_windows(n=64, seed=0):
    """Tiny synthetic train/val splits for CPU smoke runs only."""
    rng = np.random.default_rng(seed)
    out = {}
    for split, count in (("train", n), ("val", max(n // 2, 8))):
        by_symbol = {}
        for s_i, symbol in enumerate(SYMBOLS):
            t = np.arange(WINDOW)
            base = np.sin(t / 9.0 + s_i)[:, None]
            x = rng.standard_normal((count, WINDOW, len(FEATURE_NAMES))) * 0.4
            x = x + base * rng.standard_normal((count, 1, len(FEATURE_NAMES))) * 0.3
            x[:, :, 1] = np.abs(x[:, :, 1]) + 0.4 + 0.2 * s_i
            x[:, :, 4] = np.tanh(x[:, :, 4])
            x[:, :, 7] = np.tanh(x[:, :, 7])
            x[:, :, 9] = np.tanh(x[:, :, 9])
            for i in (2, 3, 5, 6, 8, 10, 11):
                x[:, :, i] = np.abs(x[:, :, i]) + 2.0
            history = rng.standard_normal(
                (count, WINDOW, len(FEATURE_NAMES))) * 0.4
            history[:, :, 1] = np.abs(history[:, :, 1]) + 0.4 + 0.2 * s_i
            history[:, :, 4] = np.tanh(history[:, :, 4])
            history[:, :, 8] = np.abs(history[:, :, 8]) + 2.0
            by_symbol[symbol] = {"windows": x,
                                 "regimes": regime_summary(history)}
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
