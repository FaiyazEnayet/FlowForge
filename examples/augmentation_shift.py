"""Synthetic augmentation under regime shift (FL5), fixture run.

Trains one fixed utility task (spread_widen_30s) on three fixed-size
arms, real-only, synthetic-only and real-plus-synthetic, with equal
total rows and identical tuning, and scores them on unseen sessions
from a shifted regime: balanced accuracy and Brier with session
bootstrap intervals, the per-session augmentation harm rate, and
OOD-conditioned generation diagnostics by lookback-volatility regime.

The committed run is a DECLARED FIXTURE. Raw multi-session recordings
are not committed to this repo (data/ood_manifest.json records hashes
and counts only), so no real-data number is claimed here. The fixture
generator is a jittered resample of the fixture train windows; the
same `augmentation_shift_report` accepts real windows and windows
from any generator (DDPM, VAE, chunk-copy) when recordings are
available locally, using only train-pool days for training and
generation and session-disjoint unseen days for scoring. Fixture
numbers are not comparable to any real-data number in this repo.

No trading-outcome or causal claim is made: this diagnoses whether
augmentation preserves conditional structure under shift.

Usage: PYTHONPATH=. python examples/augmentation_shift.py
Writes examples/augmentation_shift_results.json.
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flowforge.data import FEATURE_NAMES, WINDOW
from flowforge.evaluate import augmentation_shift_report

J = {n: FEATURE_NAMES.index(n) for n in FEATURE_NAMES}
SEED = 7
BUDGET = 240
EPOCHS = 300
N_BOOT = 500
OUT = os.path.join(os.path.dirname(__file__),
                   "augmentation_shift_results.json")


def fixture_windows(n_sessions, per_session, seed, widen_prob, vol):
    """Physical-unit fixture windows with known conditional structure:
    the feature-half spread trend predicts spread widening with
    probability `widen_prob`; `vol` sets the return-noise regime."""
    rng = np.random.default_rng(seed)
    n = n_sessions * per_session
    x = np.zeros((n, WINDOW, len(FEATURE_NAMES)))
    x[:, :, J["log_spread_bps"]] = np.log1p(5.0)
    x[:, :, J["log_trade_count"]] = np.log1p(2.0)
    x[:, :, J["log_ret"]] = rng.normal(0, vol, (n, WINDOW))
    x[:, :, J["imbalance"]] = rng.normal(0, 0.2, (n, WINDOW))
    trend_up = rng.random(n) < 0.5
    x[trend_up, 15:30, J["log_spread_bps"]] += 0.4
    x[~trend_up, 15:30, J["log_spread_bps"]] -= 0.2
    widen = np.where(rng.random(n) < widen_prob, trend_up, ~trend_up)
    x[widen, 30:, J["log_spread_bps"]] += 0.6
    x[~widen, 30:, J["log_spread_bps"]] -= 0.1
    sessions = np.repeat([f"fixture-{seed}-{i}"
                          for i in range(n_sessions)], per_session)
    return x, sessions


def fixture_synthetic(real_train, n, seed):
    """Declared fixture generator: jittered resample of train windows.
    Conditioning label is the source window's lookback-vol regime."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(real_train), n)
    syn = real_train[idx] + rng.normal(0, 0.02, (n, WINDOW,
                                                  len(FEATURE_NAMES)))
    vol = real_train[:, :30, J["log_ret"]].std(axis=1)
    threshold = float(np.median(vol))
    conditioning = np.where(vol[idx] > threshold,
                            "high_vol", "low_vol")
    return syn, conditioning


def _clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def main() -> None:
    real_train, train_sessions = fixture_windows(
        8, 40, seed=11, widen_prob=0.75, vol=0.001)
    synthetic, conditioning = fixture_synthetic(real_train, 320, seed=12)
    # Unseen sessions: shifted regime (higher volatility, weaker
    # trend-to-widening link), disjoint session ids by construction.
    unseen, unseen_sessions = fixture_windows(
        6, 40, seed=13, widen_prob=0.60, vol=0.004)
    rep = augmentation_shift_report(
        real_train, synthetic, unseen,
        train_session_ids=train_sessions,
        unseen_session_ids=unseen_sessions,
        task="spread_widen_30s", budget=BUDGET, real_fraction=0.5,
        seed=SEED, epochs=EPOCHS, n_boot=N_BOOT,
        data_label="fixture",
        synthetic_conditioning=conditioning)
    rep["fixture"] = {
        "generator": "jittered resample of fixture train windows",
        "train_sessions": 8, "windows_per_train_session": 40,
        "unseen_sessions": 6, "windows_per_unseen_session": 40,
        "train_widen_prob": 0.75, "unseen_widen_prob": 0.60,
        "train_vol": 0.001, "unseen_vol": 0.004,
        "comparability": ("fixture numbers only; not comparable to "
                          "real-data numbers elsewhere in this repo"),
    }
    with open(OUT, "w") as f:
        json.dump(_clean(rep), f, indent=2, sort_keys=True)
        f.write("\n")
    for name, arm in rep["arms"].items():
        print(f"{name}: n_real={arm['n_real']} "
              f"n_synthetic={arm['n_synthetic']} "
              f"balanced_accuracy={arm['balanced_accuracy']:.3f} "
              f"brier={arm['brier']:.4f} "
              f"brier_ci=[{arm['brier_ci']['ci'][0]:.4f}, "
              f"{arm['brier_ci']['ci'][1]:.4f}]")
    harm = rep["augmentation_harm"]
    print(f"brier harm rate: {harm['brier_harm_rate']:.3f} over "
          f"{harm['n_unseen_sessions']} unseen sessions")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
