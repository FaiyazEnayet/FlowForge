# SPDX-License-Identifier: Apache-2.0
"""Fidelity, latency, and bootstrap confidence interval helpers.

Reuses FlowForge's authoritative depth-metrics-v3 scoring definitions
from ``flowforge.bench.metrics`` and optionally cross-checks against
the compiled ``lob-eval`` Rust binary when available.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Callable

import numpy as np

from ..bench import data as bench_data_mod
from ..bench.metrics import METRIC_REVISION, physical_consistency, score_windows

LOB_EVAL_BIN = Path(__file__).resolve().parents[2] / "lob-eval" / "target" / "release" / "lob-eval"


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate with percentile bootstrap confidence interval."""

    point: float
    low: float
    high: float
    confidence: float
    n_boot: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "point": round(self.point, 8),
            "low": round(self.low, 8),
            "high": round(self.high, 8),
            "confidence": self.confidence,
            "n_boot": self.n_boot,
        }


@dataclass(frozen=True)
class LatencyStats:
    """Wall-clock rollout latency normalized per 100 events (ms)."""

    mean_ms_per_100: float
    median_ms_per_100: float
    p95_ms_per_100: float
    min_ms_per_100: float
    max_ms_per_100: float
    samples_ms_per_100: tuple[float, ...]
    ci: BootstrapCI

    def to_dict(self) -> dict[str, object]:
        return {
            "mean_ms_per_100": round(self.mean_ms_per_100, 6),
            "median_ms_per_100": round(self.median_ms_per_100, 6),
            "p95_ms_per_100": round(self.p95_ms_per_100, 6),
            "min_ms_per_100": round(self.min_ms_per_100, 6),
            "max_ms_per_100": round(self.max_ms_per_100, 6),
            "n_samples": len(self.samples_ms_per_100),
            "ci": self.ci.to_dict(),
        }


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 400,
    confidence: float = 0.95,
    seed: int = 0,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> BootstrapCI:
    """Deterministic percentile bootstrap CI for a 1D sample array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires non-empty values")
    if not np.isfinite(arr).all():
        raise ValueError("bootstrap_ci received non-finite values")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")

    point = float(stat(arr))
    if arr.size == 1:
        return BootstrapCI(point=point, low=point, high=point, confidence=confidence, n_boot=n_boot)

    rng = np.random.default_rng(int(seed))
    draws = np.empty(n_boot, dtype=np.float64)
    n = arr.size
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draws[i] = float(stat(arr[idx]))

    alpha = 0.5 * (1.0 - confidence)
    low = float(np.quantile(draws, alpha))
    high = float(np.quantile(draws, 1.0 - alpha))
    low = min(low, point)
    high = max(high, point)
    return BootstrapCI(point=point, low=low, high=high, confidence=confidence, n_boot=n_boot)


def score_fidelity(real: np.ndarray, gen: np.ndarray) -> dict[str, object]:
    """Score generated windows against real windows using depth-metrics-v3."""
    real_arr = np.asarray(real, dtype=np.float64)
    gen_arr = np.asarray(gen, dtype=np.float64)
    if real_arr.ndim != 3 or gen_arr.ndim != 3:
        raise ValueError("score_fidelity expects 3D arrays (n, L, F)")
    if real_arr.shape[1:] != gen_arr.shape[1:]:
        raise ValueError(
            f"shape mismatch: real={real_arr.shape[1:]} vs gen={gen_arr.shape[1:]}"
        )
    if real_arr.shape[0] == 0 or gen_arr.shape[0] == 0:
        raise ValueError("score_fidelity requires non-empty real and gen arrays")
    if not (np.isfinite(real_arr).all() and np.isfinite(gen_arr).all()):
        raise ValueError("score_fidelity received non-finite values")

    scores = score_windows(real_arr, gen_arr)
    consistency = physical_consistency(gen_arr)
    return {
        "metric_revision": METRIC_REVISION,
        "composite": float(scores["composite"]),
        "marginal": float(scores["marginal"]),
        "temporal": float(scores["temporal"]),
        "conditional": float(scores["conditional"]),
        "validity": float(scores["validity"]),
        "physical_consistency": {k: float(v) for k, v in consistency.items()},
    }


def measure_rollout_latency(
    fn: Callable[[], np.ndarray],
    events_per_call: int,
    warmup: int = 2,
    repeats: int = 8,
    n_boot: int = 400,
    confidence: float = 0.95,
    seed: int = 0,
) -> LatencyStats:
    """Measure wall-clock latency normalized to milliseconds per 100 events."""
    if events_per_call <= 0:
        raise ValueError(f"events_per_call must be positive, got {events_per_call}")
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")

    for _ in range(warmup):
        fn()

    samples: list[float] = []
    scale = 100.0 / float(events_per_call)
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError(f"invalid elapsed latency {elapsed_ms}")
        samples.append(elapsed_ms * scale)

    arr = np.asarray(samples, dtype=np.float64)
    ci = bootstrap_ci(arr, n_boot=n_boot, confidence=confidence, seed=seed, stat=np.median)
    return LatencyStats(
        mean_ms_per_100=float(np.mean(arr)),
        median_ms_per_100=float(np.median(arr)),
        p95_ms_per_100=float(np.quantile(arr, 0.95)),
        min_ms_per_100=float(np.min(arr)),
        max_ms_per_100=float(np.max(arr)),
        samples_ms_per_100=tuple(float(v) for v in arr),
        ci=ci,
    )


def verify_lob_eval_parity(
    real: np.ndarray,
    gen: np.ndarray,
    tol: float = 1e-9,
) -> dict[str, object]:
    """Cross-check depth-metrics-v3 scores against Rust lob-eval if built."""
    if not LOB_EVAL_BIN.exists():
        return {"available": False, "passed": None, "reason": "lob-eval binary not built"}

    py_scores = score_windows(real, gen)
    with tempfile.TemporaryDirectory() as tmp:
        real_csv = Path(tmp) / "real.csv"
        gen_csv = Path(tmp) / "gen.csv"
        for path, arr in ((real_csv, real), (gen_csv, gen)):
            rows = ["window_id,step," + ",".join(bench_data_mod.FEATURE_NAMES)]
            for w in range(arr.shape[0]):
                for t in range(arr.shape[1]):
                    vals = ",".join(f"{float(v):.12g}" for v in arr[w, t])
                    rows.append(f"{w},{t},{vals}")
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(LOB_EVAL_BIN), "depth-score", "--real", str(real_csv), "--gen", str(gen_csv)],
            check=True,
            capture_output=True,
            text=True,
        )
        rust_scores = json.loads(proc.stdout)

    max_diff = max(
        abs(float(py_scores[k]) - float(rust_scores[k]))
        for k in ("composite", "marginal", "temporal", "conditional", "validity")
    )
    return {
        "available": True,
        "passed": bool(max_diff <= tol),
        "max_abs_diff": float(max_diff),
        "tol": float(tol),
    }
