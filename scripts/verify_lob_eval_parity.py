"""Verify numerical parity between Rust lob-eval and FlowForge Python reference math."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flowforge.bench import data as depth_data
from flowforge.bench.metrics import score_windows
from flowforge.evaluation.bootstrap import (
    block_summary,
    paired_stratified_bootstrap,
    segment_aware_blocks,
)
from flowforge.evaluation.scoring import (
    exact_weighted_crps,
    exact_weighted_energy,
    fair_crps,
    fair_energy_scores,
    reassignment_advantage,
)

BIN = ROOT / "lob-eval" / "target" / "release" / "lob-eval"
TOL = 1e-10


def make_windows(n_windows: int, steps: int, seed: int, shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((n_windows, steps, depth_data.N_FEATURES), dtype=np.float64)
    for w in range(n_windows):
        for t in range(steps):
            ret = 0.0 if rng.random() < 0.6 else rng.normal(shift, 1.5)
            spread = 1.0 + rng.exponential(1.2) + abs(shift) * 0.1
            b5 = 50.0 + rng.uniform(0.0, 120.0)
            a5 = 50.0 + rng.uniform(0.0, 120.0)
            imb5 = (b5 - a5) / (b5 + a5 + 1e-12)
            b20 = b5 + 100.0 + rng.uniform(0.0, 200.0)
            a20 = a5 + 100.0 + rng.uniform(0.0, 200.0)
            imb20 = (b20 - a20) / (b20 + a20 + 1e-12)
            tc_raw = int(rng.poisson(2.0))
            if tc_raw == 0:
                tc, tv, svr = 0.0, 0.0, 0.0
            else:
                tc = math.log1p(tc_raw)
                tv = math.log1p(rng.uniform(1.0, 20.0))
                svr = rng.uniform(-1.0, 1.0)
            du = math.log1p(rng.uniform(1.0, 15.0))
            out[w, t] = [
                ret,
                spread,
                math.log1p(b5),
                math.log1p(a5),
                imb5,
                math.log1p(b20),
                math.log1p(a20),
                imb20,
                tc,
                svr,
                tv,
                du,
            ]
    return out


def assert_close(label: str, rust_val: float, py_val: float, tol: float = TOL) -> float:
    err = abs(float(rust_val) - float(py_val))
    if not (math.isfinite(err) and err <= tol):
        raise AssertionError(f"{label} mismatch: rust={rust_val} python={py_val} abs_err={err}")
    return err


def main() -> None:
    if not BIN.exists():
        raise FileNotFoundError(f"Release binary not found at {BIN}. Run cargo build --release first.")

    max_err = 0.0
    real = make_windows(40, depth_data.WINDOW, seed=101)
    gen = make_windows(40, depth_data.WINDOW, seed=202, shift=0.25)

    t0 = time.perf_counter()
    py_score = score_windows(real, gen)
    py_ms = (time.perf_counter() - t0) * 1000.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        real_path = tmp_path / "real.json"
        gen_path = tmp_path / "gen.json"
        real_path.write_text(json.dumps(real.tolist()))
        gen_path.write_text(json.dumps(gen.tolist()))

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(BIN), "score", "--real", str(real_path), "--gen", str(gen_path), "--steps", str(depth_data.WINDOW)],
            check=True,
            capture_output=True,
            text=True,
        )
        rust_cli_ms = (time.perf_counter() - t0) * 1000.0
        rs_score = json.loads(proc.stdout)

        for key in ("composite", "marginal", "temporal", "conditional", "validity"):
            max_err = max(max_err, assert_close(f"score.{key}", rs_score[key], py_score[key]))

        assert rs_score["estimable"] == py_score["estimable"]
        assert rs_score["metric_revision"] == py_score["metric_revision"]

        for feat, val in py_score["detail"]["marginal_per_feature"].items():
            max_err = max(
                max_err,
                assert_close(f"marginal.{feat}", rs_score["detail"]["marginal_per_feature"][feat], val),
            )
        for series, val in py_score["detail"]["temporal_per_series"].items():
            if series == "degenerate_correlations":
                continue
            max_err = max(
                max_err,
                assert_close(f"temporal.{series}", rs_score["detail"]["temporal_per_series"][series], val),
            )
        for key in ("spread_by_vol_tercile", "lead_correlations", "responsiveness_proxy"):
            max_err = max(
                max_err,
                assert_close(
                    f"conditional.{key}",
                    rs_score["detail"]["conditional_components"][key],
                    py_score["detail"]["conditional_components"][key],
                ),
            )
        for key, val in py_score["detail"]["validity_rates"].items():
            max_err = max(
                max_err,
                assert_close(f"validity.{key}", rs_score["detail"]["validity_rates"][key], val),
            )
        for key, val in py_score["detail"]["physical_consistency"].items():
            max_err = max(
                max_err,
                assert_close(
                    f"consistency.{key}",
                    rs_score["detail"]["physical_consistency"][key],
                    val,
                ),
            )

        # Conditional scoring parity
        rng = np.random.default_rng(7)
        obs = rng.normal(size=(8, 3))
        fc = rng.normal(size=(8, 6, 3))
        perm = [1, 2, 3, 4, 5, 6, 7, 0]
        w_obs = rng.normal(size=(3,))
        w_sup = rng.normal(size=(5, 3))
        w_raw = rng.uniform(0.1, 1.0, size=(5,))
        w_weights = w_raw / w_raw.sum()

        cond_path = tmp_path / "cond.json"
        cond_path.write_text(
            json.dumps(
                {
                    "observations": obs.tolist(),
                    "forecasts": fc.tolist(),
                    "permutation": perm,
                    "weighted_observation": w_obs.tolist(),
                    "weighted_support": w_sup.tolist(),
                    "weighted_weights": w_weights.tolist(),
                }
            )
        )
        cond_proc = subprocess.run(
            [str(BIN), "conditional", str(cond_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        rs_cond = json.loads(cond_proc.stdout)

        for i, v in enumerate(fair_energy_scores(obs, fc)):
            max_err = max(max_err, assert_close(f"fair_energy[{i}]", rs_cond["fair_energy_scores"][i], v))
        py_crps = fair_crps(obs, fc)
        for i in range(py_crps.shape[0]):
            for d in range(py_crps.shape[1]):
                max_err = max(max_err, assert_close(f"fair_crps[{i},{d}]", rs_cond["fair_crps"][i][d], py_crps[i, d]))
        for i, v in enumerate(reassignment_advantage(obs, fc, perm)):
            max_err = max(max_err, assert_close(f"reassignment[{i}]", rs_cond["reassignment_advantage"][i], v))
        max_err = max(
            max_err,
            assert_close(
                "exact_weighted_energy",
                rs_cond["exact_weighted_energy"],
                exact_weighted_energy(w_obs, w_sup, w_weights),
            ),
        )
        for d, v in enumerate(exact_weighted_crps(w_obs, w_sup, w_weights)):
            max_err = max(max_err, assert_close(f"exact_weighted_crps[{d}]", rs_cond["exact_weighted_crps"][d], v))

        # Bootstrap point estimate and block summary parity
        ts_ms = [0.0, 1000.0, 60_000.0, 61_000.0, 120_000.0, 121_000.0]
        seg_ids = [0, 0, 0, 1, 1, 1]
        py_keys = segment_aware_blocks(ts_ms, seg_ids, 1.0)
        py_bs = block_summary(py_keys)
        strata = [
            {
                "blocks": py_keys.tolist(),
                "generator": [1.0, 1.2, 0.9, 1.1, 0.8, 1.3],
                "comparators": {"base": [2.0, 2.1, 1.8, 2.2, 1.9, 2.4]},
            }
        ]
        py_boot = paired_stratified_bootstrap(strata, reps=200, seed=0)

        boot_path = tmp_path / "boot.json"
        boot_path.write_text(
            json.dumps(
                {
                    "reps": 200,
                    "seed": 0,
                    "strata": strata,
                    "timestamps_ms": ts_ms,
                    "segment_ids": seg_ids,
                    "block_minutes": 1.0,
                }
            )
        )
        boot_proc = subprocess.run(
            [str(BIN), "bootstrap", str(boot_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        rs_boot = json.loads(boot_proc.stdout)
        max_err = max(max_err, assert_close("bootstrap.point", rs_boot["base"]["point"], py_boot["base"]["point"]))
        assert rs_boot["block_summary"]["n_blocks"] == py_bs["n_blocks"]
        assert rs_boot["block_summary"]["singleton_blocks"] == py_bs["singleton_blocks"]

        # Built-in Rust compute-only benchmark (no JSON parsing overhead)
        bench_proc = subprocess.run(
            [str(BIN), "bench", "40"],
            check=True,
            capture_output=True,
            text=True,
        )
        rs_bench = json.loads(bench_proc.stdout)

    print(
        json.dumps(
            {
                "status": "ok",
                "max_abs_err": max_err,
                "tolerance": TOL,
                "python_score_windows_ms": round(py_ms, 3),
                "rust_cli_with_json_io_ms": round(rust_cli_ms, 3),
                "rust_compute_only_ms": round(rs_bench["elapsed_ms"], 3),
                "rust_compute_rows_per_sec": round(rs_bench["rows_per_sec"], 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
