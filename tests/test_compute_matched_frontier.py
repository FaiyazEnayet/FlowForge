# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the compute-matched architecture frontier benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from flowforge.bench import data as bench_data_mod
from flowforge.bench.metrics import METRIC_REVISION
from flowforge.frontier import (
    ARCHITECTURES,
    FrontierConfig,
    bootstrap_ci,
    build_adapter,
    compute_pareto_frontier,
    decode_factorized_depth,
    encode_factorized_depth,
    estimate_model_forward_flops,
    estimate_rollout_flops,
    format_markdown_report,
    match_compute_budget,
    measure_rollout_latency,
    run_frontier_benchmark,
    score_fidelity,
    write_report_files,
)
from flowforge.frontier.adapters import default_candidate_configs


class TestFlopAccounting:
    def test_linear_flops_exact(self):
        layer = nn.Linear(10, 4, bias=True)
        b = estimate_model_forward_flops(layer, seq_len=5, batch_size=1)
        expected = 2 * 10 * 4 * 5 + 4 * 5
        assert b.linear_flops == expected
        assert b.total_flops == expected

    def test_conv1d_flops_exact(self):
        layer = nn.Conv1d(3, 8, kernel_size=3, padding=1, bias=False)
        b = estimate_model_forward_flops(layer, seq_len=12, batch_size=2)
        expected = 2 * (12 * 8 * 3 * 3) * 2
        assert b.conv1d_flops == expected
        assert b.total_flops == expected

    def test_gru_flops_positive_and_monotone(self):
        small = nn.GRU(16, 32, batch_first=True)
        large = nn.GRU(16, 64, batch_first=True)
        bs = estimate_model_forward_flops(small, seq_len=60)
        bl = estimate_model_forward_flops(large, seq_len=60)
        assert bs.gru_flops > 0
        assert bl.gru_flops > bs.gru_flops

    def test_rollout_flops_scale_with_nfe(self):
        adapter = build_adapter(
            "flow_matching",
            {"channels": 16, "blocks": 1, "cond_dim": 32, "steps": 4},
            seed=0,
        )
        b4, total4 = estimate_rollout_flops(
            "flow_matching", adapter.model, seq_len=60, nfe_steps=4, rollout_events=100
        )
        b8, total8 = estimate_rollout_flops(
            "flow_matching", adapter.model, seq_len=60, nfe_steps=8, rollout_events=100
        )
        assert b8.total_flops == 2 * b4.total_flops
        assert total8 == 2 * total4
        assert b4.nfe == 4
        assert b8.nfe == 8

    def test_invalid_inputs_fail_closed(self):
        layer = nn.Linear(4, 4)
        with pytest.raises(ValueError):
            estimate_model_forward_flops(layer, seq_len=0)
        with pytest.raises(ValueError):
            estimate_model_forward_flops(layer, seq_len=10, batch_size=0)
        with pytest.raises(ValueError):
            estimate_rollout_flops("unknown_arch", layer, seq_len=60, nfe_steps=1)

    def test_budget_matching_selects_closest_within_tolerance(self):
        target = 25_000_000
        match = match_compute_budget(
            arch="autoregressive_gru",
            target_flops_per_100=target,
            candidate_configs=default_candidate_configs("autoregressive_gru"),
            builder=lambda c: (
                build_adapter("autoregressive_gru", c, seed=0).model,
                bench_data_mod.WINDOW,
            ),
            max_rel_error=0.35,
        )
        assert match.target_flops_per_100 == target
        assert match.rel_error <= 0.35
        assert match.param_count > 0

    def test_budget_matching_fails_closed_when_infeasible(self):
        with pytest.raises(ValueError, match="could not match budget"):
            match_compute_budget(
                arch="autoregressive_gru",
                target_flops_per_100=100,
                candidate_configs=[{"hidden": 32, "n_components": 2}],
                builder=lambda c: (
                    build_adapter("autoregressive_gru", c, seed=0).model,
                    bench_data_mod.WINDOW,
                ),
                max_rel_error=0.10,
            )


class TestAdapters:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_adapter_deterministic_generation(self, arch: str):
        cfg = default_candidate_configs(arch)[0]
        adapter = build_adapter(arch, cfg, seed=7)
        sym = torch.zeros(4, dtype=torch.long)
        reg = torch.zeros(4, len(bench_data_mod.REGIME_NAMES), dtype=torch.float32)

        out1 = adapter.generate(sym, reg, seed=42)
        out2 = adapter.generate(sym, reg, seed=42)
        assert out1.shape == (4, bench_data_mod.WINDOW, bench_data_mod.N_FEATURES)
        assert np.isfinite(out1).all()
        np.testing.assert_allclose(out1, out2, rtol=0.0, atol=0.0)

    def test_factorized_depth_consistency(self):
        rng = np.random.default_rng(123)
        raw = rng.standard_normal((6, bench_data_mod.WINDOW, bench_data_mod.N_FEATURES))
        enc = encode_factorized_depth(raw)
        dec = decode_factorized_depth(enc)
        assert np.isfinite(dec).all()
        assert (dec[:, :, 1] > 0).all()
        for bid_idx, ask_idx, imb_idx in ((2, 3, 4), (5, 6, 7)):
            bid = np.exp(dec[:, :, bid_idx])
            ask = np.exp(dec[:, :, ask_idx])
            implied = (bid - ask) / (bid + ask)
            np.testing.assert_allclose(dec[:, :, imb_idx], implied, atol=1e-6)


class TestMetricsAndBootstrap:
    def test_bootstrap_ci_deterministic_and_ordered(self):
        vals = np.array([1.2, 1.5, 1.1, 1.8, 1.4, 1.3], dtype=np.float64)
        ci1 = bootstrap_ci(vals, n_boot=300, confidence=0.95, seed=11)
        ci2 = bootstrap_ci(vals, n_boot=300, confidence=0.95, seed=11)
        assert ci1 == ci2
        assert ci1.low <= ci1.point <= ci1.high

    def test_bootstrap_ci_rejects_invalid_inputs(self):
        with pytest.raises(ValueError):
            bootstrap_ci(np.array([]))
        with pytest.raises(ValueError):
            bootstrap_ci(np.array([1.0, float("nan")]))
        with pytest.raises(ValueError):
            bootstrap_ci(np.array([1.0, 2.0]), n_boot=0)
        with pytest.raises(ValueError):
            bootstrap_ci(np.array([1.0, 2.0]), confidence=1.0)

    def test_score_fidelity_uses_depth_metrics_v3(self):
        rng = np.random.default_rng(0)
        real = np.abs(rng.standard_normal((8, bench_data_mod.WINDOW, bench_data_mod.N_FEATURES)))
        real[:, :, 4] = np.clip(real[:, :, 4] - 0.5, -1.0, 1.0)
        real[:, :, 7] = np.clip(real[:, :, 7] - 0.5, -1.0, 1.0)
        real[:, :, 9] = np.clip(real[:, :, 9] - 0.5, -1.0, 1.0)
        out = score_fidelity(real, real.copy())
        assert out["metric_revision"] == METRIC_REVISION
        assert math.isclose(float(out["composite"]), 0.0, abs_tol=1e-9)

    def test_measure_rollout_latency_normalizes_per_100(self):
        stats = measure_rollout_latency(
            fn=lambda: np.zeros((2, 50, 12)),
            events_per_call=100,
            warmup=1,
            repeats=4,
            n_boot=100,
            seed=3,
        )
        assert len(stats.samples_ms_per_100) == 4
        assert stats.min_ms_per_100 <= stats.median_ms_per_100 <= stats.max_ms_per_100
        assert stats.ci.low <= stats.ci.point <= stats.ci.high


class TestRunnerAndPareto:
    def test_pareto_frontier_dominance(self):
        pts = [
            ("a", 0.2, 1.0),  # Pareto optimal
            ("b", 0.1, 2.5),  # Pareto optimal
            ("c", 0.3, 1.5),  # Dominated by a
            ("d", 0.2, 3.0),  # Dominated by a and b
        ]
        assert compute_pareto_frontier(pts) == {"a", "b"}

    def test_config_validation_fails_closed(self):
        with pytest.raises(ValueError):
            FrontierConfig(target_flops_per_100=0).validate()
        with pytest.raises(ValueError):
            FrontierConfig(architectures=("bogus",)).validate()
        with pytest.raises(ValueError):
            FrontierConfig(max_budget_rel_error=1.5).validate()

    def test_end_to_end_runner_and_outputs(self, tmp_path: Path):
        cfg = FrontierConfig(
            target_flops_per_100=20_000_000,
            max_budget_rel_error=0.35,
            architectures=("flow_matching", "autoregressive_gru"),
            n_fixture_windows=16,
            eval_windows=6,
            train_steps=1,
            warmup_runs=0,
            latency_repeats=2,
            n_boot=50,
            gen_seeds=(0, 100),
            seed=5,
        )
        report = run_frontier_benchmark(cfg)
        assert report.metric_revision == METRIC_REVISION
        assert report.data_mode == "fixture"
        assert len(report.results) == 2
        assert any(r.on_pareto_frontier for r in report.results)

        json_path, md_path = write_report_files(report, tmp_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        md = md_path.read_text(encoding="utf-8")
        assert payload["schema"] == "flowforge-compute-matched-frontier-v1"
        assert len(payload["results"]) == 2
        assert "\u2014" not in md
        assert format_markdown_report(report) == md
