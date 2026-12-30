# SPDX-License-Identifier: Apache-2.0
"""Deterministic runner and reporting for compute-matched frontier benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..bench import data as bench_data_mod
from ..bench.metrics import METRIC_REVISION
from ..depth_models.data import fixture_windows
from .adapters import (
    ARCHITECTURES,
    build_adapter,
    default_candidate_configs,
)
from .flops import BudgetMatchResult, match_compute_budget
from .metrics import (
    BootstrapCI,
    LatencyStats,
    bootstrap_ci,
    measure_rollout_latency,
    score_fidelity,
    verify_lob_eval_parity,
)


@dataclass(frozen=True)
class FrontierConfig:
    """Configuration for a locked compute-budget frontier run."""

    target_flops_per_100: int = 40_000_000
    max_budget_rel_error: float = 0.30
    architectures: tuple[str, ...] = ARCHITECTURES
    n_fixture_windows: int = 32
    eval_windows: int = 16
    train_steps: int = 4
    lr: float = 1e-3
    warmup_runs: int = 1
    latency_repeats: int = 6
    n_boot: int = 200
    confidence: float = 0.95
    seed: int = 0
    gen_seeds: tuple[int, ...] = (0, 100, 200)
    run_lob_eval_check: bool = False

    def validate(self) -> None:
        if self.target_flops_per_100 <= 0:
            raise ValueError("target_flops_per_100 must be positive")
        if not (0.0 < self.max_budget_rel_error <= 1.0):
            raise ValueError("max_budget_rel_error must lie in (0, 1]")
        if not self.architectures:
            raise ValueError("architectures must not be empty")
        unknown = [a for a in self.architectures if a not in ARCHITECTURES]
        if unknown:
            raise ValueError(f"unknown architectures: {unknown}")
        if self.n_fixture_windows < 16:
            raise ValueError("n_fixture_windows must be at least 16")
        if self.eval_windows < 4:
            raise ValueError("eval_windows must be at least 4")
        if self.train_steps < 0:
            raise ValueError("train_steps must be non-negative")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if self.warmup_runs < 0 or self.latency_repeats <= 0:
            raise ValueError("warmup_runs >= 0 and latency_repeats > 0 required")
        if self.n_boot <= 0 or not (0.0 < self.confidence < 1.0):
            raise ValueError("invalid bootstrap settings")
        if not self.gen_seeds:
            raise ValueError("gen_seeds must not be empty")


@dataclass(frozen=True)
class ArchitectureResult:
    """Measured fidelity and latency results for one matched architecture."""

    arch: str
    budget_match: BudgetMatchResult
    fidelity: dict[str, object]
    composite_ci: BootstrapCI
    latency: LatencyStats
    train_losses: tuple[float, ...]
    on_pareto_frontier: bool = False
    lob_eval_parity: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "arch": self.arch,
            "on_pareto_frontier": self.on_pareto_frontier,
            "budget_match": self.budget_match.to_dict(),
            "fidelity": self.fidelity,
            "composite_ci": self.composite_ci.to_dict(),
            "latency": self.latency.to_dict(),
            "train_loss_start": round(self.train_losses[0], 6) if self.train_losses else None,
            "train_loss_end": round(self.train_losses[-1], 6) if self.train_losses else None,
        }
        if self.lob_eval_parity is not None:
            out["lob_eval_parity"] = self.lob_eval_parity
        return out


@dataclass(frozen=True)
class FrontierReport:
    """Complete output of a compute-matched frontier benchmark run."""

    metric_revision: str
    data_mode: str
    config: FrontierConfig
    results: tuple[ArchitectureResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "flowforge-compute-matched-frontier-v1",
            "metric_revision": self.metric_revision,
            "data_mode": self.data_mode,
            "target_flops_per_100": self.config.target_flops_per_100,
            "max_budget_rel_error": self.config.max_budget_rel_error,
            "eval_windows": self.config.eval_windows,
            "train_steps": self.config.train_steps,
            "gen_seeds": list(self.config.gen_seeds),
            "n_boot": self.config.n_boot,
            "confidence": self.config.confidence,
            "seed": self.config.seed,
            "results": [r.to_dict() for r in self.results],
        }


def compute_pareto_frontier(
    points: Sequence[tuple[str, float, float]],
) -> set[str]:
    """Identify non-dominated architectures minimizing (fidelity_error, latency).

    Returns the set of architecture identifiers that are not strictly
    dominated by any other architecture on both objectives.
    """
    frontier: set[str] = set()
    for name_a, fid_a, lat_a in points:
        dominated = False
        for name_b, fid_b, lat_b in points:
            if name_a == name_b:
                continue
            if (fid_b <= fid_a and lat_b <= lat_a) and (fid_b < fid_a or lat_b < lat_a):
                dominated = True
                break
        if not dominated:
            frontier.add(name_a)
    return frontier


def run_frontier_benchmark(config: FrontierConfig | None = None) -> FrontierReport:
    """Run the compute-matched architecture frontier benchmark on synthetic fixtures.

    Uses ``flowforge.depth_models.data.fixture_windows`` so historical
    sealed Dec 22-23 and quarantined Dec 24 populations remain untouched.
    """
    cfg = FrontierConfig() if config is None else config
    cfg.validate()

    train_split, val_split = fixture_windows(n=cfg.n_fixture_windows, seed=cfg.seed)
    symbol = sorted(train_split.keys())[0]
    train_win = np.asarray(train_split[symbol]["windows"], dtype=np.float32)
    train_reg = np.asarray(train_split[symbol]["regimes"], dtype=np.float32)
    val_win = np.asarray(val_split[symbol]["windows"][: cfg.eval_windows], dtype=np.float64)
    val_reg = np.asarray(val_split[symbol]["regimes"][: cfg.eval_windows], dtype=np.float32)

    train_x_t = torch.from_numpy(train_win)
    train_r_t = torch.from_numpy(train_reg)
    train_s_t = torch.zeros(train_win.shape[0], dtype=torch.long)

    val_r_t = torch.from_numpy(val_reg)
    val_s_t = torch.zeros(val_reg.shape[0], dtype=torch.long)
    events_per_call = int(val_reg.shape[0] * bench_data_mod.WINDOW)

    prelim: list[ArchitectureResult] = []
    for arch_idx, arch in enumerate(cfg.architectures):
        def _builder(c: dict[str, int | float | str], _arch: str = arch):
            adapter = build_adapter(_arch, c, seed=cfg.seed + arch_idx)
            return adapter.model, adapter.nfe_steps

        match = match_compute_budget(
            arch=arch,
            target_flops_per_100=cfg.target_flops_per_100,
            candidate_configs=default_candidate_configs(arch),
            builder=_builder,
            seq_len=bench_data_mod.WINDOW,
            rollout_events=100,
            max_rel_error=cfg.max_budget_rel_error,
        )

        adapter = build_adapter(arch, match.config, seed=cfg.seed + arch_idx)
        losses = adapter.train_steps(
            windows=train_x_t,
            symbol_id=train_s_t,
            regime=train_r_t,
            steps=cfg.train_steps,
            lr=cfg.lr,
            seed=cfg.seed + arch_idx,
        )

        seed_scores: list[dict[str, object]] = []
        composites: list[float] = []
        last_gen: np.ndarray | None = None
        for g_seed in cfg.gen_seeds:
            gen = adapter.generate(val_s_t, val_r_t, seed=cfg.seed + int(g_seed))
            scored = score_fidelity(val_win, gen)
            seed_scores.append(scored)
            composites.append(float(scored["composite"]))
            last_gen = gen

        avg_fidelity: dict[str, object] = {
            "metric_revision": METRIC_REVISION,
            "composite": float(np.mean([float(s["composite"]) for s in seed_scores])),
            "marginal": float(np.mean([float(s["marginal"]) for s in seed_scores])),
            "temporal": float(np.mean([float(s["temporal"]) for s in seed_scores])),
            "conditional": float(np.mean([float(s["conditional"]) for s in seed_scores])),
            "validity": float(np.mean([float(s["validity"]) for s in seed_scores])),
            "per_seed_composite": composites,
        }
        comp_ci = bootstrap_ci(
            np.asarray(composites, dtype=np.float64),
            n_boot=cfg.n_boot,
            confidence=cfg.confidence,
            seed=cfg.seed + 1000 + arch_idx,
        )
        latency = measure_rollout_latency(
            fn=lambda _a=adapter: _a.generate(val_s_t, val_r_t, seed=cfg.seed),
            events_per_call=events_per_call,
            warmup=cfg.warmup_runs,
            repeats=cfg.latency_repeats,
            n_boot=cfg.n_boot,
            confidence=cfg.confidence,
            seed=cfg.seed + 2000 + arch_idx,
        )
        parity = None
        if cfg.run_lob_eval_check and last_gen is not None:
            parity = verify_lob_eval_parity(val_win, last_gen)

        prelim.append(
            ArchitectureResult(
                arch=arch,
                budget_match=match,
                fidelity=avg_fidelity,
                composite_ci=comp_ci,
                latency=latency,
                train_losses=tuple(losses),
                on_pareto_frontier=False,
                lob_eval_parity=parity,
            )
        )

    frontier = compute_pareto_frontier([
        (r.arch, float(r.fidelity["composite"]), r.latency.median_ms_per_100)
        for r in prelim
    ])
    final_results = tuple(
        ArchitectureResult(
            arch=r.arch,
            budget_match=r.budget_match,
            fidelity=r.fidelity,
            composite_ci=r.composite_ci,
            latency=r.latency,
            train_losses=r.train_losses,
            on_pareto_frontier=r.arch in frontier,
            lob_eval_parity=r.lob_eval_parity,
        )
        for r in prelim
    )
    return FrontierReport(
        metric_revision=METRIC_REVISION,
        data_mode="fixture",
        config=cfg,
        results=final_results,
    )


def format_markdown_report(report: FrontierReport) -> str:
    """Format a compute-matched frontier report as clean Markdown."""
    lines = [
        "# Compute-Matched Architecture Frontier",
        "",
        f"Metric revision: `{report.metric_revision}` | Data mode: `{report.data_mode}` | "
        f"Locked budget: `{report.config.target_flops_per_100:,}` FLOPs per 100 events "
        f"(max error `{report.config.max_budget_rel_error:.0%}`).",
        "",
        "| Architecture | Params | NFE/win | FLOPs/100e | Budget err | Composite (95% CI) | "
        "Median ms/100e (95% CI) | Pareto |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in report.results:
        bm = r.budget_match
        ci = r.composite_ci
        lat = r.latency.ci
        lines.append(
            f"| `{r.arch}` | {bm.param_count:,} | {bm.nfe_per_window} | "
            f"{bm.actual_flops_per_100:,} | {bm.rel_error:.1%} | "
            f"{ci.point:.4f} [{ci.low:.4f}, {ci.high:.4f}] | "
            f"{lat.point:.3f} [{lat.low:.3f}, {lat.high:.3f}] | "
            f"{'yes' if r.on_pareto_frontier else 'no'} |"
        )
    lines.append("")
    lines.append(
        "Lower composite error and lower latency are better. Synthetic fixture mode "
        "keeps sealed Dec 22-23 and quarantined Dec 24 splits untouched."
    )
    return "\n".join(lines) + "\n"


def write_report_files(report: FrontierReport, output_dir: Path) -> tuple[Path, Path]:
    """Write reproducible JSON and Markdown outputs into `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "compute_matched_frontier.json"
    md_path = output_dir / "compute_matched_frontier.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    return json_path, md_path
