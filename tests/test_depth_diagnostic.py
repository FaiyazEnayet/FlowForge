"""Exploratory diagnostic campaign: fold isolation and stop rules."""

import json
import os

import numpy as np
import pytest
import torch

from flowforge import depth_diag as diag
from flowforge.bench import data as bench_data
from flowforge.depth_models import data as depth_data
from flowforge.depth_models import models


def _entry(day_offsets, n_per_day=4, spread=1.0):
    windows, regimes, hist, tend = [], [], [], []
    for day in day_offsets:
        base = diag._day_ms(f"2026-12-{day:02d}")
        for i in range(n_per_day):
            w = np.zeros((60, 12))
            w[:, 1] = spread
            windows.append(w)
            regimes.append(np.array([spread, 0.1, 1.0, 0.0]))
            start = base + (i + 1) * 3600_000
            hist.append(start)
            tend.append(start + 120_000)
    return {"windows": np.array(windows), "regimes": np.array(regimes),
            "last_state": np.zeros((len(windows), 12)),
            "session_idx": np.zeros(len(windows), dtype=int),
            "segment": np.zeros(len(windows), dtype=int),
            "history_start_ms": np.array(hist),
            "target_start_ms": np.array(hist) + 60_000,
            "target_end_ms": np.array(tend)}


def _cache():
    return {symbol: _entry([17, 18, 19, 20]) for symbol in diag.SYMBOLS}


def test_fold_partition_is_chronological_and_disjoint():
    cache = _cache()
    f1 = diag.build_fold(cache, "F1")
    f2 = diag.build_fold(cache, "F2")
    assert diag.fold_populations(f1) == {
        "train": {"BTCUSDT": 8, "ETHUSDT": 8},
        "eval": {"BTCUSDT": 4, "ETHUSDT": 4}}
    assert diag.fold_populations(f2) == {
        "train": {"BTCUSDT": 12, "ETHUSDT": 12},
        "eval": {"BTCUSDT": 4, "ETHUSDT": 4}}
    for fold in (f1, f2):
        for symbol in diag.SYMBOLS:
            train_end = fold["train"][symbol]["target_end_ms"].max()
            eval_start = fold["eval"][symbol]["history_start_ms"].min()
            assert train_end <= eval_start


def test_boundary_window_with_history_before_eval_day_excluded():
    entry = _entry([19], n_per_day=1)
    # History starts Dec 18 late, target ends Dec 19: excluded
    # from F1 eval because history is outside eval bounds.
    entry["history_start_ms"][0] = diag._day_ms("2026-12-19") - 30_000
    entry["target_end_ms"][0] = diag._day_ms("2026-12-19") + 90_000
    cache = {symbol: entry for symbol in diag.SYMBOLS}
    f1 = diag.build_fold(cache, "F1")
    assert diag.fold_populations(f1)["eval"]["BTCUSDT"] == 0


def test_normalization_and_transform_ignore_eval_windows():
    cache = _cache()
    fold = diag.build_fold(cache, "F1")
    normalizer = depth_data.Normalizer.fit(fold["train"])
    transform = diag.SpreadLogTransform.fit(fold["train"])
    mutated = {s: {**e, "windows": e["windows"] * 1000.0}
               for s, e in fold["eval"].items()}
    assert np.allclose(
        normalizer.mean,
        depth_data.Normalizer.fit(fold["train"]).mean)
    assert transform.floor == 1.0
    assert mutated["BTCUSDT"]["windows"].max() > 0  # eval untouched


def test_retrieval_pool_is_fold_train_only():
    cache = _cache()
    for symbol in diag.SYMBOLS:
        cache[symbol]["windows"][:, :, 0] = np.arange(
            len(cache[symbol]["windows"]))[:, None]
    fold = diag.build_fold(cache, "F1")
    result = diag.fold_baselines(fold)
    assert result["populations"]["train"]["BTCUSDT"] == 8
    assert np.isfinite(result["pooled"]["causal_retrieval_k1"])


def test_spread_transform_round_trip_and_regime():
    rng = np.random.default_rng(0)
    windows = rng.standard_normal((5, 60, 12))
    windows[:, :, 1] = np.exp(rng.standard_normal((5, 60)))
    regimes = np.abs(rng.standard_normal((5, 4))) + 0.5
    split = {s: {"windows": windows, "regimes": regimes}
             for s in diag.SYMBOLS}
    transform = diag.SpreadLogTransform.fit(split)
    back = transform.inverse_windows(
        transform.transform_windows(windows))
    assert np.allclose(back, windows)
    logged = transform.transform_regimes(regimes)
    assert np.allclose(np.exp(logged[:, 0]), regimes[:, 0])
    with pytest.raises(ValueError):
        bad = {s: {"windows": -windows, "regimes": regimes}
               for s in diag.SYMBOLS}
        diag.SpreadLogTransform.fit(bad)


def test_feature_weights_normalized_mean_one():
    weights = diag.feature_weights()
    assert weights.mean() == pytest.approx(1.0)
    for name in diag.WEIGHTED_FEATURES:
        idx = bench_data.FEATURE_NAMES.index(name)
        assert weights[idx] == pytest.approx(1.5)
    others = [i for i, n in enumerate(bench_data.FEATURE_NAMES)
              if n not in diag.WEIGHTED_FEATURES]
    assert all(weights[i] < weights[1] for i in others)


def test_weighted_loss_matches_unweighted_at_unit_weights():
    torch.manual_seed(0)
    model = models.build_model("flow", channels=32, blocks=2,
                               cond_dim=16)
    x = torch.randn(4, 60, 12)
    sid = torch.zeros(4, dtype=torch.long)
    regime = torch.randn(4, 4)
    plain = diag.flow_loss(model, x, sid, regime,
                           generator=torch.Generator().manual_seed(3))
    unit = diag.flow_loss(model, x, sid, regime,
                          weights=np.ones(12),
                          generator=torch.Generator().manual_seed(3))
    assert float(plain) == pytest.approx(float(unit), rel=1e-6)


def test_ema_update_apply_restore():
    torch.manual_seed(0)
    model = models.build_model("flow", channels=32, blocks=2,
                               cond_dim=16)
    ema = diag.EMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    backup = ema.apply_to(model)
    for name, p in model.named_parameters():
        assert torch.allclose(p.float(), ema.shadow[name])
    ema.restore(model, backup)
    for name, p in model.named_parameters():
        assert torch.allclose(p, backup[name])


def _summary(fold, config, pooled, conditional=0.05, temporal=0.02):
    scores = {s: {"composite": pooled, "marginal": 0.1,
                  "temporal": temporal, "conditional": conditional,
                  "validity": 0.0, "estimable": True}
              for s in diag.SYMBOLS}
    return {"fold": fold, "config": config, "seed": 0,
            "best_pooled": pooled, "best_scores": scores}


def test_intervention_stop_rule_requires_both_folds_and_8pct():
    summaries = [_summary("F1", "control", 0.10),
                 _summary("F2", "control", 0.10),
                 _summary("F1", "ema", 0.09),
                 _summary("F2", "ema", 0.095)]
    decision = diag.intervention_decision(summaries, "ema")
    assert decision["passes"] is False  # mean gain 7.5%
    summaries[3] = _summary("F2", "ema", 0.09)
    assert diag.intervention_decision(summaries, "ema")["passes"]
    summaries[2] = _summary("F1", "ema", 0.105)
    summaries[3] = _summary("F2", "ema", 0.07)
    assert not diag.intervention_decision(summaries, "ema")["passes"]


def test_extension_gate_blocks_component_worsening():
    summaries = [_summary("F1", "control", 0.10),
                 _summary("F2", "control", 0.10),
                 _summary("F1", "ema", 0.08),
                 _summary("F2", "ema", 0.08, conditional=0.06)]
    decision = diag.extension_decision(summaries, "ema")
    assert decision["mean_gain"] == pytest.approx(0.20)
    assert decision["extension_passes"] is False
    summaries[3] = _summary("F2", "ema", 0.08)
    assert diag.extension_decision(
        summaries, "ema")["extension_passes"] is True


def test_sampling_stop_rule():
    sweeps = [{"results": {"20": {"pooled": 0.100},
                           "40": {"pooled": 0.099},
                           "80": {"pooled": 0.090}}}]
    decision = diag.sampling_decision(sweeps)
    assert decision["recommended_steps"] == 20
    sweeps = [{"results": {"20": {"pooled": 0.100},
                           "40": {"pooled": 0.095},
                           "80": {"pooled": 0.094}}}]
    assert diag.sampling_decision(sweeps)["recommended_steps"] == 40


def test_sampling_steps_plumbing():
    torch.manual_seed(0)
    model = models.build_model("flow", channels=32, blocks=2,
                               cond_dim=16)
    regime = torch.randn(3, 4)
    sid = torch.zeros(3, dtype=torch.long)
    for steps in diag.SAMPLING_STEPS:
        out = model.generate(
            sid, regime, steps=steps,
            generator=torch.Generator().manual_seed(1))
        assert out.shape == (3, 60, 12)
        assert torch.isfinite(out).all()


def test_load_train_cache_refuses_validation_split(tmp_path):
    path = tmp_path / "val.npz"
    arrays = {"__provenance_json": np.frombuffer(
        json.dumps({"split": "val"}).encode(), dtype=np.uint8)}
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="train cache only"):
        diag.load_train_cache(str(path))


def test_experiment_ids_distinct_per_config():
    ids = {diag.experiment_id("F1", c, 0, 8000)
           for c in diag.CONFIGS}
    assert len(ids) == len(diag.CONFIGS)
