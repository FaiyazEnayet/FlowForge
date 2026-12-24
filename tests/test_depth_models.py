"""CPU smoke tests for the depth bake-off scaffolding, tiny fixtures."""

import json
import os

import numpy as np
import pytest
import torch

from flowforge.bench.metrics import score_windows
from flowforge.depth_models.data import (Normalizer, WindowBatcher,
                                         fixture_windows, load_train_val,
                                         physical_projection)
from flowforge.depth_models.models import build_model
from flowforge.depth_models.train import DEFAULTS, export_npz, train

TINY = {
    "flow": {"channels": 32, "blocks": 2, "cond_dim": 32},
    "transformer": {"d_model": 64, "layers": 2, "heads": 4, "cond_dim": 32},
}


def _cfg(arch, **over):
    cfg = dict(DEFAULTS, arch=arch, max_steps=4, eval_every=2,
               eval_windows=16, batch_size=8, checkpoint_minutes=0.0,
               patience=10)
    cfg.update(over)
    return cfg


def test_normalizer_uses_train_only():
    train_split, val_split = fixture_windows(n=32, seed=1)
    normalizer = Normalizer.fit(train_split)
    pooled = np.concatenate(
        [e["windows"].reshape(-1, 12) for e in train_split.values()])
    assert np.allclose(normalizer.mean, pooled.mean(0))
    regimes = np.concatenate([e["regimes"] for e in train_split.values()])
    assert np.allclose(normalizer.regime_mean, regimes.mean(0))
    shifted = np.concatenate(
        [(e["windows"] + 100.0).reshape(-1, 12)
         for e in val_split.values()])
    assert not np.allclose(normalizer.mean, shifted.mean(0))
    btc = train_split["BTCUSDT"]["windows"]
    z = normalizer.transform(btc)
    assert np.allclose(normalizer.inverse(z), btc, atol=1e-4)


def test_batcher_deterministic_and_regimes_from_train():
    train_split, _ = fixture_windows(n=32, seed=2)
    normalizer = Normalizer.fit(train_split)
    a = WindowBatcher(train_split, normalizer, seed=3)
    b = WindowBatcher(train_split, normalizer, seed=3)
    xa, sa, ra = a.batch(8)
    xb, sb, rb = b.batch(8)
    assert np.array_equal(xa, xb) and np.array_equal(sa, sb)
    regimes = a.sample_regimes("ETHUSDT", 5, seed=9)
    pool = a.regimes[a.symbol_ids == a.symbols.index("ETHUSDT")]
    for row in regimes:
        assert np.any(np.all(np.isclose(pool, row), axis=1))


def test_physical_projection_validity():
    x = np.random.default_rng(0).standard_normal((4, 60, 12)) * 3
    y = physical_projection(x)
    assert np.all(y[:, :, 1] > 0)
    assert np.all(np.abs(y[:, :, 4]) <= 1)
    assert np.all(y[:, :, 2] >= 0)


@pytest.mark.parametrize("arch", ["flow", "transformer"])
def test_model_loss_and_generate_shapes(arch):
    torch.manual_seed(0)
    model = build_model(arch, **TINY[arch])
    x = torch.randn(4, 60, 12)
    sid = torch.tensor([0, 1, 0, 1])
    regime = torch.randn(4, 4)
    loss = model.loss(x, sid, regime)
    loss.backward()
    assert torch.isfinite(loss)
    gen = model.generate(sid, regime, steps=3,
                         generator=torch.Generator().manual_seed(0)) \
        if arch == "flow" else model.generate(
            sid, regime, generator=torch.Generator().manual_seed(0))
    assert gen.shape == (4, 60, 12)
    assert torch.isfinite(gen).all()


@pytest.mark.parametrize("arch", ["flow", "transformer"])
def test_train_checkpoint_resume_and_npz_scoring(arch, tmp_path):
    train_split, val_split = fixture_windows(n=32, seed=4)
    out = str(tmp_path / arch)
    summary = train(_cfg(arch), train_split, val_split, out,
                    model_overrides=TINY[arch])
    assert summary["steps"] == 4
    assert os.path.exists(os.path.join(out, "best.pt"))
    assert os.path.exists(os.path.join(out, "summary.json"))
    with open(os.path.join(out, "heartbeat.jsonl")) as fh:
        events = [json.loads(line)["event"] for line in fh]
    assert "eval" in events and events[-1] == "done"
    ckpts = [f for f in os.listdir(out) if f.startswith("ckpt-step")]
    assert 1 <= len(ckpts) <= 2

    resumed = train(_cfg(arch, max_steps=6), train_split, val_split, out,
                    resume=os.path.join(out, "best.pt"),
                    model_overrides=TINY[arch])
    assert resumed["steps"] == 6

    npz_path = str(tmp_path / f"gen-{arch}.npz")
    shapes = export_npz(os.path.join(out, "best.pt"), npz_path,
                        n_per_symbol=16, fixture=True)
    assert shapes == {"BTCUSDT": [16, 60, 12], "ETHUSDT": [16, 60, 12]}
    blob = np.load(npz_path)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        score = score_windows(val_split[symbol]["windows"][:16],
                              blob[symbol])
        assert np.isfinite(score["composite"])
        assert score["validity"] == 0.0


def test_load_train_val_cache_roundtrip(tmp_path):
    train_split, val_split = fixture_windows(n=16, seed=5)
    for name, split in (("train", train_split), ("val", val_split)):
        payload = {}
        for symbol, entry in split.items():
            payload[symbol] = entry["windows"]
            payload[f"{symbol}__regime"] = entry["regimes"]
        np.savez_compressed(tmp_path / f"{name}-w60-causal.npz", **payload)
    loaded_train, loaded_val = load_train_val(cache_dir=str(tmp_path))
    assert loaded_train["BTCUSDT"]["windows"].shape == \
        train_split["BTCUSDT"]["windows"].shape
    assert loaded_val["ETHUSDT"]["regimes"].shape == \
        val_split["ETHUSDT"]["regimes"].shape
    with pytest.raises(FileNotFoundError):
        load_train_val(cache_dir=str(tmp_path / "missing"))
