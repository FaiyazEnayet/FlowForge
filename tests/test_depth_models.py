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
                    resume=os.path.join(out, "last.pt"),
                    model_overrides=TINY[arch])
    assert resumed["steps"] == 6
    assert os.path.exists(os.path.join(out, "last.pt"))
    assert os.path.exists(os.path.join(out, "registry.jsonl"))

    npz_path = str(tmp_path / f"gen-{arch}.npz")
    shapes = export_npz(os.path.join(out, "best.pt"), npz_path,
                        n_per_symbol=16, fixture=True, fixture_n=32,
                        fixture_seed=4)
    assert shapes == {"BTCUSDT": [16, 60, 12], "ETHUSDT": [16, 60, 12]}
    blob = np.load(npz_path)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        score = score_windows(val_split[symbol]["windows"][:16],
                              blob[symbol])
        assert np.isfinite(score["composite"])
        assert score["validity"] == 0.0


def test_load_train_val_cache_roundtrip(tmp_path):
    # Provenance caches are built by the benchmark loader from
    # fixture sessions; identity-free npz files are rejected.
    import datetime as dt

    from flowforge.bench.data import load_split_windows
    from tests.test_depth_audit_fixes import _manifest, _write_session

    def epoch(iso):
        return int(dt.datetime.fromisoformat(iso).timestamp() * 1000)

    for symbol in ("BTCUSDT", "ETHUSDT"):
        _write_session(tmp_path, symbol,
                       "session-20261217-060000-utc",
                       epoch("2026-12-17T06:00:00+00:00"))
        _write_session(tmp_path, symbol,
                       "session-20261221-010000-utc",
                       epoch("2026-12-21T01:00:00+00:00"))
    manifest = _manifest()
    for split, session, start in (
            ("train", "session-20261217-060000-utc",
             "2026-12-17T06:00:00+00:00"),
            ("val", "session-20261221-010000-utc",
             "2026-12-21T01:00:00+00:00")):
        manifest["splits"][split] = [
            {"symbol": symbol, "session": session,
             "start_utc": start}
            for symbol in ("BTCUSDT", "ETHUSDT")]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for split in ("train", "val"):
        load_split_windows(
            str(tmp_path), manifest, split,
            cache_path=str(cache_dir / f"{split}-w60-causal.npz"))
    with pytest.raises(ValueError, match="official cache loading"):
        load_train_val(cache_dir=str(cache_dir))
    loaded_train, loaded_val = load_train_val(
        cache_dir=str(cache_dir), exploratory=True)
    assert loaded_train["BTCUSDT"]["windows"].shape[1:] == (60, 12)
    assert loaded_val["BTCUSDT"]["regimes"].shape[1] == 4
    assert loaded_train["BTCUSDT"]["ordered_window_ids_hash"]
    # Swapping the validation cache into the training slot fails.
    import shutil
    shutil.copy(cache_dir / "val-w60-causal.npz",
                cache_dir / "train-w60-causal.npz")
    with pytest.raises(ValueError, match="outside frozen"):
        load_train_val(cache_dir=str(cache_dir), exploratory=True)
    with pytest.raises(FileNotFoundError):
        load_train_val(cache_dir=str(tmp_path / "missing"),
                       exploratory=True)


@pytest.mark.parametrize("arch", ["flow", "transformer"])
def test_resume_exact_parity_cpu(arch, tmp_path):
    # Uninterrupted 12 steps vs 5 steps, checkpoint, fresh train()
    # call resumed to 12: batch indices, losses, model, optimizer,
    # and RNG state must match exactly on CPU.
    train_split, val_split = fixture_windows(n=32, seed=11)
    cfg = _cfg(arch, max_steps=12, eval_every=1000, patience=10)
    out_a = str(tmp_path / "full")
    train(cfg, train_split, val_split, out_a,
          model_overrides=TINY[arch])
    out_b = str(tmp_path / "split")
    train(_cfg(arch, max_steps=5, eval_every=1000, patience=10),
          train_split, val_split, out_b, model_overrides=TINY[arch])
    train(cfg, train_split, val_split, out_b,
          resume=os.path.join(out_b, "last.pt"),
          model_overrides=TINY[arch])
    blob_a = torch.load(os.path.join(out_a, "last.pt"),
                        weights_only=False)
    blob_b = torch.load(os.path.join(out_b, "last.pt"),
                        weights_only=False)
    assert blob_a["batch_index_history"] == \
        blob_b["batch_index_history"]
    assert blob_a["loss_history"] == blob_b["loss_history"]
    for key in blob_a["model"]:
        assert torch.equal(blob_a["model"][key], blob_b["model"][key]), key
    state_a = blob_a["optimizer"]["state"]
    state_b = blob_b["optimizer"]["state"]
    for pid in state_a:
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state_a[pid][key], state_b[pid][key])
    assert blob_a["stale"] == blob_b["stale"]
    assert blob_a["rng"]["batcher"] == blob_b["rng"]["batcher"]
    assert torch.equal(blob_a["rng"]["torch_cpu"],
                       blob_b["rng"]["torch_cpu"])


def test_resume_rejects_incompatible_config(tmp_path):
    train_split, val_split = fixture_windows(n=32, seed=12)
    out = str(tmp_path / "run")
    train(_cfg("flow", max_steps=2, eval_every=1000),
          train_split, val_split, out, model_overrides=TINY["flow"])
    with pytest.raises(ValueError, match="identity mismatch"):
        train(_cfg("flow", max_steps=4, eval_every=1000, lr=1e-3),
              train_split, val_split, out,
              resume=os.path.join(out, "last.pt"),
              model_overrides=TINY["flow"])


@pytest.mark.parametrize("grad_checkpointing", [False, True])
def test_transformer_causal_mask_regression(grad_checkpointing):
    torch.manual_seed(0)
    model = build_model("transformer", grad_checkpointing=
                        grad_checkpointing, **TINY["transformer"])
    model.train()
    x = torch.randn(2, 60, 12)
    sid = torch.tensor([0, 1])
    regime = torch.randn(2, 4)

    def predict(inputs):
        start = model.start.expand(2, 1, model.d_model)
        tokens = torch.cat([start, model.in_proj(inputs[:, :-1])],
                           dim=1)
        return model._encode(tokens, sid, regime)

    mean, logscale = predict(x)
    i = 20
    mutated = x.clone()
    mutated[:, i:] = mutated[:, i:] * 100 + 50
    mean2, logscale2 = predict(mutated)
    # Shifted-input convention: predictions through step i read
    # tokens up to x[i-1], so mutating x[i:] cannot move them.
    assert torch.allclose(mean[:, :i + 1], mean2[:, :i + 1],
                          atol=1e-6)
    assert torch.allclose(logscale[:, :i + 1], logscale2[:, :i + 1],
                          atol=1e-6)
    assert not torch.allclose(mean[:, i + 1:], mean2[:, i + 1:])


def test_transformer_unmasked_negative_control():
    # Removing the causal mask must break the invariance above,
    # proving the regression test can catch future-token leakage.
    import torch.nn as nn

    torch.manual_seed(0)
    model = build_model("transformer", **TINY["transformer"])
    model.eval()
    x = torch.randn(2, 60, 12)
    sid = torch.tensor([0, 1])
    regime = torch.randn(2, 4)

    def predict_unmasked(inputs):
        start = model.start.expand(2, 1, model.d_model)
        tokens = torch.cat([start, model.in_proj(inputs[:, :-1])],
                           dim=1)
        n, steps, _ = tokens.shape
        pos = model.pos_emb(torch.arange(steps))
        cond = model.symbol_emb(sid) + model.regime_proj(regime)
        h = tokens + pos[None] + cond[:, None]
        h = model.encoder(h)  # no mask: future tokens visible
        return model.mean_head(model.out_norm(h))

    mean = predict_unmasked(x)
    mutated = x.clone()
    mutated[:, 20:] = mutated[:, 20:] * 100 + 50
    mean2 = predict_unmasked(mutated)
    assert not torch.allclose(mean[:, :21], mean2[:, :21], atol=1e-6)
