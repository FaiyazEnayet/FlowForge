"""Bake-off training CLI for the depth benchmark generators.

Examples (short lines, one command each):
  python -m flowforge.depth_models smoke --arch flow
  python -m flowforge.depth_models train --arch flow \
      --cache-dir depth-cache --out runs/flow-seed0
  python -m flowforge.depth_models generate \
      --checkpoint runs/flow-seed0/best.pt --out gen-flow.npz

Discipline: train split fits normalization and causal regime
statistics, validation split selects the checkpoint and its causal
regime vectors condition generation (paired, identical information
to the retrieval baseline), test split is never loaded here.
Checkpoints are written atomically every 15 minutes by default and
the newest two are kept, plus best.pt, so a power cut costs at most
one checkpoint interval. A heartbeat JSONL line lands at every
evaluation and checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from ..bench.data import canonical_json_sha256
from ..bench.metrics import METRIC_REVISION, projection_report, \
    score_windows
from .data import (SYMBOLS, Normalizer, WindowBatcher, fixture_windows,
                   load_train_val, normalizer_fingerprint,
                   physical_projection, split_fingerprint, split_regimes,
                   split_windows)
from .models import build_model

DEFAULTS = {
    "batch_size": 64,
    "lr": 2e-4,
    "max_steps": 8000,
    "max_minutes": 300.0,
    "eval_every": 1000,
    "eval_windows": 0,  # 0 means all validation windows
    "patience": 4,
    "checkpoint_minutes": 15.0,
    "seed": 0,
    "gen_steps": 20,
}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(payload, path):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def prune_checkpoints(out_dir, keep=2):
    ckpts = sorted(
        (f for f in os.listdir(out_dir)
         if f.startswith("ckpt-step") and f.endswith(".pt")),
        key=lambda f: int(f[len("ckpt-step"):-len(".pt")]))
    for old in ckpts[:-keep]:
        os.remove(os.path.join(out_dir, old))


def heartbeat(out_dir, record):
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with open(os.path.join(out_dir, "heartbeat.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


@torch.no_grad()
def generate_windows(model, batcher, normalizer, n_per_symbol, seed,
                     device, gen_steps=20, regimes_by_symbol=None,
                     return_raw=False):
    """Raw-unit generated windows per symbol.

    With regimes_by_symbol (raw causal regime vectors, normally the
    validation split's), generation is paired: window i conditions
    on validation regime i, tiling deterministically if more windows
    are requested than regimes available. Without it, regimes are
    sampled from train causal regimes.
    """
    model.eval()
    out = {}
    for sid, symbol in enumerate(batcher.symbols):
        if regimes_by_symbol is not None:
            raw_regimes = np.asarray(regimes_by_symbol[symbol],
                                     dtype=np.float64)
            reps = int(np.ceil(n_per_symbol / len(raw_regimes)))
            raw_regimes = np.tile(raw_regimes, (reps, 1))[:n_per_symbol]
            regimes = normalizer.transform_regime(raw_regimes)
        else:
            regimes = batcher.sample_regimes(symbol, n_per_symbol,
                                             seed + sid)
        regime_t = torch.as_tensor(regimes, device=device)
        symbol_t = torch.full((n_per_symbol,), sid, dtype=torch.long,
                              device=device)
        gen = torch.Generator(device=device).manual_seed(seed + 100 + sid)
        chunks = []
        for start in range(0, n_per_symbol, 256):
            r = regime_t[start:start + 256]
            s = symbol_t[start:start + 256]
            if model.arch == "flow":
                z = model.generate(s, r, steps=gen_steps, generator=gen)
            else:
                z = model.generate(s, r, generator=gen)
            chunks.append(z.float().cpu().numpy())
        raw = normalizer.inverse(np.concatenate(chunks))
        out[symbol] = (raw, physical_projection(raw)) if return_raw \
            else physical_projection(raw)
    model.train()
    return out


def evaluate(model, batcher, normalizer, val_split, cfg, device):
    val_windows = split_windows(val_split)
    val_regimes = split_regimes(val_split)
    available = min(len(v) for v in val_windows.values())
    requested = cfg.get("eval_windows") or available
    n = min(requested, available)
    gen = generate_windows(
        model, batcher, normalizer, n, seed=cfg["seed"] + 777,
        device=device, gen_steps=cfg["gen_steps"],
        regimes_by_symbol={s: r[:n] for s, r in val_regimes.items()})
    scores = {symbol: score_windows(val_windows[symbol][:n], gen[symbol])
              for symbol in val_windows}
    composite = float(np.mean([s["composite"] for s in scores.values()]))
    return composite, scores


# Config keys a resume may change (budget extensions). Everything
# else defines the experiment and must match the checkpoint exactly.
RESUME_MUTABLE_KEYS = ("max_steps", "max_minutes", "patience",
                       "eval_every", "checkpoint_minutes")


def experiment_id(cfg, train_split, val_split, model_config):
    """Immutable run identity from config, data, and protocol."""
    return canonical_json_sha256({
        "arch": cfg["arch"],
        "config": {k: cfg.get(k) for k in sorted(DEFAULTS)
                   if k not in RESUME_MUTABLE_KEYS},
        "model_config": model_config,
        "train_fingerprint": split_fingerprint(train_split),
        "val_fingerprint": split_fingerprint(val_split),
        "metric_revision": METRIC_REVISION,
    })[:16]


def _registry(out_dir, record):
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with open(os.path.join(out_dir, "registry.jsonl"), "a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def _rng_state(batcher):
    return {
        "batcher": batcher.rng.bit_generator.state,
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else []),
    }


def _restore_rng(state, batcher):
    batcher.rng.bit_generator.state = state["batcher"]
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def train(cfg, train_split, val_split, out_dir, resume=None,
          device=None, model_overrides=None):
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    normalizer = Normalizer.fit(train_split)
    batcher = WindowBatcher(train_split, normalizer, seed=cfg["seed"])
    model = build_model(cfg["arch"],
                        grad_checkpointing=cfg.get("grad_checkpointing",
                                                   False),
                        **(model_overrides or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    exp_id = experiment_id(cfg, train_split, val_split, model.config())
    data_fingerprint = {
        "train": split_fingerprint(train_split),
        "val": split_fingerprint(val_split),
        "normalizer": normalizer_fingerprint(normalizer),
    }
    step, best, stale, best_step = 0, float("inf"), 0, None
    elapsed_before = 0.0
    loss_history, batch_index_history = [], []
    summary_path = os.path.join(out_dir, "summary.json")
    if not resume and os.path.exists(summary_path):
        with open(summary_path) as fh:
            prior = json.load(fh)
        if prior.get("experiment_id") != exp_id:
            raise ValueError(
                f"{out_dir} already holds completed experiment "
                f"{prior.get('experiment_id')}; refusing to "
                "overwrite it with a different experiment")
    if resume:
        blob = torch.load(resume, map_location=device,
                          weights_only=False)
        required = ("model", "optimizer", "step", "best_val_composite",
                    "best_step", "stale", "elapsed_seconds", "rng",
                    "scaler", "data_fingerprint", "experiment_id",
                    "config", "model_config", "normalizer", "symbols")
        missing = [k for k in required if k not in blob]
        if missing:
            raise ValueError(
                f"checkpoint {resume} lacks {missing}; it predates "
                "complete-state checkpoints and cannot resume "
                "reproducibly")
        if blob["experiment_id"] != exp_id:
            raise ValueError(
                "resume experiment identity mismatch: checkpoint "
                f"{blob['experiment_id']} vs requested {exp_id} "
                "(architecture, data, seed, or hyperparameters "
                "changed; only budget extensions may change)")
        if blob["data_fingerprint"] != data_fingerprint:
            raise ValueError(
                "resume data fingerprint mismatch; the dataset or "
                "normalizer changed since the checkpoint")
        if blob["symbols"] != batcher.symbols:
            raise ValueError("resume symbol list mismatch")
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["optimizer"])
        scaler.load_state_dict(blob["scaler"])
        step = blob["step"]
        best = blob["best_val_composite"]
        best_step = blob["best_step"]
        stale = blob["stale"]
        elapsed_before = float(blob["elapsed_seconds"])
        loss_history = list(blob.get("loss_history", []))
        batch_index_history = list(blob.get("batch_index_history", []))
        # Restore randomness last, immediately before the next
        # stochastic operation, so continuation is exact.
        _restore_rng(blob["rng"], batcher)
        _registry(out_dir, {"event": "resumed",
                            "experiment_id": exp_id, "step": step,
                            "from": os.path.basename(resume)})
        heartbeat(out_dir, {"event": "resumed", "step": step,
                            "best_val_composite": best,
                            "experiment_id": exp_id})
    n_params = sum(p.numel() for p in model.parameters())
    _registry(out_dir, {"event": "started" if not resume else "continued",
                        "experiment_id": exp_id, "arch": cfg["arch"],
                        "device": device, "params": n_params,
                        "config": {k: cfg[k] for k in DEFAULTS
                                   if k in cfg},
                        "data_fingerprint": data_fingerprint})
    heartbeat(out_dir, {"event": "start", "arch": cfg["arch"],
                        "device": device, "params": n_params,
                        "train_windows": len(batcher),
                        "experiment_id": exp_id,
                        "config": {k: cfg[k] for k in DEFAULTS
                                   if k in cfg}})

    started = time.time()
    last_ckpt = time.time()
    last_loss = float("nan")

    def elapsed():
        return elapsed_before + (time.time() - started)

    def save(step_now, tag):
        payload = {"model": model.state_dict(),
                   "optimizer": opt.state_dict(), "step": step_now,
                   "best_val_composite": best, "best_step": best_step,
                   "stale": stale, "elapsed_seconds": elapsed(),
                   "rng": _rng_state(batcher),
                   "scaler": scaler.state_dict(),
                   "data_fingerprint": data_fingerprint,
                   "experiment_id": exp_id,
                   "loss_history": loss_history,
                   "batch_index_history": batch_index_history,
                   "config": cfg, "model_config": model.config(),
                   "normalizer": normalizer.to_dict(),
                   "symbols": batcher.symbols}
        atomic_save(payload, os.path.join(out_dir, tag))
        if tag.startswith("ckpt-step"):
            prune_checkpoints(out_dir, keep=2)

    try:
        while step < cfg["max_steps"]:
            if elapsed() / 60.0 >= cfg["max_minutes"]:
                heartbeat(out_dir, {"event": "budget_minutes_reached",
                                    "step": step})
                break
            x, sid, regime, idx = batcher.batch(cfg["batch_size"],
                                                return_idx=True)
            batch_index_history.append([int(i) for i in idx])
            x_t = torch.as_tensor(x, device=device)
            sid_t = torch.as_tensor(sid, device=device)
            regime_t = torch.as_tensor(regime, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                loss = model.loss(x_t, sid_t, regime_t)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            last_loss = float(loss.detach())
            loss_history.append(last_loss)
            step += 1
            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                composite, scores = evaluate(
                    model, batcher, normalizer, val_split, cfg, device)
                heartbeat(out_dir, {
                    "event": "eval", "step": step,
                    "loss": round(last_loss, 5),
                    "val_composite": round(composite, 5),
                    "eval_windows_per_symbol":
                        scores[batcher.symbols[0]]["n_real_windows"],
                    "per_symbol": {s: round(v["composite"], 5)
                                   for s, v in scores.items()},
                    "elapsed_minutes": round(elapsed() / 60, 2)})
                if composite < best:
                    best, stale, best_step = composite, 0, step
                    save(step, "best.pt")
                else:
                    stale += 1
                    if stale >= cfg["patience"]:
                        heartbeat(out_dir, {"event": "early_stop",
                                            "step": step,
                                            "best_val_composite": best})
                        break
            if (time.time() - last_ckpt) / 60.0 \
                    >= cfg["checkpoint_minutes"]:
                save(step, f"ckpt-step{step}.pt")
                save(step, "last.pt")
                heartbeat(out_dir, {"event": "checkpoint", "step": step})
                last_ckpt = time.time()
    except BaseException as exc:
        _registry(out_dir, {"event": "failed",
                            "experiment_id": exp_id, "step": step,
                            "error": f"{type(exc).__name__}: {exc}"})
        raise
    save(step, f"ckpt-step{step}.pt")
    save(step, "last.pt")
    summary = {"arch": cfg["arch"], "steps": step, "params": n_params,
               "best_val_composite": best, "best_step": best_step,
               "device": device, "experiment_id": exp_id,
               "data_fingerprint": data_fingerprint,
               "elapsed_minutes": round(elapsed() / 60, 2),
               "config": {k: cfg[k] for k in DEFAULTS if k in cfg}}
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    _registry(out_dir, {"event": "completed",
                        "experiment_id": exp_id, "step": step,
                        "best_val_composite": best,
                        "best_step": best_step})
    heartbeat(out_dir, {"event": "done", **summary})
    return summary


def export_npz(checkpoint, out_path, n_per_symbol=None, seed=0,
               device=None, cache_dir=None, data_root=None,
               manifest_path=None, fixture=False, regime_source="val"):
    """Generate benchmark windows plus a provenance sidecar.

    Default conditioning is paired validation causal regimes, one
    generated window per validation target. The sidecar
    (out_path + ".manifest.json") binds the arrays to the split
    manifest, ordered window ids, conditioning hash, checkpoint
    hash, config hash, seed, and counts, and carries the raw versus
    projected validity report. Official benchmark scoring rejects
    exports whose sidecar does not match the scored population.
    """
    if regime_source not in ("val", "train"):
        raise ValueError(f"unknown regime_source {regime_source!r}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(checkpoint, map_location=device,
                      weights_only=False)
    cfg = blob["config"]
    if fixture:
        train_split, val_split = fixture_windows(seed=cfg["seed"])
    else:
        train_split, val_split = load_train_val(
            cache_dir=cache_dir, data_root=data_root,
            manifest_path=manifest_path)
    normalizer = Normalizer.from_dict(blob["normalizer"])
    batcher = WindowBatcher(train_split, normalizer, seed=cfg["seed"])
    overrides = {k: v for k, v in blob["model_config"].items()
                 if k != "arch"}
    model = build_model(cfg["arch"], **overrides).to(device)
    model.load_state_dict(blob["model"])
    if n_per_symbol is None:
        n_per_symbol = min(len(e["windows"]) for e in val_split.values())
    regimes = split_regimes(val_split) if regime_source == "val" else None
    gen_pairs = generate_windows(
        model, batcher, normalizer, n_per_symbol, seed=seed,
        device=device, gen_steps=cfg.get("gen_steps", 20),
        regimes_by_symbol=regimes, return_raw=True)
    gen = {s: pair[1] for s, pair in gen_pairs.items()}
    np.savez_compressed(
        out_path, **{s: gen[s].astype(np.float32) for s in SYMBOLS
                     if s in gen})
    with open(checkpoint, "rb") as fh:
        checkpoint_hash = hashlib.sha256(fh.read()).hexdigest()
    manifest_sha = None
    ids_hash, conditioning_hash = {}, {}
    if not fixture:
        for symbol, entry in val_split.items():
            manifest_sha = entry.get("provenance", {}).get(
                "manifest_sha256")
            ids_hash[symbol] = entry.get("ordered_window_ids_hash")
            conditioning_hash[symbol] = entry.get("conditioning_hash")
    sidecar = {
        "schema": "flowforge-depth-generated-v1",
        "condition_source": regime_source,
        "manifest_sha256": manifest_sha,
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": blob.get("step"),
        "experiment_id": blob.get("experiment_id"),
        "generator_config_hash": canonical_json_sha256({
            "config": cfg, "model_config": blob["model_config"]}),
        "sampling_seed": seed,
        "gen_steps": cfg.get("gen_steps", 20),
        "number_of_windows": {s: int(len(gen[s])) for s in gen},
        "tiled_conditioning": bool(
            regime_source == "val" and any(
                n_per_symbol > len(val_split[s]["windows"])
                for s in gen)),
        "fixture": bool(fixture),
        "projection_report": {
            s: projection_report(pair[0], pair[1])
            for s, pair in gen_pairs.items()},
    }
    with open(out_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh, indent=2)
    return {s: list(gen[s].shape) for s in gen}


def _cfg_from_args(args):
    cfg = dict(DEFAULTS)
    if getattr(args, "config", None):
        with open(args.config) as fh:
            cfg.update(json.load(fh))
    for key in DEFAULTS:
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    cfg["arch"] = args.arch
    cfg["grad_checkpointing"] = bool(
        getattr(args, "grad_checkpointing", False))
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flowforge.depth_models")
    sub = parser.add_subparsers(dest="command", required=True)

    def data_args(p):
        p.add_argument("--cache-dir")
        p.add_argument("--data-root")
        p.add_argument("--manifest")
        p.add_argument("--jobs", type=int, default=1)
        p.add_argument("--fixture", action="store_true",
                       help="tiny synthetic windows, smoke runs only")

    def train_args(p):
        p.add_argument("--arch", required=True,
                       choices=["flow", "transformer"])
        p.add_argument("--out", required=True)
        p.add_argument("--config", help="JSON config file")
        p.add_argument("--resume")
        p.add_argument("--grad-checkpointing", action="store_true")
        for key, kind in (("batch_size", int), ("lr", float),
                          ("max_steps", int), ("max_minutes", float),
                          ("eval_every", int), ("eval_windows", int),
                          ("patience", int), ("checkpoint_minutes", float),
                          ("seed", int), ("gen_steps", int)):
            p.add_argument("--" + key.replace("_", "-"), type=kind)

    p_train = sub.add_parser("train")
    train_args(p_train)
    data_args(p_train)

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--arch", required=True,
                         choices=["flow", "transformer"])
    p_smoke.add_argument("--out", default="runs/smoke")

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--checkpoint", required=True)
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--n-per-symbol", type=int,
                       help="default: one per validation window")
    p_gen.add_argument("--regime-source", choices=["val", "train"],
                       default="val")
    p_gen.add_argument("--seed", type=int, default=0)
    data_args(p_gen)

    args = parser.parse_args(argv)
    if args.command == "smoke":
        cfg = dict(DEFAULTS, arch=args.arch, max_steps=4, eval_every=2,
                   eval_windows=16, batch_size=8, checkpoint_minutes=0.0)
        train_split, val_split = fixture_windows()
        summary = train(cfg, train_split, val_split, args.out)
        shapes = export_npz(os.path.join(args.out, "best.pt"),
                            os.path.join(args.out, "gen.npz"),
                            n_per_symbol=16, fixture=True)
        print(json.dumps({"smoke": summary, "npz_shapes": shapes}, indent=2))
        return 0
    if args.command == "generate":
        shapes = export_npz(args.checkpoint, args.out,
                            n_per_symbol=args.n_per_symbol, seed=args.seed,
                            cache_dir=args.cache_dir,
                            data_root=args.data_root,
                            manifest_path=args.manifest,
                            fixture=args.fixture,
                            regime_source=args.regime_source)
        print(json.dumps({"npz": args.out, "shapes": shapes}, indent=2))
        return 0
    cfg = _cfg_from_args(args)
    if args.fixture:
        train_split, val_split = fixture_windows(seed=cfg["seed"])
    else:
        train_split, val_split = load_train_val(
            cache_dir=args.cache_dir, data_root=args.data_root,
            manifest_path=args.manifest, jobs=args.jobs)
    train(cfg, train_split, val_split, args.out,
          resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
