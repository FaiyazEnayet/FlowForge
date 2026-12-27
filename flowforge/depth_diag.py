"""Exploratory diagnostic campaign for the depth benchmark.

Registered Dec 25, 2026 after the official 8,000-step bake-off:
both architectures returned do_not_scale, official scaling is
closed, and the null is reported with the same prominence as a
win. Everything here is exploratory follow-up on chronological
development folds inside Dec 17-20, 2026 only. Dec 21 validation
is never evaluated by this harness, the Dec 22-23 test split
stays sealed, and Dec 24 stays quarantined. See
docs/depth-diagnostic-campaign.md for the registration.

Folds: F1 trains Dec 17-18 and evaluates Dec 19; F2 trains
Dec 17-19 and evaluates Dec 20 (UTC). A window enters a fold
side only when its full history and target lie inside that
side's UTC bounds, so no eval second can leak into training,
normalization, retrieval pools, or fitted transforms.
Normalization, retrieval pools, and transforms are recomputed
independently per fold from fold-train windows only.

Experiments (seeds 0-4, 8,000 steps unless stated): original
flow control, sampling convergence at 20/40/80 Euler steps from
control checkpoints, EMA flow (decay 0.999), train-fitted log
spread transform, targeted feature-weighted loss, and a gated
20,000-step extension of the best intervention. Stop rules are
enforced by the queue runner, not just documented.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

from .bench import baselines as baselines_mod
from .bench import data as bench_data_mod
from .bench import metrics as metrics_mod
from .depth_models import data as depth_data_mod

SYMBOLS = ("BTCUSDT", "ETHUSDT")
SEEDS = (0, 1, 2, 3, 4)
BASE_STEPS = 8000
EXTENSION_STEPS = 20000
EMA_DECAY = 0.999
SAMPLING_STEPS = (20, 40, 80)
WEIGHTED_FEATURES = ("spread_bps", "imbalance5", "log_trade_volume",
                     "log_mid_return_bps")
INTERVENTIONS = ("ema", "spread_log", "weighted")
CONFIGS = ("control",) + INTERVENTIONS

# Stop-rule thresholds, registered before any diagnostic run.
SAMPLING_MIN_GAIN = 0.02        # doubling Euler steps must gain 2%
INTERVENTION_MIN_GAIN = 0.08    # mean pooled gain, both folds improve
EXTENSION_MIN_GAIN = 0.12       # pooled gain, no cond/temporal worsening
FREEZE_DATE = "2026-12-28"


def _day_ms(date_str):
    day = datetime.date.fromisoformat(date_str)
    start = datetime.datetime(day.year, day.month, day.day,
                              tzinfo=datetime.timezone.utc)
    return int(start.timestamp() * 1000)


FOLDS = {
    "F1": {"train": ("2026-12-17", "2026-12-19"),
           "eval": ("2026-12-19", "2026-12-20")},
    "F2": {"train": ("2026-12-17", "2026-12-20"),
           "eval": ("2026-12-20", "2026-12-21")},
}


def fold_bounds(fold, side):
    lo, hi = FOLDS[fold][side]
    return _day_ms(lo), _day_ms(hi)


def partition_mask(history_start_ms, target_end_ms, fold, side):
    """Windows whose history and target lie inside the fold side."""
    lo, hi = fold_bounds(fold, side)
    return ((np.asarray(history_start_ms) >= lo)
            & (np.asarray(target_end_ms) <= hi))


def load_train_cache(cache_path):
    """Load the official train cache arrays plus provenance.

    Only the Dec 17-20 train cache is accepted. A cache whose
    provenance split is not train, or whose windows reach Dec 21
    or later, is refused so this harness cannot touch validation
    or the sealed test split.
    """
    with np.load(cache_path) as blob:
        prov = json.loads(bytes(blob["__provenance_json"]).decode())
        if prov.get("split") != "train":
            raise ValueError(
                f"diagnostic harness accepts the train cache only; "
                f"provenance split is {prov.get('split')!r}")
        data = {}
        for symbol in SYMBOLS:
            entry = {
                "windows": blob[symbol],
                "regimes": blob[f"{symbol}__regime"],
                "last_state": blob[f"{symbol}__last_state"],
                "session_idx": blob[f"{symbol}__session_idx"],
                "segment": blob[f"{symbol}__segment"],
                "history_start_ms": blob[f"{symbol}__history_start_ms"],
                "target_start_ms": blob[f"{symbol}__target_start_ms"],
                "target_end_ms": blob[f"{symbol}__target_end_ms"],
            }
            if len(entry["windows"]) and int(
                    entry["target_end_ms"].max()) > _day_ms("2026-12-21"):
                raise ValueError(
                    f"{symbol} cache reaches Dec 21 or later; the "
                    "diagnostic harness is confined to Dec 17-20")
            data[symbol] = entry
    return data, prov


def build_fold(cache_data, fold):
    """Split cache windows into fold train/eval per symbol.

    Returns {side: {symbol: entry}} with windows, regimes, and
    timing arrays. Session boundaries and causal regimes are
    carried through unchanged from extraction; eligibility is
    the history-plus-target-inside-bounds rule above.
    """
    if fold not in FOLDS:
        raise ValueError(f"unknown fold {fold!r}; use {sorted(FOLDS)}")
    out = {"train": {}, "eval": {}}
    for symbol in SYMBOLS:
        entry = cache_data[symbol]
        masks = {side: partition_mask(entry["history_start_ms"],
                                      entry["target_end_ms"],
                                      fold, side)
                 for side in ("train", "eval")}
        if (masks["train"] & masks["eval"]).any():
            raise ValueError(f"{fold} {symbol} train/eval overlap")
        for side, mask in masks.items():
            out[side][symbol] = {
                key: value[mask] for key, value in entry.items()}
    return out


def fold_populations(fold_data):
    return {side: {symbol: int(len(entry["windows"]))
                   for symbol, entry in fold_data[side].items()}
            for side in ("train", "eval")}


class SpreadLogTransform:
    """Log spread transform fitted on fold-train windows only.

    Spread is strictly positive in physical units. The transform
    replaces spread_bps with log(spread_bps) and the regime
    mean_spread_bps with log(mean_spread_bps) before
    standardization, and inverts with exp before physical
    projection and scoring, so metric definitions never change.
    Fit records train spread quantiles for the registration
    record; the transform itself has no fitted parameters beyond
    the positivity floor observed on train.
    """

    def __init__(self, floor=1e-4, train_quantiles=None):
        self.floor = float(floor)
        self.train_quantiles = train_quantiles or {}

    @classmethod
    def fit(cls, train_split):
        idx = bench_data_mod.FEATURE_NAMES.index("spread_bps")
        spreads = np.concatenate(
            [e["windows"][:, :, idx].ravel()
             for e in train_split.values()])
        if (spreads <= 0).any():
            raise ValueError("train spread must be strictly positive")
        quantiles = {str(q): float(np.quantile(spreads, q))
                     for q in (0.01, 0.5, 0.99)}
        return cls(floor=float(spreads.min()), train_quantiles=quantiles)

    def transform_windows(self, windows):
        w = np.array(windows, dtype=np.float64, copy=True)
        idx = bench_data_mod.FEATURE_NAMES.index("spread_bps")
        w[:, :, idx] = np.log(np.maximum(w[:, :, idx], self.floor))
        return w

    def inverse_windows(self, windows):
        w = np.array(windows, dtype=np.float64, copy=True)
        idx = bench_data_mod.FEATURE_NAMES.index("spread_bps")
        w[:, :, idx] = np.exp(w[:, :, idx])
        return w

    def transform_regimes(self, regimes):
        r = np.array(regimes, dtype=np.float64, copy=True)
        idx = bench_data_mod.REGIME_NAMES.index("mean_spread_bps")
        r[:, idx] = np.log(np.maximum(r[:, idx], self.floor))
        return r

    def to_dict(self):
        return {"kind": "log_spread", "floor": self.floor,
                "train_quantiles": self.train_quantiles}

    @classmethod
    def from_dict(cls, blob):
        return cls(floor=blob["floor"],
                   train_quantiles=blob.get("train_quantiles"))


def feature_weights():
    """2x on targeted features, 1x elsewhere, normalized mean one."""
    weights = np.ones(len(bench_data_mod.FEATURE_NAMES))
    for name in WEIGHTED_FEATURES:
        weights[bench_data_mod.FEATURE_NAMES.index(name)] = 2.0
    return weights / weights.mean()


def apply_transform(split, transform):
    if transform is None:
        return split
    return {symbol: {**entry,
                     "windows": transform.transform_windows(
                         entry["windows"]),
                     "regimes": transform.transform_regimes(
                         entry["regimes"])}
            for symbol, entry in split.items()}


def fold_baselines(fold_data, seed=0):
    """Retrieval k=1 and chunk-copy per fold, train pool only."""
    out = {}
    for symbol in SYMBOLS:
        train = fold_data["train"][symbol]
        ev = fold_data["eval"][symbol]
        retrieval, _ = baselines_mod.causal_retrieval_windows(
            train["windows"], train["regimes"], ev["regimes"],
            seed=seed, k=1)
        chunk, _ = baselines_mod.chunk_copy_windows(
            train["windows"], len(ev["windows"]), seed=seed)
        out[symbol] = {
            "causal_retrieval_k1": metrics_mod.score_windows(
                ev["windows"], retrieval),
            "chunk_copy": metrics_mod.score_windows(
                ev["windows"], chunk),
        }
    pooled = {}
    for method in ("causal_retrieval_k1", "chunk_copy"):
        pooled[method] = float(np.mean(
            [out[s][method]["composite"] for s in SYMBOLS]))
    return {"per_symbol": out, "pooled": pooled,
            "populations": fold_populations(fold_data)}


def experiment_id(fold, config, seed, steps):
    payload = {"campaign": "depth-diagnostic-dec25", "fold": fold,
               "config": config, "seed": seed, "steps": steps,
               "arch": "flow", "ema_decay": EMA_DECAY
               if config == "ema" else None,
               "weighted_features": list(WEIGHTED_FEATURES)
               if config == "weighted" else None}
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class EMA:
    """Exponential moving average of model weights.

    Initialized from the original model weights; the raw
    optimizer trajectory is unchanged. Evaluation and export use
    EMA weights for the ema configuration.
    """

    def __init__(self, model, decay=EMA_DECAY):
        import torch
        self.decay = float(decay)
        self.shadow = {name: p.detach().clone().float()
                       for name, p in model.named_parameters()}
        self._torch = torch

    @property
    def num_updates(self):
        return getattr(self, "_updates", 0)

    def update(self, model):
        self._updates = self.num_updates + 1
        with self._torch.no_grad():
            for name, p in model.named_parameters():
                self.shadow[name].mul_(self.decay).add_(
                    p.detach().float(), alpha=1.0 - self.decay)

    def apply_to(self, model):
        """Copy EMA weights into model; return raw backup."""
        backup = {}
        with self._torch.no_grad():
            for name, p in model.named_parameters():
                backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(p.dtype))
        return backup

    def restore(self, model, backup):
        with self._torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(backup[name])

    def state_dict(self):
        return {name: value.clone()
                for name, value in self.shadow.items()}

    def load_state_dict(self, state):
        for name in self.shadow:
            self.shadow[name].copy_(state[name].float())


def flow_loss(model, x, symbol_id, regime, weights=None,
              generator=None):
    """Rectified flow loss, optionally feature-weighted.

    Identical to FlowMatchingGenerator.loss when weights is
    None; with weights, per-feature squared error is averaged
    with the registered weights (mean one) instead of uniformly.
    """
    import torch
    import torch.nn.functional as F
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                        generator=generator)
    t = torch.rand(x.shape[0], device=x.device, generator=generator)
    xt = (1 - t[:, None, None]) * noise + t[:, None, None] * x
    pred = model.velocity(xt, t, symbol_id, regime)
    if weights is None:
        return F.mse_loss(pred, x - noise)
    w = torch.as_tensor(weights, device=x.device, dtype=x.dtype)
    per_feature = ((pred - (x - noise)) ** 2).mean(dim=(0, 1))
    return (per_feature * w).mean()


def _generate_raw(model, normalizer, transform, eval_split, seed,
                  gen_steps, device):
    """Paired generation on eval causal regimes, raw units."""
    import torch
    model.eval()
    out = {}
    for sid, symbol in enumerate(SYMBOLS):
        raw_regimes = eval_split[symbol]["regimes"]
        if transform is not None:
            raw_regimes = transform.transform_regimes(raw_regimes)
        regimes = normalizer.transform_regime(raw_regimes)
        chunks = []
        gen = torch.Generator(device=device).manual_seed(
            seed + 100 + sid)
        for start in range(0, len(regimes), 256):
            r = torch.as_tensor(regimes[start:start + 256],
                                device=device)
            s = torch.full((len(r),), sid, dtype=torch.long,
                           device=device)
            z = model.generate(s, r, steps=gen_steps, generator=gen)
            chunks.append(z.float().cpu().numpy())
        raw = normalizer.inverse(np.concatenate(chunks))
        if transform is not None:
            raw = transform.inverse_windows(raw)
        out[symbol] = depth_data_mod.physical_projection(raw)
    model.train()
    return out


def _evaluate(model, normalizer, transform, eval_split, seed,
              gen_steps, device):
    gen = _generate_raw(model, normalizer, transform, eval_split,
                        seed + 777, gen_steps, device)
    scores = {symbol: metrics_mod.score_windows(
        eval_split[symbol]["windows"], gen[symbol])
        for symbol in SYMBOLS}
    pooled = float(np.mean([s["composite"] for s in scores.values()]))
    return pooled, scores


def _score_summary(scores):
    return {symbol: {key: scores[symbol][key] for key in
                     ("composite", "marginal", "temporal",
                      "conditional", "validity", "estimable")}
            for symbol in SYMBOLS}


def train_run(fold, config, seed, steps, fold_data, out_dir,
              device=None, eval_every=1000, patience=4,
              batch_size=64, lr=2e-4, gen_steps=20):
    """One diagnostic training run. Exploratory identity only."""
    import torch
    from .depth_models import models as models_mod
    from .depth_models import train as train_mod
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    transform = (SpreadLogTransform.fit(fold_data["train"])
                 if config == "spread_log" else None)
    train_split = apply_transform(fold_data["train"], transform)
    normalizer = depth_data_mod.Normalizer.fit(train_split)
    batcher = depth_data_mod.WindowBatcher(train_split, normalizer,
                                           seed=seed)
    train_mod.set_seed(seed)
    model = models_mod.build_model("flow").to(device)
    ema = EMA(model) if config == "ema" else None
    weights = feature_weights() if config == "weighted" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    exp_id = experiment_id(fold, config, seed, steps)
    best = {"pooled": None, "step": None, "scores": None}
    stale = 0
    started = time.time()
    step = 0
    while step < steps:
        x, sid, regime = batcher.batch(batch_size)
        x_t = torch.as_tensor(x, device=device)
        sid_t = torch.as_tensor(sid, device=device)
        regime_t = torch.as_tensor(regime, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            loss = flow_loss(model, x_t, sid_t, regime_t,
                             weights=weights)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(model)
        step += 1
        if step % eval_every == 0 or step == steps:
            backup = ema.apply_to(model) if ema else None
            pooled, scores = _evaluate(
                model, normalizer, transform, fold_data["eval"],
                seed, gen_steps, device)
            eligible = all(s["estimable"] for s in scores.values())
            record = {"step": step, "loss": float(loss.item()),
                      "eval_pooled": pooled, "eligible": eligible,
                      "elapsed_min": (time.time() - started) / 60}
            with open(os.path.join(out_dir, "heartbeat.jsonl"),
                      "a") as fh:
                fh.write(json.dumps(record) + "\n")
            print(json.dumps({"run": f"{fold}-{config}-seed{seed}",
                              **record}), flush=True)
            if eligible and (best["pooled"] is None
                             or pooled < best["pooled"]):
                best = {"pooled": pooled, "step": step,
                        "scores": _score_summary(scores)}
                stale = 0
                payload = {
                    "state_dict": {k: v.detach().cpu()
                                   for k, v in
                                   model.state_dict().items()},
                    "normalizer": normalizer.to_dict(),
                    "transform": transform.to_dict()
                    if transform else None,
                    "fold": fold, "config": config, "seed": seed,
                    "steps": steps, "best_step": step,
                    "experiment_id": exp_id,
                    "ema_decay": EMA_DECAY if ema else None,
                }
                train_mod.atomic_save(
                    payload, os.path.join(out_dir, "best.pt"))
            else:
                stale += 1
            if backup is not None:
                ema.restore(model, backup)
            if stale >= patience:
                break
    summary = {
        "campaign": "depth-diagnostic-dec25",
        "status": "completed" if best["pooled"] is not None
        else "no_eligible_checkpoint",
        "fold": fold, "config": config, "seed": seed,
        "steps_budget": steps, "steps_run": step,
        "best_step": best["step"], "best_pooled": best["pooled"],
        "best_scores": best["scores"],
        "experiment_id": exp_id, "device": device,
        "gen_steps": gen_steps,
        "populations": fold_populations(fold_data),
        "transform": transform.to_dict() if transform else None,
        "weights": weights.tolist() if weights is not None else None,
        "elapsed_min": (time.time() - started) / 60,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    return summary


def sampling_sweep(fold, seed, fold_data, run_dir, device=None,
                   steps_list=SAMPLING_STEPS):
    """20/40/80 Euler steps from the control best checkpoint."""
    import torch
    from .depth_models import models as models_mod
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(os.path.join(run_dir, "best.pt"),
                      map_location="cpu", weights_only=False)
    if ckpt["config"] != "control" or ckpt["fold"] != fold:
        raise ValueError("sampling sweep needs the fold control "
                         "checkpoint")
    normalizer = depth_data_mod.Normalizer.from_dict(
        ckpt["normalizer"])
    model = models_mod.build_model("flow").to(device)
    model.load_state_dict(ckpt["state_dict"])
    results = {}
    for gen_steps in steps_list:
        pooled, scores = _evaluate(model, normalizer, None,
                                   fold_data["eval"], seed,
                                   gen_steps, device)
        results[str(gen_steps)] = {
            "pooled": pooled, "scores": _score_summary(scores)}
    out = {"fold": fold, "seed": seed,
           "experiment_id": ckpt["experiment_id"],
           "results": results}
    with open(os.path.join(run_dir, "sampling.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return out


def _pooled_by_fold(summaries, config):
    """Mean pooled composite per fold for one config."""
    out = {}
    for fold in FOLDS:
        vals = [s["best_pooled"] for s in summaries
                if s["fold"] == fold and s["config"] == config
                and s["best_pooled"] is not None]
        out[fold] = float(np.mean(vals)) if vals else None
    return out


def _component_by_fold(summaries, config, component):
    out = {}
    for fold in FOLDS:
        vals = []
        for s in summaries:
            if (s["fold"] == fold and s["config"] == config
                    and s["best_scores"]):
                vals.append(float(np.mean(
                    [s["best_scores"][sym][component]
                     for sym in SYMBOLS])))
        out[fold] = float(np.mean(vals)) if vals else None
    return out


def intervention_decision(summaries, config):
    """Registered stop rule for one intervention vs control."""
    control = _pooled_by_fold(summaries, "control")
    cand = _pooled_by_fold(summaries, config)
    if any(v is None for v in list(control.values())
           + list(cand.values())):
        return {"config": config, "passes": False,
                "reason": "incomplete fold results",
                "control": control, "candidate": cand}
    gains = {fold: 1.0 - cand[fold] / control[fold] for fold in FOLDS}
    mean_gain = float(np.mean(list(gains.values())))
    passes = (all(g > 0 for g in gains.values())
              and mean_gain >= INTERVENTION_MIN_GAIN)
    return {"config": config, "passes": passes, "gains": gains,
            "mean_gain": mean_gain, "control": control,
            "candidate": cand,
            "threshold": INTERVENTION_MIN_GAIN}


def extension_decision(summaries, config):
    """20k extension gate: 12% pooled, no cond/temporal worsening."""
    base = intervention_decision(summaries, config)
    worsened = {}
    for component in ("conditional", "temporal"):
        control = _component_by_fold(summaries, "control", component)
        cand = _component_by_fold(summaries, config, component)
        worsened[component] = {
            fold: (cand[fold] is None or control[fold] is None
                   or cand[fold] > control[fold]) for fold in FOLDS}
    passes = (base["mean_gain"] is not None
              and base["mean_gain"] >= EXTENSION_MIN_GAIN
              and all(base["gains"][f] > 0 for f in FOLDS)
              and not any(any(v.values()) for v in worsened.values()))
    return {**base, "extension_passes": bool(passes),
            "extension_threshold": EXTENSION_MIN_GAIN,
            "component_worsened": worsened}


def sampling_decision(sweeps):
    """Stop increasing Euler steps when doubling gains under 2%."""
    means = {}
    for gen_steps in SAMPLING_STEPS:
        vals = [s["results"][str(gen_steps)]["pooled"]
                for s in sweeps if str(gen_steps) in s["results"]]
        means[gen_steps] = float(np.mean(vals)) if vals else None
    gains = {}
    for lo, hi in zip(SAMPLING_STEPS, SAMPLING_STEPS[1:]):
        gains[f"{lo}->{hi}"] = (
            None if means[lo] is None or means[hi] is None
            else 1.0 - means[hi] / means[lo])
    recommended = SAMPLING_STEPS[0]
    for lo, hi in zip(SAMPLING_STEPS, SAMPLING_STEPS[1:]):
        gain = gains[f"{lo}->{hi}"]
        if gain is not None and gain >= SAMPLING_MIN_GAIN:
            recommended = hi
        else:
            break
    return {"means": {str(k): v for k, v in means.items()},
            "gains": gains, "recommended_steps": recommended,
            "threshold": SAMPLING_MIN_GAIN}


def _run_dir(root, fold, config, seed, steps):
    suffix = "" if steps == BASE_STEPS else f"-{steps // 1000}k"
    return os.path.join(root, f"{fold}-{config}-seed{seed}{suffix}")


def _load_summaries(root):
    summaries = []
    if not os.path.isdir(root):
        return summaries
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "summary.json")
        if os.path.isfile(path):
            with open(path) as fh:
                summaries.append(json.load(fh))
    return summaries


def _queue_one(root, fold, config, seed, steps, fold_data, log):
    """Run or skip one queue entry; preserve interrupted attempts."""
    run_dir = _run_dir(root, fold, config, seed, steps)
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.isfile(summary_path):
        log(f"SKIP {fold} {config} seed {seed} steps {steps} "
            "(completed summary present)")
        with open(summary_path) as fh:
            return json.load(fh)
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        stamp = time.strftime("%Y%m%dT%H%M%S")
        preserved = f"{run_dir}.interrupted-{stamp}"
        os.replace(run_dir, preserved)
        log(f"PRESERVE interrupted {run_dir} -> {preserved}; "
            "restarting from registered seed")
    log(f"TRAIN {fold} {config} seed {seed} steps {steps} "
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')}")
    summary = train_run(fold, config, seed, steps, fold_data, run_dir)
    log(f"DONE {fold} {config} seed {seed} "
        f"best_pooled={summary['best_pooled']} "
        f"status={summary['status']}")
    return summary


def run_queue(cache_path, root, seeds=SEEDS, device=None):
    """Sequential resumable diagnostic queue with enforced stops.

    Order: fold baselines, control both folds, sampling sweep,
    interventions, decisions, gated 20k extension of the best
    passing intervention only. Dec 28 freeze is recorded in the
    decision file; the queue never evaluates Dec 21.
    """
    os.makedirs(root, exist_ok=True)
    log_path = os.path.join(root, "queue.log")

    def log(message):
        print(message, flush=True)
        with open(log_path, "a") as fh:
            fh.write(message + "\n")

    cache_data, prov = load_train_cache(cache_path)
    folds = {fold: build_fold(cache_data, fold) for fold in FOLDS}
    log(f"DIAGNOSTIC QUEUE START {time.strftime('%Y-%m-%dT%H:%M:%S')} "
        f"freeze={FREEZE_DATE} exploratory, Dec 17-20 folds only")
    for fold in FOLDS:
        path = os.path.join(root, f"baselines-{fold}.json")
        if not os.path.isfile(path):
            result = fold_baselines(folds[fold])
            with open(path, "w") as fh:
                json.dump(result, fh, indent=1, sort_keys=True,
                          default=float)
            log(f"BASELINES {fold} pooled={result['pooled']} "
                f"populations={result['populations']}")
    summaries = []
    for fold in FOLDS:
        for seed in seeds:
            summaries.append(_queue_one(
                root, fold, "control", seed, BASE_STEPS,
                folds[fold], log))
    sweeps = []
    for fold in FOLDS:
        for seed in seeds:
            run_dir = _run_dir(root, fold, "control", seed,
                               BASE_STEPS)
            path = os.path.join(run_dir, "sampling.json")
            if os.path.isfile(path):
                with open(path) as fh:
                    sweeps.append(json.load(fh))
            elif os.path.isfile(os.path.join(run_dir, "best.pt")):
                sweeps.append(sampling_sweep(
                    fold, seed, folds[fold], run_dir, device=device))
                log(f"SAMPLING {fold} seed {seed} done")
    sampling = sampling_decision(sweeps)
    log(f"SAMPLING DECISION {json.dumps(sampling)}")
    for config in INTERVENTIONS:
        for fold in FOLDS:
            for seed in seeds:
                summaries.append(_queue_one(
                    root, fold, config, seed, BASE_STEPS,
                    folds[fold], log))
    summaries = _load_summaries(root)
    decisions = {config: extension_decision(summaries, config)
                 for config in INTERVENTIONS}
    passing = [c for c in INTERVENTIONS
               if decisions[c]["extension_passes"]]
    best = (max(passing, key=lambda c: decisions[c]["mean_gain"])
            if passing else None)
    decision_record = {
        "freeze_date": FREEZE_DATE,
        "sampling": sampling,
        "interventions": decisions,
        "extension_config": best,
        "extension_rule": (
            f"20k only if mean pooled gain >= "
            f"{EXTENSION_MIN_GAIN:.0%} on both folds with no "
            "conditional or temporal worsening on either fold"),
    }
    with open(os.path.join(root, "decisions.json"), "w") as fh:
        json.dump(decision_record, fh, indent=1, sort_keys=True)
    log(f"DECISIONS {json.dumps(decision_record)}")
    if best is None:
        log("EXTENSION SKIPPED: no intervention cleared the "
            "registered 12% gate; queue stops, freeze Dec 28")
    else:
        log(f"EXTENSION {best} cleared the gate; running 20k "
            "seeds 0-4 both folds")
        for fold in FOLDS:
            for seed in seeds:
                _queue_one(root, fold, best, seed, EXTENSION_STEPS,
                           folds[fold], log)
    log(f"DIAGNOSTIC QUEUE COMPLETE "
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')}")
    return decision_record


def pack_sendback(root, out_path):
    """Tar summaries, decisions, baselines, logs; no weights/arrays."""
    import tarfile
    keep_suffixes = ("summary.json", "sampling.json",
                     "heartbeat.jsonl")
    with tarfile.open(out_path, "w:gz") as tar:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.isfile(path) and (
                    name.startswith("baselines-")
                    or name in ("decisions.json", "queue.log")):
                tar.add(path, arcname=name)
            elif os.path.isdir(path):
                for inner in sorted(os.listdir(path)):
                    if inner in keep_suffixes:
                        tar.add(os.path.join(path, inner),
                                arcname=f"{name}/{inner}")
    digest = hashlib.sha256()
    with open(out_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return {"path": out_path, "sha256": digest.hexdigest(),
            "bytes": os.path.getsize(out_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Exploratory depth diagnostic campaign")
    sub = parser.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--cache", required=True)
    q.add_argument("--root", default="runs-diagnostic")
    b = sub.add_parser("baselines")
    b.add_argument("--cache", required=True)
    b.add_argument("--fold", choices=sorted(FOLDS), required=True)
    p = sub.add_parser("pack")
    p.add_argument("--root", default="runs-diagnostic")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "queue":
        run_queue(args.cache, args.root)
    elif args.cmd == "baselines":
        cache_data, _ = load_train_cache(args.cache)
        result = fold_baselines(build_fold(cache_data, args.fold))
        print(json.dumps(result, indent=1, sort_keys=True,
                         default=float))
    elif args.cmd == "pack":
        print(json.dumps(pack_sendback(args.root, args.out),
                         indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
