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
import glob
import hashlib
import os
import time
import uuid

import numpy as np
import torch

from ..bench import campaign as campaign_mod
from ..bench import data as bench_data_mod
from ..bench import metrics as metrics_mod
from ..bench import strict_json as strict_json_mod
from . import data as depth_data_mod
from . import models as models_mod

# External alias only; internal code reads the authoritative
# campaign mapping through campaign_mod so rebinding
# this name cannot drift the registered defaults.
DEFAULTS = campaign_mod.DEFAULT_EXPERIMENT_CONFIG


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
        fh.write(strict_json_mod.dumps_strict(record) + "\n")
    print(strict_json_mod.dumps_strict(record), flush=True)


@torch.no_grad()
def generate_windows(model, batcher, normalizer, n_per_symbol, seed,
                     device, gen_steps=None, regimes_by_symbol=None,
                     return_raw=False):
    """Raw-unit generated windows per symbol.

    With regimes_by_symbol (raw causal regime vectors, normally the
    validation split's), generation is paired: window i conditions
    on validation regime i, tiling deterministically if more windows
    are requested than regimes available. Without it, regimes are
    sampled from train causal regimes.
    """
    if gen_steps is None:
        gen_steps = campaign_mod.DEFAULT_EXPERIMENT_CONFIG["gen_steps"]
    model.eval()
    out = {}
    for sid, symbol in enumerate(batcher.symbols):
        n_symbol = (n_per_symbol[symbol]
                    if isinstance(n_per_symbol, dict) else n_per_symbol)
        if regimes_by_symbol is not None:
            raw_regimes = np.asarray(regimes_by_symbol[symbol],
                                     dtype=np.float64)
            reps = int(np.ceil(n_symbol / len(raw_regimes)))
            raw_regimes = np.tile(raw_regimes, (reps, 1))[:n_symbol]
            regimes = normalizer.transform_regime(raw_regimes)
        else:
            regimes = batcher.sample_regimes(symbol, n_symbol,
                                             seed + sid)
        regime_t = torch.as_tensor(regimes, device=device)
        symbol_t = torch.full((n_symbol,), sid, dtype=torch.long,
                              device=device)
        gen = torch.Generator(device=device).manual_seed(seed + 100 + sid)
        chunks = []
        for start in range(0, n_symbol, 256):
            r = regime_t[start:start + 256]
            s = symbol_t[start:start + 256]
            if model.arch == "flow":
                z = model.generate(s, r, steps=gen_steps, generator=gen)
            else:
                z = model.generate(s, r, generator=gen)
            chunks.append(z.float().cpu().numpy())
        raw = normalizer.inverse(np.concatenate(chunks))
        out[symbol] = (raw, depth_data_mod.physical_projection(raw)) if return_raw \
            else depth_data_mod.physical_projection(raw)
    model.train()
    return out


def evaluate(model, batcher, normalizer, val_split, cfg, device):
    """Validation scores per symbol on each symbol's population.

    eval_windows=0 evaluates every validation window of every
    symbol. A positive cap applies per symbol (min(cap, available)
    each); symbols are never truncated to the smaller population.
    """
    val_windows = depth_data_mod.split_windows(val_split)
    val_regimes = depth_data_mod.split_regimes(val_split)
    requested = cfg.get("eval_windows") or 0
    counts = {symbol: (len(windows) if not requested
                       else min(requested, len(windows)))
              for symbol, windows in val_windows.items()}
    gen = generate_windows(
        model, batcher, normalizer, counts, seed=cfg["seed"] + 777,
        device=device, gen_steps=cfg["gen_steps"],
        regimes_by_symbol={s: r[:counts[s]]
                           for s, r in val_regimes.items()})
    scores = {symbol: metrics_mod.score_windows(val_windows[symbol][:counts[symbol]],
                                    gen[symbol])
              for symbol in val_windows}
    composite = float(np.mean([s["composite"] for s in scores.values()]))
    return composite, scores


def evaluation_eligible(scores):
    """(eligible, reasons): a checkpoint may become best only when
    every registered asset is explicitly estimable with finite
    components. An inestimable lower composite never wins."""
    reasons = []
    if sorted(scores) != sorted(campaign_mod.REQUIRED_SYMBOLS):
        reasons.append(
            f"evaluation symbols {sorted(scores)} are not exactly "
            f"the registered {list(campaign_mod.REQUIRED_SYMBOLS)}; empty, partial, or "
            "extra-asset evaluations can never become best")
    for symbol, score in sorted(scores.items()):
        if score.get("estimable") is not True:
            reasons.append(
                f"{symbol} inestimable: "
                + "; ".join(score.get("inestimable_reasons", [])
                            or ["estimable flag missing or False"]))
        for key in ("composite", "marginal", "temporal",
                    "conditional", "validity"):
            value = score.get(key)
            if not isinstance(value, (int, float)) \
                    or not np.isfinite(value):
                reasons.append(f"{symbol} {key} is not finite")
    return not reasons, reasons


def source_snapshot_sha256():
    """Hash of the depth benchmark and model source files.

    Works in a bundle without .git, so experiment identity binds
    the exact code that ran, not just a claimed revision.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [here, os.path.join(here, "..", "bench")]
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*.py"))):
            digest.update(os.path.basename(root).encode())
            digest.update(os.path.basename(path).encode())
            with open(path, "rb") as fh:
                digest.update(fh.read())
    return digest.hexdigest()


def _precision_label(device):
    return "amp-fp16" if device == "cuda" else "fp32"


def lineage_id(cfg, train_split, val_split, model_config, device):
    """Training lineage: model, data, seed, and optimization setup.

    Budget and evaluation-schedule keys are excluded here and
    included in experiment_id, so an 8k, 20k, and 40k run share a
    lineage but never an experiment identity.
    """
    input_mode, manifest_sha = depth_data_mod.split_ancestry(train_split, val_split)
    return bench_data_mod.canonical_json_sha256({
        "input_mode": input_mode,
        "training_manifest_sha256": manifest_sha,
        "training_seed": cfg["seed"],
        "arch": cfg["arch"],
        "config": {k: cfg.get(k) for k in sorted(campaign_mod.DEFAULT_EXPERIMENT_CONFIG)
                   if k not in campaign_mod.RESUME_MUTABLE_KEYS},
        "grad_checkpointing": bool(cfg.get("grad_checkpointing",
                                           False)),
        "precision": _precision_label(device),
        "model_config": model_config,
        "train_fingerprint": depth_data_mod.split_fingerprint(train_split),
        "val_fingerprint": depth_data_mod.split_fingerprint(val_split),
        "metric_revision": metrics_mod.METRIC_REVISION,
        "extraction_revision": bench_data_mod.EXTRACTION_REVISION,
        "source_snapshot_sha256": source_snapshot_sha256(),
    })[:16]


def experiment_id(cfg, train_split, val_split, model_config,
                  device="cpu"):
    """Full registered experiment identity, budget included."""
    return bench_data_mod.canonical_json_sha256({
        "lineage_id": lineage_id(cfg, train_split, val_split,
                                 model_config, device),
        "config": {k: cfg.get(k) for k in sorted(campaign_mod.DEFAULT_EXPERIMENT_CONFIG)},
        "grad_checkpointing": bool(cfg.get("grad_checkpointing",
                                           False)),
    })[:16]


def _registry(out_dir, record):
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with open(os.path.join(out_dir, "registry.jsonl"), "a") as fh:
        fh.write(strict_json_mod.dumps_strict(record) + "\n")


def _rng_state(batcher):
    return {
        "batcher": batcher.rng.bit_generator.state,
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else []),
    }


def _cpu_byte_tensor(value):
    """Generator state as a CPU byte tensor, wherever it was saved.

    A checkpoint loaded with map_location on CUDA can carry the
    CPU generator state on the GPU; torch.set_rng_state requires
    a CPU byte tensor. Converting explicitly makes restore correct
    regardless of how the checkpoint was mapped.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", dtype=torch.uint8)
    return torch.as_tensor(np.asarray(value), dtype=torch.uint8)


def _restore_rng(state, batcher):
    batcher.rng.bit_generator.state = state["batcher"]
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_cpu_byte_tensor(state["torch_cpu"]))
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(
            [_cpu_byte_tensor(s) for s in state["torch_cuda"]])


def _split_array_fingerprint(split_data, split_name, manifest_sha):
    """Campaign array fingerprint from loaded split entries.

    Every component is recomputed from the actual arrays and
    window ids in memory, never read from stored metadata
    hashes: mutating a regime value or a window id after
    loading changes the fingerprint and fails campaign
    admission before optimization. Stored hashes, when
    present, must agree with the recomputed values.
    """
    ids_hash, conditioning_hash = {}, {}
    for symbol, entry in split_data.items():
        if "window_ids" not in entry:
            raise ValueError(
                f"{split_name} {symbol} entry carries no window "
                "ids; campaign admission recomputes the ordered "
                "id hash from the ids themselves and never "
                "trusts a stored hash")
        ids_hash[symbol] = bench_data_mod.ordered_ids_hash(entry["window_ids"])
        conditioning_hash[symbol] = bench_data_mod.array_digest(entry["regimes"])
        for field, recomputed in (
                ("ordered_window_ids_hash", ids_hash[symbol]),
                ("conditioning_hash", conditioning_hash[symbol])):
            stored = entry.get(field)
            if stored is not None and stored != recomputed:
                raise ValueError(
                    f"{split_name} {symbol} stored {field} does "
                    "not match the value recomputed from the "
                    "actual arrays and window ids; altered "
                    "conditioning or identities cannot enter "
                    "campaign training under a stale hash")
    identity = {
        "manifest_sha256": manifest_sha,
        "split": split_name,
        "extraction_revision": bench_data_mod.EXTRACTION_REVISION,
        "symbols": sorted(split_data),
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
        "target_array_hash": {
            s: bench_data_mod.array_digest(e["windows"])
            for s, e in split_data.items()},
        "windows_per_symbol": {
            s: int(len(e["windows"]))
            for s, e in split_data.items()},
    }
    return campaign_mod.array_fingerprint(identity)


def _campaign_admission(campaign, cfg, model_config, input_mode,
                        manifest_sha, train_split, val_split):
    """(campaign_hash, config_hash) or raise.

    Official training under an approved campaign freezes the
    exact configuration (selection population included) and
    binds the loaded caches to the campaign fingerprints, the
    same admission preflight and scoring derive from.
    """
    config_hash = campaign_mod.experiment_config_hash(
        cfg["arch"], cfg, model_config,
        cfg.get("grad_checkpointing", False))
    if campaign is None:
        return None, config_hash
    problems = campaign_mod.campaign_problems(campaign)
    if problems:
        raise ValueError("campaign manifest rejected: "
                         + "; ".join(problems))
    if input_mode != "official":
        raise ValueError(
            "campaign training requires official manifest-backed "
            f"ancestry, got {input_mode!r}")
    if manifest_sha != campaign["split_manifest_sha256"]:
        raise ValueError("training manifest does not match the "
                         "approved campaign")
    registered = campaign_mod.registered_experiment(
        campaign, cfg["arch"], cfg["seed"])
    if registered is None:
        raise ValueError(
            "no registered campaign experiment for "
            f"{cfg['arch']} seed {cfg['seed']}")
    if registered["config_hash"] != config_hash:
        raise ValueError(
            "training configuration does not match the "
            "registered campaign configuration (selection "
            "population, budget, schedule, and model overrides "
            "are frozen per experiment)")
    if _split_array_fingerprint(train_split, "train",
                                manifest_sha) \
            != campaign["train_array_fingerprint"]:
        raise ValueError("training cache fingerprint does not "
                         "match the approved campaign")
    if _split_array_fingerprint(val_split, "val", manifest_sha) \
            != campaign["val_array_fingerprint"]:
        raise ValueError("validation cache fingerprint does not "
                         "match the approved campaign")
    return campaign_mod.campaign_hash(campaign), config_hash


def build_selection_artifact(run_dir):
    """Selection record from summary plus registry.

    Independent of the export sidecar: generated from the
    completed training summary and its terminal registry event,
    binding the selected checkpoint step and file hash. A
    post-export sidecar edit cannot upgrade checkpoint role
    against this record.
    """
    summary_path = os.path.join(run_dir, "summary.json")
    registry_path = os.path.join(run_dir, "registry.jsonl")
    with open(summary_path) as fh:
        summary = strict_json_mod.loads_strict(fh.read())
    if summary.get("status") != "completed" \
            or summary.get("best_step") is None:
        raise ValueError(
            "selection artifact requires a completed run with a "
            "registered selected checkpoint")
    terminal = None
    with open(registry_path) as fh:
        for line in fh:
            record = strict_json_mod.loads_strict(line)
            if record.get("event") in ("completed",
                                       "no_eligible_checkpoint"):
                terminal = record
    if terminal is None or terminal.get("event") != "completed" \
            or terminal.get("experiment_id") \
            != summary["experiment_id"] \
            or terminal.get("attempt_id") != summary["attempt_id"] \
            or terminal.get("best_step") != summary["best_step"] \
            or terminal.get("config_hash") \
            != summary.get("config_hash") \
            or terminal.get("campaign_hash") \
            != summary.get("campaign_hash") \
            or terminal.get("selected_experiment_id") \
            != summary.get("selected_experiment_id"):
        raise ValueError(
            "registry terminal event does not match the run "
            "summary; selection cannot be established")
    best_path = os.path.join(run_dir, "best.pt")
    with open(best_path, "rb") as fh:
        best_sha = hashlib.sha256(fh.read()).hexdigest()
    if best_sha != summary.get("best_checkpoint_sha256"):
        raise ValueError(
            "best.pt file hash does not match the run summary")
    selection = {
        "schema": campaign_mod.SELECTION_SCHEMA,
        "experiment_id": summary.get("selected_experiment_id")
        or summary["experiment_id"],
        "attempt_id": summary.get("selected_attempt_id")
        or summary["attempt_id"],
        "summary_experiment_id": summary["experiment_id"],
        "summary_attempt_id": summary["attempt_id"],
        "lineage_id": summary["lineage_id"],
        "training_seed": summary["training_seed"],
        "arch": summary["arch"],
        "input_mode": summary["input_mode"],
        "training_manifest_sha256":
            summary["training_manifest_sha256"],
        "data_fingerprint": summary["data_fingerprint"],
        "config_hash": summary["config_hash"],
        "campaign_hash": summary.get("campaign_hash"),
        "selected_step": summary["best_step"],
        "selected_checkpoint_sha256": best_sha,
        "checkpoint_role": "best",
    }
    return selection


def train(cfg, train_split, val_split, out_dir, resume=None,
          device=None, model_overrides=None, campaign=None):
    if cfg.get("arch") not in campaign_mod.CANDIDATE_ARCHS:
        raise ValueError(f"unknown arch {cfg.get('arch')!r}")
    if not campaign_mod.is_genuine_int(cfg.get("seed")):
        raise ValueError("training seed must be a genuine "
                         "integer, never a boolean or float")
    for key in ("batch_size", "max_steps", "eval_every",
                "patience", "gen_steps"):
        if not campaign_mod.is_genuine_int(cfg.get(key)) or cfg[key] <= 0:
            raise ValueError(f"config {key} must be a positive "
                             "genuine integer")
    if not campaign_mod.is_genuine_int(cfg.get("eval_windows")) \
            or cfg["eval_windows"] < 0:
        raise ValueError("config eval_windows must be a "
                         "non-negative genuine integer")
    if not resume and os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ValueError(
            f"{out_dir} is not empty; a fresh run refuses to "
            "overwrite existing evidence. Resume explicitly or "
            "choose a new output directory")
    os.makedirs(out_dir, exist_ok=True)
    attempt_id = uuid.uuid4().hex[:16]
    parent_attempt_id = None
    parent_experiment_id = None
    set_seed(cfg["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    normalizer = depth_data_mod.Normalizer.fit(train_split)
    batcher = depth_data_mod.WindowBatcher(train_split, normalizer, seed=cfg["seed"])
    model = models_mod.build_model(cfg["arch"],
                        grad_checkpointing=cfg.get("grad_checkpointing",
                                                   False),
                        **(model_overrides or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    input_mode, training_manifest_sha = depth_data_mod.split_ancestry(
        train_split, val_split)
    lin_id = lineage_id(cfg, train_split, val_split,
                        model.config(), device)
    exp_id = experiment_id(cfg, train_split, val_split,
                           model.config(), device)
    data_fingerprint = {
        "train": depth_data_mod.split_fingerprint(train_split),
        "val": depth_data_mod.split_fingerprint(val_split),
        "normalizer": depth_data_mod.normalizer_fingerprint(normalizer),
    }
    approved_campaign_hash, config_hash = _campaign_admission(
        campaign, cfg, model.config(), input_mode,
        training_manifest_sha, train_split, val_split)
    selected_experiment_id = None
    selected_attempt_id = None
    step, best, stale, best_step = 0, float("inf"), 0, None
    elapsed_before = 0.0
    loss_history, batch_index_history = [], []
    summary_path = os.path.join(out_dir, "summary.json")
    if resume:
        # Load to CPU first so generator states stay CPU tensors;
        # model and optimizer state move to the device explicitly
        # through load_state_dict on already-placed modules.
        blob = torch.load(resume, map_location="cpu",
                          weights_only=False)
        required = ("model", "optimizer", "step", "best_val_composite",
                    "best_step", "stale", "elapsed_seconds", "rng",
                    "scaler", "data_fingerprint", "experiment_id",
                    "lineage_id", "config", "model_config",
                    "normalizer", "symbols", "input_mode",
                    "training_manifest_sha256", "training_seed")
        missing = [k for k in required if k not in blob]
        if missing:
            raise ValueError(
                f"checkpoint {resume} lacks {missing}; it predates "
                "complete-state checkpoints and cannot resume "
                "reproducibly")
        if blob["lineage_id"] != lin_id:
            raise ValueError(
                "resume lineage identity mismatch: checkpoint "
                f"{blob['lineage_id']} vs requested {lin_id} "
                "(architecture, data, seed, precision, source, or "
                "lineage hyperparameters changed)")
        if blob["experiment_id"] != exp_id:
            changed = [k for k in campaign_mod.RESUME_MUTABLE_KEYS
                       if blob["config"].get(k) != cfg.get(k)]
            other = [k for k in campaign_mod.DEFAULT_EXPERIMENT_CONFIG
                     if k not in campaign_mod.RESUME_MUTABLE_KEYS
                     and blob["config"].get(k) != cfg.get(k)]
            if other or not changed:
                raise ValueError(
                    "resume experiment identity mismatch outside "
                    f"the mutable extension keys: {other}")
            parent_experiment_id = blob["experiment_id"]
        if blob["data_fingerprint"] != data_fingerprint:
            raise ValueError(
                "resume data fingerprint mismatch; the dataset or "
                "normalizer changed since the checkpoint")
        if blob["model_config"] != model.config():
            raise ValueError(
                "resume model configuration mismatch: checkpoint "
                f"{blob['model_config']!r} vs requested "
                f"{model.config()!r}")
        if blob["symbols"] != batcher.symbols:
            raise ValueError("resume symbol list mismatch")
        if blob["input_mode"] != input_mode \
                or blob["training_manifest_sha256"] \
                != training_manifest_sha \
                or blob["training_seed"] != cfg["seed"]:
            raise ValueError(
                "resume ancestry mismatch: checkpoint input_mode "
                f"{blob['input_mode']!r} / manifest "
                f"{blob['training_manifest_sha256']!r} / training "
                f"seed {blob['training_seed']!r} vs requested "
                f"{input_mode!r} / {training_manifest_sha!r} / "
                f"{cfg['seed']!r}")
        if approved_campaign_hash is not None \
                and blob.get("campaign_hash") \
                != approved_campaign_hash:
            raise ValueError(
                "resume campaign identity mismatch: checkpoint "
                "was not produced under the approved campaign")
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
        parent_attempt_id = blob.get("attempt_id")
        # Restore randomness last, immediately before the next
        # stochastic operation, so continuation is exact.
        _restore_rng(blob["rng"], batcher)
        if best_step is not None:
            # The inherited selected checkpoint keeps its
            # original experiment identity, whether it is
            # already in out_dir or copied from beside the
            # resume checkpoint. An already-present best.pt is
            # verified, never trusted by presence; a summary
            # must never claim a selected checkpoint that does
            # not match its recorded step, lineage, and role.
            dest_best = os.path.join(out_dir, "best.pt")
            if not os.path.exists(dest_best):
                parent_best = os.path.join(
                    os.path.dirname(os.path.abspath(resume)),
                    "best.pt")
                if not os.path.exists(parent_best):
                    raise ValueError(
                        "resume inherits best_step "
                        f"{best_step} but no best.pt exists "
                        f"beside {resume} or in {out_dir}; "
                        "refusing to claim a selected checkpoint "
                        "that is not present. Use a fresh run "
                        "for primary comparisons")
                import shutil
                shutil.copyfile(parent_best, dest_best)
            best_blob = torch.load(dest_best, map_location="cpu",
                                   weights_only=False)
            if best_blob.get("step") != best_step \
                    or best_blob.get("lineage_id") != lin_id \
                    or best_blob.get("checkpoint_role") != "best":
                raise ValueError(
                    "inherited best.pt does not match the "
                    "recorded best step, lineage, and checkpoint "
                    "role; refusing the resume")
            selected_experiment_id = best_blob.get(
                "experiment_id")
            selected_attempt_id = best_blob.get("attempt_id")
        _registry(out_dir, {"event": "resumed",
                            "experiment_id": exp_id,
                            "lineage_id": lin_id,
                            "attempt_id": attempt_id,
                            "parent_attempt_id": parent_attempt_id,
                            "parent_experiment_id":
                                parent_experiment_id,
                            "step": step,
                            "from": os.path.basename(resume)})
        heartbeat(out_dir, {"event": "resumed", "step": step,
                            "best_val_composite": best,
                            "experiment_id": exp_id,
                            "attempt_id": attempt_id})
    n_params = sum(p.numel() for p in model.parameters())
    _registry(out_dir, {"event": "started" if not resume else "continued",
                        "experiment_id": exp_id, "lineage_id": lin_id,
                        "attempt_id": attempt_id,
                        "parent_attempt_id": parent_attempt_id,
                        "parent_experiment_id": parent_experiment_id,
                        "source_snapshot_sha256":
                            source_snapshot_sha256(),
                        "arch": cfg["arch"],
                        "input_mode": input_mode,
                        "training_manifest_sha256":
                            training_manifest_sha,
                        "training_seed": cfg["seed"],
                        "campaign_hash": approved_campaign_hash,
                        "config_hash": config_hash,
                        "device": device, "params": n_params,
                        "config": {k: cfg[k] for k in campaign_mod.DEFAULT_EXPERIMENT_CONFIG
                                   if k in cfg},
                        "data_fingerprint": data_fingerprint})
    heartbeat(out_dir, {"event": "start", "arch": cfg["arch"],
                        "device": device, "params": n_params,
                        "train_windows": len(batcher),
                        "experiment_id": exp_id, "lineage_id": lin_id,
                        "attempt_id": attempt_id,
                        "config": {k: cfg[k] for k in campaign_mod.DEFAULT_EXPERIMENT_CONFIG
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
                   "experiment_id": exp_id, "lineage_id": lin_id,
                   "attempt_id": attempt_id,
                   "parent_attempt_id": parent_attempt_id,
                   "parent_experiment_id": parent_experiment_id,
                   "source_snapshot_sha256":
                       source_snapshot_sha256(),
                   "loss_history": loss_history,
                   "batch_index_history": batch_index_history,
                   "config": cfg, "model_config": model.config(),
                   "normalizer": normalizer.to_dict(),
                   "input_mode": input_mode,
                   "training_manifest_sha256":
                       training_manifest_sha,
                   "training_seed": cfg["seed"],
                   "campaign_hash": approved_campaign_hash,
                   "config_hash": config_hash,
                   "selected_experiment_id":
                       selected_experiment_id,
                   "selected_attempt_id": selected_attempt_id,
                   "checkpoint_role": (
                       "best" if tag == "best.pt" else "last"),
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
                eligible, reasons = evaluation_eligible(scores)
                heartbeat(out_dir, {
                    "event": "eval", "step": step,
                    "loss": round(last_loss, 5),
                    "val_composite": composite,
                    "eligible": eligible,
                    "ineligible_reasons": reasons,
                    "eval_windows_per_symbol": {
                        s: v["n_real_windows"]
                        for s, v in scores.items()},
                    "per_symbol": {s: v["composite"]
                                   for s, v in scores.items()},
                    "elapsed_minutes": round(elapsed() / 60, 2)})
                if not eligible:
                    # Registered patience rule: an ineligible
                    # evaluation can never become best and counts
                    # toward patience, so a collapsed generator
                    # stops instead of training indefinitely.
                    _registry(out_dir, {
                        "event": "eval_ineligible", "step": step,
                        "experiment_id": exp_id,
                        "attempt_id": attempt_id,
                        "val_composite": composite,
                        "reasons": reasons})
                    stale += 1
                elif composite < best:
                    best, stale, best_step = composite, 0, step
                    selected_experiment_id = exp_id
                    selected_attempt_id = attempt_id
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
                            "experiment_id": exp_id,
                            "lineage_id": lin_id,
                            "attempt_id": attempt_id, "step": step,
                            "error": f"{type(exc).__name__}: {exc}"})
        raise
    save(step, f"ckpt-step{step}.pt")
    save(step, "last.pt")
    status = ("completed" if best_step is not None
              else "no_eligible_checkpoint")
    best_path = os.path.join(out_dir, "best.pt")
    best_sha = None
    if best_step is not None and os.path.exists(best_path):
        with open(best_path, "rb") as fh:
            best_sha = hashlib.sha256(fh.read()).hexdigest()
    summary = {"arch": cfg["arch"], "steps": step, "params": n_params,
               "status": status,
               "best_val_composite": (best if best_step is not None
                                      else None),
               "best_step": best_step,
               "best_checkpoint_sha256": best_sha,
               "device": device, "experiment_id": exp_id,
               "input_mode": input_mode,
               "training_manifest_sha256": training_manifest_sha,
               "training_seed": cfg["seed"],
               "campaign_hash": approved_campaign_hash,
               "config_hash": config_hash,
               "model_config": model.config(),
               "selected_experiment_id": selected_experiment_id,
               "selected_attempt_id": selected_attempt_id,
               "lineage_id": lin_id, "attempt_id": attempt_id,
               "parent_attempt_id": parent_attempt_id,
               "parent_experiment_id": parent_experiment_id,
               "source_snapshot_sha256": source_snapshot_sha256(),
               "data_fingerprint": data_fingerprint,
               "elapsed_minutes": round(elapsed() / 60, 2),
               "config": {k: cfg[k] for k in campaign_mod.DEFAULT_EXPERIMENT_CONFIG if k in cfg}}
    with open(summary_path, "w") as fh:
        fh.write(strict_json_mod.dumps_strict(summary, indent=2) + "\n")
    _registry(out_dir, {"event": status,
                        "experiment_id": exp_id,
                        "lineage_id": lin_id,
                        "attempt_id": attempt_id, "step": step,
                        "campaign_hash": approved_campaign_hash,
                        "config_hash": config_hash,
                        "selected_experiment_id":
                            selected_experiment_id,
                        "best_val_composite":
                            summary["best_val_composite"],
                        "best_step": best_step})
    if status == "completed":
        selection = build_selection_artifact(out_dir)
        with open(os.path.join(out_dir, "selection.json"),
                  "w") as fh:
            fh.write(strict_json_mod.dumps_strict(selection, indent=2) + "\n")
        summary["selection_digest"] = campaign_mod.selection_digest(selection)
    heartbeat(out_dir, {"event": "done", **summary})
    return summary


def export_npz(checkpoint, out_path, n_per_symbol=None, seed=0,
               device=None, cache_dir=None, data_root=None,
               manifest_path=None, fixture=False, regime_source=None,
               exploratory=False, fixture_n=64, fixture_seed=None,
               campaign=None):
    """Generate benchmark windows plus a provenance sidecar.

    Default conditioning is paired validation causal regimes, one
    generated window per validation target. Before generating, the
    checkpoint's saved training, validation, and normalizer
    fingerprints are verified against the supplied data, so a
    checkpoint trained elsewhere cannot acquire this dataset's
    provenance. The sidecar (out_path + ".manifest.json", schema
    flowforge-depth-generated-v4) binds the stored arrays by
    digest to the split manifest, ordered window ids, conditioning
    hash, checkpoint hash, experiment and lineage identity, config
    hash, and sampling seed. For a selected best checkpoint, an
    export receipt binding the generated-array digests,
    generation configuration, selection and campaign digests,
    and the canonical sidecar digest is appended to the run
    registry before the export files are written; official
    scoring verifies the export against that independently
    retained receipt, so substituting arrays and updating
    sidecar digests after export is rejected. A second,
    different export under the same campaign, sampling seed,
    and conditioning source is refused: the first retained
    receipt is authoritative.
    """
    regime_source = (campaign_mod.EXPECTED_SPLIT
                     if regime_source is None else regime_source)
    if regime_source not in (campaign_mod.EXPECTED_SPLIT,
                             campaign_mod.TRAIN_SPLIT):
        raise ValueError(f"unknown regime_source {regime_source!r}")
    if not campaign_mod.is_genuine_int(seed):
        raise ValueError("sampling seed must be a genuine "
                         "integer, never a boolean or float")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(checkpoint, map_location="cpu",
                      weights_only=False)
    for key in ("config", "model_config", "model", "normalizer",
                "data_fingerprint", "experiment_id", "lineage_id",
                "step", "input_mode", "training_manifest_sha256",
                "training_seed", "checkpoint_role"):
        if key not in blob:
            raise ValueError(
                f"checkpoint {checkpoint} lacks {key!r}; it cannot "
                "establish export provenance")
    cfg = blob["config"]
    selection = None
    if campaign is not None:
        problems = campaign_mod.campaign_problems(campaign)
        if problems:
            raise ValueError("campaign manifest rejected: "
                             + "; ".join(problems))
        if blob.get("campaign_hash") != campaign_mod.campaign_hash(campaign):
            raise ValueError(
                "export rejected: checkpoint was not produced "
                "under the approved campaign")
        if seed != campaign["sampling_seed"]:
            raise ValueError(
                "export rejected: sampling seed is not the "
                "campaign sampling seed")
        registered = campaign_mod.registered_experiment(
            campaign, cfg["arch"], blob["training_seed"])
        if registered is None or blob.get("config_hash") \
                != registered["config_hash"]:
            raise ValueError(
                "export rejected: checkpoint configuration is "
                "not the registered campaign configuration")
        # The checkpoint's actual configuration, not only its
        # stored hash, must match the registered experiment:
        # editing gen_steps or any frozen key inside the
        # checkpoint cannot ride on an unchanged config_hash.
        drifted = [key for key in campaign_mod.EXPERIMENT_CONFIG_KEYS
                   if cfg.get(key) != registered["config"][key]]
        if drifted or blob["model_config"] \
                != registered["model_config"] \
                or bool(cfg.get("grad_checkpointing", False)) \
                != registered["grad_checkpointing"]:
            raise ValueError(
                "export rejected: checkpoint configuration "
                f"drifts from the registered campaign "
                f"configuration on {drifted or 'model_config'}; "
                "generation settings are frozen per experiment")
    if cfg.get("seed") != blob["training_seed"] \
            or cfg.get("arch") != blob["model_config"].get("arch"):
        raise ValueError(
            "export rejected: checkpoint config seed/arch does "
            "not match its recorded training seed and model "
            "configuration")
    if blob["checkpoint_role"] == "best":
        # Bind admission to the registered selected checkpoint:
        # the run summary beside best.pt must name this exact
        # file hash, step, and experiment. A relabeled last.pt
        # or an edited checkpoint does not match.
        summary_path = os.path.join(
            os.path.dirname(os.path.realpath(checkpoint)),
            "summary.json")
        if not os.path.exists(summary_path):
            raise ValueError(
                "export rejected: best checkpoint has no run "
                "summary beside it; registered selection cannot "
                "be established")
        with open(summary_path) as fh:
            summary = strict_json_mod.loads_strict(fh.read())
        with open(checkpoint, "rb") as fh:
            actual_sha = hashlib.sha256(fh.read()).hexdigest()
        selected_experiment = summary.get(
            "selected_experiment_id") or summary.get(
                "experiment_id")
        if summary.get("status") != "completed" \
                or summary.get("best_step") != blob["step"] \
                or selected_experiment != blob["experiment_id"] \
                or summary.get("best_checkpoint_sha256") \
                != actual_sha:
            raise ValueError(
                "export rejected: checkpoint does not match the "
                "registered selected best checkpoint in the run "
                "summary (status, best_step, selected "
                "experiment, or file hash)")
        # Independent selection artifact, rebuilt from summary
        # plus registry and compared with the recorded copy.
        run_dir = os.path.dirname(os.path.realpath(checkpoint))
        selection = build_selection_artifact(run_dir)
        recorded_path = os.path.join(run_dir, "selection.json")
        if not os.path.exists(recorded_path):
            raise ValueError(
                "export rejected: no selection artifact beside "
                "the checkpoint; registered selection cannot "
                "be established from the sidecar alone")
        with open(recorded_path) as fh:
            recorded = strict_json_mod.loads_strict(fh.read())
        if recorded != selection:
            raise ValueError(
                "export rejected: recorded selection artifact "
                "does not match the summary and registry")
    if fixture:
        train_split, val_split = depth_data_mod.fixture_windows(
            n=fixture_n,
            seed=cfg["seed"] if fixture_seed is None else fixture_seed)
    else:
        train_split, val_split = depth_data_mod.load_train_val(
            cache_dir=cache_dir, data_root=data_root,
            manifest_path=manifest_path, exploratory=exploratory)
    export_input_mode, export_manifest_sha = depth_data_mod.split_ancestry(
        train_split, val_split)
    supplied = {
        "train": depth_data_mod.split_fingerprint(train_split),
        "val": depth_data_mod.split_fingerprint(val_split),
        "normalizer": depth_data_mod.normalizer_fingerprint(
            depth_data_mod.Normalizer.fit(train_split)),
    }
    saved = blob["data_fingerprint"]
    mismatched = [k for k in supplied if saved.get(k) != supplied[k]]
    if mismatched:
        raise ValueError(
            "export rejected: checkpoint data fingerprint mismatch "
            f"on {mismatched}; the checkpoint was not trained on "
            "the supplied data and cannot take its provenance")
    normalizer = depth_data_mod.Normalizer.from_dict(blob["normalizer"])
    if depth_data_mod.normalizer_fingerprint(normalizer) != supplied["normalizer"]:
        raise ValueError(
            "export rejected: checkpoint normalizer does not match "
            "the supplied training data")
    batcher = depth_data_mod.WindowBatcher(train_split, normalizer, seed=cfg["seed"])
    overrides = {k: v for k, v in blob["model_config"].items()
                 if k != "arch"}
    model = models_mod.build_model(cfg["arch"], **overrides).to(device)
    model.load_state_dict(blob["model"])
    if n_per_symbol is None:
        counts = {s: len(val_split[s]["windows"]) for s in campaign_mod.REQUIRED_SYMBOLS
                  if s in val_split}
    elif isinstance(n_per_symbol, dict):
        if set(n_per_symbol) != set(campaign_mod.REQUIRED_SYMBOLS):
            raise ValueError(
                "n_per_symbol must cover exactly the registered "
                "symbols")
        counts = dict(n_per_symbol)
    else:
        counts = {s: int(n_per_symbol) for s in campaign_mod.REQUIRED_SYMBOLS
                  if s in val_split}
    regimes = (depth_data_mod.split_regimes(val_split)
               if regime_source == campaign_mod.EXPECTED_SPLIT else None)
    gen_pairs = generate_windows(
        model, batcher, normalizer, counts, seed=seed,
        device=device, gen_steps=cfg["gen_steps"],
        regimes_by_symbol=regimes, return_raw=True)
    stored = {s: gen_pairs[s][1].astype(np.float32)
              for s in campaign_mod.REQUIRED_SYMBOLS if s in gen_pairs}
    with open(checkpoint, "rb") as fh:
        checkpoint_hash = hashlib.sha256(fh.read()).hexdigest()
    manifest_sha = None
    ids_hash, conditioning_hash = {}, {}
    if not fixture:
        # Recompute identity hashes from the actual window ids
        # and regime arrays being conditioned on; stored entry
        # hashes must agree, never substitute for them.
        manifest_sha = export_manifest_sha
        for symbol, entry in val_split.items():
            if "window_ids" not in entry:
                raise ValueError(
                    f"export rejected: {symbol} validation entry "
                    "carries no window ids; identity is "
                    "recomputed from the ids themselves")
            ids_hash[symbol] = bench_data_mod.ordered_ids_hash(
                entry["window_ids"])
            conditioning_hash[symbol] = bench_data_mod.array_digest(
                entry["regimes"])
            for field, recomputed in (
                    ("ordered_window_ids_hash", ids_hash[symbol]),
                    ("conditioning_hash",
                     conditioning_hash[symbol])):
                stored_hash = entry.get(field)
                if stored_hash is not None \
                        and stored_hash != recomputed:
                    raise ValueError(
                        f"export rejected: {symbol} stored "
                        f"{field} does not match the actual "
                        "validation arrays and window ids")
            if entry.get("manifest_sha256") != manifest_sha:
                raise ValueError(
                    f"export rejected: {symbol} manifest identity "
                    "does not match the export ancestry")
    exact_pairing = regime_source == campaign_mod.EXPECTED_SPLIT and all(
        counts[s] == len(val_split[s]["windows"]) for s in stored)
    sidecar = {
        "schema": campaign_mod.GENERATED_SIDECAR_SCHEMA,
        "input_mode": blob["input_mode"],
        "export_input_mode": export_input_mode,
        "training_manifest_sha256":
            blob["training_manifest_sha256"],
        "training_seed": blob["training_seed"],
        "checkpoint_role": blob["checkpoint_role"],
        "arch": cfg["arch"],
        "condition_source": regime_source,
        "manifest_sha256": manifest_sha,
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": blob.get("step"),
        "experiment_id": blob.get("experiment_id"),
        "lineage_id": blob.get("lineage_id"),
        "attempt_id": blob.get("attempt_id"),
        "generator_config_hash": bench_data_mod.canonical_json_sha256({
            "config": cfg, "model_config": blob["model_config"]}),
        "config_hash": blob.get("config_hash"),
        "campaign_hash": blob.get("campaign_hash"),
        "selection_digest": (campaign_mod.selection_digest(selection)
                             if selection is not None else None),
        "data_fingerprint": blob["data_fingerprint"],
        "sampling_seed": seed,
        "gen_steps": cfg["gen_steps"],
        "symbols": sorted(stored),
        "metric_revision": metrics_mod.METRIC_REVISION,
        "extraction_revision": bench_data_mod.EXTRACTION_REVISION,
        "number_of_windows": {s: int(len(stored[s]))
                              for s in stored},
        "array_digests": {s: bench_data_mod.array_digest(stored[s]) for s in stored},
        "tiled_conditioning": not exact_pairing,
        "fixture": bool(fixture),
        "projection_report": {
            s: metrics_mod.projection_report(pair[0], pair[1])
            for s, pair in gen_pairs.items()},
    }
    if selection is not None:
        # Retain the export receipt in the run registry before
        # writing any export file. The scorer verifies the
        # bundle against this record, so arrays substituted
        # after export cannot acquire official status by
        # updating sidecar digests. The first receipt under an
        # export identity is authoritative: an identical
        # re-export is idempotent, a different one is refused.
        receipt = campaign_mod.make_export_receipt(sidecar)
        problems = campaign_mod.export_receipt_problems(receipt)
        if problems:
            raise ValueError(
                "export rejected: export receipt invalid: "
                + "; ".join(problems))
        run_dir = os.path.dirname(os.path.realpath(checkpoint))
        registry_path = os.path.join(run_dir, "registry.jsonl")
        existing = [r for r in campaign_mod.load_export_receipts(registry_path)
                    if campaign_mod.export_receipt_key(r)
                    == campaign_mod.export_receipt_key(receipt)]
        if any(campaign_mod.export_receipt_digest(r)
               != campaign_mod.export_receipt_digest(receipt)
               for r in existing):
            raise ValueError(
                "export rejected: the run registry already "
                "retains a different export receipt for this "
                "experiment, checkpoint, campaign, sampling "
                "seed, and conditioning source; the first "
                "retained export is authoritative and a second, "
                "different export cannot acquire official "
                "status")
        if not existing:
            _registry(run_dir, receipt)
    np.savez_compressed(out_path, **stored)
    with open(out_path + ".manifest.json", "w") as fh:
        fh.write(strict_json_mod.dumps_strict(sidecar, indent=2) + "\n")
    selection_out = out_path + ".selection.json"
    if selection is not None:
        with open(selection_out, "w") as fh:
            fh.write(strict_json_mod.dumps_strict(selection, indent=2) + "\n")
    elif os.path.exists(selection_out):
        # A stale selection artifact must never travel with a
        # non-selected export.
        os.remove(selection_out)
    return {s: list(stored[s].shape) for s in stored}


def _cfg_from_args(args):
    cfg = dict(campaign_mod.DEFAULT_EXPERIMENT_CONFIG)
    if getattr(args, "config", None):
        with open(args.config) as fh:
            overrides = strict_json_mod.loads_strict(fh.read())
        unknown = sorted(set(overrides) - set(campaign_mod.DEFAULT_EXPERIMENT_CONFIG))
        if unknown:
            raise ValueError(
                f"config file has unknown keys {unknown}; "
                "unregistered configuration cannot drift in "
                "silently")
        cfg.update(overrides)
    for key in campaign_mod.DEFAULT_EXPERIMENT_CONFIG:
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
        p.add_argument("--exploratory", action="store_true",
                       help="allow manifest-free cache loading; "
                            "results cannot enter the official gate")
        p.add_argument("--campaign-manifest",
                       help="approved campaign manifest; "
                            "required for official training "
                            "and export admission")

    def train_args(p):
        p.add_argument("--arch", required=True,
                       choices=list(campaign_mod.CANDIDATE_ARCHS))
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
                         choices=list(campaign_mod.CANDIDATE_ARCHS))
    p_smoke.add_argument("--out", default="runs/smoke")

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--checkpoint", required=True)
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--n-per-symbol", type=int,
                       help="default: one per validation window")
    p_gen.add_argument("--regime-source",
                       choices=[campaign_mod.EXPECTED_SPLIT,
                                campaign_mod.TRAIN_SPLIT],
                       default=campaign_mod.EXPECTED_SPLIT)
    p_gen.add_argument("--seed", type=int, default=0)
    data_args(p_gen)

    args = parser.parse_args(argv)
    if args.command == "smoke":
        cfg = dict(campaign_mod.DEFAULT_EXPERIMENT_CONFIG, arch=args.arch, max_steps=4, eval_every=2,
                   eval_windows=16, batch_size=8, checkpoint_minutes=0.0)
        train_split, val_split = depth_data_mod.fixture_windows()
        summary = train(cfg, train_split, val_split, args.out)
        shapes = export_npz(os.path.join(args.out, "best.pt"),
                            os.path.join(args.out, "gen.npz"),
                            n_per_symbol=16, fixture=True)
        print(strict_json_mod.dumps_strict({"smoke": summary, "npz_shapes": shapes},
                           indent=2))
        return 0
    if args.command == "generate":
        shapes = export_npz(
            args.checkpoint, args.out,
            n_per_symbol=args.n_per_symbol, seed=args.seed,
            cache_dir=args.cache_dir, data_root=args.data_root,
            manifest_path=args.manifest, fixture=args.fixture,
            regime_source=args.regime_source,
            exploratory=args.exploratory,
            campaign=(campaign_mod.load_campaign(args.campaign_manifest)
                      if args.campaign_manifest else None))
        print(strict_json_mod.dumps_strict({"npz": args.out, "shapes": shapes},
                           indent=2))
        return 0
    cfg = _cfg_from_args(args)
    if args.fixture:
        train_split, val_split = depth_data_mod.fixture_windows(seed=cfg["seed"])
    else:
        train_split, val_split = depth_data_mod.load_train_val(
            cache_dir=args.cache_dir, data_root=args.data_root,
            manifest_path=args.manifest, jobs=args.jobs,
            exploratory=args.exploratory)
    train(cfg, train_split, val_split, args.out,
          resume=args.resume,
          campaign=(campaign_mod.load_campaign(args.campaign_manifest)
                    if args.campaign_manifest else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
