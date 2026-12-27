"""Data quantity, diversity and temporal quality comparison (P01).

Usage:
    PYTHONPATH=. python examples/data_scaling.py \
        --sessions-root ~/path/to/BTCUSDT

The pool is exactly the train days frozen in data/ood_manifest.json
(the multi-session OOD plan). Validation, test, and OOD days from
that manifest are excluded and stay untouched: this experiment
neither trains nor tunes nor evaluates on them. Inside the pool, a
preregistered nested plan holds the last two days as validation and
the next two as test, constant across arms, and builds small (4
sessions), medium (7), and large (10) train sets as nested prefixes
of the remaining sessions. An overlap control arm samples the small
sessions at stride 4 instead of stride 10, matching the large arm's
window count from the same unique seconds, which separates gains
from genuine coverage from gains from reusing correlated overlap
windows.

Model size, training budget in epochs, seeds, and evaluation are
frozen across arms: paired-seed DDPM, VAE, and regime-matched
chunk-copy, generated windows conditioned on the constant test (and
validation) regimes, scored by mean marginal Wasserstein-1 against
the real windows, with paired moving-block bootstrap intervals for
every arm difference. Standardization statistics come from the
large train arm for every arm, so the evaluation scale is identical
across arms; no validation, test, or excluded day contributes to
them.

Writes examples/data_scaling_results.json, the quality audit of the
pool sessions to data/quality_report.json, and a quality versus
independent-hours and sampling-cost plot to
examples/data_scaling.svg. Raw recordings stay local.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flowforge.baselines import (RegimeMatchedChunkCopyBaseline,
                                 segment_ids_from_windows)
from flowforge.data import build_dataset
from flowforge.models import BookDDPM, CondVAE, count_params, train_ddpm, train_vae
from flowforge.quality import (assert_quality, effective_coverage,
                               inventory_and_audit, mean_w1,
                               nested_train_plan, paired_block_ci,
                               windows_at_stride)

# Preregistered plan and frozen configuration. Changing any of these
# after seeing results would unfreeze the comparison.
SIZES = {"small": 4, "medium": 7, "large": 10}
N_VAL = 2
N_TEST = 2
OVERLAP_STRIDE = 4
SEEDS = (0, 1, 2)
DDPM_CONFIG = {"ch": 48, "n_blocks": 2, "t_steps": 100, "epochs": 16,
               "batch": 32, "lr": 2e-4}
VAE_CONFIG = {"latent_dim": 16, "epochs": 25, "batch": 64, "lr": 1e-3}
CHUNK_COPY_BLOCK = 4
BOOT_BLOCK_LEN = 10
N_BOOT = 200
# Fixed thread count: wall times stay comparable across arms and
# reruns do not depend on how many cores the host exposes.
TORCH_THREADS = 2
torch.set_num_threads(TORCH_THREADS)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _arm_windows(ds, n_sessions):
    keep = ds.train.session_ids < n_sessions
    segment_ids = segment_ids_from_windows(
        ds.train.session_ids[keep], ds.train.t_start[keep],
        ds.train.t_end[keep])
    return (ds.train.x[keep], ds.train.regime[keep],
            ds.train.session_ids[keep], segment_ids)


def _run_method(method, arm, x, regime, session_ids, segment_ids, ds, seed):
    """Train one method on one arm with one paired seed; generate
    test- and validation-conditioned windows and score both."""
    x_t = torch.from_numpy(np.ascontiguousarray(x))
    r_t = torch.from_numpy(np.ascontiguousarray(regime))
    test_r = torch.from_numpy(ds.test.regime)
    val_r = torch.from_numpy(ds.val.regime)
    sample_seed = 1000 + seed
    t0 = time.time()
    if method == "ddpm":
        model = BookDDPM(t_steps=DDPM_CONFIG["t_steps"],
                         ch=DDPM_CONFIG["ch"],
                         n_blocks=DDPM_CONFIG["n_blocks"], seed=seed)
        n_params = count_params(model)
        train_ddpm(model, x_t, r_t, epochs=DDPM_CONFIG["epochs"],
                   batch=DDPM_CONFIG["batch"], lr=DDPM_CONFIG["lr"],
                   seed=seed, verbose=False)
        train_seconds = time.time() - t0
        t0 = time.time()
        gen_test = model.sample(test_r, seed=sample_seed).numpy()
        gen_val = model.sample(val_r, seed=sample_seed).numpy()
        sample_seconds = time.time() - t0
        steps = DDPM_CONFIG["epochs"] * int(
            np.ceil(len(x) / DDPM_CONFIG["batch"]))
    elif method == "vae":
        model = CondVAE(latent_dim=VAE_CONFIG["latent_dim"], seed=seed)
        n_params = count_params(model)
        train_vae(model, x_t, r_t, epochs=VAE_CONFIG["epochs"],
                  batch=VAE_CONFIG["batch"], lr=VAE_CONFIG["lr"],
                  seed=seed, verbose=False)
        train_seconds = time.time() - t0
        t0 = time.time()
        gen_test = model.generate(test_r, seed=sample_seed).numpy()
        gen_val = model.generate(val_r, seed=sample_seed).numpy()
        sample_seconds = time.time() - t0
        steps = VAE_CONFIG["epochs"] * int(
            np.ceil(len(x) / VAE_CONFIG["batch"]))
    elif method == "chunk_copy":
        baseline = RegimeMatchedChunkCopyBaseline(
            x, regime, block_len=CHUNK_COPY_BLOCK,
            session_ids=session_ids, segment_ids=segment_ids)
        n_params = 0
        train_seconds = time.time() - t0
        t0 = time.time()
        gen_test, _ = baseline.generate(len(ds.test.x), ds.test.regime,
                                        seed=sample_seed)
        gen_val, _ = baseline.generate(len(ds.val.x), ds.val.regime,
                                       seed=sample_seed)
        sample_seconds = time.time() - t0
        steps = 0
    else:
        raise ValueError(f"unknown method {method!r}")
    row = {
        "method": method, "arm": arm, "seed": seed,
        "n_train_windows": int(len(x)),
        "n_params": int(n_params),
        "optimizer_steps": int(steps),
        "train_seconds": float(train_seconds),
        "sample_seconds": float(sample_seconds),
        "test_mean_w1": float(mean_w1(ds.test.x, gen_test)),
        "val_mean_w1": float(mean_w1(ds.val.x, gen_val)),
    }
    return row, gen_test


def _plot(summary, arms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    markers = {"ddpm": "o", "vae": "s", "chunk_copy": "^"}
    for method in ("ddpm", "vae", "chunk_copy"):
        hours, w1, cost = [], [], []
        for arm in ("small", "medium", "large"):
            hours.append(arms[arm]["independent_hours"])
            w1.append(summary["point_mean_w1"][f"{method}_{arm}"])
            rows = [r for r in summary["rows"]
                    if r["method"] == method and r["arm"] == arm]
            cost.append(float(np.mean(
                [r["train_seconds"] + r["sample_seconds"]
                 for r in rows])))
        axes[0].plot(hours, w1, marker=markers[method], label=method)
        axes[1].plot(cost, w1, marker=markers[method], label=method)
        # Overlap control: large window count, small unique seconds.
        axes[0].plot([arms["overlap"]["independent_hours"]],
                     [summary["point_mean_w1"][f"{method}_overlap"]],
                     marker="x", markersize=10, linestyle="None",
                     label=f"{method} overlap" if method == "ddpm"
                     else None)
    axes[0].set_xlabel("independent recorded hours in train arm")
    axes[0].set_ylabel("test mean marginal W1 (lower is closer)")
    axes[0].set_title("Quality vs independent coverage")
    axes[1].set_xlabel("mean train + sample seconds per seed")
    axes[1].set_ylabel("test mean marginal W1 (lower is closer)")
    axes[1].set_title("Quality vs sampling cost")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", required=True,
                    help="folder holding one subfolder per recording")
    ap.add_argument("--ood-manifest",
                    default=os.path.join(ROOT, "data",
                                         "ood_manifest.json"))
    ap.add_argument("--out", default=os.path.join(
        ROOT, "examples", "data_scaling_results.json"))
    ap.add_argument("--quality-out", default=os.path.join(
        ROOT, "data", "quality_report.json"))
    ap.add_argument("--plot", default=os.path.join(
        ROOT, "examples", "data_scaling.svg"))
    args = ap.parse_args()

    with open(args.ood_manifest) as fh:
        manifest = json.load(fh)
    pool_days = manifest["split_plan"]["train"]["days"]
    excluded_days = sum(
        (manifest["split_plan"][name]["days"]
         for name in ("val", "test", "ood")), [])

    report = inventory_and_audit(
        os.path.expanduser(args.sessions_root),
        include_days=pool_days, expected_symbol=manifest["symbol"])
    assert_quality(report)
    plan = nested_train_plan(report["sessions"], SIZES, N_VAL, N_TEST,
                             excluded_days=excluded_days)
    by_id = {s["session_id"]: s for s in report["sessions"]}
    pool_dirs = [os.path.join(os.path.expanduser(args.sessions_root),
                              s["session_id"])
                 for s in report["sessions"]]
    ds = build_dataset(
        pool_dirs,
        session_split={"train": list(range(SIZES["large"])),
                       "val": [SIZES["large"], SIZES["large"] + 1],
                       "test": [SIZES["large"] + 2,
                                SIZES["large"] + 3]})

    arm_data = {}
    arms = {}
    for arm, n_sessions in SIZES.items():
        x, regime, session_ids, segment_ids = _arm_windows(
            ds, n_sessions)
        arm_data[arm] = (x, regime, session_ids, segment_ids)
        sessions = [by_id[sid] for sid in plan["arms"][arm]]
        arms[arm] = effective_coverage(sessions, len(x))
        arms[arm]["days"] = plan["arm_days"][arm]
    overlap = windows_at_stride(
        pool_dirs[:SIZES["small"]], OVERLAP_STRIDE,
        ds.feature_mean, ds.feature_std, ds.regime_mean, ds.regime_std)
    arm_data["overlap"] = (overlap["x"], overlap["regime"],
                           overlap["session_ids"],
                           overlap["segment_ids"])
    arms["overlap"] = effective_coverage(
        [by_id[sid] for sid in plan["arms"]["small"]],
        len(overlap["x"]))
    arms["overlap"]["days"] = plan["arm_days"]["small"]
    arms["overlap"]["stride_seconds"] = OVERLAP_STRIDE

    rows = []
    gens: dict[str, list[np.ndarray]] = {}
    for method in ("ddpm", "vae", "chunk_copy"):
        for arm in ("small", "medium", "large", "overlap"):
            x, regime, session_ids, segment_ids = arm_data[arm]
            for seed in SEEDS:
                row, gen_test = _run_method(
                    method, arm, x, regime, session_ids, segment_ids,
                    ds, seed)
                rows.append(row)
                gens.setdefault(f"{method}_{arm}", []).append(gen_test)
                print(f"{method} {arm} seed {seed}: "
                      f"test W1 {row['test_mean_w1']:.4f} "
                      f"val W1 {row['val_mean_w1']:.4f} "
                      f"({row['train_seconds']:.1f}s train, "
                      f"{row['sample_seconds']:.1f}s sample)",
                      flush=True)

    pairs = []
    for method in ("ddpm", "vae", "chunk_copy"):
        pairs += [(f"{method}_medium", f"{method}_small"),
                  (f"{method}_large", f"{method}_medium"),
                  (f"{method}_large", f"{method}_small"),
                  (f"{method}_large", f"{method}_overlap"),
                  (f"{method}_overlap", f"{method}_small")]
    paired = paired_block_ci(ds.test.x, gens, pairs,
                             block_len=BOOT_BLOCK_LEN, n_boot=N_BOOT,
                             seed=0)

    def regime_means(session_ids):
        entries = [by_id[sid] for sid in session_ids]
        return {
            "mean_realized_vol_1s": float(np.mean(
                [s["realized_vol_1s"] for s in entries])),
            "mean_trades_per_second": float(np.mean(
                [s["trades_per_second"] for s in entries])),
            "mean_spread_bps": float(np.mean(
                [s["mean_spread_bps"] for s in entries])),
        }

    results = {
        "schema": "flowforge-data-scaling/1",
        "protocol": (
            "Preregistered nested train subsets inside the frozen "
            "OOD-manifest train days only; validation and test days "
            "constant across arms; the manifest val, test, and OOD "
            "days are excluded and untouched. Fixed model size, "
            "epochs, paired seeds, and frozen evaluation; "
            "standardization from the large train arm for every arm. "
            "The overlap arm matches the large window count from "
            "the small sessions at a denser stride."),
        "pool_days": pool_days,
        "excluded_days_untouched": excluded_days,
        "plan": plan,
        "config": {"sizes_sessions": SIZES, "n_val_sessions": N_VAL,
                   "n_test_sessions": N_TEST,
                   "overlap_stride_seconds": OVERLAP_STRIDE,
                   "seeds": list(SEEDS), "ddpm": DDPM_CONFIG,
                   "vae": VAE_CONFIG,
                   "chunk_copy_block": CHUNK_COPY_BLOCK,
                   "bootstrap_block_len": BOOT_BLOCK_LEN,
                   "n_boot": N_BOOT,
                   "torch_threads": TORCH_THREADS},
        "audit": {
            "coverage": report["coverage"],
            "violations": report["violations"],
            "failed_folders_excluded":
                report["failed_folders_excluded"],
            "sessions_not_audited":
                report["sessions_not_audited"],
            "report_sha256": report["report_sha256"],
            "dataset_manifest_sha256": ds.manifest_sha256,
        },
        "arms": arms,
        "regime_means": {
            **{arm: regime_means(plan["arms"][arm]) for arm in SIZES},
            "val": regime_means(plan["val"]),
            "test": regime_means(plan["test"]),
        },
        "rows": rows,
        "point_mean_w1": paired["point_mean_w1"],
        "paired_diffs_test": paired["diffs"],
        "note": ("Negative differences mean the first arm sits "
                 "closer to the real test windows. Fixture numbers "
                 "in tests are not comparable to these real-data "
                 "numbers, and these numbers describe only the "
                 "recorded sessions in the pool."),
    }
    with open(args.quality_out, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1, sort_keys=True)
        fh.write("\n")
    _plot(results, arms, args.plot)
    print(f"wrote {args.out}")
    print(f"wrote {args.quality_out}")
    print(f"wrote {args.plot}")
    for key, diff in paired["diffs"].items():
        print(f"{key}: {diff['point']:+.4f} "
              f"CI [{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
