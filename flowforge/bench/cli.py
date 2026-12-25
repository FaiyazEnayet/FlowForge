"""Run the depth benchmark: baselines or an external generator.

Examples:
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val --jobs 4 \
      --cache-dir /tmp/depth-cache --out report.json --md leaderboard.md
  python -m flowforge.bench --data-root <extracted> \
      --manifest split-manifest.json --split val \
      --synthetic-npz gen.npz --official --out report.json
  python -m flowforge.bench preflight --manifest split-manifest.json \
      --cache-dir depth-cache

Official synthetic scoring requires the sidecar manifest written
beside the generated npz (gen.npz.manifest.json), the selection
artifact beside it, the approved campaign manifest, the campaign
evidence ledger, and the run registry (--export-registry)
retaining the export receipt appended at export time. The
receipt binds the generated arrays and generation settings to
the selected checkpoint; substituting arrays and updating
sidecar digests is rejected against it. Without --official,
scoring is exploratory and labeled as such in the report. Raw
recorded data is read locally and never copied into outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .baselines import (GaussianVARBaseline, causal_persistence_windows,
                        causal_retrieval_windows, chunk_copy_windows,
                        oracle_first_target_state_persistence_windows,
                        oracle_regime_chunk_copy_windows)
from .data import (EXTRACTION_REVISION, FEATURE_NAMES, HISTORY,
                   REGIME_NAMES, WINDOW, array_digest, load_manifest,
                   load_split_windows, manifest_sha256,
                   ordered_ids_hash, split_sessions, window_ids)
from .campaign import (
    GENERATED_SIDECAR_SCHEMA, LEDGER_SCHEMA,
    SIDECAR_REQUIRED_FIELDS, append_ledger, array_fingerprint,
    campaign_hash, campaign_problems, export_receipt_digest,
    is_genuine_int, is_hex64, load_campaign,
    load_selection, protocol_hash, registered_experiment,
    report_digest, selection_digest, selection_problems,
    verify_export_receipt)
from .metrics import METRIC_REVISION, projection_report, score_windows
from .strict_json import dump_strict, loads_strict

BASELINE_CONDITIONING = {
    "persistence": (
        "causal: last observable historical book state held frozen, "
        "flow features at no-change values; auxiliary sanity "
        "control, not information-parity rival"),
    "chunk_copy": "unconditional, train windows only",
    "causal_regime_retrieval": (
        "causal regime vector from the 60 seconds strictly before "
        "each target window; candidate keys are causal train "
        "history summaries, same symbol, exact nearest neighbor; "
        "primary gate comparator"),
    "causal_regime_retrieval_k8": (
        "same causal conditioning, uniform draw among the eight "
        "nearest train candidates, seeded; secondary comparator"),
    "oracle_regime_chunk_copy_diagnostic": (
        "DIAGNOSTIC ONLY, retired oracle conditioning on the target "
        "window's own regime summary; never part of the gate"),
    "oracle_first_target_state_persistence_diagnostic": (
        "DIAGNOSTIC ONLY, retired persistence reading the first "
        "target second; never part of the gate"),
    "gaussian_var": "unconditional VAR(1), train windows only, raw",
    "gaussian_var_projected_diagnostic": (
        "DIAGNOSTIC ONLY, VAR output after the neural generators' "
        "physical projection, for validity asymmetry accounting"),
}


def _identity(manifest, split, meta, windows, max_per_symbol=None):
    rows = split_sessions(manifest, split,
                          max_per_symbol=max_per_symbol)
    session_names = [r["session"] for r in rows]
    ids_hash, conditioning_hash, target_hash = {}, {}, {}
    for symbol in sorted(windows):
        wm = meta["window_meta"][symbol]
        sessions = [session_names[i] for i in wm["session_idx"]]
        ids_hash[symbol] = ordered_ids_hash(window_ids(
            symbol, sessions, wm["segment_ids"], wm["target_start_ms"]))
        conditioning_hash[symbol] = array_digest(
            meta["regimes"][symbol])
        # Bind the actual target values, not only their ids and
        # conditioning: changing targets while preserving window
        # identities and regimes changes this hash.
        target_hash[symbol] = array_digest(windows[symbol])
    return {
        "manifest_sha256": manifest_sha256(manifest),
        "split": split,
        "metric_revision": METRIC_REVISION,
        "extraction_revision": EXTRACTION_REVISION,
        "symbols": sorted(windows),
        "ordered_window_ids_hash": ids_hash,
        "conditioning_hash": conditioning_hash,
        "target_array_hash": target_hash,
        "windows_per_symbol": {s: int(len(w))
                               for s, w in windows.items()},
    }


def _validate_official_sidecar(sidecar, identity, real_by_symbol,
                               blob):
    """Complete fail-closed sidecar validation for official scoring.

    Binds the generated arrays themselves (per-symbol digests in
    stored dtype), the checkpoint and experiment identity, the
    sampling seed, and the paired conditioning context. Reordered
    or modified arrays, missing identity, fixture exports, and
    tiled conditioning are all rejected.
    """
    problems = []
    if not isinstance(sidecar, dict):
        return ["sidecar is not a JSON object"]
    for field in SIDECAR_REQUIRED_FIELDS:
        if field not in sidecar:
            problems.append(f"sidecar missing required field {field}")
    extra = sorted(set(sidecar) - set(SIDECAR_REQUIRED_FIELDS))
    if extra:
        problems.append(f"sidecar has unknown fields {extra}; "
                        "the scorer schema is exact")
    if problems:
        return problems
    if sidecar["schema"] != GENERATED_SIDECAR_SCHEMA:
        problems.append(
            f"sidecar schema {sidecar['schema']!r} is not "
            f"{GENERATED_SIDECAR_SCHEMA!r}")
    if sidecar["fixture"] is not False:
        problems.append("fixture exports cannot be scored officially")
    if sidecar["tiled_conditioning"] is not False:
        problems.append(
            "tiled or truncated conditioning cannot be scored "
            "officially; official pairing is one generated window "
            "per validation window")
    if sidecar["input_mode"] != "official":
        problems.append(
            f"sidecar input_mode {sidecar['input_mode']!r} is not "
            "'official'; exploratory or fixture training ancestry "
            "cannot acquire official status at export")
    if sidecar["export_input_mode"] != "official":
        problems.append(
            f"sidecar export_input_mode "
            f"{sidecar['export_input_mode']!r} is not 'official'; "
            "official exports require manifest-backed data")
    if sidecar["checkpoint_role"] != "best":
        problems.append(
            f"sidecar checkpoint_role "
            f"{sidecar['checkpoint_role']!r} is not 'best'; only "
            "the registered selected checkpoint may be scored "
            "officially, never last.pt")
    if sidecar["training_manifest_sha256"] \
            != identity["manifest_sha256"]:
        problems.append(
            "training_manifest_sha256 mismatch; the checkpoint "
            "was not trained under the scored manifest")
    if sidecar["arch"] not in ("flow", "transformer"):
        problems.append(
            f"sidecar arch {sidecar['arch']!r} is not a registered "
            "architecture")
    if not is_genuine_int(sidecar["training_seed"]):
        problems.append("training_seed missing or not a genuine "
                        "integer")
    if sidecar["condition_source"] != identity["split"]:
        problems.append(
            f"condition_source {sidecar['condition_source']!r} is "
            f"not the scored split {identity['split']!r}")
    if sidecar["manifest_sha256"] != identity["manifest_sha256"]:
        problems.append("manifest_sha256 mismatch")
    if sidecar["metric_revision"] != METRIC_REVISION:
        problems.append(
            f"sidecar metric_revision "
            f"{sidecar['metric_revision']!r} is not {METRIC_REVISION!r}")
    if sidecar["extraction_revision"] != EXTRACTION_REVISION:
        problems.append(
            f"sidecar extraction_revision "
            f"{sidecar['extraction_revision']!r} is not "
            f"{EXTRACTION_REVISION!r}")
    for field in ("checkpoint_sha256", "generator_config_hash",
                  "config_hash", "campaign_hash",
                  "selection_digest"):
        if not is_hex64(sidecar[field]):
            problems.append(f"{field} missing or malformed")
    if not is_genuine_int(sidecar["checkpoint_step"]) \
            or sidecar["checkpoint_step"] < 0:
        problems.append("checkpoint_step missing or malformed")
    for field in ("experiment_id", "attempt_id", "lineage_id"):
        if not isinstance(sidecar[field], str) or not sidecar[field]:
            problems.append(f"{field} missing or empty")
    if not is_genuine_int(sidecar["sampling_seed"]):
        problems.append("sampling_seed missing or not a genuine "
                        "integer")
    if not is_genuine_int(sidecar["gen_steps"]) \
            or sidecar["gen_steps"] <= 0:
        problems.append("gen_steps missing or malformed")
    fingerprint = sidecar["data_fingerprint"]
    if not isinstance(fingerprint, dict) or any(
            not is_hex64(fingerprint.get(k))
            for k in ("train", "val", "normalizer")):
        problems.append("data_fingerprint must bind train, val, "
                        "and normalizer SHA-256 values")
    if not isinstance(sidecar["projection_report"], dict) \
            or not sidecar["projection_report"]:
        problems.append("projection_report missing")
    symbols = sorted(real_by_symbol)
    if sidecar["symbols"] != symbols:
        problems.append(
            f"sidecar symbols {sidecar['symbols']!r} do not match "
            f"the scored symbols {symbols}")
    if set(blob.files) != set(symbols):
        problems.append(
            f"generated npz arrays {sorted(blob.files)} do not "
            f"match the scored symbols {symbols}; undeclared or "
            "missing arrays are rejected")
    for symbol in symbols:
        for field in ("ordered_window_ids_hash", "conditioning_hash"):
            value = sidecar[field].get(symbol) \
                if isinstance(sidecar[field], dict) else None
            if value != identity[field][symbol]:
                problems.append(
                    f"{symbol} {field} mismatch; generated windows "
                    "were not paired on this population and "
                    "conditioning")
        count = sidecar["number_of_windows"].get(symbol) \
            if isinstance(sidecar["number_of_windows"], dict) \
            else None
        if count != len(real_by_symbol[symbol]):
            problems.append(
                f"{symbol} number_of_windows {count!r} is not the "
                f"scored population {len(real_by_symbol[symbol])}")
        if symbol in blob.files:
            gen = blob[symbol]
            if gen.shape != real_by_symbol[symbol].shape:
                problems.append(
                    f"{symbol} generated shape {gen.shape} does not "
                    f"match real shape "
                    f"{real_by_symbol[symbol].shape}")
            digest = sidecar["array_digests"].get(symbol) \
                if isinstance(sidecar["array_digests"], dict) else None
            if not is_hex64(digest):
                problems.append(
                    f"{symbol} array digest missing or malformed")
            elif digest != array_digest(gen):
                problems.append(
                    f"{symbol} generated array digest mismatch; "
                    "the arrays were reordered or modified after "
                    "export and no longer match the sidecar")
    return problems


def _selection_vs_sidecar_problems(selection, sidecar):
    """Independent selection record versus export sidecar.

    The sidecar alone never establishes checkpoint eligibility:
    editing checkpoint_role (or any identity field) after export
    disagrees with the selection artifact written from the
    training summary and registry.
    """
    problems = selection_problems(selection)
    pairs = (
        ("experiment_id", sidecar.get("experiment_id")),
        ("attempt_id", sidecar.get("attempt_id")),
        ("lineage_id", sidecar.get("lineage_id")),
        ("training_seed", sidecar.get("training_seed")),
        ("arch", sidecar.get("arch")),
        ("input_mode", sidecar.get("input_mode")),
        ("training_manifest_sha256",
         sidecar.get("training_manifest_sha256")),
        ("data_fingerprint", sidecar.get("data_fingerprint")),
        ("config_hash", sidecar.get("config_hash")),
        ("campaign_hash", sidecar.get("campaign_hash")),
        ("selected_step", sidecar.get("checkpoint_step")),
        ("selected_checkpoint_sha256",
         sidecar.get("checkpoint_sha256")),
        ("checkpoint_role", sidecar.get("checkpoint_role")),
    )
    problems += [f"selection artifact {field} does not match "
                 "the export sidecar"
                 for field, value in pairs
                 if selection.get(field) != value]
    if sidecar.get("selection_digest") != selection_digest(selection):
        problems.append("sidecar selection_digest does not match "
                        "the selection artifact beside the export")
    return problems


def _campaign_admission_problems(campaign, manifest, identity,
                                 train_identity, sidecar):
    """Bind scorer admission to the approved campaign.

    A cache that would fail frozen preflight (protocol, manifest,
    or array fingerprints changed) cannot produce an official
    report here either: scorer and preflight derive admission
    from the same campaign manifest.
    """
    problems = campaign_problems(campaign)
    if protocol_hash() != campaign["protocol_hash"]:
        problems.append(
            "live protocol hash does not match the approved "
            "campaign; decision constants or comparison rules "
            "changed after approval")
    if manifest_sha256(manifest) \
            != campaign["split_manifest_sha256"]:
        problems.append("split manifest does not match the "
                        "approved campaign")
    if array_fingerprint(identity) \
            != campaign["val_array_fingerprint"]:
        problems.append(
            "validation cache fingerprint does not match the "
            "approved campaign; this cache would fail preflight")
    if array_fingerprint(train_identity) \
            != campaign["train_array_fingerprint"]:
        problems.append(
            "training cache fingerprint does not match the "
            "approved campaign; this cache would fail preflight")
    if sidecar.get("campaign_hash") != campaign_hash(campaign):
        problems.append("sidecar campaign_hash does not match "
                        "the approved campaign manifest")
    if sidecar.get("sampling_seed") != campaign["sampling_seed"] \
            or not is_genuine_int(sidecar.get("sampling_seed")):
        problems.append(
            "sidecar sampling_seed is not the campaign "
            "sampling seed")
    registered = registered_experiment(
        campaign, sidecar.get("arch"),
        sidecar.get("training_seed")) \
        if is_genuine_int(sidecar.get("training_seed")) else None
    if registered is None:
        problems.append(
            "no registered campaign experiment for this "
            "architecture and training seed")
    elif sidecar.get("config_hash") != registered["config_hash"]:
        problems.append(
            "sidecar config_hash does not match the registered "
            "campaign configuration (selection population, "
            "budget, schedule, model overrides frozen)")
    if registered is not None and sidecar.get("gen_steps") \
            != registered["config"]["gen_steps"]:
        problems.append(
            f"sidecar gen_steps {sidecar.get('gen_steps')!r} "
            "does not match the registered campaign generation "
            f"steps {registered['config']['gen_steps']!r}; "
            "generation settings are frozen per experiment")
    return problems



def _score_synthetic(real_by_symbol, real_meta, identity,
                     synthetic_npz, official, campaign=None,
                     train_identity=None, manifest=None,
                     export_registry_path=None):
    sidecar_path = synthetic_npz + ".manifest.json"
    sidecar = None
    receipt_digest_value = None
    if os.path.exists(sidecar_path):
        with open(sidecar_path) as fh:
            sidecar = loads_strict(fh.read())
    with np.load(synthetic_npz) as blob:
        if official:
            if sidecar is None:
                raise ValueError(
                    f"official scoring requires sidecar manifest "
                    f"{sidecar_path}; unpaired generated arrays are "
                    "exploratory only")
            problems = _validate_official_sidecar(
                sidecar, identity, real_by_symbol, blob)
            selection_path = synthetic_npz + ".selection.json"
            if not os.path.exists(selection_path):
                problems.append(
                    "official scoring requires the independent "
                    f"selection artifact {selection_path} beside "
                    "the export")
            else:
                try:
                    selection = load_selection(selection_path)
                    problems += _selection_vs_sidecar_problems(
                        selection, sidecar)
                except ValueError as exc:
                    problems.append(str(exc))
            problems += _campaign_admission_problems(
                campaign, manifest, identity, train_identity,
                sidecar)
            # Independent export receipt retained in the run
            # registry: the sidecar being scored must match the
            # record appended at export time, array digests and
            # generation settings included. Substituting arrays
            # and updating sidecar digests fails here even when
            # campaign and selection are untouched.
            if not export_registry_path:
                problems.append(
                    "official scoring requires the run registry "
                    "retaining the export receipt "
                    "(--export-registry)")
            else:
                receipt, receipt_problems = verify_export_receipt(
                    export_registry_path, sidecar)
                problems += receipt_problems
                if receipt is not None and not receipt_problems:
                    receipt_digest_value = \
                        export_receipt_digest(receipt)
            if problems:
                raise ValueError(
                    "official scoring rejected: "
                    + "; ".join(problems))
        results = {}
        for symbol, real in real_by_symbol.items():
            if symbol not in blob.files:
                raise ValueError(f"synthetic npz missing {symbol}")
            gen = blob[symbol]
            if official and len(gen) != len(real):
                raise ValueError(
                    f"official scoring needs one generated window "
                    f"per real window; {symbol} has {len(gen)} "
                    f"generated vs {len(real)} real")
            results[symbol] = {"synthetic": score_windows(real, gen)}
    return results, sidecar, receipt_digest_value


def _check_test_authorization(manifest, split, authorization_path):
    """The sealed test split needs a frozen confirmation artifact.

    The artifact is a strict-JSON file naming the manifest hash,
    the test split, and the registered protocol revisions. It is
    checked before any test recording or cache is loaded. This
    gate governs this command only; it cannot establish historical
    non-access, which needs an access policy and logs.
    """
    if split != "test":
        return None
    if not authorization_path:
        raise ValueError(
            "the test split is sealed: scoring it requires a "
            "frozen confirmation authorization artifact "
            "(--confirmation-authorization) naming the manifest "
            "hash and protocol revisions")
    with open(authorization_path) as fh:
        auth = loads_strict(fh.read())
    expected = {
        "authorization": "flowforge-depth-confirmation-v1",
        "split": "test",
        "manifest_sha256": manifest_sha256(manifest),
        "metric_revision": METRIC_REVISION,
        "extraction_revision": EXTRACTION_REVISION,
    }
    problems = [f"{k}: {auth.get(k)!r} != {v!r}"
                for k, v in expected.items() if auth.get(k) != v]
    if problems:
        raise ValueError(
            "confirmation authorization rejected: "
            + "; ".join(problems))
    return auth


def run_benchmark(data_root, manifest_path, split="val", seed=0, jobs=1,
                  cache_dir=None, max_per_symbol=None,
                  synthetic_npz=None, official=False,
                  confirmation_authorization=None,
                  campaign_manifest_path=None,
                  evidence_ledger_path=None,
                  export_registry_path=None):
    manifest = load_manifest(manifest_path)
    authorization = _check_test_authorization(
        manifest, split, confirmation_authorization)
    started = time.time()

    def load(name):
        cache = None
        if cache_dir:
            suffix = f"-max{max_per_symbol}" if max_per_symbol else ""
            cache = os.path.join(cache_dir,
                                 f"{name}{suffix}-w{WINDOW}-causal.npz")
        return load_split_windows(data_root, manifest, name, jobs=jobs,
                                  max_per_symbol=max_per_symbol,
                                  cache_path=cache)

    if not is_genuine_int(seed):
        raise ValueError("benchmark seed must be a genuine "
                         "integer")
    campaign = None
    if official:
        if not synthetic_npz:
            raise ValueError(
                "official scoring requires a synthetic export; "
                "baselines are never official candidate evidence")
        if split != "val":
            raise ValueError(
                "official candidate scoring is registered on "
                "the validation split only")
        if not campaign_manifest_path or not evidence_ledger_path \
                or not export_registry_path:
            raise ValueError(
                "official scoring requires the approved "
                "campaign manifest (--campaign-manifest), the "
                "campaign evidence ledger (--evidence-ledger), "
                "and the run registry retaining the export "
                "receipt (--export-registry); admission is "
                "derived from the campaign and retained "
                "records, not caller arguments")
        campaign = load_campaign(campaign_manifest_path)
    real_by_symbol, real_meta = load(split)
    identity = _identity(manifest, split, real_meta, real_by_symbol,
                         max_per_symbol)
    sidecar = None
    receipt_digest_value = None
    train_identity = None
    if synthetic_npz:
        if official:
            train_by_symbol, train_meta = load("train")
            train_identity = _identity(
                manifest, "train", train_meta, train_by_symbol,
                max_per_symbol)
        results, sidecar, receipt_digest_value = _score_synthetic(
            real_by_symbol, real_meta, identity, synthetic_npz,
            official, campaign=campaign,
            train_identity=train_identity, manifest=manifest,
            export_registry_path=export_registry_path)
        scoring_mode = "official" if official else "exploratory"
        if official:
            # The report carries the actual sampling seed from the
            # sidecar, never a caller-supplied default.
            seed = sidecar["sampling_seed"]
    else:
        from ..depth_models.data import physical_projection
        train_by_symbol, train_meta = load("train")
        train_identity = _identity(manifest, "train", train_meta,
                                   train_by_symbol, max_per_symbol)
        results = {}
        for symbol, real in real_by_symbol.items():
            train = train_by_symbol[symbol]
            train_regimes = train_meta["regimes"][symbol]
            query_regimes = real_meta["regimes"][symbol]
            n, steps = len(real), real.shape[1]
            var_raw = GaussianVARBaseline().fit(train).generate(
                n, steps, seed)
            var_projected = physical_projection(var_raw)
            generated = {
                "persistence": causal_persistence_windows(
                    real_meta["last_history_state"][symbol], steps),
                "chunk_copy": chunk_copy_windows(train, n, seed)[0],
                "causal_regime_retrieval": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed)[0],
                "causal_regime_retrieval_k8": causal_retrieval_windows(
                    train, train_regimes, query_regimes, seed, k=8)[0],
                "oracle_regime_chunk_copy_diagnostic":
                    oracle_regime_chunk_copy_windows(
                        train, real, seed)[0],
                "oracle_first_target_state_persistence_diagnostic":
                    oracle_first_target_state_persistence_windows(real),
                "gaussian_var": var_raw,
                "gaussian_var_projected_diagnostic": var_projected,
            }
            results[symbol] = {name: score_windows(real, gen)
                               for name, gen in generated.items()}
            results[symbol]["gaussian_var"]["detail"][
                "projection_report"] = projection_report(
                    var_raw, var_projected)
        scoring_mode = "baselines"
    identity = {**identity, "scoring_mode": scoring_mode}
    if train_identity is not None:
        train_identity = {**train_identity,
                          "scoring_mode": scoring_mode}
    report = {
        "benchmark": "flowforge-depth-v1",
        "confirmation_authorization": authorization,
        "protocol": "causal conditioning plus Dec 24 2026 audit "
                    "fixes; docs/depth-causal-correction.md",
        "metric_revision": METRIC_REVISION,
        "extraction_revision": EXTRACTION_REVISION,
        "scoring_mode": scoring_mode,
        "identity": identity,
        "train_identity": train_identity,
        "history_steps": HISTORY,
        "regime_features": list(REGIME_NAMES),
        "excluded_windows_no_clean_history": real_meta.get("excluded"),
        "reconciliation": real_meta.get("reconciliation"),
        "split": split,
        "seed": seed,
        "window_steps": WINDOW,
        "step_seconds": 1,
        "features": list(FEATURE_NAMES),
        "manifest_rule": manifest.get("rule"),
        "conditioning": BASELINE_CONDITIONING,
        "synthetic_sidecar": sidecar,
        "export_receipt_digest": receipt_digest_value,
        "campaign_hash": (campaign_hash(campaign)
                          if campaign is not None else None),
        "results": results,
        "runtime_seconds": round(time.time() - started, 2),
    }
    if official:
        # Record the scorer-produced report in the independent
        # campaign evidence ledger before returning it. The
        # gate verifies this digest; an edited report or a
        # second report for the same run cannot be admitted.
        append_ledger(evidence_ledger_path, {
            "schema": LEDGER_SCHEMA,
            "campaign_hash": report["campaign_hash"],
            "report_digest": report_digest(report),
            "export_receipt_digest": receipt_digest_value,
            "experiment_id": sidecar["experiment_id"],
            "attempt_id": sidecar["attempt_id"],
            "lineage_id": sidecar["lineage_id"],
            "training_seed": sidecar["training_seed"],
            "arch": sidecar["arch"],
            "checkpoint_sha256": sidecar["checkpoint_sha256"],
            "selected_step": sidecar["checkpoint_step"],
            "selection_digest": sidecar["selection_digest"],
            "config_hash": sidecar["config_hash"],
            "sampling_seed": sidecar["sampling_seed"],
        })
    return report


def leaderboard_markdown(report):
    lines = [
        f"Depth benchmark v1 (causal conditioning, "
        f"{report['metric_revision']}), split `{report['split']}`, "
        f"{report['window_steps']} one-second steps, seed "
        f"{report['seed']}. Lower is better on every column. Rows "
        "ending in _diagnostic are labeled diagnostics, not gate "
        "baselines. Persistence is causal (last historical state).",
        "",
        "| Symbol | Method | Composite | Marginal | Temporal | "
        "Conditional | Validity | Windows |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, methods in report["results"].items():
        for name, score in sorted(
                methods.items(),
                key=lambda kv: (kv[1]["composite"]
                                if np.isfinite(kv[1]["composite"])
                                else np.inf)):
            def fmt(value):
                return (f"{value:.4f}" if value is not None
                        and np.isfinite(value) else "inestimable")
            lines.append(
                f"| {symbol} | {name} | {fmt(score['composite'])} | "
                f"{fmt(score['marginal'])} | {fmt(score['temporal'])} | "
                f"{fmt(score['conditional'])} | "
                f"{fmt(score['validity'])} | "
                f"{score['n_real_windows']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "preflight":
        from .preflight import main as preflight_main
        return preflight_main(argv[1:])
    parser = argparse.ArgumentParser(prog="flowforge.bench")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-sessions-per-symbol", type=int)
    parser.add_argument("--synthetic-npz")
    parser.add_argument("--official", action="store_true",
                        help="strict paired scoring with sidecar "
                             "manifest verification")
    parser.add_argument("--confirmation-authorization",
                        help="frozen confirmation authorization "
                             "artifact, required for --split test")
    parser.add_argument("--campaign-manifest",
                        help="approved campaign manifest, "
                             "required with --official")
    parser.add_argument("--evidence-ledger",
                        help="campaign evidence ledger JSONL, "
                             "required with --official")
    parser.add_argument("--export-registry",
                        help="run registry JSONL retaining the "
                             "export receipt, required with "
                             "--official")
    parser.add_argument("--out")
    parser.add_argument("--md")
    args = parser.parse_args(argv)
    report = run_benchmark(
        args.data_root, args.manifest, split=args.split, seed=args.seed,
        jobs=args.jobs, cache_dir=args.cache_dir,
        max_per_symbol=args.max_sessions_per_symbol,
        synthetic_npz=args.synthetic_npz, official=args.official,
        confirmation_authorization=args.confirmation_authorization,
        campaign_manifest_path=args.campaign_manifest,
        evidence_ledger_path=args.evidence_ledger,
        export_registry_path=args.export_registry)
    if args.out:
        with open(args.out, "w") as fh:
            dump_strict(report, fh, indent=2)
            fh.write("\n")
    table = leaderboard_markdown(report)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(table)
    print(table)
    print(f"runtime_seconds={report['runtime_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
