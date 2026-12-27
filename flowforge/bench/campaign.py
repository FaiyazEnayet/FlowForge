"""Single authoritative admission path for official depth results.

The approved campaign manifest is the one source from which the
gate, scorer, and preflight derive the registered seed panel,
sampling seed, candidate architectures, allowed experiment
configurations, baseline identity, and data fingerprints.
Caller-supplied duplicates of those facts do not exist in the
official APIs: there is no panel argument, no sampling-seed
argument, and no detached identity argument to disagree with the
manifest.

Evidence chain, each link independent of the next artifact it
checks:

- campaign manifest (approved, frozen): protocol hash, split
  manifest SHA-256, train/validation array fingerprints, approved
  baseline report file SHA-256 and canonical digest, seed panel,
  sampling seed, and one allowed configuration per
  (architecture, training seed) experiment.
- selection artifact (written by training from summary plus
  registry): the registered selected checkpoint identity.
- export receipt (appended to the run registry at export,
  before scoring): generated-array digests, generation
  configuration, sampling seed, checkpoint, selection and
  campaign digests, and the canonical sidecar digest. The
  sidecar alone never establishes which arrays the selected
  checkpoint generated; substituting arrays and updating
  sidecar digests disagrees with this independently retained
  receipt.
- export sidecar: generated arrays bound to checkpoint, selection
  digest, campaign hash, and configuration hash.
- scoring report: produced only after campaign admission of the
  caches, cross-check of sidecar against selection artifact,
  and verification of the export receipt in the run registry.
- evidence ledger: scorer appends the report digest, export
  receipt digest, and run identity; the gate verifies every
  admitted report against it.

Every entrypoint that admits a campaign (preflight, training,
export, scoring, gate) validates it through campaign_problems,
which requires the frozen protocol hash to equal the live
protocol built from current decision constants and admission
source. A decision rule edited after approval therefore fails
admission everywhere, before any numerical evaluation.

Generating a campaign manifest produces a candidate. It becomes
the frozen registration only when approved and kept unchanged;
nothing here approves its own anchor.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from types import MappingProxyType

from . import data as data_mod
from . import metrics as metrics_mod
from . import strict_json as strict_json_mod

CAMPAIGN_SCHEMA = "flowforge-depth-campaign-v2"
SELECTION_SCHEMA = "flowforge-depth-selection-v1"
LEDGER_SCHEMA = "flowforge-depth-evidence-ledger-v1"
GENERATED_SIDECAR_SCHEMA = "flowforge-depth-generated-v4"
EXPORT_RECEIPT_SCHEMA = "flowforge-depth-export-receipt-v1"

PRIMARY_RETRIEVAL = "causal_regime_retrieval"
AUXILIARY_BASELINE = "persistence"
CHUNK_COPY_BASELINE = "chunk_copy"
SECONDARY_RETRIEVAL = "causal_regime_retrieval_k8"
REQUIRED_BASELINES = (CHUNK_COPY_BASELINE, AUXILIARY_BASELINE,
                      PRIMARY_RETRIEVAL)
# Gate comparison roles, defined once here and read through this
# module by the gate: a copy captured in another module could be
# rebound there without changing the frozen protocol hash.
BEAT_BASELINES = (CHUNK_COPY_BASELINE, AUXILIARY_BASELINE)
ESTIMABLE_BASELINES = (CHUNK_COPY_BASELINE, PRIMARY_RETRIEVAL)
NONINFERIOR_COMPONENTS = ("conditional", "temporal")
IDENTITY_HASH_MAPS = ("ordered_window_ids_hash",
                      "conditioning_hash", "target_array_hash")
REQUIRED_SYMBOLS = ("BTCUSDT", "ETHUSDT")
CANDIDATE_ARCHS = ("flow", "transformer")
EXPECTED_SPLIT = "val"
TRAIN_SPLIT = "train"
TEST_SPLIT = "test"
# Config keys a resume may change as an explicit budget or
# schedule extension; every other key is lineage-defining.
RESUME_MUTABLE_KEYS = ("max_steps", "max_minutes", "patience",
                       "eval_every", "checkpoint_minutes")
# Declared conditioning of every baseline method in the report.
BASELINE_CONDITIONING = MappingProxyType({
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
})
# The registered resource decision rule. It lives here, inside
# the frozen protocol identity below, and the gate reads this
# exact value: changing the threshold changes the protocol hash
# and fails preflight against an approved campaign.
RELATIVE_IMPROVEMENT = 0.05

# Training configuration keys frozen per campaign experiment.
# depth_models.train.DEFAULTS is this same mapping, not a copy.
EXPERIMENT_CONFIG_KEYS = (
    "batch_size", "lr", "max_steps", "max_minutes", "eval_every",
    "eval_windows", "patience", "checkpoint_minutes", "seed",
    "gen_steps")
DEFAULT_EXPERIMENT_CONFIG = MappingProxyType({
    "batch_size": 64, "lr": 2e-4, "max_steps": 8000,
    "max_minutes": 300.0, "eval_every": 1000, "eval_windows": 0,
    "patience": 4, "checkpoint_minutes": 15.0, "seed": 0,
    "gen_steps": 20})
# Authoritative model defaults; build_model reads these.
DEFAULT_MODEL_CONFIGS = MappingProxyType({
    "flow": MappingProxyType(
        {"arch": "flow", "channels": 256, "blocks": 8,
         "cond_dim": 128}),
    "transformer": MappingProxyType(
        {"arch": "transformer", "d_model": 256, "layers": 6,
         "heads": 8, "cond_dim": 128}),
})

CAMPAIGN_REQUIRED_FIELDS = (
    "schema", "protocol_hash", "split_manifest_sha256",
    "train_array_fingerprint", "val_array_fingerprint",
    "baseline_report_sha256", "baseline_report_digest",
    "registered_seeds", "sampling_seed", "candidate_archs",
    "experiments")

SELECTION_REQUIRED_FIELDS = (
    "schema", "experiment_id", "attempt_id", "lineage_id",
    "training_seed", "arch", "input_mode",
    "training_manifest_sha256", "data_fingerprint", "config_hash",
    "campaign_hash", "selected_step",
    "selected_checkpoint_sha256", "checkpoint_role")

# Complete sidecar schema required for official scoring and for
# gate admission: one definition, shared by scorer and gate, so
# the gate cannot accept a report the scorer would refuse.
SIDECAR_REQUIRED_FIELDS = (
    "schema", "condition_source", "manifest_sha256",
    "ordered_window_ids_hash", "conditioning_hash",
    "checkpoint_sha256", "checkpoint_step", "experiment_id",
    "attempt_id", "lineage_id", "generator_config_hash",
    "config_hash", "campaign_hash", "selection_digest",
    "data_fingerprint", "sampling_seed", "gen_steps",
    "number_of_windows", "array_digests", "tiled_conditioning",
    "fixture", "projection_report", "symbols", "metric_revision",
    "extraction_revision", "input_mode", "export_input_mode",
    "training_manifest_sha256", "training_seed",
    "checkpoint_role", "arch")

# Export receipt appended to the run registry at export time.
# It binds the exact generated arrays and generation settings
# to the selected checkpoint, selection, and campaign, so the
# scorer can verify them against a record retained separately
# from the export bundle it is scoring.
EXPORT_RECEIPT_REQUIRED_FIELDS = (
    "schema", "event", "campaign_hash", "selection_digest",
    "experiment_id", "attempt_id", "lineage_id", "training_seed",
    "arch", "checkpoint_sha256", "checkpoint_step",
    "sampling_seed", "generation_config", "array_digests",
    "sidecar_digest")
GENERATION_CONFIG_FIELDS = (
    "gen_steps", "condition_source", "symbols",
    "number_of_windows", "generator_config_hash", "config_hash")


def admission_source_sha256():
    """Hash of the bench and depth-model source files.

    Decision and generation logic that is not a named constant
    (eligibility rules, comparison operators, schema checks,
    sampling offsets, export binding) is still a live input to
    every official result. Binding the source into the protocol
    identity means editing that logic after campaign approval
    changes the live protocol hash and fails admission at every
    entrypoint, exactly like editing a threshold.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [here, os.path.join(here, "..", "depth_models")]
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*.py"))):
            digest.update(os.path.basename(root).encode())
            digest.update(os.path.basename(path).encode())
            with open(path, "rb") as fh:
                digest.update(fh.read())
    return digest.hexdigest()


def registered_protocol():
    """Frozen protocol identity, built from live constants.

    The gate decision constants and comparison rules are inside
    the hash: editing the relative-improvement threshold, the
    primary comparator, or a noninferiority rule changes the
    protocol hash and fails admission against the approved
    campaign manifest at preflight, training, export, scoring,
    and the gate.
    """
    return {
        "admission_source_sha256": admission_source_sha256(),
        "schemas": {
            "campaign": CAMPAIGN_SCHEMA,
            "selection": SELECTION_SCHEMA,
            "ledger": LEDGER_SCHEMA,
            "generated_sidecar": GENERATED_SIDECAR_SCHEMA,
            "export_receipt": EXPORT_RECEIPT_SCHEMA,
            "cache_provenance": data_mod.PROVENANCE_SCHEMA,
        },
        "required_fields": {
            "campaign": list(CAMPAIGN_REQUIRED_FIELDS),
            "selection": list(SELECTION_REQUIRED_FIELDS),
            "sidecar": list(SIDECAR_REQUIRED_FIELDS),
            "export_receipt": list(EXPORT_RECEIPT_REQUIRED_FIELDS),
            "generation_config": list(GENERATION_CONFIG_FIELDS),
        },
        "metric_revision": metrics_mod.METRIC_REVISION,
        "extraction_revision": data_mod.EXTRACTION_REVISION,
        "window": data_mod.WINDOW,
        "history": data_mod.HISTORY,
        "features": list(data_mod.FEATURE_NAMES),
        "n_features": data_mod.N_FEATURES,
        "flow_features": list(data_mod.FLOW_FEATURES),
        "regimes": list(data_mod.REGIME_NAMES),
        "max_event_gap_ms": data_mod.MAX_EVENT_GAP_MS,
        "split_utc_dates": {
            split: list(dates)
            for split, dates in data_mod.SPLIT_UTC_DATES.items()},
        "cache_array_suffixes": list(data_mod.CACHE_ARRAY_SUFFIXES),
        "score_components": list(metrics_mod.SCORE_COMPONENTS),
        "acf_series": list(metrics_mod.ACF_SERIES),
        "acf_lags": list(metrics_mod.ACF_LAGS),
        "min_response_obs": metrics_mod.MIN_RESPONSE_OBS,
        "required_symbols": list(REQUIRED_SYMBOLS),
        "required_baselines": list(REQUIRED_BASELINES),
        "primary_retrieval": PRIMARY_RETRIEVAL,
        "auxiliary_baseline": AUXILIARY_BASELINE,
        "chunk_copy_baseline": CHUNK_COPY_BASELINE,
        "secondary_retrieval": SECONDARY_RETRIEVAL,
        "beat_baselines": list(BEAT_BASELINES),
        "estimable_baselines": list(ESTIMABLE_BASELINES),
        "noninferior_components": list(NONINFERIOR_COMPONENTS),
        "identity_hash_maps": list(IDENTITY_HASH_MAPS),
        "baseline_conditioning": dict(BASELINE_CONDITIONING),
        "candidate_archs": list(CANDIDATE_ARCHS),
        "expected_split": EXPECTED_SPLIT,
        "train_split": TRAIN_SPLIT,
        "test_split": TEST_SPLIT,
        "experiment_config_keys": list(EXPERIMENT_CONFIG_KEYS),
        "default_experiment_config": dict(DEFAULT_EXPERIMENT_CONFIG),
        "default_model_configs": {
            arch: dict(cfg)
            for arch, cfg in DEFAULT_MODEL_CONFIGS.items()},
        "resume_mutable_keys": list(RESUME_MUTABLE_KEYS),
        "relative_improvement": RELATIVE_IMPROVEMENT,
        "comparison_rules": {
            "scopes": ["per_symbol", "pooled"],
            "beat": list(BEAT_BASELINES),
            "beat_rule": "candidate composite strictly below "
                         "comparator composite",
            "noninferior_to_primary": list(NONINFERIOR_COMPONENTS),
            "noninferiority_margin": 0.0,
            "composite_relative_improvement_vs_primary":
                RELATIVE_IMPROVEMENT,
            "candidate_estimable_required": True,
            "chunk_copy_and_primary_estimable_required": True,
            "persistence_finite_numeric_required": True,
            "seed_panel_exact_from_campaign": True,
            "sampling_seed_from_campaign": True,
        },
    }


def protocol_hash():
    return data_mod.canonical_json_sha256(registered_protocol())


def is_genuine_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def array_fingerprint(identity):
    """Fingerprint binding target values, ids, and conditioning."""
    return data_mod.canonical_json_sha256({
        key: identity[key] for key in (
            "manifest_sha256", "split", "extraction_revision",
            "symbols", "ordered_window_ids_hash",
            "conditioning_hash", "target_array_hash",
            "windows_per_symbol")})


def canonical_experiment_config(arch, cfg, model_config,
                                grad_checkpointing=False):
    """The exact configuration a campaign experiment freezes.

    Includes the checkpoint-selection population (eval_windows),
    budget, schedule, and model overrides: a run selected on a
    validation subset hashes differently from a full-population
    run and cannot enter a full-population campaign.
    """
    config = {}
    for key in EXPERIMENT_CONFIG_KEYS:
        if key not in cfg:
            raise ValueError(
                f"experiment config missing {key}; the registered "
                "configuration is complete or it is not registered")
        config[key] = cfg[key]
    return {"arch": arch, "config": config,
            "grad_checkpointing": bool(grad_checkpointing),
            "model_config": dict(model_config)}


def experiment_config_hash(arch, cfg, model_config,
                           grad_checkpointing=False):
    return data_mod.canonical_json_sha256(canonical_experiment_config(
        arch, cfg, model_config, grad_checkpointing))


def default_experiment(arch, training_seed):
    cfg = dict(DEFAULT_EXPERIMENT_CONFIG, seed=training_seed)
    model_config = dict(DEFAULT_MODEL_CONFIGS[arch])
    return {"arch": arch, "training_seed": training_seed,
            "config": cfg, "grad_checkpointing": False,
            "model_config": model_config,
            "config_hash": experiment_config_hash(
                arch, cfg, model_config)}


def campaign_hash(campaign):
    return data_mod.canonical_json_sha256(campaign)


def report_digest(report):
    """Digest of a scoring report's evidence content.

    runtime_seconds is operational metadata, not evidence, and
    is excluded so rescoring the identical export reproduces
    the identical digest. Every score, identity, sidecar, and
    campaign field is inside the digest.
    """
    return data_mod.canonical_json_sha256({
        k: v for k, v in report.items()
        if k != "runtime_seconds"})


def selection_digest(selection):
    return data_mod.canonical_json_sha256(selection)


def _experiment_problems(entry, campaign):
    problems = []
    if not isinstance(entry, dict):
        return ["campaign experiment is not an object"]
    for field in ("arch", "training_seed", "config",
                  "grad_checkpointing", "model_config",
                  "config_hash"):
        if field not in entry:
            problems.append(f"campaign experiment missing {field}")
    extra = sorted(set(entry) - {"arch", "training_seed",
                                 "config", "grad_checkpointing",
                                 "model_config", "config_hash"})
    if extra:
        problems.append(
            f"campaign experiment has unknown fields {extra}")
    if problems:
        return problems
    arch, seed = entry["arch"], entry["training_seed"]
    if arch not in CANDIDATE_ARCHS:
        problems.append(f"campaign experiment arch {arch!r} is not "
                        f"a registered architecture")
    if not is_genuine_int(seed):
        problems.append("campaign experiment training_seed is not "
                        "a genuine integer")
    config = entry["config"]
    if not isinstance(config, dict) \
            or set(config) != set(EXPERIMENT_CONFIG_KEYS):
        problems.append(
            "campaign experiment config must carry exactly the "
            f"registered keys {list(EXPERIMENT_CONFIG_KEYS)}")
        return problems
    if config.get("seed") != seed or not is_genuine_int(
            config.get("seed")):
        problems.append(
            "campaign experiment config seed does not match its "
            "training_seed")
    if not isinstance(entry["model_config"], dict) \
            or entry["model_config"].get("arch") != arch:
        problems.append("campaign experiment model_config arch "
                        "mismatch")
    for key in ("batch_size", "max_steps", "eval_every",
                "patience", "gen_steps"):
        if not is_genuine_int(config.get(key)) or config[key] <= 0:
            problems.append(
                f"campaign experiment config {key} must be a "
                "positive genuine integer")
    if not is_genuine_int(config.get("eval_windows")) \
            or config["eval_windows"] < 0:
        problems.append(
            "campaign experiment config eval_windows must be a "
            "non-negative genuine integer (0 is the full "
            "selection population)")
    for key in ("lr", "max_minutes"):
        value = config.get(key)
        if not isinstance(value, (int, float)) \
                or isinstance(value, bool) or value <= 0 \
                or value != value or value in (float("inf"),):
            problems.append(
                f"campaign experiment config {key} must be a "
                "positive finite number")
    value = config.get("checkpoint_minutes")
    if not isinstance(value, (int, float)) \
            or isinstance(value, bool) or value < 0 \
            or value != value or value == float("inf"):
        problems.append(
            "campaign experiment config checkpoint_minutes must "
            "be a non-negative finite number")
    if isinstance(entry["model_config"], dict) and any(
            not is_genuine_int(v) or v <= 0
            for k, v in entry["model_config"].items()
            if k != "arch"):
        problems.append(
            "campaign experiment model_config values must be "
            "positive genuine integers")
    if not isinstance(entry["grad_checkpointing"], bool):
        problems.append("campaign experiment grad_checkpointing "
                        "is not a boolean")
    if not problems:
        expected = experiment_config_hash(
            arch, config, entry["model_config"],
            entry["grad_checkpointing"])
        if entry["config_hash"] != expected:
            problems.append(
                "campaign experiment config_hash does not match "
                "its frozen configuration")
    return problems


def campaign_problems(campaign):
    """Completeness, internal consistency, and live-protocol
    equality of a campaign.

    Shared by preflight, training, export, scoring, and the
    gate: the frozen protocol hash must equal the protocol
    built from the live decision constants and admission
    source. A threshold or comparison rule edited after
    approval is rejected here, before any numerical decision
    reads the edited value.
    """
    if not isinstance(campaign, dict):
        return ["campaign manifest is not an object"]
    problems = [f"campaign manifest missing {field}"
                for field in CAMPAIGN_REQUIRED_FIELDS
                if field not in campaign]
    extra = sorted(set(campaign) - set(CAMPAIGN_REQUIRED_FIELDS))
    if extra:
        problems.append(
            f"campaign manifest has unknown fields {extra}; "
            "the approved schema is exact")
    if problems:
        return problems
    if campaign["schema"] != CAMPAIGN_SCHEMA:
        problems.append(
            f"campaign schema {campaign['schema']!r} is not "
            f"{CAMPAIGN_SCHEMA!r}")
    for field in ("protocol_hash", "split_manifest_sha256",
                  "train_array_fingerprint",
                  "val_array_fingerprint",
                  "baseline_report_sha256",
                  "baseline_report_digest"):
        if not is_hex64(campaign[field]):
            problems.append(f"campaign {field} is not a SHA-256")
    if campaign["protocol_hash"] != protocol_hash():
        problems.append(
            "live protocol differs from frozen campaign: the "
            "decision constants, comparison rules, revisions, "
            "or admission source changed after approval, so "
            "this campaign cannot admit training, export, "
            "scoring, or a gate decision under the edited rule")
    seeds = campaign["registered_seeds"]
    if not isinstance(seeds, list) or not seeds \
            or len(set(seeds)) != len(seeds) or any(
                not is_genuine_int(s) for s in seeds):
        problems.append(
            f"registered_seeds {seeds!r} must be a non-empty "
            "list of unique genuine integers")
        seeds = []
    if not is_genuine_int(campaign["sampling_seed"]):
        problems.append(
            "campaign sampling_seed must be a genuine integer, "
            "never None or a boolean")
    archs = campaign["candidate_archs"]
    if not isinstance(archs, list) or not archs \
            or len(set(archs)) != len(archs) or any(
                a not in CANDIDATE_ARCHS for a in archs):
        problems.append(
            f"candidate_archs {archs!r} must be a non-empty "
            f"unique subset of {list(CANDIDATE_ARCHS)}")
        archs = []
    experiments = campaign["experiments"]
    if not isinstance(experiments, list) or not experiments:
        problems.append("campaign experiments must be a non-empty "
                        "list")
        return problems
    seen = []
    for entry in experiments:
        problems += _experiment_problems(entry, campaign)
        if isinstance(entry, dict):
            seen.append((entry.get("arch"),
                         entry.get("training_seed")))
    if len(set(seen)) != len(seen):
        problems.append("campaign experiments contain duplicate "
                        "(arch, training_seed) entries")
    expected = {(arch, seed) for arch in archs for seed in seeds}
    if set(seen) != expected:
        problems.append(
            "campaign experiments must cover exactly candidate "
            "archs x registered seeds; missing "
            f"{sorted(expected - set(seen), key=str)}, extra "
            f"{sorted(set(seen) - expected, key=str)}")
    return problems


def load_campaign(path):
    with open(path) as fh:
        campaign = strict_json_mod.loads_strict(fh.read())
    problems = campaign_problems(campaign)
    if problems:
        raise ValueError("campaign manifest rejected: "
                         + "; ".join(problems))
    return campaign


def registered_experiment(campaign, arch, training_seed):
    for entry in campaign["experiments"]:
        if entry["arch"] == arch \
                and entry["training_seed"] == training_seed:
            return entry
    return None


def selection_problems(selection):
    if not isinstance(selection, dict):
        return ["selection artifact is not an object"]
    problems = [f"selection artifact missing {field}"
                for field in SELECTION_REQUIRED_FIELDS
                if field not in selection]
    # summary_experiment_id/attempt_id are recorded when the
    # selected checkpoint was inherited by an extended run.
    extra = sorted(set(selection)
                   - set(SELECTION_REQUIRED_FIELDS)
                   - {"summary_experiment_id",
                      "summary_attempt_id"})
    if extra:
        problems.append(
            f"selection artifact has unknown fields {extra}")
    if problems:
        return problems
    if selection["schema"] != SELECTION_SCHEMA:
        problems.append(
            f"selection schema {selection['schema']!r} is not "
            f"{SELECTION_SCHEMA!r}")
    if selection["checkpoint_role"] != "best":
        problems.append("selection checkpoint_role is not 'best'")
    if selection["input_mode"] != "official":
        problems.append(
            f"selection input_mode {selection['input_mode']!r} "
            "is not 'official'")
    if selection["arch"] not in CANDIDATE_ARCHS:
        problems.append("selection arch is not registered")
    if not is_genuine_int(selection["training_seed"]):
        problems.append("selection training_seed is not a "
                        "genuine integer")
    if not is_genuine_int(selection["selected_step"]) \
            or selection["selected_step"] < 0:
        problems.append("selection selected_step is malformed")
    for field in ("training_manifest_sha256", "config_hash",
                  "campaign_hash", "selected_checkpoint_sha256"):
        if not is_hex64(selection[field]):
            problems.append(f"selection {field} is not a SHA-256")
    for field in ("experiment_id", "attempt_id", "lineage_id"):
        if not isinstance(selection[field], str) \
                or not selection[field]:
            problems.append(f"selection {field} is missing")
    fingerprint = selection["data_fingerprint"]
    if not isinstance(fingerprint, dict) or any(
            not is_hex64(fingerprint.get(k))
            for k in ("train", "val", "normalizer")):
        problems.append(
            "selection data_fingerprint must bind train, val, "
            "and normalizer SHA-256 values")
    return problems


def load_selection(path):
    with open(path) as fh:
        selection = strict_json_mod.loads_strict(fh.read())
    problems = selection_problems(selection)
    if problems:
        raise ValueError("selection artifact rejected: "
                         + "; ".join(problems))
    return selection


def ledger_entry_problems(entry):
    if not isinstance(entry, dict):
        return ["evidence ledger entry is not an object"]
    required = ("schema", "campaign_hash", "report_digest",
                "export_receipt_digest",
                "experiment_id", "attempt_id", "lineage_id",
                "training_seed", "arch", "checkpoint_sha256",
                "selected_step", "selection_digest", "config_hash",
                "sampling_seed")
    problems = [f"evidence ledger entry missing {field}"
                for field in required if field not in entry]
    extra = sorted(set(entry) - set(required))
    if extra:
        problems.append(
            f"evidence ledger entry has unknown fields {extra}")
    if problems:
        return problems
    if entry["schema"] != LEDGER_SCHEMA:
        problems.append("evidence ledger schema mismatch")
    for field in ("campaign_hash", "report_digest",
                  "export_receipt_digest",
                  "checkpoint_sha256", "selection_digest",
                  "config_hash"):
        if not is_hex64(entry[field]):
            problems.append(f"evidence ledger {field} is not a "
                            "SHA-256")
    if not is_genuine_int(entry["training_seed"]) \
            or not is_genuine_int(entry["sampling_seed"]) \
            or not is_genuine_int(entry["selected_step"]):
        problems.append("evidence ledger seeds/step must be "
                        "genuine integers")
    return problems


def load_ledger(path):
    entries = []
    if not os.path.exists(path):
        return entries
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(strict_json_mod.loads_strict(line))
    return entries


def append_ledger(path, entry):
    """Append one scorer-produced report to the evidence ledger.

    Idempotent for the identical entry (rescoring the same
    export reproduces the same report digest). A second,
    different report for the same experiment or checkpoint is
    refused: detached score edits cannot acquire a second
    ledger identity.
    """
    problems = ledger_entry_problems(entry)
    if problems:
        raise ValueError("evidence ledger entry rejected: "
                         + "; ".join(problems))
    existing = load_ledger(path)
    for old in existing:
        if old == entry:
            return entry
        if old.get("report_digest") == entry["report_digest"]:
            raise ValueError(
                "evidence ledger already records this report "
                "digest under different run identity")
        if old.get("experiment_id") == entry["experiment_id"] \
                or old.get("checkpoint_sha256") \
                == entry["checkpoint_sha256"]:
            raise ValueError(
                "evidence ledger already records a different "
                "report for this experiment/checkpoint; refusing "
                "a second official identity for the same run")
    with open(path, "a") as fh:
        fh.write(strict_json_mod.dumps_strict(entry) + "\n")
    return entry


def sidecar_digest(sidecar):
    """Canonical digest of the complete export sidecar."""
    return data_mod.canonical_json_sha256(sidecar)


def make_export_receipt(sidecar):
    """Export receipt binding arrays and generation settings.

    Built from the sidecar at export time and appended to the
    run registry, retained separately from the export bundle.
    The scorer rebuilds the expected receipt from the sidecar
    it is asked to score and requires an exact match with the
    registry record: substituting generated arrays and updating
    their sidecar digests, or editing generation settings such
    as gen_steps, changes the expected receipt and fails.
    """
    return {
        "schema": EXPORT_RECEIPT_SCHEMA,
        "event": "export_receipt",
        "campaign_hash": sidecar.get("campaign_hash"),
        "selection_digest": sidecar.get("selection_digest"),
        "experiment_id": sidecar.get("experiment_id"),
        "attempt_id": sidecar.get("attempt_id"),
        "lineage_id": sidecar.get("lineage_id"),
        "training_seed": sidecar.get("training_seed"),
        "arch": sidecar.get("arch"),
        "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
        "checkpoint_step": sidecar.get("checkpoint_step"),
        "sampling_seed": sidecar.get("sampling_seed"),
        "generation_config": {
            "gen_steps": sidecar.get("gen_steps"),
            "condition_source": sidecar.get("condition_source"),
            "symbols": sidecar.get("symbols"),
            "number_of_windows": sidecar.get("number_of_windows"),
            "generator_config_hash":
                sidecar.get("generator_config_hash"),
            "config_hash": sidecar.get("config_hash"),
        },
        "array_digests": sidecar.get("array_digests"),
        "sidecar_digest": sidecar_digest(sidecar),
    }


def export_receipt_digest(receipt):
    """Digest of receipt evidence content, registry time aside."""
    return data_mod.canonical_json_sha256({
        k: v for k, v in receipt.items() if k != "time"})


def export_receipt_key(receipt):
    """Identity a receipt is retained under.

    One selected checkpoint may legitimately export under
    different sampling seeds or conditioning sources for
    exploratory work; each such export retains its own
    receipt. Official scoring looks up exactly the campaign
    sampling seed and validation conditioning, so a receipt
    for another seed, campaign, or checkpoint cannot be
    replayed into the official path.
    """
    generation = receipt.get("generation_config") or {}
    return (receipt.get("experiment_id"),
            receipt.get("checkpoint_sha256"),
            receipt.get("campaign_hash"),
            receipt.get("sampling_seed"),
            generation.get("condition_source"))


def export_receipt_problems(receipt):
    if not isinstance(receipt, dict):
        return ["export receipt is not an object"]
    problems = [f"export receipt missing {field}"
                for field in EXPORT_RECEIPT_REQUIRED_FIELDS
                if field not in receipt]
    extra = sorted(set(receipt)
                   - set(EXPORT_RECEIPT_REQUIRED_FIELDS) - {"time"})
    if extra:
        problems.append(f"export receipt has unknown fields {extra}")
    if problems:
        return problems
    if receipt["schema"] != EXPORT_RECEIPT_SCHEMA \
            or receipt["event"] != "export_receipt":
        problems.append("export receipt schema/event mismatch")
    if receipt["campaign_hash"] is not None \
            and not is_hex64(receipt["campaign_hash"]):
        problems.append("export receipt campaign_hash is not a "
                        "SHA-256")
    for field in ("selection_digest", "checkpoint_sha256",
                  "sidecar_digest"):
        if not is_hex64(receipt[field]):
            problems.append(f"export receipt {field} is not a "
                            "SHA-256")
    for field in ("experiment_id", "attempt_id", "lineage_id"):
        if not isinstance(receipt[field], str) \
                or not receipt[field]:
            problems.append(f"export receipt {field} is missing")
    if receipt["arch"] not in CANDIDATE_ARCHS:
        problems.append("export receipt arch is not registered")
    if not is_genuine_int(receipt["training_seed"]) \
            or not is_genuine_int(receipt["sampling_seed"]) \
            or not is_genuine_int(receipt["checkpoint_step"]) \
            or receipt["checkpoint_step"] < 0:
        problems.append("export receipt seeds/step must be "
                        "genuine integers")
    generation = receipt["generation_config"]
    if not isinstance(generation, dict) \
            or set(generation) != set(GENERATION_CONFIG_FIELDS):
        problems.append(
            "export receipt generation_config must carry exactly "
            f"{list(GENERATION_CONFIG_FIELDS)}")
        generation = {}
    if not is_genuine_int(generation.get("gen_steps")) \
            or generation.get("gen_steps", 0) <= 0:
        problems.append("export receipt gen_steps is malformed")
    if generation.get("symbols") != list(REQUIRED_SYMBOLS):
        problems.append("export receipt symbols are not the "
                        "registered set")
    counts = generation.get("number_of_windows")
    if not isinstance(counts, dict) \
            or set(counts) != set(REQUIRED_SYMBOLS) or any(
                not is_genuine_int(v) or v <= 0
                for v in counts.values()):
        problems.append("export receipt number_of_windows is "
                        "malformed")
    for field in ("generator_config_hash", "config_hash"):
        if not is_hex64(generation.get(field)):
            problems.append(f"export receipt {field} is not a "
                            "SHA-256")
    digests = receipt["array_digests"]
    if not isinstance(digests, dict) \
            or set(digests) != set(REQUIRED_SYMBOLS) or any(
                not is_hex64(v) for v in digests.values()):
        problems.append("export receipt array_digests must bind "
                        "exactly the registered symbols")
    return problems


def load_export_receipts(registry_path):
    """Export receipts retained in a run registry JSONL file."""
    receipts = []
    with open(registry_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = strict_json_mod.loads_strict(line)
            if isinstance(record, dict) \
                    and record.get("event") == "export_receipt":
                receipts.append({k: v for k, v in record.items()
                                 if k != "time"})
    return receipts


def verify_export_receipt(registry_path, sidecar):
    """(receipt, problems): registry receipt versus this export.

    The expected receipt is rebuilt from the sidecar being
    scored. Exactly one distinct retained receipt may exist
    under the export identity, and it must match the expected
    receipt field for field. Missing, conflicting, replayed
    from another campaign/seed/checkpoint, or array-substituted
    exports are all rejected.
    """
    expected = make_export_receipt(sidecar)
    try:
        receipts = load_export_receipts(registry_path)
    except (OSError, ValueError) as exc:
        return None, [f"export registry {registry_path} cannot "
                      f"be read: {exc}"]
    key = export_receipt_key(expected)
    matching = [r for r in receipts
                if export_receipt_key(r) == key]
    if not matching:
        return None, [
            "no export receipt in the run registry for this "
            "experiment, checkpoint, campaign, sampling seed, "
            "and conditioning source; generated arrays without "
            "an independently retained export record cannot be "
            "scored officially"]
    problems = []
    for receipt in matching:
        problems += export_receipt_problems(receipt)
    distinct = {export_receipt_digest(r) for r in matching}
    if len(distinct) > 1:
        problems.append(
            "run registry contains conflicting export receipts "
            "for this export identity; the first retained "
            "receipt is authoritative and a second, different "
            "export cannot acquire official status")
    receipt = matching[0]
    if receipt != expected:
        differing = sorted(
            field for field in EXPORT_RECEIPT_REQUIRED_FIELDS
            if receipt.get(field) != expected.get(field))
        problems.append(
            "export receipt does not match the export being "
            f"scored (differing fields {differing}); generated "
            "arrays or generation settings were substituted "
            "after export, or the sidecar was edited")
    return receipt, problems


def file_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()
