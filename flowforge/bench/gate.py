"""Machine-enforced bake-off gate for the depth benchmark.

One authoritative admission path: the approved campaign
manifest (bench/campaign.py) is the single source for the seed
panel, sampling seed, allowed configurations, baseline identity,
and data fingerprints. evaluate_gate takes no panel, sampling
seed, or identity arguments that could disagree with it.

Every candidate report must carry the complete scorer schema,
match its independent selection artifact and evidence-ledger
entry (export receipt digest included), use a distinct
registered experiment, and match the campaign configuration
for its architecture and training seed, generation steps
included. Campaign admission itself requires the frozen
protocol to equal the live decision rule, so an edited
threshold is rejected before any numerical evaluation.
The baseline must be the exact approved report, training
identity included. The purely numerical comparison lives in
evaluate_gate_numerical; its output is labeled numerical-only
and cannot issue an official scale decision.
"""

from __future__ import annotations

import math

from . import campaign as campaign_mod
from . import data as data_mod
from . import metrics as metrics_mod

def _identity_scalars():
    # Built per call from the authoritative modules: a copy
    # captured at import time could drift from the frozen
    # protocol without changing its hash.
    return {
        "manifest_sha256": None,
        "split": campaign_mod.EXPECTED_SPLIT,
        "metric_revision": metrics_mod.METRIC_REVISION,
        "extraction_revision": data_mod.EXTRACTION_REVISION,
    }


def _is_diagnostic(method):
    name = str(method).lower()
    return "oracle" in name or name.endswith("_diagnostic") \
        or name == "oracle_first_target_state_persistence"


def _identity_problems(identity, label):
    """Completeness and registered-value problems for one identity."""
    if not isinstance(identity, dict) or not identity:
        return [f"{label} identity is missing or empty; the official "
                "gate requires a complete comparison identity"]
    problems = []
    allowed = set(_identity_scalars()) | {"symbols", "scoring_mode",
                                        "windows_per_symbol"} \
        | set(campaign_mod.IDENTITY_HASH_MAPS)
    extra = sorted(set(identity) - allowed)
    if extra:
        problems.append(f"{label} identity has unknown fields "
                        f"{extra}")
    for key, expected in _identity_scalars().items():
        value = identity.get(key)
        if not isinstance(value, str) or not value:
            problems.append(f"{label} identity {key} is missing or "
                            "empty")
        elif expected is not None and value != expected:
            problems.append(
                f"{label} identity {key} is {value!r}, registered "
                f"value is {expected!r}")
    symbols = identity.get("symbols")
    if symbols is None:
        problems.append(
            f"{label} identity symbols is missing; the registered "
            f"symbol set {list(campaign_mod.REQUIRED_SYMBOLS)} must be stated "
            "explicitly, never inferred from score rows")
    elif tuple(symbols) != campaign_mod.REQUIRED_SYMBOLS:
        problems.append(
            f"{label} identity symbols {symbols!r} are not the "
            f"registered {list(campaign_mod.REQUIRED_SYMBOLS)}")
    for key in campaign_mod.IDENTITY_HASH_MAPS:
        hashes = identity.get(key)
        if not isinstance(hashes, dict) or not hashes:
            problems.append(f"{label} identity {key} is missing or "
                            "empty")
            continue
        if set(hashes) != set(campaign_mod.REQUIRED_SYMBOLS):
            problems.append(
                f"{label} identity {key} covers "
                f"{sorted(hashes)}, registered symbols are "
                f"{list(campaign_mod.REQUIRED_SYMBOLS)}")
        for symbol, digest in hashes.items():
            if not campaign_mod.is_hex64(digest):
                problems.append(
                    f"{label} identity {key}[{symbol}] is not a "
                    "SHA-256")
    return problems


def validate_comparison_identity(candidate_identity, baseline_identity):
    """Reject comparisons across different data or protocol identity.

    Both identities must be complete and carry the registered
    split and revisions; two empty or partial identities never
    validate. Returns a list of problem strings; empty means the
    comparison is identity-complete and matched.
    """
    problems = _identity_problems(candidate_identity, "candidate")
    problems += _identity_problems(baseline_identity, "baseline")
    if problems:
        return problems
    for key in _identity_scalars():
        if candidate_identity[key] != baseline_identity[key]:
            problems.append(
                f"{key}: candidate {candidate_identity[key]!r} "
                f"vs baseline {baseline_identity[key]!r}")
    for key in campaign_mod.IDENTITY_HASH_MAPS:
        for symbol in campaign_mod.REQUIRED_SYMBOLS:
            if candidate_identity[key][symbol] \
                    != baseline_identity[key][symbol]:
                problems.append(
                    f"{key}[{symbol}] mismatch: candidate and "
                    "baseline were not scored on the identical "
                    "ordered window population and conditioning")
    return problems


def aggregate_seed_results(seed_results, registered_seeds):
    """Aggregate per-seed score dicts against a registered panel.

    The registered panel is a required argument: there is no
    unregistered aggregation path. Every entry must carry its
    training seed and cover exactly the registered symbols;
    duplicate, missing, or unregistered seeds are rejected
    unconditionally, as are score rows whose metric revision is
    not the registered revision. A single inestimable seed
    (including a missing estimable flag) makes the aggregate
    inestimable rather than being dropped.
    """
    if not seed_results:
        raise ValueError("no seed results to aggregate")
    registered = list(registered_seeds)
    if not registered or any(not isinstance(s, int)
                             or isinstance(s, bool)
                             for s in registered):
        raise ValueError(
            f"registered seed panel {registered!r} must be a "
            "non-empty list of integer training seeds")
    if len(set(registered)) != len(registered):
        raise ValueError(
            f"registered seed panel has duplicates: {registered}")
    entries = []
    for entry in seed_results:
        if not isinstance(entry, dict) or "scores" not in entry \
                or "seed" not in entry:
            raise ValueError(
                "seed results must carry their training seed and "
                "scores; detached score dicts cannot be aggregated")
        entries.append((entry["seed"], entry["scores"]))
    seeds = [seed for seed, _ in entries]
    if any(not campaign_mod.is_genuine_int(seed) for seed in seeds):
        raise ValueError(
            f"seed results carry non-integer training seeds "
            f"{seeds!r}; boolean or float seeds never match a "
            "registered panel")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seed results: {seeds}")
    if set(seeds) != set(registered):
        raise ValueError(
            f"seed panel {sorted(seeds)} does not match the "
            f"registered panel {sorted(registered)}; missing "
            f"{sorted(set(registered) - set(seeds))}, "
            f"unregistered {sorted(set(seeds) - set(registered))}")
    seed_scores = [scores for _, scores in entries]
    for scores in seed_scores:
        if sorted(scores) != sorted(campaign_mod.REQUIRED_SYMBOLS):
            raise ValueError(
                f"seed results cover {sorted(scores)}, registered "
                f"symbols are {list(campaign_mod.REQUIRED_SYMBOLS)}")
    revisions = {s[symbol].get("metric_revision")
                 for s in seed_scores for symbol in campaign_mod.REQUIRED_SYMBOLS}
    if revisions != {metrics_mod.METRIC_REVISION}:
        raise ValueError(
            "seed results must all carry metric revision "
            f"{metrics_mod.METRIC_REVISION!r}; got "
            f"{sorted(map(str, revisions))}")
    out = {}
    for symbol in campaign_mod.REQUIRED_SYMBOLS:
        rows = [s[symbol] for s in seed_scores]
        agg = {"n_seeds": len(rows),
               "seeds": list(seeds),
               "metric_revision": metrics_mod.METRIC_REVISION,
               "estimable": all(r.get("estimable") is True
                                for r in rows)}
        for key in metrics_mod.SCORE_COMPONENTS:
            values = [float(r[key]) for r in rows]
            if all(math.isfinite(v) for v in values):
                mean = sum(values) / len(values)
                var = sum((v - mean) ** 2 for v in values) / len(values)
                agg[key] = mean
                agg[f"{key}_std"] = math.sqrt(var)
            else:
                agg[key] = float("nan")
                agg[f"{key}_std"] = float("nan")
                agg["estimable"] = False
        out[symbol] = agg
    return out


def _criterion(name, value, comparator, threshold, passed, detail=""):
    return {"criterion": name, "value": value,
            "comparator": comparator, "threshold": threshold,
            "passed": bool(passed), "detail": detail}


def _finite_components(score):
    return all(isinstance(score.get(k), (int, float))
               and not isinstance(score.get(k), bool)
               and math.isfinite(float(score[k]))
               for k in metrics_mod.SCORE_COMPONENTS)


def evaluate_gate_numerical(candidate_scores, baseline_scores,
                            candidate_method="candidate"):
    """Numerical gate arithmetic only; no identity, no official use.

    Estimable flags are required explicitly: a missing flag is not
    True. Retrieval and chunk-copy must themselves be estimable;
    causal persistence is the registered auxiliary exception and
    may be inestimable for definitional missing support while
    keeping a finite numeric composite.
    """
    if _is_diagnostic(candidate_method):
        raise ValueError(
            f"diagnostic method {candidate_method!r} cannot enter "
            "the gate")
    for method in baseline_scores:
        if _is_diagnostic(method):
            raise ValueError(
                f"diagnostic comparator {method!r} cannot enter "
                "the gate")
    missing = [m for m in campaign_mod.REQUIRED_BASELINES if m not in baseline_scores]
    if missing:
        raise ValueError(f"gate baselines missing: {missing}")
    symbols = sorted(candidate_scores)
    if not symbols:
        raise ValueError("candidate scores are empty")
    for method in campaign_mod.REQUIRED_BASELINES:
        if sorted(baseline_scores[method]) != symbols:
            raise ValueError(
                f"baseline {method} symbols "
                f"{sorted(baseline_scores[method])} do not match "
                f"candidate symbols {symbols}")
    criteria = []

    def check(scope, cand, base):
        retrieval = base[campaign_mod.PRIMARY_RETRIEVAL]
        estimable = cand.get("estimable") is True \
            and _finite_components(cand)
        criteria.append(_criterion(
            f"{scope}:estimable", estimable, "finite components",
            True, estimable,
            "; ".join(cand.get("inestimable_reasons", []))))
        for method in campaign_mod.ESTIMABLE_BASELINES:
            base_ok = base[method].get("estimable") is True \
                and _finite_components(base[method])
            criteria.append(_criterion(
                f"{scope}:{method}_estimable", base_ok,
                "registered comparator estimable", True, base_ok,
                "; ".join(base[method].get("inestimable_reasons", []))))
        persistence = base[campaign_mod.AUXILIARY_BASELINE]
        persistence_ok = isinstance(persistence.get("estimable"), bool) \
            and _finite_components(persistence)
        criteria.append(_criterion(
            f"{scope}:{campaign_mod.AUXILIARY_BASELINE}_numeric", persistence_ok,
            "auxiliary control with finite composite; estimable "
            "flag required but may be False by definition",
            True, persistence_ok))
        usable = estimable and persistence_ok and all(
            base[m].get("estimable") is True
            and _finite_components(base[m])
            for m in campaign_mod.ESTIMABLE_BASELINES)
        for method in campaign_mod.BEAT_BASELINES:
            criteria.append(_criterion(
                f"{scope}:beat_{method}", cand.get("composite"),
                method, base[method].get("composite"),
                usable and cand["composite"]
                < base[method]["composite"]))
        for component in campaign_mod.NONINFERIOR_COMPONENTS:
            criteria.append(_criterion(
                f"{scope}:{component}_noninferior_to_retrieval",
                cand.get(component), campaign_mod.PRIMARY_RETRIEVAL,
                retrieval.get(component),
                usable and cand[component] <= retrieval[component]))
        threshold = (1.0 - campaign_mod.RELATIVE_IMPROVEMENT) \
            * retrieval["composite"] \
            if _finite_components(retrieval) else float("nan")
        criteria.append(_criterion(
            f"{scope}:composite_5pct_better_than_retrieval",
            cand.get("composite"), campaign_mod.PRIMARY_RETRIEVAL, threshold,
            usable and cand["composite"] <= threshold,
            "5 percent relative improvement is a registered "
            "resource decision rule"))

    for symbol in symbols:
        check(symbol, candidate_scores[symbol],
              {m: baseline_scores[m][symbol]
               for m in campaign_mod.REQUIRED_BASELINES})

    def pooled(scores_by_symbol):
        keys = metrics_mod.SCORE_COMPONENTS
        out = {}
        for k in keys:
            values = [scores_by_symbol[s].get(k) for s in symbols]
            out[k] = (sum(float(v) for v in values) / len(values)
                      if all(isinstance(v, (int, float))
                             and math.isfinite(float(v))
                             for v in values) else float("nan"))
        out["estimable"] = all(
            scores_by_symbol[s].get("estimable") is True
            for s in symbols)
        out["inestimable_reasons"] = [
            reason for s in symbols
            for reason in scores_by_symbol[s].get(
                "inestimable_reasons", [])]
        return out

    check("pooled", pooled(candidate_scores),
          {m: pooled(baseline_scores[m]) for m in campaign_mod.REQUIRED_BASELINES})
    passed = all(c["passed"] for c in criteria)
    return {
        "gate": "flowforge-depth-bakeoff-numerical-only",
        "official": False,
        "candidate_method": candidate_method,
        "primary_retrieval": campaign_mod.PRIMARY_RETRIEVAL,
        "relative_improvement_rule":
            campaign_mod.RELATIVE_IMPROVEMENT,
        "symbols": symbols,
        "numerical_passed": passed,
        "decision": "numerical_only_not_official_approval",
        "criteria": criteria,
    }


def _score_row_problems(row, label):
    problems = []
    if not isinstance(row, dict) or not row:
        return [f"{label} is missing or empty"]
    if row.get("metric_revision") != metrics_mod.METRIC_REVISION:
        problems.append(
            f"{label} metric_revision is "
            f"{row.get('metric_revision')!r}, registered value is "
            f"{metrics_mod.METRIC_REVISION!r}; score rows cannot "
            "carry a stale revision under a current identity")
    for key in metrics_mod.SCORE_COMPONENTS:
        value = row.get(key)
        if not isinstance(value, (int, float)) \
                or isinstance(value, bool) \
                or not math.isfinite(float(value)):
            problems.append(f"{label} {key} is missing or "
                            "nonfinite")
    if not isinstance(row.get("estimable"), bool):
        problems.append(f"{label} estimable flag is missing")
    if not campaign_mod.is_genuine_int(row.get("n_real_windows")) \
            or row["n_real_windows"] <= 0:
        problems.append(f"{label} n_real_windows is missing or "
                        "malformed")
    return problems


def _train_identity_problems(report, label):
    identity = report.get("train_identity")
    if not isinstance(identity, dict) or not identity:
        return [f"{label} train_identity is missing; the "
                "approved baseline and candidate reports bind "
                "the training population they were produced "
                "against"]
    problems = []
    if identity.get("split") != campaign_mod.TRAIN_SPLIT:
        problems.append(f"{label} train_identity split is "
                        f"{identity.get('split')!r}, expected "
                        "'train'")
    if identity.get("symbols") != list(campaign_mod.REQUIRED_SYMBOLS):
        problems.append(f"{label} train_identity symbols are "
                        "not the registered set")
    if not campaign_mod.is_hex64(identity.get("manifest_sha256")):
        problems.append(f"{label} train_identity "
                        "manifest_sha256 is not a SHA-256")
    if identity.get("extraction_revision") \
            != data_mod.EXTRACTION_REVISION:
        problems.append(f"{label} train_identity "
                        "extraction_revision is not registered")
    for key in campaign_mod.IDENTITY_HASH_MAPS:
        hashes = identity.get(key)
        if not isinstance(hashes, dict) \
                or set(hashes) != set(campaign_mod.REQUIRED_SYMBOLS) or any(
                    not campaign_mod.is_hex64(v) for v in hashes.values()):
            problems.append(f"{label} train_identity {key} is "
                            "incomplete")
    counts = identity.get("windows_per_symbol")
    if not isinstance(counts, dict) \
            or set(counts) != set(campaign_mod.REQUIRED_SYMBOLS) or any(
                not campaign_mod.is_genuine_int(v) or v <= 0
                for v in counts.values()):
        problems.append(f"{label} train_identity "
                        "windows_per_symbol is incomplete")
    return problems


def _report_problems(report, label, expected_mode):
    """Complete scorer-schema problems in one report.

    The gate validates the same required fields the official
    scorer produces, so a minimal hand-assembled report that
    omits generated-array digests, checkpoint step, or training
    identity cannot obtain approval the scorer would refuse.
    """
    if not isinstance(report, dict):
        return [f"{label} report is not an object"]
    problems = []
    allowed = {"benchmark", "scoring_mode", "identity",
               "train_identity", "metric_revision",
               "extraction_revision", "split", "seed", "results",
               "campaign_hash", "synthetic_sidecar",
               "confirmation_authorization", "protocol",
               "history_steps", "regime_features",
               "excluded_windows_no_clean_history",
               "reconciliation", "window_steps", "step_seconds",
               "features", "manifest_rule", "conditioning",
               "export_receipt_digest", "runtime_seconds"}
    extra = sorted(set(report) - allowed)
    if extra:
        problems.append(f"{label} report has unknown fields "
                        f"{extra}; the scorer schema is exact")
    for field in ("benchmark", "scoring_mode", "identity",
                  "train_identity", "metric_revision",
                  "extraction_revision", "split", "seed",
                  "results"):
        if field not in report:
            problems.append(f"{label} report missing required "
                            f"field {field}")
    if report.get("scoring_mode") != expected_mode:
        problems.append(
            f"{label} scoring_mode is {report.get('scoring_mode')!r}; "
            f"the official gate requires {expected_mode!r} reports")
    if report.get("split") != campaign_mod.EXPECTED_SPLIT:
        problems.append(
            f"{label} split is {report.get('split')!r}, registered "
            f"validation split is {campaign_mod.EXPECTED_SPLIT!r}")
    for key, expected in (
            ("metric_revision", metrics_mod.METRIC_REVISION),
            ("extraction_revision", data_mod.EXTRACTION_REVISION)):
        if report.get(key) != expected:
            problems.append(
                f"{label} report {key} is {report.get(key)!r}, "
                f"registered value is {expected!r}")
    if not campaign_mod.is_genuine_int(report.get("seed")):
        problems.append(
            f"{label} report seed {report.get('seed')!r} is not "
            "a genuine integer sampling seed")
    if expected_mode == "official" and not campaign_mod.is_hex64(
            report.get("export_receipt_digest")):
        problems.append(
            f"{label} report export_receipt_digest is missing "
            "or malformed; official evidence must bind the "
            "export receipt the scorer verified in the run "
            "registry")
    if expected_mode != "official" \
            and report.get("export_receipt_digest") is not None:
        problems.append(
            f"{label} report carries an export_receipt_digest "
            "but is not an official candidate report")
    identity = report.get("identity")
    if not isinstance(identity, dict):
        problems.append(f"{label} report identity is missing")
        identity = {}
    if identity.get("scoring_mode") != expected_mode:
        problems.append(
            f"{label} identity scoring_mode is "
            f"{identity.get('scoring_mode')!r}, expected "
            f"{expected_mode!r}")
    counts = identity.get("windows_per_symbol")
    if not isinstance(counts, dict) \
            or set(counts) != set(campaign_mod.REQUIRED_SYMBOLS) or any(
                not campaign_mod.is_genuine_int(v) or v <= 0
                for v in counts.values()):
        problems.append(f"{label} identity windows_per_symbol "
                        "is incomplete")
    problems += _train_identity_problems(report, label)
    results = report.get("results")
    if not isinstance(results, dict) \
            or sorted(results) != sorted(campaign_mod.REQUIRED_SYMBOLS):
        problems.append(
            f"{label} results cover "
            f"{sorted(results) if isinstance(results, dict) else results!r}, "
            f"registered symbols are {list(campaign_mod.REQUIRED_SYMBOLS)}")
        results = {}
    methods = ("synthetic",) if expected_mode == "official" \
        else campaign_mod.REQUIRED_BASELINES
    for symbol in campaign_mod.REQUIRED_SYMBOLS:
        rows = results.get(symbol)
        if not isinstance(rows, dict):
            problems.append(f"{label} results[{symbol}] is missing")
            continue
        if set(rows) != set(methods) and expected_mode == "official":
            problems.append(
                f"{label} results[{symbol}] methods "
                f"{sorted(rows)} are not exactly {list(methods)}")
        if expected_mode != "official" and not set(
                campaign_mod.REQUIRED_BASELINES) <= set(rows):
            problems.append(
                f"{label} results[{symbol}] is missing required "
                "baseline methods")
        for method in methods:
            problems += _score_row_problems(
                rows.get(method),
                f"{label} results[{symbol}][{method}]")
            row = rows.get(method) or {}
            expected_n = counts.get(symbol) \
                if isinstance(counts, dict) else None
            if expected_n is not None \
                    and row.get("n_real_windows") != expected_n:
                problems.append(
                    f"{label} results[{symbol}][{method}] "
                    "n_real_windows does not match the identity "
                    "population")
            if expected_mode == "official" \
                    and row.get("n_gen_windows") != expected_n:
                problems.append(
                    f"{label} results[{symbol}][{method}] "
                    "n_gen_windows does not match the identity "
                    "population")
    return problems


def _candidate_sidecar_problems(report):
    """Complete sidecar schema and ancestry problems.

    Same required-field list the scorer enforces
    (campaign.SIDECAR_REQUIRED_FIELDS), with type rules: genuine
    integer seeds and step, SHA-256 digests, per-symbol array
    digests and window counts.
    """
    sidecar = report.get("synthetic_sidecar")
    if not isinstance(sidecar, dict):
        return ["candidate report synthetic_sidecar is missing; "
                "official evidence must carry its export sidecar"]
    problems = [f"sidecar missing required field {field}"
                for field in campaign_mod.SIDECAR_REQUIRED_FIELDS
                if field not in sidecar]
    extra = sorted(set(sidecar) - set(campaign_mod.SIDECAR_REQUIRED_FIELDS))
    if extra:
        problems.append(f"sidecar has unknown fields {extra}; "
                        "the scorer schema is exact")
    if problems:
        return problems
    if sidecar["schema"] != campaign_mod.GENERATED_SIDECAR_SCHEMA:
        problems.append(
            f"sidecar schema {sidecar['schema']!r} is not "
            f"{campaign_mod.GENERATED_SIDECAR_SCHEMA!r}")
    if sidecar["input_mode"] != "official":
        problems.append(
            f"sidecar input_mode is {sidecar['input_mode']!r}; "
            "exploratory or fixture ancestry cannot enter the "
            "official gate")
    if sidecar["export_input_mode"] != "official":
        problems.append(
            f"sidecar export_input_mode is "
            f"{sidecar['export_input_mode']!r}; official exports "
            "are produced against manifest-backed data")
    if sidecar["checkpoint_role"] != "best":
        problems.append(
            f"sidecar checkpoint_role is "
            f"{sidecar['checkpoint_role']!r}; only the registered "
            "selected best checkpoint may enter an official "
            "comparison, never last.pt")
    if sidecar["fixture"] is not False:
        problems.append("fixture exports cannot enter the gate")
    if sidecar["tiled_conditioning"] is not False:
        problems.append("tiled conditioning cannot enter the gate")
    if sidecar["condition_source"] != campaign_mod.EXPECTED_SPLIT:
        problems.append("sidecar condition_source is not the "
                        "validation split")
    if sidecar["metric_revision"] != metrics_mod.METRIC_REVISION \
            or sidecar["extraction_revision"] \
            != data_mod.EXTRACTION_REVISION:
        problems.append("sidecar revisions are not registered")
    identity = report.get("identity") or {}
    if sidecar["training_manifest_sha256"] \
            != identity.get("manifest_sha256"):
        problems.append(
            "sidecar training_manifest_sha256 does not match the "
            "scored manifest")
    if sidecar["manifest_sha256"] != identity.get("manifest_sha256"):
        problems.append("sidecar manifest_sha256 mismatch")
    for field in ("ordered_window_ids_hash", "conditioning_hash"):
        if sidecar[field] != identity.get(field):
            problems.append(
                f"sidecar {field} does not match the report "
                "identity; scores and identity are detached")
    if sidecar["symbols"] != list(campaign_mod.REQUIRED_SYMBOLS):
        problems.append(
            f"sidecar symbols {sidecar['symbols']!r} are not "
            f"the registered {list(campaign_mod.REQUIRED_SYMBOLS)}")
    if not campaign_mod.is_genuine_int(sidecar["training_seed"]):
        problems.append("sidecar training_seed is not a genuine "
                        "integer")
    if not campaign_mod.is_genuine_int(sidecar["sampling_seed"]):
        problems.append(
            f"sidecar sampling_seed {sidecar['sampling_seed']!r} "
            "is not a genuine integer; missing or boolean seeds "
            "never compare equal to a registered seed")
    elif sidecar["sampling_seed"] != report.get("seed"):
        problems.append("sidecar sampling_seed does not match "
                        "the report seed")
    if sidecar["arch"] not in campaign_mod.CANDIDATE_ARCHS:
        problems.append(
            f"sidecar arch {sidecar['arch']!r} is not a "
            "registered architecture")
    if not campaign_mod.is_genuine_int(sidecar["checkpoint_step"]) \
            or sidecar["checkpoint_step"] < 0:
        problems.append("sidecar checkpoint_step is missing or "
                        "malformed")
    if not campaign_mod.is_genuine_int(sidecar["gen_steps"]) \
            or sidecar["gen_steps"] <= 0:
        problems.append("sidecar gen_steps is malformed")
    for field in ("checkpoint_sha256", "generator_config_hash",
                  "config_hash", "campaign_hash",
                  "selection_digest", "training_manifest_sha256",
                  "manifest_sha256"):
        if not campaign_mod.is_hex64(sidecar[field]):
            problems.append(f"sidecar {field} is not a SHA-256")
    for field in ("experiment_id", "attempt_id", "lineage_id"):
        if not isinstance(sidecar[field], str) \
                or not sidecar[field]:
            problems.append(f"sidecar {field} is missing or empty")
    for field in ("array_digests", "number_of_windows"):
        value = sidecar[field]
        if not isinstance(value, dict) \
                or set(value) != set(campaign_mod.REQUIRED_SYMBOLS):
            problems.append(f"sidecar {field} must cover exactly "
                            "the registered symbols")
    digests = sidecar["array_digests"]
    if isinstance(digests, dict) and any(
            not campaign_mod.is_hex64(digests.get(s)) for s in campaign_mod.REQUIRED_SYMBOLS):
        problems.append("sidecar array_digests are not SHA-256 "
                        "values")
    counts = sidecar["number_of_windows"]
    if isinstance(counts, dict) and any(
            not campaign_mod.is_genuine_int(counts.get(s)) or counts[s] <= 0
            for s in campaign_mod.REQUIRED_SYMBOLS):
        problems.append("sidecar number_of_windows is malformed")
    if isinstance(counts, dict) \
            and counts != identity.get("windows_per_symbol"):
        problems.append(
            "sidecar number_of_windows does not match the "
            "identity population")
    fingerprint = sidecar["data_fingerprint"]
    if not isinstance(fingerprint, dict) or any(
            not campaign_mod.is_hex64(fingerprint.get(k))
            for k in ("train", "val", "normalizer")):
        problems.append("sidecar data_fingerprint must bind "
                        "train, val, and normalizer SHA-256 values")
    if not isinstance(sidecar["projection_report"], dict) \
            or not sidecar["projection_report"]:
        problems.append("sidecar projection_report is missing")
    return problems


def _selection_match_problems(report, selection):
    sidecar = report["synthetic_sidecar"]
    pairs = (
        ("experiment_id", sidecar["experiment_id"]),
        ("attempt_id", sidecar["attempt_id"]),
        ("lineage_id", sidecar["lineage_id"]),
        ("training_seed", sidecar["training_seed"]),
        ("arch", sidecar["arch"]),
        ("input_mode", sidecar["input_mode"]),
        ("training_manifest_sha256",
         sidecar["training_manifest_sha256"]),
        ("data_fingerprint", sidecar["data_fingerprint"]),
        ("config_hash", sidecar["config_hash"]),
        ("campaign_hash", sidecar["campaign_hash"]),
        ("selected_step", sidecar["checkpoint_step"]),
        ("selected_checkpoint_sha256",
         sidecar["checkpoint_sha256"]),
        ("checkpoint_role", sidecar["checkpoint_role"]),
    )
    problems = [f"selection artifact {field} does not match the "
                "export sidecar; a post-export sidecar edit "
                "cannot upgrade checkpoint eligibility"
                for field, value in pairs
                if selection.get(field) != value]
    if sidecar["selection_digest"] != campaign_mod.selection_digest(selection):
        problems.append("sidecar selection_digest does not match "
                        "the selection artifact")
    return problems


def evaluate_gate(candidate_reports, baseline_report, campaign,
                  evidence_ledger, selection_artifacts,
                  candidate_method):
    """Official gate, admitted only through the campaign.

    candidate_reports is one official paired-scoring report per
    registered training seed for candidate_method;
    baseline_report is the approved baselines report; campaign
    is the approved campaign manifest dict; evidence_ledger is
    the scorer-appended ledger entries; selection_artifacts are
    the independent per-run selection records. Panel, sampling
    seed, allowed configurations, baseline identity, and data
    fingerprints are derived from the campaign, never supplied
    by the caller. Repeated experiment, lineage, attempt, or
    checkpoint evidence under different seed labels is rejected.
    """
    if _is_diagnostic(candidate_method):
        raise ValueError(
            f"diagnostic method {candidate_method!r} cannot enter "
            "the gate")
    problems = campaign_mod.campaign_problems(campaign)
    if problems:
        raise ValueError("official gate rejected: "
                         + "; ".join(problems))
    if candidate_method not in campaign["candidate_archs"]:
        raise ValueError(
            f"candidate_method {candidate_method!r} is not a "
            "registered campaign architecture "
            f"{campaign['candidate_archs']}")
    if not isinstance(candidate_reports, (list, tuple)) \
            or not candidate_reports:
        raise ValueError(
            "official gate requires a non-empty list of complete "
            "candidate scoring reports, one per registered "
            "training seed")
    if not isinstance(evidence_ledger, (list, tuple)):
        raise ValueError("official gate requires the campaign "
                         "evidence ledger entries")
    if not isinstance(selection_artifacts, (list, tuple)):
        raise ValueError("official gate requires the independent "
                         "selection artifacts")
    approved_hash = campaign_mod.campaign_hash(campaign)
    panel = list(campaign["registered_seeds"])
    sampling_seed = campaign["sampling_seed"]

    problems = _report_problems(baseline_report, "baseline",
                                "baselines")
    problems += _identity_problems(
        (baseline_report or {}).get("identity"), "baseline")
    if isinstance(baseline_report, dict):
        if campaign_mod.report_digest(baseline_report) \
                != campaign["baseline_report_digest"]:
            problems.append(
                "baseline report is not the exact approved "
                "baseline in the campaign manifest")
        base_identity = baseline_report.get("identity") or {}
        base_train = baseline_report.get("train_identity") or {}
        try:
            if campaign_mod.array_fingerprint(base_identity) \
                    != campaign["val_array_fingerprint"]:
                problems.append(
                    "baseline validation fingerprint does not "
                    "match the approved campaign")
            if campaign_mod.array_fingerprint(base_train) \
                    != campaign["train_array_fingerprint"]:
                problems.append(
                    "baseline training fingerprint does not "
                    "match the approved campaign")
        except (KeyError, TypeError):
            problems.append("baseline identity cannot be "
                            "fingerprinted against the campaign")

    ledger_by_digest = {}
    for entry in evidence_ledger:
        problems += campaign_mod.ledger_entry_problems(entry)
        if isinstance(entry, dict) \
                and entry.get("report_digest") in ledger_by_digest:
            problems.append("evidence ledger contains duplicate "
                            "report digests")
        if isinstance(entry, dict):
            ledger_by_digest[entry.get("report_digest")] = entry
    selections_by_experiment = {}
    for selection in selection_artifacts:
        problems += campaign_mod.selection_problems(selection)
        if isinstance(selection, dict):
            key = selection.get("experiment_id")
            if key in selections_by_experiment:
                problems.append("duplicate selection artifacts "
                                "for one experiment")
            selections_by_experiment[key] = selection

    seed_entries = []
    identities = []
    seen = {"experiment_id": {}, "lineage_id": {},
            "attempt_id": {}, "checkpoint_sha256": {}}
    for report in candidate_reports:
        problems += _report_problems(report, "candidate",
                                     "official")
        problems += _candidate_sidecar_problems(report)
        if not isinstance(report, dict):
            continue
        sidecar = report.get("synthetic_sidecar") or {}
        identity = report.get("identity")
        identities.append(identity)
        problems += _identity_problems(identity, "candidate")
        if report.get("campaign_hash") != approved_hash:
            problems.append(
                "candidate report campaign_hash does not match "
                "the approved campaign manifest")
        if sidecar.get("campaign_hash") != approved_hash:
            problems.append(
                "candidate sidecar campaign_hash does not match "
                "the approved campaign manifest")
        if sidecar.get("sampling_seed") != sampling_seed \
                or not campaign_mod.is_genuine_int(sidecar.get("sampling_seed")):
            problems.append(
                f"candidate sampling_seed "
                f"{sidecar.get('sampling_seed')!r} is not the "
                f"campaign sampling seed {sampling_seed!r}")
        if sidecar.get("arch") != candidate_method:
            problems.append(
                f"candidate arch {sidecar.get('arch')!r} does "
                f"not match candidate_method {candidate_method!r}")
        seed = sidecar.get("training_seed")
        registered = campaign_mod.registered_experiment(
            campaign, candidate_method, seed) \
            if campaign_mod.is_genuine_int(seed) else None
        if registered is None:
            problems.append(
                f"candidate training seed {seed!r} has no "
                "registered campaign experiment for "
                f"{candidate_method!r}")
        elif sidecar.get("config_hash") \
                != registered["config_hash"]:
            problems.append(
                "candidate config_hash does not match the "
                "registered campaign configuration for seed "
                f"{seed} (selection population, budget, "
                "schedule, and model overrides are frozen)")
        if registered is not None and sidecar.get("gen_steps") \
                != registered["config"]["gen_steps"]:
            problems.append(
                f"candidate gen_steps {sidecar.get('gen_steps')!r} "
                "does not match the registered campaign "
                f"generation steps "
                f"{registered['config']['gen_steps']!r} for seed "
                f"{seed}; generation settings are frozen per "
                "experiment")
        for field in seen:
            value = sidecar.get(field)
            if value in seen[field]:
                problems.append(
                    f"repeated {field} {value!r} across "
                    f"training seeds {seen[field][value]!r} and "
                    f"{seed!r}; the same run cannot count as "
                    "multiple independent seeds")
            else:
                seen[field][value] = seed
        try:
            if campaign_mod.array_fingerprint(identity or {}) \
                    != campaign["val_array_fingerprint"]:
                problems.append(
                    "candidate validation fingerprint does not "
                    "match the approved campaign")
            if campaign_mod.array_fingerprint(report.get("train_identity")
                                 or {}) \
                    != campaign["train_array_fingerprint"]:
                problems.append(
                    "candidate training fingerprint does not "
                    "match the approved campaign")
        except (KeyError, TypeError):
            problems.append("candidate identity cannot be "
                            "fingerprinted against the campaign")
        selection = selections_by_experiment.get(
            sidecar.get("experiment_id"))
        if selection is None:
            problems.append(
                "no independent selection artifact for candidate "
                f"experiment {sidecar.get('experiment_id')!r}")
        elif not _candidate_sidecar_problems(report):
            problems += _selection_match_problems(report,
                                                  selection)
        digest = campaign_mod.report_digest(report)
        entry = ledger_by_digest.get(digest)
        if entry is None:
            problems.append(
                "candidate report digest is absent from the "
                "campaign evidence ledger; detached or edited "
                "score reports cannot enter the gate")
        else:
            expected_entry = {
                "campaign_hash": approved_hash,
                "export_receipt_digest":
                    report.get("export_receipt_digest"),
                "experiment_id": sidecar.get("experiment_id"),
                "attempt_id": sidecar.get("attempt_id"),
                "lineage_id": sidecar.get("lineage_id"),
                "training_seed": seed,
                "arch": candidate_method,
                "checkpoint_sha256":
                    sidecar.get("checkpoint_sha256"),
                "selected_step": sidecar.get("checkpoint_step"),
                "selection_digest":
                    sidecar.get("selection_digest"),
                "config_hash": sidecar.get("config_hash"),
                "sampling_seed": sampling_seed,
            }
            for field, value in expected_entry.items():
                if entry.get(field) != value:
                    problems.append(
                        f"evidence ledger {field} does not match "
                        "the candidate report")
        results = report.get("results") or {}
        seed_entries.append({
            "seed": seed,
            "scores": {symbol: (results.get(symbol) or {}).get(
                "synthetic") for symbol in campaign_mod.REQUIRED_SYMBOLS},
        })
    baseline_identity = (baseline_report or {}).get("identity")
    for identity in identities:
        problems += validate_comparison_identity(
            identity, baseline_identity)
    if problems:
        raise ValueError(
            "official gate rejected: " + "; ".join(problems))
    candidate_scores = aggregate_seed_results(seed_entries, panel)
    baseline_scores = {
        method: {symbol: baseline_report["results"][symbol][method]
                 for symbol in campaign_mod.REQUIRED_SYMBOLS}
        for method in campaign_mod.REQUIRED_BASELINES}
    decision = evaluate_gate_numerical(
        candidate_scores, baseline_scores,
        candidate_method=candidate_method)
    passed = decision["numerical_passed"] and all(
        c["passed"] for c in decision["criteria"])
    decision.update({
        "gate": "flowforge-depth-bakeoff-v2",
        "official": True,
        "passed": passed,
        "decision": "scale" if passed else "do_not_scale",
        "campaign_hash": approved_hash,
        "registered_seeds": panel,
        "registered_sampling_seed": sampling_seed,
        "training_seeds": [e["seed"] for e in seed_entries],
        "candidate_experiment_ids": [
            r["synthetic_sidecar"]["experiment_id"]
            for r in candidate_reports],
        "candidate_report_digests": [
            campaign_mod.report_digest(r) for r in candidate_reports],
        "identity": {
            "candidate": identities[0],
            "baseline": baseline_identity,
        },
    })
    decision["criteria"] = [_criterion(
        "campaign_admission", approved_hash,
        "approved campaign manifest, selection artifacts, "
        "evidence ledger", "exact match", True)] + \
        decision["criteria"]
    return decision
