"""Machine-enforced bake-off gate for the depth benchmark.

The gate was previously documented prose. This module makes it an
auditable decision object: every criterion carries its value,
comparator, threshold, and pass/fail outcome, per asset and pooled.
Oracle and diagnostic methods are rejected categorically as
candidates and as comparators. The 5 percent relative improvement
rule is a registered resource decision rule, not a scientific
constant (docs/depth-benchmark.md).

Fail-closed identity discipline (Dec 24 2026 re-audit fix): the
official gate requires complete candidate and baseline identities
bound to the frozen validation split, the registered metric and
extraction revisions, the identical ordered window population, and
the identical conditioning vectors for both registered symbols.
Missing identity never compares equal to missing identity. The
official gate consumes complete scoring reports and aggregates
the registered seed panel internally; detached score dicts are
not an official input. The purely numerical comparison lives in
evaluate_gate_numerical for unit tests; its output is labeled
numerical-only and cannot issue an official scale decision.
"""

from __future__ import annotations

import math

PRIMARY_RETRIEVAL = "causal_regime_retrieval"
REQUIRED_BASELINES = ("chunk_copy", "persistence", PRIMARY_RETRIEVAL)
RELATIVE_IMPROVEMENT = 0.05
REQUIRED_SYMBOLS = ("BTCUSDT", "ETHUSDT")
EXPECTED_SPLIT = "val"
EXPECTED_METRIC_REVISION = "depth-metrics-v2"
EXPECTED_EXTRACTION_REVISION = "depth-extract-v3"
_IDENTITY_SCALARS = {
    "manifest_sha256": None,  # any non-empty string, must match
    "split": EXPECTED_SPLIT,
    "metric_revision": EXPECTED_METRIC_REVISION,
    "extraction_revision": EXPECTED_EXTRACTION_REVISION,
}
_IDENTITY_HASH_MAPS = ("ordered_window_ids_hash", "conditioning_hash",
                       "target_array_hash")
EXPECTED_SIDECAR_SCHEMA = "flowforge-depth-generated-v3"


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
    for key, expected in _IDENTITY_SCALARS.items():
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
            f"symbol set {list(REQUIRED_SYMBOLS)} must be stated "
            "explicitly, never inferred from score rows")
    elif tuple(symbols) != REQUIRED_SYMBOLS:
        problems.append(
            f"{label} identity symbols {symbols!r} are not the "
            f"registered {list(REQUIRED_SYMBOLS)}")
    for key in _IDENTITY_HASH_MAPS:
        hashes = identity.get(key)
        if not isinstance(hashes, dict) or not hashes:
            problems.append(f"{label} identity {key} is missing or "
                            "empty")
            continue
        if set(hashes) != set(REQUIRED_SYMBOLS):
            problems.append(
                f"{label} identity {key} covers "
                f"{sorted(hashes)}, registered symbols are "
                f"{list(REQUIRED_SYMBOLS)}")
        for symbol, digest in hashes.items():
            if not isinstance(digest, str) or not digest:
                problems.append(
                    f"{label} identity {key}[{symbol}] is missing "
                    "or empty")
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
    for key in _IDENTITY_SCALARS:
        if candidate_identity[key] != baseline_identity[key]:
            problems.append(
                f"{key}: candidate {candidate_identity[key]!r} "
                f"vs baseline {baseline_identity[key]!r}")
    for key in _IDENTITY_HASH_MAPS:
        for symbol in REQUIRED_SYMBOLS:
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
        if sorted(scores) != sorted(REQUIRED_SYMBOLS):
            raise ValueError(
                f"seed results cover {sorted(scores)}, registered "
                f"symbols are {list(REQUIRED_SYMBOLS)}")
    revisions = {s[symbol].get("metric_revision")
                 for s in seed_scores for symbol in REQUIRED_SYMBOLS}
    if revisions != {EXPECTED_METRIC_REVISION}:
        raise ValueError(
            "seed results must all carry metric revision "
            f"{EXPECTED_METRIC_REVISION!r}; got "
            f"{sorted(map(str, revisions))}")
    out = {}
    for symbol in REQUIRED_SYMBOLS:
        rows = [s[symbol] for s in seed_scores]
        agg = {"n_seeds": len(rows),
               "seeds": list(seeds),
               "metric_revision": EXPECTED_METRIC_REVISION,
               "estimable": all(r.get("estimable") is True
                                for r in rows)}
        for key in ("composite", "marginal", "temporal",
                    "conditional", "validity"):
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
               and math.isfinite(float(score[k]))
               for k in ("composite", "marginal", "temporal",
                         "conditional", "validity"))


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
    missing = [m for m in REQUIRED_BASELINES if m not in baseline_scores]
    if missing:
        raise ValueError(f"gate baselines missing: {missing}")
    symbols = sorted(candidate_scores)
    if not symbols:
        raise ValueError("candidate scores are empty")
    for method in REQUIRED_BASELINES:
        if sorted(baseline_scores[method]) != symbols:
            raise ValueError(
                f"baseline {method} symbols "
                f"{sorted(baseline_scores[method])} do not match "
                f"candidate symbols {symbols}")
    criteria = []

    def check(scope, cand, base):
        retrieval = base[PRIMARY_RETRIEVAL]
        estimable = cand.get("estimable") is True \
            and _finite_components(cand)
        criteria.append(_criterion(
            f"{scope}:estimable", estimable, "finite components",
            True, estimable,
            "; ".join(cand.get("inestimable_reasons", []))))
        for method in ("chunk_copy", PRIMARY_RETRIEVAL):
            base_ok = base[method].get("estimable") is True \
                and _finite_components(base[method])
            criteria.append(_criterion(
                f"{scope}:{method}_estimable", base_ok,
                "registered comparator estimable", True, base_ok,
                "; ".join(base[method].get("inestimable_reasons", []))))
        persistence = base["persistence"]
        persistence_ok = isinstance(persistence.get("estimable"), bool) \
            and _finite_components(persistence)
        criteria.append(_criterion(
            f"{scope}:persistence_numeric", persistence_ok,
            "auxiliary control with finite composite; estimable "
            "flag required but may be False by definition",
            True, persistence_ok))
        usable = estimable and persistence_ok and all(
            base[m].get("estimable") is True
            and _finite_components(base[m])
            for m in ("chunk_copy", PRIMARY_RETRIEVAL))
        for method in ("chunk_copy", "persistence"):
            criteria.append(_criterion(
                f"{scope}:beat_{method}", cand.get("composite"),
                method, base[method].get("composite"),
                usable and cand["composite"]
                < base[method]["composite"]))
        for component in ("conditional", "temporal"):
            criteria.append(_criterion(
                f"{scope}:{component}_noninferior_to_retrieval",
                cand.get(component), PRIMARY_RETRIEVAL,
                retrieval.get(component),
                usable and cand[component] <= retrieval[component]))
        threshold = (1.0 - RELATIVE_IMPROVEMENT) \
            * retrieval["composite"] \
            if _finite_components(retrieval) else float("nan")
        criteria.append(_criterion(
            f"{scope}:composite_5pct_better_than_retrieval",
            cand.get("composite"), PRIMARY_RETRIEVAL, threshold,
            usable and cand["composite"] <= threshold,
            "5 percent relative improvement is a registered "
            "resource decision rule"))

    for symbol in symbols:
        check(symbol, candidate_scores[symbol],
              {m: baseline_scores[m][symbol]
               for m in REQUIRED_BASELINES})

    def pooled(scores_by_symbol):
        keys = ("composite", "marginal", "temporal", "conditional",
                "validity")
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
          {m: pooled(baseline_scores[m]) for m in REQUIRED_BASELINES})
    passed = all(c["passed"] for c in criteria)
    return {
        "gate": "flowforge-depth-bakeoff-numerical-only",
        "official": False,
        "candidate_method": candidate_method,
        "primary_retrieval": PRIMARY_RETRIEVAL,
        "relative_improvement_rule": RELATIVE_IMPROVEMENT,
        "symbols": symbols,
        "numerical_passed": passed,
        "decision": "numerical_only_not_official_approval",
        "criteria": criteria,
    }


def _report_problems(report, label, expected_mode):
    """Structural problems in one complete scoring report.

    The official gate consumes whole reports, never detached
    score and identity dicts, so scores cannot be associated
    with an identity they were not produced under.
    """
    if not isinstance(report, dict):
        return [f"{label} report is not an object"]
    problems = []
    if report.get("scoring_mode") != expected_mode:
        problems.append(
            f"{label} scoring_mode is {report.get('scoring_mode')!r}; "
            f"the official gate requires {expected_mode!r} reports")
    if report.get("split") != EXPECTED_SPLIT:
        problems.append(
            f"{label} split is {report.get('split')!r}, registered "
            f"validation split is {EXPECTED_SPLIT!r}")
    for key, expected in (
            ("metric_revision", EXPECTED_METRIC_REVISION),
            ("extraction_revision", EXPECTED_EXTRACTION_REVISION)):
        if report.get(key) != expected:
            problems.append(
                f"{label} report {key} is {report.get(key)!r}, "
                f"registered value is {expected!r}")
    identity = report.get("identity")
    if not isinstance(identity, dict):
        problems.append(f"{label} report identity is missing")
        identity = {}
    if identity.get("scoring_mode") != expected_mode:
        problems.append(
            f"{label} identity scoring_mode is "
            f"{identity.get('scoring_mode')!r}, expected "
            f"{expected_mode!r}")
    results = report.get("results")
    if not isinstance(results, dict) \
            or sorted(results) != sorted(REQUIRED_SYMBOLS):
        problems.append(
            f"{label} results cover "
            f"{sorted(results) if isinstance(results, dict) else results!r}, "
            f"registered symbols are {list(REQUIRED_SYMBOLS)}")
        results = {}
    methods = ("synthetic",) if expected_mode == "official" \
        else REQUIRED_BASELINES
    for symbol in REQUIRED_SYMBOLS:
        rows = results.get(symbol)
        if not isinstance(rows, dict):
            problems.append(f"{label} results[{symbol}] is missing")
            continue
        for method in methods:
            row = rows.get(method)
            if not isinstance(row, dict):
                problems.append(
                    f"{label} results[{symbol}][{method}] is missing")
                continue
            if row.get("metric_revision") != EXPECTED_METRIC_REVISION:
                problems.append(
                    f"{label} results[{symbol}][{method}] "
                    f"metric_revision is "
                    f"{row.get('metric_revision')!r}, registered "
                    f"value is {EXPECTED_METRIC_REVISION!r}; score "
                    "rows cannot carry a stale revision under a "
                    "current identity")
    return problems


def _candidate_sidecar_problems(report):
    """Ancestry problems in one candidate report's sidecar."""
    sidecar = report.get("synthetic_sidecar")
    if not isinstance(sidecar, dict):
        return ["candidate report synthetic_sidecar is missing; "
                "official evidence must carry its export sidecar"]
    problems = []
    if sidecar.get("schema") != EXPECTED_SIDECAR_SCHEMA:
        problems.append(
            f"sidecar schema {sidecar.get('schema')!r} is not "
            f"{EXPECTED_SIDECAR_SCHEMA!r}")
    if sidecar.get("input_mode") != "official":
        problems.append(
            f"sidecar input_mode is {sidecar.get('input_mode')!r}; "
            "exploratory or fixture ancestry cannot enter the "
            "official gate")
    if sidecar.get("export_input_mode") != "official":
        problems.append(
            f"sidecar export_input_mode is "
            f"{sidecar.get('export_input_mode')!r}; official "
            "exports are produced against manifest-backed data")
    if sidecar.get("checkpoint_role") != "best":
        problems.append(
            f"sidecar checkpoint_role is "
            f"{sidecar.get('checkpoint_role')!r}; only the "
            "registered selected best checkpoint may enter an "
            "official comparison, never last.pt or an arbitrary "
            "final checkpoint")
    if sidecar.get("fixture") is not False:
        problems.append("fixture exports cannot enter the gate")
    if sidecar.get("tiled_conditioning") is not False:
        problems.append("tiled conditioning cannot enter the gate")
    identity = report.get("identity") or {}
    if sidecar.get("training_manifest_sha256") \
            != identity.get("manifest_sha256"):
        problems.append(
            "sidecar training_manifest_sha256 does not match the "
            "scored manifest; the checkpoint was not trained "
            "under the registered manifest")
    if sidecar.get("manifest_sha256") \
            != identity.get("manifest_sha256"):
        problems.append("sidecar manifest_sha256 mismatch")
    for field in ("ordered_window_ids_hash", "conditioning_hash"):
        if sidecar.get(field) != identity.get(field):
            problems.append(
                f"sidecar {field} does not match the report "
                "identity; scores and identity are detached")
    if sidecar.get("symbols") != list(REQUIRED_SYMBOLS):
        problems.append(
            f"sidecar symbols {sidecar.get('symbols')!r} are not "
            f"the registered {list(REQUIRED_SYMBOLS)}")
    if not isinstance(sidecar.get("training_seed"), int) \
            or isinstance(sidecar.get("training_seed"), bool):
        problems.append(
            "sidecar training_seed is missing; training seed is "
            "carried separately from sampling seed")
    if sidecar.get("arch") not in ("flow", "transformer"):
        problems.append(
            f"sidecar arch {sidecar.get('arch')!r} is not a "
            "registered architecture")
    if sidecar.get("sampling_seed") != report.get("seed"):
        problems.append(
            "sidecar sampling_seed does not match the report "
            "seed")
    for field in ("experiment_id", "lineage_id",
                  "checkpoint_sha256"):
        if not isinstance(sidecar.get(field), str) \
                or not sidecar[field]:
            problems.append(f"sidecar {field} is missing or empty")
    return problems


def evaluate_gate(candidate_reports, baseline_report, registered_seeds,
                  registered_sampling_seed, candidate_method):
    """Official gate over complete verified scoring reports.

    candidate_reports is one official paired-scoring report per
    registered training seed, exactly as run_benchmark produces
    with official=True; baseline_report is the baselines report.
    Aggregation over the registered seed panel happens inside
    the gate. Detached score dicts, unregistered or duplicate
    seeds, exploratory ancestry, non-best checkpoints, stale
    score-row revisions, and mismatched identities are rejected
    with ValueError, never approved.
    """
    if _is_diagnostic(candidate_method):
        raise ValueError(
            f"diagnostic method {candidate_method!r} cannot enter "
            "the gate")
    if not isinstance(candidate_reports, (list, tuple)) \
            or not candidate_reports:
        raise ValueError(
            "official gate requires a non-empty list of complete "
            "candidate scoring reports, one per registered "
            "training seed")
    problems = _report_problems(baseline_report, "baseline",
                                "baselines")
    problems += _identity_problems(
        (baseline_report or {}).get("identity"), "baseline")
    seed_entries = []
    identities = []
    for report in candidate_reports:
        problems += _report_problems(report, "candidate", "official")
        problems += _candidate_sidecar_problems(report)
        sidecar = (report or {}).get("synthetic_sidecar") or {}
        if sidecar.get("sampling_seed") != registered_sampling_seed:
            problems.append(
                f"candidate sampling_seed "
                f"{sidecar.get('sampling_seed')!r} is not the "
                f"registered sampling seed "
                f"{registered_sampling_seed!r}; sampling seeds "
                "cannot be selected after results arrive")
        if sidecar.get("arch") != candidate_method:
            problems.append(
                f"candidate arch {sidecar.get('arch')!r} does not "
                f"match candidate_method {candidate_method!r}")
        identity = (report or {}).get("identity")
        identities.append(identity)
        problems += _identity_problems(identity, "candidate")
        if isinstance(report, dict) \
                and isinstance(report.get("synthetic_sidecar"), dict):
            sidecar = report["synthetic_sidecar"]
            results = report.get("results") or {}
            seed_entries.append({
                "seed": sidecar.get("training_seed"),
                "scores": {symbol: (results.get(symbol) or {}).get(
                    "synthetic") for symbol in REQUIRED_SYMBOLS},
            })
    baseline_identity = (baseline_report or {}).get("identity")
    for identity in identities:
        problems += validate_comparison_identity(
            identity, baseline_identity)
    if problems:
        raise ValueError(
            "official gate rejected: " + "; ".join(problems))
    candidate_scores = aggregate_seed_results(
        seed_entries, registered_seeds)
    baseline_scores = {
        method: {symbol: baseline_report["results"][symbol][method]
                 for symbol in REQUIRED_SYMBOLS}
        for method in REQUIRED_BASELINES}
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
        "registered_seeds": list(registered_seeds),
        "registered_sampling_seed": registered_sampling_seed,
        "training_seeds": [e["seed"] for e in seed_entries],
        "candidate_experiment_ids": [
            r["synthetic_sidecar"]["experiment_id"]
            for r in candidate_reports],
        "identity": {
            "candidate": identities[0],
            "baseline": baseline_identity,
        },
    })
    decision["criteria"] = [_criterion(
        "comparison_identity", [], "identical complete identity",
        "no mismatches", True)] + decision["criteria"]
    return decision
