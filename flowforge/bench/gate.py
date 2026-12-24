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
purely numerical comparison lives in evaluate_gate_numerical for
unit tests and exploratory arithmetic; it cannot issue an official
scale decision.
"""

from __future__ import annotations

import math

PRIMARY_RETRIEVAL = "causal_regime_retrieval"
REQUIRED_BASELINES = ("chunk_copy", "persistence", PRIMARY_RETRIEVAL)
RELATIVE_IMPROVEMENT = 0.05
REQUIRED_SYMBOLS = ("BTCUSDT", "ETHUSDT")
EXPECTED_SPLIT = "val"
EXPECTED_METRIC_REVISION = "depth-metrics-v2"
EXPECTED_EXTRACTION_REVISION = "depth-extract-v2"
_IDENTITY_SCALARS = {
    "manifest_sha256": None,  # any non-empty string, must match
    "split": EXPECTED_SPLIT,
    "metric_revision": EXPECTED_METRIC_REVISION,
    "extraction_revision": EXPECTED_EXTRACTION_REVISION,
}
_IDENTITY_HASH_MAPS = ("ordered_window_ids_hash", "conditioning_hash")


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
    if symbols is not None and tuple(symbols) != REQUIRED_SYMBOLS:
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


def aggregate_seed_results(seed_results, registered_seeds=None):
    """Aggregate per-seed score dicts into mean/std per symbol.

    seed_results entries are either {symbol: score dict} or
    {"seed": int, "scores": {symbol: score dict}}. When
    registered_seeds is given, every entry must carry its seed and
    the panel must match the registered set exactly: duplicate,
    missing, or unregistered seeds are rejected rather than
    silently aggregated. A single inestimable seed (including a
    missing estimable flag) makes the aggregate inestimable rather
    than being dropped.
    """
    if not seed_results:
        raise ValueError("no seed results to aggregate")
    entries = []
    for entry in seed_results:
        if isinstance(entry, dict) and "scores" in entry:
            entries.append((entry.get("seed"), entry["scores"]))
        else:
            entries.append((None, entry))
    if registered_seeds is not None:
        registered = list(registered_seeds)
        if len(set(registered)) != len(registered):
            raise ValueError(
                f"registered seed panel has duplicates: {registered}")
        seeds = [seed for seed, _ in entries]
        if any(seed is None for seed in seeds):
            raise ValueError(
                "seed results must carry their seed when a "
                "registered seed panel is enforced")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate seed results: {seeds}")
        if set(seeds) != set(registered):
            raise ValueError(
                f"seed panel {sorted(seeds)} does not match the "
                f"registered panel {sorted(registered)}; missing "
                f"{sorted(set(registered) - set(seeds))}, "
                f"unregistered {sorted(set(seeds) - set(registered))}")
    seed_scores = [scores for _, scores in entries]
    symbols = sorted(seed_scores[0])
    for scores in seed_scores:
        if sorted(scores) != symbols:
            raise ValueError(
                "seed results cover different symbol sets: "
                f"{symbols} vs {sorted(scores)}")
    revisions = {s[symbol].get("metric_revision")
                 for s in seed_scores for symbol in symbols}
    if revisions != {EXPECTED_METRIC_REVISION}:
        raise ValueError(
            "seed results must all carry metric revision "
            f"{EXPECTED_METRIC_REVISION!r}; got "
            f"{sorted(map(str, revisions))}")
    out = {}
    for symbol in symbols:
        rows = [s[symbol] for s in seed_scores]
        agg = {"n_seeds": len(rows),
               "seeds": [seed for seed, _ in entries],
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
        "gate": "flowforge-depth-bakeoff-v1",
        "candidate_method": candidate_method,
        "primary_retrieval": PRIMARY_RETRIEVAL,
        "relative_improvement_rule": RELATIVE_IMPROVEMENT,
        "symbols": symbols,
        "passed": passed,
        "decision": "scale" if passed else "do_not_scale",
        "criteria": criteria,
    }


def evaluate_gate(candidate_scores, baseline_scores,
                  candidate_method="candidate",
                  candidate_identity=None, baseline_identity=None):
    """Official gate: mandatory identity plus numerical criteria.

    Candidate and baseline identities are required, complete, and
    matched (see validate_comparison_identity); the candidate must
    come from official paired scoring and cover exactly the two
    registered symbols. Unidentified or exploratory inputs are
    rejected with ValueError, never approved.
    """
    identity_problems = validate_comparison_identity(
        candidate_identity, baseline_identity)
    if isinstance(candidate_identity, dict):
        mode = candidate_identity.get("scoring_mode")
        if mode != "official":
            identity_problems.append(
                f"candidate scoring_mode is {mode!r}; the official "
                "gate requires scores from official paired scoring, "
                "not exploratory scoring")
    if isinstance(baseline_identity, dict):
        mode = baseline_identity.get("scoring_mode")
        if mode not in ("official", "baselines"):
            identity_problems.append(
                f"baseline scoring_mode is {mode!r}; expected "
                "'baselines' or 'official'")
    if sorted(candidate_scores) != sorted(REQUIRED_SYMBOLS):
        identity_problems.append(
            f"candidate symbols {sorted(candidate_scores)} are not "
            f"exactly the registered {list(REQUIRED_SYMBOLS)}")
    if identity_problems:
        raise ValueError(
            "official gate rejected: " + "; ".join(identity_problems))
    decision = evaluate_gate_numerical(
        candidate_scores, baseline_scores,
        candidate_method=candidate_method)
    decision["identity"] = {
        "candidate": candidate_identity,
        "baseline": baseline_identity,
    }
    decision["criteria"] = [_criterion(
        "comparison_identity", [], "identical complete identity",
        "no mismatches", True)] + decision["criteria"]
    decision["passed"] = all(c["passed"] for c in decision["criteria"])
    decision["decision"] = "scale" if decision["passed"] \
        else "do_not_scale"
    return decision
