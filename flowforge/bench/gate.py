"""Machine-enforced bake-off gate for the depth benchmark.

The gate was previously documented prose. This module makes it an
auditable decision object: every criterion carries its value,
comparator, threshold, and pass/fail outcome, per asset and pooled.
Oracle and diagnostic methods are rejected categorically as
candidates and as comparators. The 5 percent relative improvement
rule is a registered resource decision rule, not a scientific
constant (docs/depth-benchmark.md).
"""

from __future__ import annotations

import math

PRIMARY_RETRIEVAL = "causal_regime_retrieval"
REQUIRED_BASELINES = ("chunk_copy", "persistence", PRIMARY_RETRIEVAL)
RELATIVE_IMPROVEMENT = 0.05


def _is_diagnostic(method):
    name = str(method).lower()
    return "oracle" in name or name.endswith("_diagnostic") \
        or name == "oracle_first_target_state_persistence"


def validate_comparison_identity(candidate_identity, baseline_identity):
    """Reject comparisons across different data or protocol identity.

    Identity dicts carry manifest_sha256, split, metric_revision,
    extraction_revision, and ordered_window_ids_hash per symbol.
    Returns a list of mismatch strings; empty means comparable.
    """
    problems = []
    for key in ("manifest_sha256", "split", "metric_revision",
                "extraction_revision"):
        if candidate_identity.get(key) != baseline_identity.get(key):
            problems.append(
                f"{key}: candidate {candidate_identity.get(key)!r} "
                f"vs baseline {baseline_identity.get(key)!r}")
    cand_ids = candidate_identity.get("ordered_window_ids_hash", {})
    base_ids = baseline_identity.get("ordered_window_ids_hash", {})
    for symbol in sorted(set(cand_ids) | set(base_ids)):
        if cand_ids.get(symbol) != base_ids.get(symbol):
            problems.append(
                f"ordered_window_ids_hash[{symbol}] mismatch: "
                "candidate and baseline were not scored on the "
                "identical ordered window population")
    return problems


def aggregate_seed_results(seed_scores):
    """Aggregate per-seed score dicts into mean/std per symbol.

    seed_scores: list of {symbol: score dict}. All seeds must share
    metric revision and estimability; a single inestimable seed
    makes the aggregate inestimable rather than being dropped.
    """
    if not seed_scores:
        raise ValueError("no seed results to aggregate")
    symbols = sorted(seed_scores[0])
    revisions = {s[symbol].get("metric_revision")
                 for s in seed_scores for symbol in symbols}
    if len(revisions) != 1:
        raise ValueError(
            f"seed results mix metric revisions {sorted(map(str, revisions))}")
    out = {}
    for symbol in symbols:
        rows = [s[symbol] for s in seed_scores]
        agg = {"n_seeds": len(rows),
               "metric_revision": rows[0].get("metric_revision"),
               "estimable": all(r.get("estimable", True) for r in rows)}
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


def evaluate_gate(candidate_scores, baseline_scores,
                  candidate_method="candidate",
                  candidate_identity=None, baseline_identity=None):
    """Evaluate the registered gate; return an auditable decision.

    candidate_scores: {symbol: score dict}
    baseline_scores: {method: {symbol: score dict}} and must
    contain chunk_copy, persistence (causal), and
    causal_regime_retrieval. Success requires every criterion on
    every asset and on the pooled mean.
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
    identity_problems = []
    if candidate_identity is not None or baseline_identity is not None:
        if candidate_identity is None or baseline_identity is None:
            identity_problems.append(
                "identity supplied for only one side of the comparison")
        else:
            identity_problems = validate_comparison_identity(
                candidate_identity, baseline_identity)
    symbols = sorted(candidate_scores)
    for method in REQUIRED_BASELINES:
        if sorted(baseline_scores[method]) != symbols:
            raise ValueError(
                f"baseline {method} symbols "
                f"{sorted(baseline_scores[method])} do not match "
                f"candidate symbols {symbols}")
    criteria = []
    criteria.append(_criterion(
        "comparison_identity", identity_problems, "identical identity",
        "no mismatches", not identity_problems,
        "; ".join(identity_problems)))

    def check(scope, cand, base):
        retrieval = base[PRIMARY_RETRIEVAL]
        estimable = bool(cand.get("estimable", True)) and all(
            math.isfinite(float(cand[k])) for k in
            ("composite", "conditional", "temporal"))
        criteria.append(_criterion(
            f"{scope}:estimable", estimable, "finite components",
            True, estimable,
            "; ".join(cand.get("inestimable_reasons", []))))
        for method in ("chunk_copy", "persistence"):
            criteria.append(_criterion(
                f"{scope}:beat_{method}", cand["composite"], method,
                base[method]["composite"],
                estimable and cand["composite"]
                < base[method]["composite"]))
        for component in ("conditional", "temporal"):
            criteria.append(_criterion(
                f"{scope}:{component}_noninferior_to_retrieval",
                cand[component], PRIMARY_RETRIEVAL,
                retrieval[component],
                estimable and cand[component] <= retrieval[component]))
        threshold = (1.0 - RELATIVE_IMPROVEMENT) \
            * retrieval["composite"]
        criteria.append(_criterion(
            f"{scope}:composite_5pct_better_than_retrieval",
            cand["composite"], PRIMARY_RETRIEVAL, threshold,
            estimable and cand["composite"] <= threshold,
            "5 percent relative improvement is a registered "
            "resource decision rule"))

    for symbol in symbols:
        check(symbol, candidate_scores[symbol],
              {m: baseline_scores[m][symbol]
               for m in REQUIRED_BASELINES})

    def pooled(scores_by_symbol):
        keys = ("composite", "marginal", "temporal", "conditional",
                "validity")
        out = {k: sum(float(scores_by_symbol[s][k]) for s in symbols)
               / len(symbols) for k in keys}
        out["estimable"] = all(
            scores_by_symbol[s].get("estimable", True) for s in symbols)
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
