#!/usr/bin/env python3
"""Verify published Study III aggregate arithmetic and the registered decision.

Exact equality is required for identities, counts, and categorical decisions.
Recomputed continuous bootstrap endpoints may differ by at most 1e-12 in
native ratio units (absolute, zero relative tolerance) to absorb floating
point differences across numerical library versions. Tolerance never applies
to gate thresholds.
"""
import json
import math
import sys
from pathlib import Path

TOL = 1e-12
ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "examples" / "study-iii" / "aggregates.json"
DEC = ROOT / "examples" / "study-iii" / "decision.json"

ALLOWED_AGG_KEYS = {
    "schema", "study", "headline_validation", "energies_by_fraction",
    "improvement_vs_k128_by_fraction", "primary", "bootstrap_delta_128",
    "subgroup_delta_128", "monte_carlo", "concentration", "run",
    "provenance", "notes",
}
FORBIDDEN_SUBSTRINGS = ("per_query", "raw_recording", "weights", "checkpoint_path", "generated_windows")


def close(a, b, tol=TOL):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def verify(agg, dec):
    errors = []
    if set(agg) - ALLOWED_AGG_KEYS:
        errors.append(f"unknown aggregate fields: {sorted(set(agg) - ALLOWED_AGG_KEYS)}")
    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k.lower()
                yield from keys(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from keys(v)
    for key in keys(agg):
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in key:
                errors.append(f"private field marker present: {bad}")
    energies = agg["energies_by_fraction"]
    if set(energies) != {"25", "50", "100"}:
        errors.append("fractions must be exactly 25, 50, 100")
    for frac, row in energies.items():
        if len(row) != 7:
            errors.append(f"fraction {frac} must have 7 method energies")
        imp = 1.0 - row["flow"] / row["retrieval_k128"]
        if not close(imp, agg["improvement_vs_k128_by_fraction"][frac]):
            errors.append(f"improvement vs k128 mismatch at {frac}%")
    imp = agg["improvement_vs_k128_by_fraction"]
    delta = imp["100"] - imp["50"]
    if not close(delta, agg["primary"]["delta_128"]):
        errors.append("primary delta_128 mismatch")
    early = imp["50"] - imp["25"]
    if not close(early, agg["primary"]["early_delta_128"]):
        errors.append("early delta mismatch")
    raw = 1.0 - energies["100"]["flow"] / energies["50"]["flow"]
    if not close(raw, agg["primary"]["raw_flow_improvement_50_to_100"]):
        errors.append("raw flow improvement mismatch")
    for k in ("64", "32"):
        d = (1 - energies["100"]["flow"] / energies["100"][f"retrieval_k{k}"]) - \
            (1 - energies["50"]["flow"] / energies["50"][f"retrieval_k{k}"])
        if not close(d, agg["primary"][f"delta_{k}"]):
            errors.append(f"delta_{k} mismatch")
    scenario = imp["100"] + 0.75 * delta
    if not close(scenario, agg["primary"]["scenario_value"]):
        errors.append("scenario value mismatch")
    boot = agg["bootstrap_delta_128"]["60"]
    for got, want in zip(boot["ci95"], agg["primary"]["ci95_60min"]):
        if not close(got, want):
            errors.append("bootstrap endpoint mismatch beyond 1e-12")
    if boot["reps_valid"] != 5000:
        errors.append("bootstrap replicate count mismatch")
    conc = agg["concentration"]
    if conc["cells"] != 60 or conc["exact_duplicates"] != 0:
        errors.append("concentration counts mismatch")
    if sum(conc["exceedances_by_fraction"].values()) != conc["cap_exceedances"]:
        errors.append("cap exceedance total mismatch")
    if conc["cap_exceedances"] != 47:
        errors.append("cap exceedances must remain reported as 47")
    run = agg["run"]
    if run["training_runs"] != 30 or run["dec21_read"] or run["sealed_dec22_23_touched"]:
        errors.append("run identity mismatch")
    # Decision replay: thresholds are exact, never toleranced.
    obs, thr = dec["observed"], dec["thresholds"]
    checks = {
        "delta_128_at_least_3pp": obs["delta_128"] >= thr["delta_128_min"],
        "raw_flow_improvement_at_least_3pct": obs["raw_flow_improvement"] >= thr["raw_flow_improvement_min"],
        "k64_closure_at_least_2pp": obs["delta_64"] >= thr["k64_closure_min"],
        "k32_closure_positive": obs["delta_32"] > 0,
        "matched_exposure_at_least_1p5pp": obs["matched_exposure_delta_128"] >= thr["matched_exposure_min"],
        "concentration_pass": obs["retained_delta_128"] >= thr["retained_closure_min"],
        "full_within_2pct_of_k128": obs["full_improvement_128"] >= -thr["full_deficit_max"],
        "ci_excludes_zero": obs["ci95_60min"][0] > 0,
        "mc_stable": obs["mc_move"] < thr["mc_move_max"],
        "scenario_crosses_zero": scenario > 0,
    }
    for name, value in checks.items():
        if dec["checks"].get(name) is not value:
            errors.append(f"decision check mismatch: {name}")
    failed = sorted(k for k, v in dec["checks"].items() if not v)
    if sorted(dec["failed_reasons"]) != failed:
        errors.append("failed reasons do not match checks")
    expected_gate = "green" if not failed else ("yellow" if obs["delta_128"] > 0 and obs["full_improvement_128"] > -0.05 else "red")
    if dec["gate"] != expected_gate:
        errors.append(f"gate mismatch: {dec['gate']} != {expected_gate}")
    if not close(obs["delta_128"], delta):
        errors.append("decision observed delta does not match aggregates")
    return errors


def main():
    agg = json.loads(AGG.read_text())
    dec = json.loads(DEC.read_text())
    errors = verify(agg, dec)
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1
    print("STUDY III EVIDENCE PASS")
    print(f"gate={dec['gate']} delta_128={agg['primary']['delta_128']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
