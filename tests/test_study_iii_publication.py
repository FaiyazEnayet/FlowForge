import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_study_iii", ROOT / "scripts" / "verify_study_iii.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)

AGG = json.loads((ROOT / "examples" / "study-iii" / "aggregates.json").read_text())
DEC = json.loads((ROOT / "examples" / "study-iii" / "decision.json").read_text())


def test_published_evidence_verifies():
    assert verifier.verify(copy.deepcopy(AGG), copy.deepcopy(DEC)) == []


def test_tiny_bootstrap_difference_within_tolerance():
    agg = copy.deepcopy(AGG)
    agg["bootstrap_delta_128"]["60"]["ci95"][0] += 5e-18
    assert verifier.verify(agg, copy.deepcopy(DEC)) == []


def test_material_bootstrap_difference_rejected():
    agg = copy.deepcopy(AGG)
    agg["bootstrap_delta_128"]["60"]["ci95"][0] += 1e-6
    assert verifier.verify(agg, copy.deepcopy(DEC))


def test_threshold_change_cannot_silently_change_decision():
    dec = copy.deepcopy(DEC)
    dec["thresholds"]["delta_128_min"] = 0.001
    assert verifier.verify(copy.deepcopy(AGG), dec)


def test_changed_component_cannot_retain_stale_decision():
    agg = copy.deepcopy(AGG)
    agg["energies_by_fraction"]["100"]["flow"] *= 0.9
    assert verifier.verify(agg, copy.deepcopy(DEC))


def test_near_copy_exceedances_cannot_disappear():
    agg = copy.deepcopy(AGG)
    agg["concentration"]["cap_exceedances"] = 0
    agg["concentration"]["exceedances_by_fraction"] = {"25": 0, "50": 0, "100": 0}
    assert verifier.verify(agg, copy.deepcopy(DEC))


def test_unknown_or_private_fields_rejected():
    agg = copy.deepcopy(AGG)
    agg["per_query_arrays"] = []
    assert verifier.verify(agg, copy.deepcopy(DEC))


def test_gate_tamper_rejected():
    dec = copy.deepcopy(DEC)
    dec["gate"] = "green"
    assert verifier.verify(copy.deepcopy(AGG), dec)


def test_headline_k8_win_present():
    head = AGG["headline_validation"]
    assert head["comparator"] == "retrieval_k8"
    assert head["improvement"] > 0.08
    assert head["flow_energy"] < head["k8_energy"]
