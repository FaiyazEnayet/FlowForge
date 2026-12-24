"""Adversarial attack suite for the official depth path.

Each test tries to obtain an official result, eligible
checkpoint, gate approval, registered experiment, or scored
artifact while violating an invariant, and must be rejected.
The third-audit fixtures were first reproduced against the
audited head (they succeeded), then fixed until they flipped.
"""

import copy
import inspect
import json
import os

import numpy as np
import pytest
import torch

from flowforge.bench.data import (
    array_digest, load_split_windows, session_features_with_meta)
from flowforge.bench.gate import (
    aggregate_seed_results, evaluate_gate, evaluate_gate_numerical)
from flowforge.bench.strict_json import dumps_strict
from flowforge.depth_models import train as train_mod
from flowforge.depth_models.data import fixture_windows
from flowforge.depth_models.train import (
    DEFAULTS, evaluation_eligible, export_npz, train)
from tests.test_depth_audit_fixes import (
    _baseline_report, _candidate_report, _depth, _epoch_ms,
    _identity, _score, _snap, _write_custom_session)
from tests.test_depth_final_audit import (
    TINY, _cfg, _fake_scores, _two_symbol_fixture)

T0 = 1_700_000_000_000
TRADES = {"time": [T0 - 5000], "price": [100.5], "qty": [0.5],
          "is_buyer_maker": [False]}


def _good():
    return {"BTCUSDT": _score(0.018), "ETHUSDT": _score(0.06)}


# --- P0.1 stale updates before synchronization ------------------------

def test_stale_groups_before_sync_emit_no_samples(tmp_path):
    records = [("snapshot", 0, _snap(uid=100)),
               ("depth", T0, _depth(T0, u=98)),
               ("depth", T0 + 1000, _depth(T0 + 1000, u=99)),
               ("depth", T0 + 2000, _depth(T0 + 2000, u=101)),
               ("depth", T0 + 3000, _depth(T0 + 3000, u=102))]
    path = _write_custom_session(tmp_path, records, TRADES)
    _feats, times, _seg, validity = session_features_with_meta(
        str(path))
    assert times.tolist() == [T0 + 2000, T0 + 3000]
    assert validity["stale_groups_before_sync"] == 2
    assert validity["stale_updates_before_sync"] == 2


def test_stale_groups_after_recovery_snapshot_emit_no_samples(tmp_path):
    records = [("snapshot", 0, _snap(uid=1))]
    for k in range(3):
        records.append(("depth", T0 + k * 1000,
                        _depth(T0 + k * 1000, u=2 + k)))
    # Recovery snapshot through update 100, then stale replay.
    records.append(("snapshot", 0, _snap(200.0, 201.0, 100)))
    records.append(("depth", T0 + 3000,
                    _depth(T0 + 3000, u=98, bid=200.0, ask=201.0)))
    records.append(("depth", T0 + 4000,
                    _depth(T0 + 4000, u=99, bid=200.0, ask=201.0)))
    records.append(("depth", T0 + 5000,
                    _depth(T0 + 5000, u=101, bid=200.0, ask=201.0)))
    records.append(("depth", T0 + 6000,
                    _depth(T0 + 6000, u=102, bid=200.0, ask=201.0)))
    path = _write_custom_session(tmp_path, records, TRADES)
    feats, times, segments, validity = session_features_with_meta(
        str(path))
    assert times.tolist() == [T0, T0 + 1000, T0 + 2000,
                              T0 + 5000, T0 + 6000]
    assert validity["stale_groups_before_sync"] == 2
    # Post-recovery samples are a new segment at the new book.
    assert segments[-1] != segments[0]
    assert feats[-1, 1] == pytest.approx(1e4 * 1.0 / 200.5)


def test_duplicate_only_groups_cannot_maintain_continuity(tmp_path):
    records = [("snapshot", 0, _snap(uid=1)),
               ("depth", T0, _depth(T0, u=2)),
               # Duplicate-only redeliveries during a silence.
               ("depth", T0 + 3000, _depth(T0 + 3000, u=2)),
               ("depth", T0 + 5000, _depth(T0 + 5000, u=2)),
               # Next accepted update is 7s after the last accepted
               # one: the segment must break, not bridge the gap.
               ("depth", T0 + 7000, _depth(T0 + 7000, u=3)),
               ("depth", T0 + 8000, _depth(T0 + 8000, u=4))]
    path = _write_custom_session(tmp_path, records, TRADES)
    _feats, times, segments, validity = session_features_with_meta(
        str(path))
    assert times.tolist() == [T0, T0 + 7000, T0 + 8000]
    assert segments[0] != segments[1]
    assert validity["duplicate_only_groups"] == 2
    assert validity["event_gap_breaks"] == 1


def test_first_accepted_update_must_bridge_snapshot(tmp_path):
    records = [("snapshot", 0, _snap(uid=100)),
               ("depth", T0, _depth(T0, u=98)),
               # 101 was lost; 102 cannot synchronize the book.
               ("depth", T0 + 1000, _depth(T0 + 1000, u=102)),
               ("depth", T0 + 2000, _depth(T0 + 2000, u=103))]
    path = _write_custom_session(tmp_path, records, TRADES)
    _feats, times, _seg, validity = session_features_with_meta(
        str(path))
    assert times.tolist() == []
    assert validity["sequence_breaks"] == 1


# --- P0.2 gate accepts only registered complete evidence --------------

def test_aggregate_requires_registered_panel_argument():
    params = inspect.signature(aggregate_seed_results).parameters
    assert params["registered_seeds"].default is inspect.Parameter.empty
    entry = {"seed": 0, "scores": _good()}
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_seed_results([entry, dict(entry)], [0, 1])
    with pytest.raises(ValueError, match="duplicates"):
        aggregate_seed_results([entry], [0, 0])


def test_gate_rejects_duplicate_seed_reports():
    reports = [_candidate_report(_good(), seed=0),
               _candidate_report(_good(), seed=0)]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_gate(reports, _baseline_report(), [0, 1],
                      candidate_method="flow", registered_sampling_seed=123)
    # Duplicate copies cannot satisfy a one-seed panel either.
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_gate(reports, _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_identity_missing_symbols():
    cand = _identity()
    del cand["symbols"]
    base = _identity("baselines")
    del base["symbols"]
    with pytest.raises(ValueError, match="symbols is missing"):
        evaluate_gate([_candidate_report(_good(), identity=cand)],
                      _baseline_report(identity=base), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_baseline_mode_official():
    with pytest.raises(ValueError, match="scoring_mode"):
        evaluate_gate([_candidate_report(_good())],
                      _baseline_report(identity=_identity("official")),
                      [0], candidate_method="flow", registered_sampling_seed=123)
    report = _baseline_report()
    report["scoring_mode"] = "official"
    with pytest.raises(ValueError, match="scoring_mode"):
        evaluate_gate([_candidate_report(_good())], report, [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_stale_score_row_revision():
    good = _good()
    good["BTCUSDT"]["metric_revision"] = "depth-metrics-v1"
    with pytest.raises(ValueError, match="metric_revision"):
        evaluate_gate([_candidate_report(good)],
                      _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    baselines_report = _baseline_report()
    baselines_report["results"]["ETHUSDT"]["chunk_copy"][
        "metric_revision"] = "depth-metrics-v1"
    with pytest.raises(ValueError, match="metric_revision"):
        evaluate_gate([_candidate_report(_good())],
                      baselines_report, [0], candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_detached_scores_and_identity():
    with pytest.raises(ValueError, match="complete"):
        evaluate_gate(_good(), _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    report = _candidate_report(_good())
    report["identity"] = dict(report["identity"],
                              conditioning_hash={"BTCUSDT": "z",
                                                 "ETHUSDT": "c2"})
    with pytest.raises(ValueError, match="detached|conditioning"):
        evaluate_gate([report], _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_numerical_helper_cannot_issue_official_approval():
    from tests.test_depth_audit_fixes import _baselines
    decision = evaluate_gate_numerical(_good(), _baselines(),
                                       candidate_method="flow")
    assert decision["official"] is False
    assert decision["decision"] == \
        "numerical_only_not_official_approval"
    assert "passed" not in decision


def test_gate_rejects_exploratory_ancestry_and_last_checkpoint():
    for over in ({"input_mode": "exploratory"},
                 {"export_input_mode": "exploratory"},
                 {"checkpoint_role": "last"},
                 {"training_seed": None}):
        report = _candidate_report(_good(), **over)
        with pytest.raises(ValueError):
            evaluate_gate([report], _baseline_report(), [0],
                          candidate_method="flow", registered_sampling_seed=123)


# --- P1.1 checkpoint eligibility requires both assets ------------------

@pytest.mark.parametrize("scores", [
    {},
    {"BTCUSDT": _score(0.02)},
    {"ETHUSDT": _score(0.07)},
    {"BTCUSDT": _score(0.02), "ETHUSDT": _score(0.07),
     "DOGEUSDT": _score(0.01)},
])
def test_evaluation_eligible_requires_registered_symbol_set(scores):
    eligible, reasons = evaluation_eligible(scores)
    assert eligible is False
    assert any("registered" in r for r in reasons)


def test_empty_evaluation_never_updates_best(tmp_path, monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=31)
    monkeypatch.setattr(train_mod, "evaluate",
                        lambda *a, **k: (0.01, {}))
    out = str(tmp_path / "run")
    summary = train(_cfg(max_steps=2), train_split, val_split, out,
                    model_overrides=TINY)
    assert summary["status"] == "no_eligible_checkpoint"
    assert not os.path.exists(os.path.join(out, "best.pt"))
    registry = [json.loads(line) for line in
                open(os.path.join(out, "registry.jsonl"))]
    ineligible = [r for r in registry
                  if r["event"] == "eval_ineligible"]
    assert ineligible and all(
        any("registered" in reason for reason in r["reasons"])
        for r in ineligible)


# --- P0.3 exploratory ancestry and selected checkpoint -----------------

def _fixture_run(tmp_path, exploratory=False):
    manifest = _two_symbol_fixture(tmp_path)
    if exploratory:
        # Manifest-free loading verifies split dates from session
        # names, so rename fixture sessions to encode theirs.
        for split, stamp in (("train", "20261217"), ("val", "20261221")):
            for row in manifest["splits"][split]:
                new = f"session-{stamp}-060000-utc"
                os.rename(tmp_path / row["symbol"] / row["session"],
                          tmp_path / row["symbol"] / new)
                row["session"] = new
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for split in ("train", "val"):
        load_split_windows(
            str(tmp_path), manifest, split,
            cache_path=str(cache_dir / f"{split}-w60-causal.npz"))
    from flowforge.depth_models.data import load_train_val
    if exploratory:
        train_split, val_split = load_train_val(
            cache_dir=str(cache_dir), exploratory=True)
    else:
        train_split, val_split = load_train_val(
            cache_dir=str(cache_dir),
            manifest_path=str(manifest_path))
    out = str(tmp_path / "run")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod, "evaluate",
                   lambda *a, **k: (0.05, _fake_scores(0.05)))
        summary = train(_cfg(max_steps=2), train_split, val_split,
                        out, model_overrides=TINY)
    return manifest, str(manifest_path), str(cache_dir), out, summary


def _score_official(tmp_path, manifest_path, cache_dir, gen_path):
    from flowforge.bench.cli import run_benchmark
    return run_benchmark(str(tmp_path), manifest_path, split="val",
                         cache_dir=cache_dir,
                         synthetic_npz=gen_path, official=True)


def test_exploratory_training_cannot_acquire_official_status(tmp_path):
    _m, manifest_path, cache_dir, out, summary = _fixture_run(
        tmp_path, exploratory=True)
    assert summary["input_mode"] == "exploratory"
    gen_path = str(tmp_path / "gen.npz")
    # Export later against identical manifest-backed data.
    export_npz(os.path.join(out, "best.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    assert sidecar["input_mode"] == "exploratory"
    assert sidecar["export_input_mode"] == "official"
    assert sidecar["training_seed"] == 0
    assert sidecar["sampling_seed"] == 7
    with pytest.raises(ValueError, match="input_mode"):
        _score_official(tmp_path, manifest_path, cache_dir, gen_path)


def test_last_checkpoint_cannot_substitute_for_registered_best(tmp_path):
    _m, manifest_path, cache_dir, out, summary = _fixture_run(tmp_path)
    assert summary["input_mode"] == "official"
    gen_path = str(tmp_path / "gen-last.npz")
    export_npz(os.path.join(out, "last.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    assert sidecar["checkpoint_role"] == "last"
    with pytest.raises(ValueError, match="checkpoint_role"):
        _score_official(tmp_path, manifest_path, cache_dir, gen_path)
    # Relabeling last.pt as best.pt does not match the registered
    # summary hash and is refused at export.
    blob = torch.load(os.path.join(out, "last.pt"),
                      weights_only=False)
    blob["checkpoint_role"] = "best"
    fake = os.path.join(out, "fake-best.pt")
    torch.save(blob, fake)
    with pytest.raises(ValueError, match="registered selected"):
        export_npz(fake, str(tmp_path / "gen-fake.npz"), seed=7,
                   cache_dir=cache_dir,
                   manifest_path=manifest_path)
    # The genuine registered best scores officially.
    gen_best = str(tmp_path / "gen-best.npz")
    export_npz(os.path.join(out, "best.pt"), gen_best, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path)
    report = _score_official(tmp_path, manifest_path, cache_dir,
                             gen_best)
    assert report["scoring_mode"] == "official"
    assert report["synthetic_sidecar"]["training_seed"] == 0
    assert report["seed"] == 7


def test_no_eligible_best_means_no_official_export(tmp_path):
    manifest = _two_symbol_fixture(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for split in ("train", "val"):
        load_split_windows(
            str(tmp_path), manifest, split,
            cache_path=str(cache_dir / f"{split}-w60-causal.npz"))
    from flowforge.depth_models.data import load_train_val
    train_split, val_split = load_train_val(
        cache_dir=str(cache_dir), manifest_path=str(manifest_path))
    out = str(tmp_path / "run")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            train_mod, "evaluate",
            lambda *a, **k: (0.01, _fake_scores(0.01,
                                                estimable=False)))
        summary = train(_cfg(max_steps=2), train_split, val_split,
                        out, model_overrides=TINY)
    assert summary["status"] == "no_eligible_checkpoint"
    assert not os.path.exists(os.path.join(out, "best.pt"))
    gen_path = str(tmp_path / "gen.npz")
    export_npz(os.path.join(out, "last.pt"), gen_path, seed=7,
               cache_dir=str(cache_dir),
               manifest_path=str(manifest_path))
    with pytest.raises(ValueError, match="checkpoint_role"):
        _score_official(tmp_path, str(manifest_path),
                        str(cache_dir), gen_path)


# --- P1.3 shared UTC eligibility predicate ------------------------------

def _shifted_cache(tmp_path, history_start_ms):
    manifest = _two_symbol_fixture(tmp_path)
    cache = str(tmp_path / "val-w60-causal.npz")
    load_split_windows(str(tmp_path), manifest, "val",
                       cache_path=cache)
    with np.load(cache) as blob:
        arrays = {k: blob[k] for k in blob.files}
    prov = json.loads(bytes(arrays.pop("__provenance_json")).decode())
    for symbol in ("BTCUSDT", "ETHUSDT"):
        delta = history_start_ms - int(
            arrays[f"{symbol}__history_start_ms"][0])
        for suffix in ("__history_start_ms", "__target_start_ms",
                       "__target_end_ms"):
            arrays[symbol + suffix] = arrays[symbol + suffix] + delta
    prov["array_digests"] = {k: array_digest(v)
                             for k, v in sorted(arrays.items())}
    arrays["__provenance_json"] = np.frombuffer(
        json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
    shifted = str(tmp_path / "shifted.npz")
    np.savez_compressed(shifted, **arrays)
    return manifest, shifted


@pytest.mark.parametrize("offset_ms,accepted", [
    (0, False), (1000, False), (2000, True)])
def test_cache_utc_predicate_matches_extraction(tmp_path, offset_ms,
                                                accepted):
    midnight = _epoch_ms("2026-12-21T00:00:00+00:00")
    manifest, cache = _shifted_cache(tmp_path, midnight + offset_ms)
    if accepted:
        windows, _meta = load_split_windows(
            str(tmp_path), manifest, "val", cache_path=cache)
        assert len(windows["BTCUSDT"]) >= 1
    else:
        with pytest.raises(ValueError, match="UTC bounds"):
            load_split_windows(str(tmp_path), manifest, "val",
                               cache_path=cache)


# --- P1.2 frozen campaign manifest preflight ----------------------------

def _preflight_ctx(tmp_path):
    from flowforge.bench.cli import run_benchmark
    from flowforge.bench.preflight import build_campaign_manifest
    manifest = _two_symbol_fixture(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for split in ("train", "val"):
        load_split_windows(
            str(tmp_path), manifest, split,
            cache_path=str(cache_dir / f"{split}-w60-causal.npz"))
    baseline_path = str(tmp_path / "baseline.json")
    report = run_benchmark(str(tmp_path), str(manifest_path),
                           split="val", cache_dir=str(cache_dir))
    with open(baseline_path, "w") as fh:
        fh.write(dumps_strict(report, indent=2) + "\n")
    campaign = build_campaign_manifest(
        str(manifest_path), str(cache_dir), baseline_path, [0, 1])
    campaign_path = str(tmp_path / "campaign.json")
    with open(campaign_path, "w") as fh:
        fh.write(dumps_strict(campaign, indent=2) + "\n")
    return manifest, str(manifest_path), str(cache_dir), \
        baseline_path, campaign, campaign_path


def _run_preflight(ctx):
    from flowforge.bench.preflight import run_preflight
    _m, manifest_path, cache_dir, baseline_path, _c, campaign_path = ctx
    return run_preflight(manifest_path, cache_dir, campaign_path,
                         baseline_path)


def test_preflight_accepts_frozen_campaign(tmp_path, monkeypatch):
    from flowforge.bench import preflight as pf
    monkeypatch.setattr(
        pf.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 10_000_000_000})())
    result = _run_preflight(_preflight_ctx(tmp_path))
    failed = [c for c in result["checks"] if not c["passed"]]
    assert result["passed"], failed


def test_preflight_rejects_edited_protocol_constants(tmp_path,
                                                     monkeypatch):
    from flowforge.bench import preflight as pf
    monkeypatch.setattr(
        pf.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 10_000_000_000})())
    ctx = _preflight_ctx(tmp_path)
    monkeypatch.setitem(pf.REGISTERED_PROTOCOL, "window", 61)
    result = _run_preflight(ctx)
    assert not result["passed"]
    failed = {c["check"] for c in result["checks"] if not c["passed"]}
    assert "frozen_protocol_hash_matches" in failed


def test_preflight_rejects_empty_baseline_score_bodies(tmp_path,
                                                       monkeypatch):
    import hashlib
    from flowforge.bench import preflight as pf
    monkeypatch.setattr(
        pf.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 10_000_000_000})())
    ctx = list(_preflight_ctx(tmp_path))
    report = json.loads(open(ctx[3]).read())
    for symbol in report["results"]:
        for method in report["results"][symbol]:
            report["results"][symbol][method] = {}
    with open(ctx[3], "w") as fh:
        fh.write(dumps_strict(report, indent=2) + "\n")
    # Even with the frozen hash updated to the emptied report,
    # empty score bodies fail.
    campaign = ctx[4]
    campaign["baseline_report_sha256"] = hashlib.sha256(
        open(ctx[3], "rb").read()).hexdigest()
    with open(ctx[5], "w") as fh:
        fh.write(dumps_strict(campaign, indent=2) + "\n")
    result = _run_preflight(tuple(ctx))
    assert not result["passed"]
    failed = {c["check"] for c in result["checks"] if not c["passed"]}
    assert "baseline_report_identity_matches" in failed


def test_preflight_rejects_changed_targets_same_ids(tmp_path,
                                                     monkeypatch):
    from flowforge.bench import preflight as pf
    monkeypatch.setattr(
        pf.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 10_000_000_000})())
    ctx = _preflight_ctx(tmp_path)
    cache = os.path.join(ctx[2], "val-w60-causal.npz")
    with np.load(cache) as blob:
        arrays = {k: blob[k] for k in blob.files}
    prov = json.loads(bytes(arrays.pop("__provenance_json")).decode())
    # Change target values only: ids and regimes preserved, cache
    # redigested so it is internally consistent.
    arrays["BTCUSDT"] = arrays["BTCUSDT"].copy()
    arrays["BTCUSDT"][0, 0, 0] += 1.0
    prov["array_digests"] = {k: array_digest(v)
                             for k, v in sorted(arrays.items())}
    arrays["__provenance_json"] = np.frombuffer(
        json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(cache, **arrays)
    result = _run_preflight(ctx)
    assert not result["passed"]
    failed = {c["check"] for c in result["checks"] if not c["passed"]}
    assert "val_array_fingerprint_matches_frozen" in failed


# --- Stronger early-stopping resume parity ------------------------------

def _stopping_evaluate():
    calls = {"n": 0}
    composites = [0.05, 0.06, 0.07, 0.08, 0.09]

    def evaluate(*args, **kwargs):
        comp = composites[min(calls["n"], len(composites) - 1)]
        calls["n"] += 1
        return comp, _fake_scores(comp)
    return evaluate


def test_early_stopping_resume_parity_same_policy(tmp_path,
                                                   monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=41)
    cfg = _cfg(max_steps=10, patience=2)
    monkeypatch.setattr(train_mod, "evaluate", _stopping_evaluate())
    out_full = str(tmp_path / "full")
    full = train(cfg, train_split, val_split, out_full,
                 model_overrides=TINY)
    # Interrupt immediately before patience expires: best at
    # step 1, stale at step 2, patience 2 not yet reached.
    monkeypatch.setattr(train_mod, "evaluate", _stopping_evaluate())
    out_split = str(tmp_path / "split")
    first = train(_cfg(max_steps=2, patience=2), train_split,
                  val_split, out_split, model_overrides=TINY)
    assert first["steps"] == 2 and first["best_step"] == 1
    resumed = train(cfg, train_split, val_split, out_split,
                    resume=os.path.join(out_split, "last.pt"),
                    model_overrides=TINY)
    assert resumed["steps"] == full["steps"] == 3
    assert resumed["best_step"] == full["best_step"] == 1
    assert resumed["best_val_composite"] == \
        full["best_val_composite"]
    full_last = torch.load(os.path.join(out_full, "last.pt"),
                           weights_only=False)
    split_last = torch.load(os.path.join(out_split, "last.pt"),
                            weights_only=False)
    assert split_last["loss_history"] == full_last["loss_history"]
    assert split_last["batch_index_history"] == \
        full_last["batch_index_history"]
    for key, value in full_last["model"].items():
        assert torch.equal(value, split_last["model"][key]), key
    full_opt = full_last["optimizer"]["state"]
    split_opt = split_last["optimizer"]["state"]
    assert full_opt.keys() == split_opt.keys()
    for pid in full_opt:
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(full_opt[pid][key],
                               split_opt[pid][key])
    def eval_events(out):
        return [(r["step"], r["val_composite"]) for r in
                (json.loads(line) for line in
                 open(os.path.join(out, "heartbeat.jsonl")))
                if r["event"] == "eval"]
    # Split run evaluates step 2 in both attempts; the resumed
    # attempt's evaluation history from step 3 matches the
    # uninterrupted run's stopping evaluation.
    assert eval_events(out_full) == [(1, 0.05), (2, 0.06), (3, 0.07)]
    assert eval_events(out_split)[-1] == (3, 0.07)


def test_resume_extension_carries_registered_best(tmp_path,
                                                   monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=42)
    monkeypatch.setattr(
        train_mod, "evaluate",
        lambda *a, **k: (0.05, _fake_scores(0.05)))
    out = str(tmp_path / "run")
    train(_cfg(max_steps=2), train_split, val_split, out,
          model_overrides=TINY)
    assert os.path.exists(os.path.join(out, "best.pt"))
    # Resume into a fresh directory: inherited best is copied and
    # verified, so the summary's selected checkpoint exists.
    out2 = str(tmp_path / "run2")
    resumed = train(_cfg(max_steps=3), train_split, val_split, out2,
                    resume=os.path.join(out, "last.pt"),
                    model_overrides=TINY)
    assert resumed["best_step"] is not None
    assert os.path.exists(os.path.join(out2, "best.pt"))
    # Without the parent best.pt, resume refuses rather than
    # claiming a selected checkpoint it does not contain.
    os.remove(os.path.join(out, "best.pt"))
    with pytest.raises(ValueError, match="best.pt"):
        train(_cfg(max_steps=3), train_split, val_split,
              str(tmp_path / "run3"),
              resume=os.path.join(out, "last.pt"),
              model_overrides=TINY)
