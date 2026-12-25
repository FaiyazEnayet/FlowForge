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
    _gate_call, _stamp_evidence,
    _identity, _score, _snap, _write_custom_session)
from tests.test_depth_final_audit import (
    TINY, _campaign_ctx, _cfg, _fake_scores, _two_symbol_fixture)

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
        _gate_call(reports, _baseline_report(), [0, 1],
                      candidate_method="flow", registered_sampling_seed=123)
    # Duplicate copies cannot satisfy a one-seed panel either.
    with pytest.raises(ValueError, match="duplicate"):
        _gate_call(reports, _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_identity_missing_symbols():
    cand = _identity()
    del cand["symbols"]
    base = _identity("baselines")
    del base["symbols"]
    with pytest.raises(ValueError, match="symbols is missing"):
        _gate_call([_candidate_report(_good(), identity=cand)],
                      _baseline_report(identity=base), [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_baseline_mode_official():
    with pytest.raises(ValueError, match="scoring_mode"):
        _gate_call([_candidate_report(_good())],
                      _baseline_report(identity=_identity("official")),
                      [0], candidate_method="flow", registered_sampling_seed=123)
    report = _baseline_report()
    report["scoring_mode"] = "official"
    with pytest.raises(ValueError, match="scoring_mode"):
        _gate_call([_candidate_report(_good())], report, [0],
                      candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_stale_score_row_revision():
    good = _good()
    good["BTCUSDT"]["metric_revision"] = "depth-metrics-v1"
    with pytest.raises(ValueError, match="metric_revision"):
        _gate_call([_candidate_report(good)],
                      _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    baselines_report = _baseline_report()
    baselines_report["results"]["ETHUSDT"]["chunk_copy"][
        "metric_revision"] = "depth-metrics-v1"
    with pytest.raises(ValueError, match="metric_revision"):
        _gate_call([_candidate_report(_good())],
                      baselines_report, [0], candidate_method="flow", registered_sampling_seed=123)


def test_gate_rejects_detached_scores_and_identity():
    with pytest.raises(ValueError, match="complete"):
        _gate_call(_good(), _baseline_report(), [0],
                      candidate_method="flow", registered_sampling_seed=123)
    report = _candidate_report(_good())
    report["identity"] = dict(report["identity"],
                              conditioning_hash={"BTCUSDT": "z",
                                                 "ETHUSDT": "c2"})
    with pytest.raises(ValueError, match="detached|conditioning"):
        _gate_call([report], _baseline_report(), [0],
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
            _gate_call([report], _baseline_report(), [0],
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
    cfg = _cfg(max_steps=2)
    ctx = None
    if not exploratory:
        ctx = _campaign_ctx(tmp_path, manifest_path, cache_dir,
                            cfg, sampling_seed=7)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod, "evaluate",
                   lambda *a, **k: (0.05, _fake_scores(0.05)))
        summary = train(cfg, train_split, val_split, out,
                        model_overrides=TINY,
                        campaign=ctx["campaign"] if ctx else None)
    if ctx is not None:
        ctx["registry_path"] = os.path.join(out, "registry.jsonl")
    return manifest, str(manifest_path), str(cache_dir), out, \
        summary, ctx


def _score_official(tmp_path, manifest_path, cache_dir, gen_path,
                    ctx):
    from flowforge.bench.cli import run_benchmark
    return run_benchmark(
        str(tmp_path), manifest_path, split="val",
        cache_dir=cache_dir, synthetic_npz=gen_path, official=True,
        campaign_manifest_path=ctx["campaign_path"],
        evidence_ledger_path=ctx["ledger_path"],
        export_registry_path=ctx.get(
            "registry_path",
            os.path.join(str(tmp_path), "run", "registry.jsonl")))


def test_exploratory_training_cannot_acquire_official_status(tmp_path):
    _m, manifest_path, cache_dir, out, summary, _ctx = \
        _fixture_run(tmp_path, exploratory=True)
    ctx = _campaign_ctx(tmp_path, manifest_path, cache_dir,
                        _cfg(max_steps=2), sampling_seed=7)
    ctx["registry_path"] = os.path.join(out, "registry.jsonl")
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
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)


def test_last_checkpoint_cannot_substitute_for_registered_best(tmp_path):
    _m, manifest_path, cache_dir, out, summary, ctx = \
        _fixture_run(tmp_path)
    assert summary["input_mode"] == "official"
    gen_path = str(tmp_path / "gen-last.npz")
    export_npz(os.path.join(out, "last.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    assert sidecar["checkpoint_role"] == "last"
    with pytest.raises(ValueError, match="checkpoint_role"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)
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
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    report = _score_official(tmp_path, manifest_path, cache_dir,
                             gen_best, ctx)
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
    ctx = _campaign_ctx(tmp_path, manifest_path, cache_dir,
                        _cfg(max_steps=2), sampling_seed=7)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            train_mod, "evaluate",
            lambda *a, **k: (0.01, _fake_scores(0.01,
                                                estimable=False)))
        summary = train(_cfg(max_steps=2), train_split, val_split,
                        out, model_overrides=TINY,
                        campaign=ctx["campaign"])
    assert summary["status"] == "no_eligible_checkpoint"
    assert not os.path.exists(os.path.join(out, "best.pt"))
    gen_path = str(tmp_path / "gen.npz")
    export_npz(os.path.join(out, "last.pt"), gen_path, seed=7,
               cache_dir=str(cache_dir),
               manifest_path=str(manifest_path),
               campaign=ctx["campaign"])
    with pytest.raises(ValueError, match="checkpoint_role"):
        _score_official(tmp_path, str(manifest_path),
                        str(cache_dir), gen_path, ctx)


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
    from flowforge.bench import campaign as campaign_mod
    from flowforge.bench import data as data_mod
    # Mutate the actual constants the protocol is built from,
    # not a detached copy of the protocol dictionary.
    monkeypatch.setattr(data_mod, "WINDOW", 61)
    result = _run_preflight(ctx)
    assert not result["passed"]
    failed = {c["check"] for c in result["checks"] if not c["passed"]}
    assert "frozen_protocol_hash_matches" in failed
    monkeypatch.setattr(data_mod, "WINDOW", 60)
    # The gate threshold itself is inside the frozen protocol:
    # relaxing it to 0% changes the protocol hash.
    monkeypatch.setattr(campaign_mod, "RELATIVE_IMPROVEMENT", 0.0)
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


def test_early_stopping_resume_parity_same_config(tmp_path,
                                                  monkeypatch):
    """Interrupt and resume under the identical scientific
    configuration: same max_steps, patience, schedule. Full
    optimizer state (param groups and moments) must match."""
    train_split, val_split = fixture_windows(n=32, seed=41)
    cfg = _cfg(max_steps=10, patience=2)
    monkeypatch.setattr(train_mod, "evaluate", _stopping_evaluate())
    out_full = str(tmp_path / "full")
    full = train(cfg, train_split, val_split, out_full,
                 model_overrides=TINY)
    # Interrupt at the step-3 evaluation, before patience
    # expires, without changing any configuration value.
    calls = {"n": 0}
    composites = [0.05, 0.06, 0.07]

    def interrupting(*args, **kwargs):
        comp = composites[min(calls["n"], 2)]
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return comp, _fake_scores(comp)

    monkeypatch.setattr(train_mod, "evaluate", interrupting)
    out_split = str(tmp_path / "split")
    with pytest.raises(KeyboardInterrupt):
        train(cfg, train_split, val_split, out_split,
              model_overrides=TINY)
    # Resumed attempt continues the composite sequence at step 3.
    monkeypatch.setattr(
        train_mod, "evaluate",
        lambda *a, **k: (0.07, _fake_scores(0.07)))
    resumed = train(cfg, train_split, val_split, out_split,
                    resume=os.path.join(out_split, "last.pt"),
                    model_overrides=TINY)
    assert resumed["steps"] == full["steps"] == 3
    assert resumed["best_step"] == full["best_step"] == 1
    assert resumed["best_val_composite"] == \
        full["best_val_composite"]
    assert resumed["experiment_id"] == full["experiment_id"]
    full_last = torch.load(os.path.join(out_full, "last.pt"),
                           weights_only=False)
    split_last = torch.load(os.path.join(out_split, "last.pt"),
                            weights_only=False)
    assert split_last["loss_history"] == full_last["loss_history"]
    assert split_last["batch_index_history"] == \
        full_last["batch_index_history"]
    for key, value in full_last["model"].items():
        assert torch.equal(value, split_last["model"][key]), key
    full_opt, split_opt = full_last["optimizer"], \
        split_last["optimizer"]
    assert full_opt["param_groups"] == split_opt["param_groups"]
    assert full_opt["state"].keys() == split_opt["state"].keys()
    for pid in full_opt["state"]:
        assert set(full_opt["state"][pid]) == \
            set(split_opt["state"][pid])
        for key, value in full_opt["state"][pid].items():
            other = split_opt["state"][pid][key]
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, other), (pid, key)
            else:
                assert value == other, (pid, key)
    assert split_last["scaler"] == full_last["scaler"]

    def eval_events(out):
        return [(r["step"], r["val_composite"]) for r in
                (json.loads(line) for line in
                 open(os.path.join(out, "heartbeat.jsonl")))
                if r["event"] == "eval"]
    assert eval_events(out_full) == [(1, 0.05), (2, 0.06),
                                     (3, 0.07)]
    assert eval_events(out_split)[-1] == (3, 0.07)


def test_resume_extension_inherited_best_identity(tmp_path,
                                                  monkeypatch):
    train_split, val_split = fixture_windows(n=32, seed=42)
    monkeypatch.setattr(
        train_mod, "evaluate",
        lambda *a, **k: (0.05, _fake_scores(0.05)))
    out = str(tmp_path / "run")
    first = train(_cfg(max_steps=2), train_split, val_split, out,
                  model_overrides=TINY)
    assert os.path.exists(os.path.join(out, "best.pt"))
    # Extension into a fresh directory inherits the selected
    # checkpoint under its original experiment identity, and
    # the inherited best exports under that identity.
    out2 = str(tmp_path / "run2")
    resumed = train(_cfg(max_steps=3), train_split, val_split,
                    out2, resume=os.path.join(out, "last.pt"),
                    model_overrides=TINY)
    assert resumed["experiment_id"] != first["experiment_id"]
    assert resumed["selected_experiment_id"] == \
        first["experiment_id"]
    assert resumed["best_step"] == first["best_step"]
    selection = json.loads(
        open(os.path.join(out2, "selection.json")).read())
    assert selection["experiment_id"] == first["experiment_id"]
    assert selection["summary_experiment_id"] == \
        resumed["experiment_id"]
    gen_path = str(tmp_path / "gen-inherited.npz")
    export_npz(os.path.join(out2, "best.pt"), gen_path,
               n_per_symbol=4, fixture=True, fixture_n=32,
               fixture_seed=42)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    assert sidecar["experiment_id"] == first["experiment_id"]
    assert sidecar["checkpoint_role"] == "best"
    # An already-present but mismatched best.pt is verified,
    # never trusted by presence.
    out3 = tmp_path / "run3"
    out3.mkdir()
    blob = torch.load(os.path.join(out, "last.pt"),
                      weights_only=False)
    blob["checkpoint_role"] = "best"
    torch.save(blob, out3 / "best.pt")
    with pytest.raises(ValueError, match="inherited best"):
        train(_cfg(max_steps=3), train_split, val_split,
              str(out3), resume=os.path.join(out, "last.pt"),
              model_overrides=TINY)
    # Without the parent best.pt, resume refuses rather than
    # claiming a selected checkpoint it does not contain.
    os.remove(os.path.join(out, "best.pt"))
    with pytest.raises(ValueError, match="best.pt"):
        train(_cfg(max_steps=3), train_split, val_split,
              str(tmp_path / "run4"),
              resume=os.path.join(out, "last.pt"),
              model_overrides=TINY)


# --- Fourth audit: campaign-authoritative admission -------------------

def test_gate_rejects_same_experiment_under_two_seed_labels():
    reports = [_candidate_report(_good(), seed=0),
               _candidate_report(_good(), seed=1,
                                 experiment_id="exp-0",
                                 attempt_id="attempt-0",
                                 lineage_id="lin-0",
                                 checkpoint_sha256=f"{1:064x}")]
    with pytest.raises(ValueError, match="repeated"):
        _gate_call(reports, _baseline_report(), [0, 1],
                   candidate_method="flow",
                   registered_sampling_seed=123)


@pytest.mark.parametrize("bad_seed", [None, False, 123.0, "123"])
def test_gate_rejects_non_integer_sampling_seed(bad_seed):
    report = _candidate_report(_good(), sampling_seed=bad_seed)
    with pytest.raises(ValueError, match="sampling_seed|seed"):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)


@pytest.mark.parametrize("bad_seed", [True, 0.0, "0", None])
def test_gate_rejects_non_integer_training_seed(bad_seed):
    report = _candidate_report(_good(), seed=bad_seed)
    with pytest.raises(ValueError):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)


def test_gate_rejects_baseline_without_training_identity():
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [_candidate_report(_good())], baseline, [0])
    report = _candidate_report(_good())
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    del baseline["train_identity"]
    with pytest.raises(ValueError,
                       match="train_identity|approved baseline"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")


@pytest.mark.parametrize("field", ["array_digests",
                                   "checkpoint_step",
                                   "selection_digest",
                                   "config_hash", "attempt_id"])
def test_gate_rejects_minimal_candidate_schema(field):
    report = _candidate_report(_good())
    del report["synthetic_sidecar"][field]
    with pytest.raises(ValueError, match=field):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)


def test_gate_genuine_distinct_panel_passes():
    reports = [_candidate_report(_good(), seed=seed)
               for seed in range(3)]
    decision = _gate_call(reports, _baseline_report(), [0, 1, 2],
                          candidate_method="flow",
                          registered_sampling_seed=123)
    assert decision["passed"] and decision["official"] is True
    assert decision["campaign_hash"]
    assert decision["registered_seeds"] == [0, 1, 2]


def test_gate_campaign_panel_cannot_be_shrunk_by_caller():
    # Campaign approved for seeds 0-9; one favorable report and
    # no caller panel argument exists to shrink it.
    report = _candidate_report(_good(), seed=0)
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, list(range(10)))
    with pytest.raises(ValueError, match="registered panel"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")
    params = inspect.signature(evaluate_gate).parameters
    assert "registered_seeds" not in params
    assert "registered_sampling_seed" not in params


def test_gate_rejects_edited_report_absent_from_ledger():
    report = _candidate_report(_good())
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    report["results"]["BTCUSDT"]["synthetic"]["composite"] = 0.001
    with pytest.raises(ValueError, match="evidence ledger"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")


def test_gate_rejects_subset_selected_config():
    from flowforge.bench.campaign import (
        DEFAULT_EXPERIMENT_CONFIG, DEFAULT_MODEL_CONFIGS,
        experiment_config_hash)
    subset_cfg = dict(DEFAULT_EXPERIMENT_CONFIG, seed=0,
                      eval_windows=512)
    subset_hash = experiment_config_hash(
        "flow", subset_cfg, DEFAULT_MODEL_CONFIGS["flow"])
    report = _candidate_report(_good(), config_hash=subset_hash)
    with pytest.raises(ValueError, match="config_hash"):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)


def test_post_export_sidecar_role_edit_rejected(tmp_path):
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = str(tmp_path / "gen-last.npz")
    export_npz(os.path.join(out, "last.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    sidecar["checkpoint_role"] = "best"
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError,
                       match="selection|checkpoint_role"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)
    # Editing the genuine best export's step also disagrees
    # with the independent selection artifact.
    gen_best = str(tmp_path / "gen-best.npz")
    export_npz(os.path.join(out, "best.pt"), gen_best, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    sidecar = json.loads(open(gen_best + ".manifest.json").read())
    sidecar["checkpoint_step"] += 1
    with open(gen_best + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError, match="selection"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_best, ctx)


def test_exploratory_plus_manifest_rejected_everywhere(tmp_path):
    from flowforge.depth_models.data import load_train_val
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    with pytest.raises(ValueError, match="contradictory"):
        load_train_val(cache_dir=cache_dir,
                       manifest_path=manifest_path,
                       exploratory=True)
    with pytest.raises(ValueError, match="contradictory"):
        load_train_val(data_root=str(tmp_path),
                       manifest_path=manifest_path,
                       exploratory=True)
    with pytest.raises(ValueError, match="contradictory"):
        export_npz(os.path.join(out, "best.pt"),
                   str(tmp_path / "gen.npz"), seed=7,
                   cache_dir=cache_dir,
                   manifest_path=manifest_path, exploratory=True,
                   campaign=ctx["campaign"])


def test_scorer_rejects_cache_failing_preflight(tmp_path):
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = str(tmp_path / "gen.npz")
    export_npz(os.path.join(out, "best.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    # Change validation targets, redigest cache internally:
    # preflight fingerprint fails, so official scoring must too.
    cache = os.path.join(cache_dir, "val-w60-causal.npz")
    with np.load(cache) as blob:
        arrays = {k: blob[k] for k in blob.files}
    from flowforge.bench.data import array_digest
    prov = json.loads(bytes(arrays.pop("__provenance_json")).decode())
    arrays["BTCUSDT"] = arrays["BTCUSDT"].copy()
    arrays["BTCUSDT"][0, 0, 0] += 1.0
    prov["array_digests"] = {k: array_digest(v)
                             for k, v in sorted(arrays.items())}
    arrays["__provenance_json"] = np.frombuffer(
        json.dumps(prov, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(cache, **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)


def test_campaign_training_rejects_subset_selection(tmp_path):
    from flowforge.depth_models.data import load_train_val
    _m, manifest_path, cache_dir, _out, _summary, ctx = \
        _fixture_run(tmp_path)
    train_split, val_split = load_train_val(
        cache_dir=cache_dir, manifest_path=manifest_path)
    with pytest.raises(ValueError, match="registered campaign"):
        train(_cfg(max_steps=2, eval_windows=4), train_split,
              val_split, str(tmp_path / "subset-run"),
              model_overrides=TINY, campaign=ctx["campaign"])


def test_split_ancestry_rejects_reversed_and_fabricated(tmp_path):
    from flowforge.depth_models.data import (
        load_train_val, split_ancestry)
    _m, manifest_path, cache_dir, _out, _summary, _ctx = \
        _fixture_run(tmp_path)
    train_split, val_split = load_train_val(
        cache_dir=cache_dir, manifest_path=manifest_path)
    with pytest.raises(ValueError, match="provenance|reversed"):
        split_ancestry(val_split, train_split)
    fabricated = {
        symbol: {"windows": entry["windows"],
                 "regimes": entry["regimes"],
                 "input_mode": "official",
                 "manifest_sha256": "a" * 64}
        for symbol, entry in train_split.items()}
    with pytest.raises(ValueError, match="provenance"):
        split_ancestry(fabricated, val_split)


# --- Self-check: type confusion, schema looseness, replay -------------

def test_strict_json_rejects_duplicate_keys_and_overflow():
    from flowforge.bench.strict_json import loads_strict
    with pytest.raises(ValueError, match="duplicate"):
        loads_strict('{"seed": 0, "seed": 1}')
    with pytest.raises(ValueError, match="non-finite|non-strict"):
        loads_strict('{"x": 1e999}')
    with pytest.raises(ValueError, match="non-strict"):
        loads_strict('{"x": NaN}')


def test_gate_rejects_unknown_fields_everywhere():
    report = _candidate_report(_good())
    report["synthetic_sidecar"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)
    report = _candidate_report(_good())
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    campaign["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")
    report = _candidate_report(_good())
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    selections[0]["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")
    report = _candidate_report(_good())
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    ledger[0]["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")


def test_gate_rejects_replayed_report_and_ledger():
    report = _candidate_report(_good())
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    with pytest.raises(ValueError, match="duplicate|repeated"):
        evaluate_gate([report, copy.deepcopy(report)], baseline,
                      campaign, ledger, selections,
                      candidate_method="flow")
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_gate([report], baseline, campaign,
                      ledger + ledger, selections,
                      candidate_method="flow")


def test_campaign_config_type_confusion_rejected():
    from flowforge.bench.campaign import campaign_problems
    report = _candidate_report(_good())
    campaign, _l, _s = _stamp_evidence(
        [report], _baseline_report(), [0])
    for key, value in (("eval_windows", True),
                       ("max_steps", 8000.0),
                       ("lr", "0.0002"),
                       ("patience", 0),
                       ("seed", False)):
        mutated = copy.deepcopy(campaign)
        mutated["experiments"][0]["config"][key] = value
        assert campaign_problems(mutated), (key, value)
    mutated = copy.deepcopy(campaign)
    mutated["sampling_seed"] = True
    assert campaign_problems(mutated)


def test_aggregate_rejects_bool_seed():
    entry = {"seed": True, "scores": _good()}
    with pytest.raises(ValueError, match="non-integer"):
        aggregate_seed_results([entry], [1])


def test_model_override_and_config_drift_rejected(tmp_path):
    from flowforge.depth_models.models import build_model
    with pytest.raises(ValueError, match="unknown"):
        build_model("flow", channels=32, bogus=1)
    from flowforge.depth_models.train import _cfg_from_args
    config_path = tmp_path / "cfg.json"
    config_path.write_text('{"max_steps": 2, "bogus": 1}')
    args = type("A", (), {"config": str(config_path),
                          "arch": "flow"})()
    with pytest.raises(ValueError, match="unknown"):
        _cfg_from_args(args)


def test_campaign_defaults_match_training_defaults():
    from flowforge.bench.campaign import (
        DEFAULT_EXPERIMENT_CONFIG, DEFAULT_MODEL_CONFIGS,
        EXPERIMENT_CONFIG_KEYS)
    from flowforge.depth_models.models import build_model
    assert set(EXPERIMENT_CONFIG_KEYS) == set(DEFAULTS)
    assert DEFAULT_EXPERIMENT_CONFIG == DEFAULTS
    for arch in ("flow", "transformer"):
        assert build_model(arch).config() == \
            DEFAULT_MODEL_CONFIGS[arch]


def test_end_to_end_campaign_gate_admission(tmp_path):
    """Train, export, score, and gate one registered seed
    through the real artifacts; numerical outcome aside, the
    decision is official and campaign-bound."""
    from flowforge.bench.campaign import load_ledger, load_selection
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = str(tmp_path / "gen.npz")
    export_npz(os.path.join(out, "best.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    report = _score_official(tmp_path, manifest_path, cache_dir,
                             gen_path, ctx)
    ledger = load_ledger(ctx["ledger_path"])
    assert len(ledger) == 1
    selection = load_selection(gen_path + ".selection.json")
    decision = evaluate_gate(
        [report], ctx["baseline_report"], ctx["campaign"],
        ledger, [selection], candidate_method="flow")
    assert decision["official"] is True
    assert decision["campaign_hash"] == report["campaign_hash"]
    assert decision["registered_seeds"] == [0]
    assert decision["decision"] in ("scale", "do_not_scale")
    # The scorer verified the export receipt in the run
    # registry and bound its digest into report and ledger.
    assert report["export_receipt_digest"]
    assert ledger[0]["export_receipt_digest"] == \
        report["export_receipt_digest"]


# --- Fifth audit: live protocol, export receipt, actual arrays -------

def test_gate_rejects_live_protocol_drift_before_decision(monkeypatch):
    from flowforge.bench import campaign as campaign_mod
    from flowforge.bench import data as data_mod
    from flowforge.bench.campaign import campaign_problems
    # Narrow miss under the frozen 5 percent rule.
    scores = {"BTCUSDT": _score(0.0195), "ETHUSDT": _score(0.06)}
    report = _candidate_report(scores)
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    decision = evaluate_gate([report], baseline, campaign,
                             ledger, selections,
                             candidate_method="flow")
    assert decision["decision"] == "do_not_scale"
    # Relaxing the live threshold must not flip the identical
    # campaign, reports, ledger, and selections to scale: the
    # frozen protocol no longer matches the live decision rule.
    monkeypatch.setattr(campaign_mod, "RELATIVE_IMPROVEMENT", 0.0)
    assert any("live protocol differs" in p
               for p in campaign_problems(campaign))
    with pytest.raises(ValueError, match="live protocol differs"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")
    monkeypatch.setattr(campaign_mod, "RELATIVE_IMPROVEMENT", 0.05)
    # Any live protocol constant drift is caught the same way.
    monkeypatch.setattr(data_mod, "WINDOW", 61)
    with pytest.raises(ValueError, match="live protocol differs"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")


def test_gate_rejects_gen_steps_drift_and_receipt_digest_edit():
    report = _candidate_report(_good(), gen_steps=999)
    with pytest.raises(ValueError, match="gen_steps"):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)
    report = _candidate_report(_good())
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    report["export_receipt_digest"] = "b2" * 32
    with pytest.raises(ValueError, match="evidence ledger"):
        evaluate_gate([report], baseline, campaign, ledger,
                      selections, candidate_method="flow")
    report = _candidate_report(_good())
    del report["export_receipt_digest"]
    with pytest.raises(ValueError, match="export_receipt_digest"):
        _gate_call([report], _baseline_report(), [0],
                   candidate_method="flow",
                   registered_sampling_seed=123)


def _export_best(tmp_path, out, cache_dir, manifest_path, ctx,
                 name="gen.npz"):
    gen_path = str(tmp_path / name)
    export_npz(os.path.join(out, "best.pt"), gen_path, seed=7,
               cache_dir=cache_dir, manifest_path=manifest_path,
               campaign=ctx["campaign"])
    return gen_path


def test_substituted_arrays_updated_sidecar_digests_rejected(tmp_path):
    from flowforge.bench.data import (
        array_digest, load_manifest, load_split_windows)
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = _export_best(tmp_path, out, cache_dir,
                            manifest_path, ctx)
    # Genuine export scores; receipt retained in run registry.
    report = _score_official(tmp_path, manifest_path, cache_dir,
                             gen_path, ctx)
    assert report["export_receipt_digest"]
    # Substitute validation target arrays and update only the
    # sidecar digests: campaign and selection untouched.
    manifest = load_manifest(manifest_path)
    val_windows, _meta = load_split_windows(
        str(tmp_path), manifest, "val",
        cache_path=os.path.join(cache_dir, "val-w60-causal.npz"))
    arrays = {s: val_windows[s].astype(np.float32)
              for s in val_windows}
    np.savez_compressed(gen_path, **arrays)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    sidecar["array_digests"] = {s: array_digest(arrays[s])
                                for s in arrays}
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError, match="export receipt"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)


def test_edited_gen_steps_and_selection_copy_rejected(tmp_path):
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = _export_best(tmp_path, out, cache_dir,
                            manifest_path, ctx)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    sidecar["gen_steps"] = 999
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError, match="gen_steps|export receipt"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)
    # Consistent edit of selection copy plus sidecar selection
    # digest still disagrees with the retained receipt.
    gen_path = _export_best(tmp_path, out, cache_dir,
                            manifest_path, ctx, name="gen2.npz")
    from flowforge.bench.campaign import selection_digest
    selection = json.loads(
        open(gen_path + ".selection.json").read())
    selection["data_fingerprint"] = dict(
        selection["data_fingerprint"], train="0" * 64)
    with open(gen_path + ".selection.json", "w") as fh:
        json.dump(selection, fh)
    sidecar = json.loads(open(gen_path + ".manifest.json").read())
    sidecar["data_fingerprint"] = selection["data_fingerprint"]
    sidecar["selection_digest"] = selection_digest(selection)
    with open(gen_path + ".manifest.json", "w") as fh:
        json.dump(sidecar, fh)
    with pytest.raises(ValueError, match="export receipt"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx)


def test_export_receipt_missing_conflicting_and_replayed(tmp_path):
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    gen_path = _export_best(tmp_path, out, cache_dir,
                            manifest_path, ctx)
    registry_path = ctx["registry_path"]
    lines = open(registry_path).read().splitlines()
    receipt_lines = [line for line in lines
                     if '"export_receipt"' in line]
    assert len(receipt_lines) == 1
    # Missing receipt: registry without the export record.
    stripped = tmp_path / "registry-stripped.jsonl"
    stripped.write_text("\n".join(
        line for line in lines
        if '"export_receipt"' not in line) + "\n")
    ctx_missing = dict(ctx, registry_path=str(stripped))
    with pytest.raises(ValueError, match="no export receipt"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx_missing)
    # Identical duplicate receipt lines are idempotent.
    duplicated = tmp_path / "registry-duplicated.jsonl"
    duplicated.write_text("\n".join(lines + receipt_lines) + "\n")
    ctx_dup = dict(ctx, registry_path=str(duplicated),
                   ledger_path=str(tmp_path / "ledger-dup.jsonl"))
    report = _score_official(tmp_path, manifest_path, cache_dir,
                             gen_path, ctx_dup)
    assert report["scoring_mode"] == "official"
    # Conflicting second receipt under the same identity.
    receipt = json.loads(receipt_lines[0])
    receipt["array_digests"] = {"BTCUSDT": "0" * 64,
                                "ETHUSDT": "1" * 64}
    conflicting = tmp_path / "registry-conflicting.jsonl"
    conflicting.write_text(
        "\n".join(lines + [json.dumps(receipt)]) + "\n")
    ctx_conf = dict(ctx, registry_path=str(conflicting))
    with pytest.raises(ValueError,
                       match="conflicting export receipts"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx_conf)
    # Replay under another campaign hash does not match the
    # official export identity.
    receipt = json.loads(receipt_lines[0])
    receipt["campaign_hash"] = "2" * 64
    replayed = tmp_path / "registry-replayed.jsonl"
    replayed.write_text("\n".join(
        [line for line in lines if '"export_receipt"' not in line]
        + [json.dumps(receipt)]) + "\n")
    ctx_replay = dict(ctx, registry_path=str(replayed))
    with pytest.raises(ValueError, match="no export receipt"):
        _score_official(tmp_path, manifest_path, cache_dir,
                        gen_path, ctx_replay)


def test_second_different_export_refused_at_export(tmp_path):
    _m, manifest_path, cache_dir, out, _summary, ctx = \
        _fixture_run(tmp_path)
    _export_best(tmp_path, out, cache_dir, manifest_path, ctx)
    # Identical re-export is idempotent.
    _export_best(tmp_path, out, cache_dir, manifest_path, ctx,
                 name="gen-again.npz")
    # Editing the checkpoint generation steps (stored config
    # hash unchanged) is refused against the registered config.
    blob = torch.load(os.path.join(out, "best.pt"),
                      weights_only=False)
    blob["config"] = dict(blob["config"], gen_steps=999)
    drifted = os.path.join(out, "drifted-best.pt")
    torch.save(blob, drifted)
    with pytest.raises(ValueError, match="drifts|gen_steps"):
        export_npz(drifted, str(tmp_path / "gen-drift.npz"),
                   seed=7, cache_dir=cache_dir,
                   manifest_path=manifest_path,
                   campaign=ctx["campaign"])


def test_training_admission_recomputes_actual_arrays(tmp_path):
    from flowforge.depth_models.data import (
        load_train_val, split_fingerprint)
    from flowforge.depth_models.models import build_model
    from flowforge.depth_models.train import _campaign_admission
    _m, manifest_path, cache_dir, _out, _summary, ctx = \
        _fixture_run(tmp_path)
    cfg = _cfg(max_steps=2)
    cfg["arch"] = "flow"
    model_config = build_model("flow", **TINY).config()
    manifest_sha = ctx["campaign"]["split_manifest_sha256"]

    def admission(train_split, val_split):
        return _campaign_admission(
            ctx["campaign"], cfg, model_config, "official",
            manifest_sha, train_split, val_split)

    train_split, val_split = load_train_val(
        cache_dir=cache_dir, manifest_path=manifest_path)
    approved, _ = admission(train_split, val_split)
    assert approved
    mutations = []
    for split_name in ("train", "val"):
        for field in ("regimes", "windows", "window_ids",
                      "conditioning_hash",
                      "ordered_window_ids_hash"):
            mutations.append((split_name, field))
    for split_name, field in mutations:
        train_split, val_split = load_train_val(
            cache_dir=cache_dir, manifest_path=manifest_path)
        split = train_split if split_name == "train" else val_split
        entry = split["BTCUSDT"]
        if field in ("regimes", "windows"):
            entry[field] = entry[field].copy()
            entry[field].flat[0] += 123.0
        elif field == "window_ids":
            entry[field] = list(entry[field])
            entry[field][0] = entry[field][0] + "-altered"
        else:
            entry[field] = "0" * 64
        with pytest.raises(ValueError):
            admission(train_split, val_split)
        if field in ("window_ids", "conditioning_hash",
                      "ordered_window_ids_hash"):
            with pytest.raises(ValueError):
                split_fingerprint(split)


# --- Sixth audit: independently mutable imported bindings -----------

def test_gate_local_comparator_rebinding_cannot_flip_decision(
        monkeypatch):
    from flowforge.bench import campaign as campaign_mod
    from flowforge.bench import gate as gate_mod
    # Narrow miss under the frozen rule (audit fixture).
    scores = {"BTCUSDT": _score(0.0195), "ETHUSDT": _score(0.069)}
    report = _candidate_report(scores)
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    args = ([report], baseline, campaign, ledger, selections,
            "flow")
    assert evaluate_gate(*args)["decision"] == "do_not_scale"
    # The gate holds no comparator binding of its own: creating
    # one by rebinding the gate module cannot influence the
    # decision, and the frozen protocol is unchanged.
    assert not hasattr(gate_mod, "PRIMARY_RETRIEVAL")
    monkeypatch.setattr(gate_mod, "PRIMARY_RETRIEVAL", "chunk_copy",
                        raising=False)
    assert campaign_mod.protocol_hash() == campaign["protocol_hash"]
    assert evaluate_gate(*args)["decision"] == "do_not_scale"
    # Rebinding the authoritative comparator instead changes the
    # live protocol and is rejected before any decision.
    monkeypatch.setattr(campaign_mod, "PRIMARY_RETRIEVAL",
                        "chunk_copy")
    assert campaign_mod.protocol_hash() != campaign["protocol_hash"]
    with pytest.raises(ValueError, match="live protocol differs"):
        evaluate_gate(*args)


def test_no_imported_bindings_in_official_modules():
    # Every intra-package reference in the bench and depth-model
    # modules goes through the authoritative module object, so
    # no module holds a separately rebindable copy of a decision
    # constant, revision, schema field set, or admission
    # function. Package __init__ re-exports are public API only;
    # no official-path code reads them.
    import ast
    import glob
    offenders = []
    for path in sorted(
            glob.glob("flowforge/bench/*.py")
            + glob.glob("flowforge/depth_models/*.py")):
        if path.endswith(("__init__.py", "__main__.py")):
            continue
        tree = ast.parse(open(path).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                # Module imports (from . import data as data_mod)
                # are the sanctioned form; importing names out of
                # a module creates the rebindable copy.
                if any(not (a.asname or a.name).endswith("_mod")
                       for a in node.names):
                    offenders.append(
                        f"{path}:{node.lineno} from-import "
                        f"{node.module}")
    assert offenders == []


def test_authoritative_constant_drift_rejected(monkeypatch):
    from flowforge.bench import campaign as campaign_mod
    from flowforge.bench import data as data_mod
    from flowforge.bench import metrics as metrics_mod
    report = _candidate_report(_good())
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    drift = [
        (campaign_mod, "PRIMARY_RETRIEVAL", "chunk_copy"),
        (campaign_mod, "AUXILIARY_BASELINE", "chunk_copy"),
        (campaign_mod, "CHUNK_COPY_BASELINE", "persistence"),
        (campaign_mod, "REQUIRED_BASELINES", ("chunk_copy",)),
        (campaign_mod, "BEAT_BASELINES", ("chunk_copy",)),
        (campaign_mod, "ESTIMABLE_BASELINES", ("chunk_copy",)),
        (campaign_mod, "NONINFERIOR_COMPONENTS", ("temporal",)),
        (campaign_mod, "IDENTITY_HASH_MAPS", ()),
        (campaign_mod, "REQUIRED_SYMBOLS", ("BTCUSDT",)),
        (campaign_mod, "CANDIDATE_ARCHS", ("flow",)),
        (campaign_mod, "EXPECTED_SPLIT", "train"),
        (campaign_mod, "RELATIVE_IMPROVEMENT", 0.0),
        (campaign_mod, "SIDECAR_REQUIRED_FIELDS", ()),
        (campaign_mod, "CAMPAIGN_SCHEMA", "other"),
        (campaign_mod, "RESUME_MUTABLE_KEYS", ()),
        (data_mod, "WINDOW", 61),
        (data_mod, "N_FEATURES", 13),
        (data_mod, "HISTORY", 61),
        (data_mod, "FEATURE_NAMES", data_mod.FEATURE_NAMES[::-1]),
        (data_mod, "FLOW_FEATURES", ()),
        (data_mod, "REGIME_NAMES", data_mod.REGIME_NAMES[::-1]),
        (data_mod, "MAX_EVENT_GAP_MS", 1),
        (data_mod, "EXTRACTION_REVISION", "other"),
        (data_mod, "PROVENANCE_SCHEMA", "other"),
        (data_mod, "SPLIT_UTC_DATES", {"val": ("2026-12-22",)}),
        (metrics_mod, "METRIC_REVISION", "other"),
        (metrics_mod, "SCORE_COMPONENTS", ("composite",)),
        (metrics_mod, "ACF_LAGS", (1,)),
        (metrics_mod, "ACF_SERIES", ()),
        (metrics_mod, "MIN_RESPONSE_OBS", 1),
    ]
    for module, name, bad in drift:
        with monkeypatch.context() as mp:
            mp.setattr(module, name, bad)
            assert campaign_mod.protocol_hash() != \
                campaign["protocol_hash"], name
            assert any("live protocol differs" in p for p in
                       campaign_mod.campaign_problems(campaign)), name


def test_decision_containers_are_immutable():
    from flowforge.bench import campaign as campaign_mod
    from flowforge.bench import data as data_mod
    with pytest.raises(TypeError):
        campaign_mod.DEFAULT_EXPERIMENT_CONFIG["gen_steps"] = 999
    with pytest.raises(TypeError):
        campaign_mod.DEFAULT_MODEL_CONFIGS["flow"]["channels"] = 1
    with pytest.raises(TypeError):
        campaign_mod.BASELINE_CONDITIONING["chunk_copy"] = "x"
    with pytest.raises(TypeError):
        data_mod.SPLIT_UTC_DATES["val"] = ("2026-12-22",)
    with pytest.raises(TypeError):
        train_mod.DEFAULTS["gen_steps"] = 999
    # The train alias is the authoritative mapping itself.
    assert train_mod.DEFAULTS is \
        campaign_mod.DEFAULT_EXPERIMENT_CONFIG


def test_importer_local_rebinding_has_no_effect(monkeypatch):
    import flowforge.bench as bench_pkg
    from flowforge.bench import cli as cli_mod
    from flowforge.bench import gate as gate_mod
    from flowforge.bench import preflight as preflight_mod
    scores = {"BTCUSDT": _score(0.0195), "ETHUSDT": _score(0.069)}
    report = _candidate_report(scores)
    baseline = _baseline_report()
    campaign, ledger, selections = _stamp_evidence(
        [report], baseline, [0])
    args = ([report], baseline, campaign, ledger, selections,
            "flow")
    assert evaluate_gate(*args)["decision"] == "do_not_scale"
    # Names that used to be imported copies in these modules.
    for module, name, bad in [
            (gate_mod, "REQUIRED_BASELINES", ("chunk_copy",)),
            (gate_mod, "RELATIVE_IMPROVEMENT", 0.0),
            (gate_mod, "campaign_problems", lambda c: []),
            (cli_mod, "WINDOW", 61),
            (cli_mod, "verify_export_receipt", lambda *a, **k: []),
            (preflight_mod, "campaign_problems", lambda c: []),
            (train_mod, "campaign_problems", lambda c: []),
            (train_mod, "DEFAULTS", {"gen_steps": 999}),
            (bench_pkg, "WINDOW", 61)]:
        monkeypatch.setattr(module, name, bad, raising=False)
    assert evaluate_gate(*args)["decision"] == "do_not_scale"


def test_decision_defaults_resolve_at_call_time():
    # Default arguments must not capture decision constants at
    # function definition time.
    from flowforge.bench.data import (
        load_split_windows, make_causal_windows, make_windows,
        validate_cache_blob)
    from flowforge.depth_models.models import (
        FlowMatchingGenerator, TransformerGenerator)
    from flowforge.depth_models.train import generate_windows
    for func, params in [
            (make_windows, ("window",)),
            (make_causal_windows, ("window", "history")),
            (validate_cache_blob, ("window",)),
            (load_split_windows, ("window",)),
            (generate_windows, ("gen_steps",)),
            (FlowMatchingGenerator.__init__,
             ("channels", "blocks", "cond_dim")),
            (TransformerGenerator.__init__,
             ("d_model", "layers", "heads", "cond_dim"))]:
        signature = inspect.signature(func)
        for param in params:
            assert signature.parameters[param].default is None, \
                (func.__name__, param)
