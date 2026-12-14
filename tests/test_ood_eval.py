"""C05 part 1: multi-session OOD protocol fixture tests.

Every numeric expectation is a hand-computed known answer or an
independent brute-force oracle written in this file; none of it
shares code with flowforge/ood.py. Fixture sessions and windows are
synthetic: numbers here are not comparable to published real-data
numbers, and no OOD performance claim is made in part 1.
"""

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from flowforge.data import FEATURE_NAMES, N_FEATURES, WINDOW
from flowforge.ood import (MIN_DAYS, OODHoldout, SessionRecord,
                           build_ood_manifest, causal_regime_labels,
                           config_sha256, fit_regime_thresholds,
                           inventory_sessions,
                           nearest_neighbor_memorization, ood_report,
                           plan_ood_split, subgroup_fidelity,
                           validate_sessions, verify_ood_manifest)


def _ms(day, hour=12):
    dt = datetime(2026, 1, day, hour, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _sessions(n_days, per_day=1):
    out = []
    for d in range(1, n_days + 1):
        for k in range(per_day):
            t0 = _ms(d, hour=2 + 4 * k)
            out.append(SessionRecord(
                session_id=f"session-day{d:02d}-{k}", symbol="BTCUSDT",
                t0_ms=t0, t1_ms=t0 + 30 * 60 * 1000,
                n_trades=1000 * d, n_quotes=17900))
    return out


def test_stage3_flowforge_05_part_1_day_disjoint_plan():
    sessions = _sessions(26)
    plan = plan_ood_split(sessions)
    # hand-computed from the default fractions on 26 days:
    # val/test round(0.15*26)=4, ood round(0.16*26)=4, train rest=14
    assert {k: len(v["days"]) for k, v in plan.items()} == {
        "train": 14, "val": 4, "test": 4, "ood": 4}
    days = [d for v in plan.values() for d in v["days"]]
    ids = [i for v in plan.values() for i in v["session_ids"]]
    assert len(days) == len(set(days)) == 26
    assert len(ids) == len(set(ids)) == 26
    # chronological: OOD is strictly the latest days
    assert plan["ood"]["days"] == ["2026-01-23", "2026-01-24",
                                   "2026-01-25", "2026-01-26"]
    assert max(plan["test"]["days"]) < min(plan["ood"]["days"])
    assert max(plan["train"]["days"]) < min(plan["val"]["days"])


def test_stage3_flowforge_05_part_1_same_day_sessions_never_split():
    # two recordings on each of 13 days: days group whole, so a day
    # can never straddle two splits even though sessions could
    sessions = _sessions(13, per_day=2)
    plan = plan_ood_split(sessions)
    day_of = {s.session_id: s.utc_day for s in sessions}
    for split in plan.values():
        assert {day_of[i] for i in split["session_ids"]} == set(split["days"])
        assert len(split["session_ids"]) == 2 * len(split["days"])
    all_days = [d for v in plan.values() for d in v["days"]]
    assert len(all_days) == len(set(all_days)) == 13


def test_stage3_flowforge_05_part_1_insufficient_days_rejected():
    # 11 distinct days cannot meet the 6/2/2/2 minima (needs 12)
    with pytest.raises(ValueError, match="insufficient distinct days"):
        plan_ood_split(_sessions(11))
    # many sessions on few days is still insufficient: chunks or
    # repeated recordings on the same days do not become OOD days
    with pytest.raises(ValueError, match="insufficient distinct days"):
        plan_ood_split(_sessions(4, per_day=5))
    # exactly the minimum works and every split sits at its floor
    plan = plan_ood_split(_sessions(sum(MIN_DAYS.values())))
    assert {k: len(v["days"]) for k, v in plan.items()} == MIN_DAYS


def test_stage3_flowforge_05_part_1_session_validation():
    good = _sessions(3)
    assert validate_sessions(list(reversed(good))) == good
    dup = good + [good[0]]
    with pytest.raises(ValueError, match="duplicate session_id"):
        validate_sessions(dup)
    overlap = SessionRecord("x", "BTCUSDT", good[0].t0_ms + 1,
                            good[0].t1_ms + 1, 10, 10)
    with pytest.raises(ValueError, match="overlap"):
        validate_sessions(good + [overlap])
    empty = SessionRecord("y", "BTCUSDT", _ms(9), _ms(9) + 1000, 0, 0)
    with pytest.raises(ValueError, match="not a session"):
        validate_sessions(good + [empty])
    other = SessionRecord("z", "ETHUSDT", _ms(9), _ms(9) + 1000, 5, 5)
    with pytest.raises(ValueError, match="mix symbols"):
        validate_sessions(good + [other])


def test_stage3_flowforge_05_part_1_inventory_excludes_failed(tmp_path):
    root = tmp_path / "BTCUSDT"
    for d in (1, 2):
        folder = root / f"session-day{d}"
        folder.mkdir(parents=True)
        (folder / "trades.parquet").write_bytes(b"trades" + bytes([d]))
        (folder / "quotes.parquet").write_bytes(b"quotes" + bytes([d]))
        (folder / "meta.json").write_text(json.dumps({
            "symbol": "BTCUSDT", "n_trades": 100, "n_quotes": 200,
            "t0_ms": _ms(d), "t1_ms": _ms(d) + 1800000}))
    (root / "session-failed").mkdir()  # never flushed: empty folder
    sessions, failed = inventory_sessions(str(root))
    assert [s.session_id for s in sessions] == ["session-day1",
                                                "session-day2"]
    assert failed == ["session-failed"]
    assert all(len(h) == 64 for s in sessions
               for h in s.file_sha256.values())


def test_stage3_flowforge_05_part_1_manifest_roundtrip_and_tamper():
    manifest = build_ood_manifest(_sessions(26), ["session-failed"])
    verify_ood_manifest(manifest)
    assert manifest["n_sessions"] == 26
    assert manifest["n_distinct_days"] == 26
    assert manifest["failed_folders_excluded"] == ["session-failed"]
    # moving one OOD day into train breaks the hash
    tampered = json.loads(json.dumps(manifest))
    tampered["split_plan"]["train"]["days"].append(
        tampered["split_plan"]["ood"]["days"].pop())
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_ood_manifest(tampered)
    # relabeling a session's day is caught even with a fresh hash
    from flowforge.ood import manifest_sha256
    relabeled = json.loads(json.dumps(manifest))
    relabeled["sessions"][0]["utc_day"] = "2026-02-01"
    relabeled["manifest_sha256"] = manifest_sha256(relabeled)
    with pytest.raises(ValueError, match="disagrees"):
        verify_ood_manifest(relabeled)


def test_stage3_flowforge_05_part_1_causal_regime_labels():
    # train medians by hand: vol median of [1,2,3,4] is 2.5, spread
    # median of [10,20,30,40] is 25, activity median of [5,5,9,9] is 7
    thr = fit_regime_thresholds(np.array([1., 2., 3., 4.]),
                                np.array([10., 20., 30., 40.]),
                                np.array([5., 5., 9., 9.]))
    assert (thr.vol_median, thr.spread_median,
            thr.activity_median) == (2.5, 25.0, 7.0)
    labels = causal_regime_labels(
        np.array([3.0, 1.0]), np.array([30.0, 10.0]),
        np.array([9.0, 5.0]), thr)
    assert labels == ["vol_high|spread_wide|activity_high",
                      "vol_low|spread_tight|activity_low"]
    # causality: labels are a function of lookback aggregates only;
    # the scored window is not an input, so no future second can
    # change a label. Same lookbacks, any window content, same label.
    again = causal_regime_labels(
        np.array([3.0, 1.0]), np.array([30.0, 10.0]),
        np.array([9.0, 5.0]), thr)
    assert again == labels


def _windows(n, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, WINDOW, N_FEATURES)) + shift


def test_stage3_flowforge_05_part_1_subgroup_known_answer_and_flags():
    n = 40
    real = np.zeros((n, WINDOW, N_FEATURES))
    gen = np.zeros((n, WINDOW, N_FEATURES))
    # spread column: real all 0, gen all 2 -> W1 is exactly 2 by hand
    gen[:, :, FEATURE_NAMES.index("log_spread_bps")] = 2.0
    labels = ["bin_a"] * 35 + ["bin_scarce"] * 5
    out = subgroup_fidelity(real, gen, labels, min_bin=30, n_boot=20)
    assert out["bin_a"]["insufficient"] is False
    assert out["bin_a"]["groups"]["spread"]["w1"] == pytest.approx(2.0)
    assert out["bin_a"]["groups"]["returns"]["w1"] == pytest.approx(0.0)
    lo, hi = out["bin_a"]["groups"]["spread"]["ci"]
    assert lo <= 2.0 <= hi
    # scarce bin: sizes and flag only, no metric to over-read
    scarce = out["bin_scarce"]
    assert scarce["insufficient"] is True
    assert scarce["n_real"] == 5
    assert all(g["w1"] is None and g["ci"] is None
               for g in scarce["groups"].values())
    # every contract feature group is present
    assert set(out["bin_a"]["groups"]) == {
        "returns", "spread", "size", "signed_flow", "activity"}


def test_stage3_flowforge_05_part_1_memorization_oracle():
    train = _windows(30, seed=1)
    val = _windows(20, seed=2)
    # a generator that copies train windows verbatim: distance 0
    copied = train[:20].copy()
    rep = nearest_neighbor_memorization(copied, train, val)
    assert rep["gen_nn_distance_median"] == pytest.approx(0.0)
    assert rep["memorization_ratio"] == pytest.approx(0.0)
    assert rep["val_nn_distance_median"] > 0
    # independent brute-force check of the val median distance
    dists = []
    for v in val:
        dists.append(min(float(np.linalg.norm(v - t)) for t in train))
    assert rep["val_nn_distance_median"] == pytest.approx(
        float(np.median(dists)))
    # fresh draws from the same distribution: ratio near 1, tail mass
    # near the 2 percent a faithful generator places outside 1/99 pct
    fresh = _windows(200, seed=3)
    rep2 = nearest_neighbor_memorization(fresh, _windows(200, seed=4),
                                         _windows(200, seed=5))
    assert 0.7 < rep2["memorization_ratio"] < 1.4
    for row in rep2["tail_coverage"].values():
        assert row["expected_mass"] == 0.02
        assert row["gen_tail_mass"] < 0.08


def test_stage3_flowforge_05_part_1_freeze_guard():
    config = {"model": "ddpm", "epochs": 300, "seed": 0}
    unfrozen = OODHoldout(None)
    with pytest.raises(PermissionError, match="untouched until"):
        unfrozen.access(config)
    holdout = OODHoldout(config_sha256(config))
    with pytest.raises(PermissionError, match="does not match"):
        holdout.access({**config, "epochs": 301})
    assert holdout.access_count == 0
    assert holdout.access(config) == 1
    assert holdout.access_count == 1


def test_stage3_flowforge_05_part_1_report_requires_all_methods():
    real = _windows(40, seed=6)
    labels = ["bin_a"] * 40
    gens = {"ddpm": _windows(40, seed=7), "vae": _windows(40, seed=8)}
    with pytest.raises(ValueError, match="chunk-copy"):
        ood_report(real, gens, labels, _windows(30, seed=9),
                   _windows(30, seed=10), n_boot=10)
    gens["chunk_copy"] = _windows(40, seed=11)
    rep = ood_report(real, gens, labels, _windows(30, seed=9),
                     _windows(30, seed=10), n_boot=10)
    assert set(rep["methods"]) == {"ddpm", "vae", "chunk_copy"}
    for method in rep["methods"].values():
        for group in method["subgroups"]["bin_a"]["groups"].values():
            assert group["w1"] is not None and group["ci"] is not None
            assert group["ci"][0] <= group["ci"][1]
        assert "memorization_ratio" in method["memorization"]
