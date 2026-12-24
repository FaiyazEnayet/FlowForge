# Depth official path: entrypoints, invariants, attack tests

One strict official path produces an official depth result:
frozen campaign manifest, preflight, manifest-backed training,
registered selected best.pt, paired export with sidecar v3,
official scoring report, gate over complete reports. Every other
route is exploratory, diagnostic, or fixture, and its output is
structurally ineligible: ancestry is recorded at creation time in
checkpoint, experiment identity, and sidecar, and the scorer and
gate reject it by construction. There is no caller-flippable flag
that upgrades an exploratory artifact.

## Entrypoint inventory

| Entrypoint | Official result reachable? | Guard |
|---|---|---|
| `python -m flowforge.bench` (baselines) | Baseline report only | Identity carries manifest, split, revisions, symbols, window, conditioning, and target hashes for val and train; gate requires mode baselines |
| `python -m flowforge.bench --synthetic-npz --official` | Official candidate report | Sidecar v3 required complete; digests recomputed; input mode and export mode official; checkpoint role best; training manifest matches; fixture and tiled rejected |
| `python -m flowforge.bench --synthetic-npz` (no flag) | No, labeled exploratory | Gate rejects exploratory candidate reports |
| `python -m flowforge.bench --split test` | Confirmation only | Frozen authorization artifact checked before any test recording or cache loads |
| `python -m flowforge.bench preflight` | No result, admission check | Frozen campaign manifest required: protocol hash, split manifest SHA-256, train and val array fingerprints, baseline report SHA-256, registered seed panel |
| `python -m flowforge.bench preflight --write-campaign-manifest` | Candidate anchor only | Generation approves nothing; the file becomes an anchor only once approved and recorded |
| `python -m flowforge.depth_models train --manifest` | Official training | Ancestry input_mode official plus manifest SHA-256 in lineage, checkpoint, summary, registry |
| `python -m flowforge.depth_models train --exploratory` | No | Ancestry exploratory is immutable; later export against manifest data stays ineligible |
| `python -m flowforge.depth_models smoke` / fixture | No | Fixture ancestry; sidecar fixture flag; official scoring rejects |
| `python -m flowforge.depth_models generate` | Export only | Fingerprints verified; best.pt summary hash verified for role best; sidecar records role, ancestry, training seed, sampling seed, arch |
| `evaluate_gate(candidate_reports, baseline_report, registered_seeds, registered_sampling_seed, candidate_method)` | Official decision | Complete reports only; internal aggregation; panel, sampling seed, arch, ancestry, role, revisions, identities enforced |
| `evaluate_gate_numerical(...)` | No | Output labeled numerical only, official false, no passed field, decision numerical_only_not_official_approval |
| `aggregate_seed_results(entries, registered_seeds)` | Aggregation only | Panel is a required argument; duplicates rejected unconditionally; symbols and row revisions enforced |
| `score_windows`, baseline constructors, oracle diagnostics | Numbers only | No identity, no gate admission; oracle and diagnostic method names rejected by gate |
| `load_split_windows` manifest-free | No | Exploratory loading only, same structural validation, split dates verified from session names |
| `train(..., model_overrides=...)` | Test fixture route | Overrides enter model config and experiment identity; official campaign config is the registered default set |

Removed optional surface in this revision: the gate identity
keyword arguments (detached scores and identities), the optional
registered seed panel default, the optional preflight manifest
hash and baseline anchors, the self-referential protocol hash
constant, and the numerical helper scale decision. Optional
parameters that remain either cannot produce an official result
(subset caps change identity hashes and fail frozen fingerprints)
or are recorded in identity (seed, budget, evaluation schedule).

## Invariants

| Invariant | Enforced in | Attack test |
|---|---|---|
| No sample before snapshot synchronization; duplicate-only groups emit nothing and cannot maintain continuity | bench/data.py pending_sync | test_stale_groups_before_sync_emit_no_samples, test_stale_groups_after_recovery_snapshot_emit_no_samples, test_duplicate_only_groups_cannot_maintain_continuity, test_first_accepted_update_must_bridge_snapshot |
| One UTC eligibility predicate for extraction and cache loading | bench/data.py utc_window_eligible | test_cache_utc_predicate_matches_extraction |
| Cache identity exact, digests complete, no self-declared verification set | bench/data.py validate_cache_blob | cache tests in test_depth_final_audit.py |
| Gate consumes complete verified reports, aggregates internally | bench/gate.py evaluate_gate | test_gate_rejects_detached_scores_and_identity, test_gate_rejects_duplicate_seed_reports |
| Registered training seed panel exact, duplicates rejected | bench/gate.py aggregate_seed_results | test_aggregate_requires_registered_panel_argument |
| Symbols explicit in both identities; baseline mode baselines only | bench/gate.py _identity_problems, _report_problems | test_gate_rejects_identity_missing_symbols, test_gate_rejects_baseline_mode_official |
| Score row metric revision matches enclosing report | bench/gate.py _score_row_problems | test_gate_rejects_stale_score_row_revision |
| Training seed separate from sampling seed; registered sampling seed enforced | depth_models/train.py sidecar, bench/gate.py | test_exploratory_training_cannot_acquire_official_status, test_last_checkpoint_cannot_substitute_for_registered_best |
| Exploratory ancestry immutable and ineligible | depth_models/data.py split_ancestry, train.py lineage and checkpoint, bench/cli.py sidecar validation | test_exploratory_training_cannot_acquire_official_status, test_gate_rejects_exploratory_ancestry_and_last_checkpoint |
| Only registered selected best.pt enters official comparison | train.py export summary hash check, cli.py role check, gate.py role check | test_last_checkpoint_cannot_substitute_for_registered_best, test_no_eligible_best_means_no_official_export |
| Eligibility requires exactly the registered symbol set, estimable, finite | train.py evaluation_eligible | test_evaluation_eligible_requires_registered_symbol_set, test_empty_evaluation_never_updates_best |
| Preflight anchors frozen externally, protocol and targets bound | bench/preflight.py campaign manifest | test_preflight_rejects_edited_protocol_constants, test_preflight_rejects_empty_baseline_score_bodies, test_preflight_rejects_changed_targets_same_ids |
| Numerical helper cannot issue approval | bench/gate.py evaluate_gate_numerical | test_numerical_helper_cannot_issue_official_approval |
| Early-stopping resume parity under same policy | train.py resume state | test_early_stopping_resume_parity_same_policy |
| Resume extension carries registered best or refuses | train.py inherited best copy | test_resume_extension_carries_registered_best |
| Test split authorization before any test load | bench/cli.py run_benchmark | test_test_split_requires_confirmation_authorization |

## Honest limits

- Gate admission is only as strong as the frozen campaign
  manifest approval step; code cannot approve its own anchor.
- A gate decision binds the reports it consumed. It does not
  prove no other unregistered runs exist; the registry and
  campaign record carry that burden.
- CUDA interrupted-resume with AMP is unverified on the RTX 3070;
  interrupted GPU attempts are discarded, preserved in the
  registry, and restarted from the registered seed.
- Snapshot availability rests on journal position plus update-ID
  synchronization because the recorder writes no snapshot as-of
  time.
- Preflight cannot establish historical non-access to the test
  split.
