# Depth audit response: finding by finding

Two external audits of draft PR #90 returned FIX FIRST before any
official training. This record maps every finding to the fix and
the regression test that pins it, so a re-audit can verify claims
without re-deriving them. Test split sealed and untouched
throughout. Metric revision depth-metrics-v2, extraction revision
depth-extract-v2.

## First audit (head b35abd4)

| Finding | Fix | Evidence |
|---|---|---|
| Oracle regime conditioning on target summary | Regime vectors from the 60 seconds strictly before each target; oracle kept as labeled diagnostic | docs/depth-causal-correction.md; tests/test_depth_conditioning_causality.py |
| P0.1 split/cache identity not enforced | Manifest validation plus embedded cache provenance with digests; UTC-boundary eligibility | test_cache_identity_enforced, test_reject_validation_cache_as_training, test_reject_cache_from_other_manifest, test_reject_stale_extraction_protocol, test_reject_tampered_cache_array, test_reject_target_crossing_utc_boundary |
| P0.2 persistence reads target | Causal persistence from last historical state; oracle version diagnostic only | test_causal_persistence_ignores_target_mutation |
| P0.3 checkpoint resume incomplete | Batcher, NumPy, torch CPU/CUDA RNG, scaler, stale, elapsed, fingerprints saved and restored | test_resume_exact_parity_cpu, test_resume_rejects_incompatible_config |
| P0.4 inexact Wasserstein | Exact empirical CDF integration, depth-metrics-v2, old results preserved as prior revision | test_wasserstein tests in tests/test_depth_audit_fixes.py |
| P0.5 extraction timing edges | Equal-timestamp grouping, invalid-sample reset, recovery trade clamp, sequence-gap book clearing, ordering validation | extraction tests in tests/test_depth_audit_fixes.py |
| P1.1 prefix test inadequate | Parameterized prefixes, k=1 and k=8, seeds, truncated and mutated suffix, noncausal negative control | test_retrieval_prefix_invariance_k1_and_k8 |
| P1.2 gate not enforceable | flowforge/bench/gate.py decision object, diagnostic rejection | gate tests, hardened further below |
| P1.3 selection subset bias | All validation windows per symbol by default | train evaluate; test_evaluate_unequal_symbol_populations_not_truncated |
| P1.4 missing support silent | Recorded, gate-ineligible, deterministic scoring convention | test_conditional_missing_generated_tercile_inestimable, test_responsiveness_missing_support_not_zero |
| P1.5 projection validity asymmetry | Raw versus projected validity, correction magnitude, imbalance residuals, nested-depth and zero-trade diagnostics | test_physical_consistency_and_projection_report |
| P1.6 export not bound to contexts | Sidecar manifest, official scoring rejects unpaired | hardened further below |
| Secondary: symbol isolation, transformer mask, normalization, reconciliation, README disclosure, continuity identities, artifact policy | Integration and regression tests added; one README disclosure sentence, header untouched | tests/test_depth_audit_fixes.py, tests/test_depth_models.py |

## Re-audit (head 9c02fe02): fail-open safeguards

Verified correct by the re-audit and unchanged: causal
persistence, exact Wasserstein, prefix invariance, full-validation
selection for equal populations, committed validation arithmetic,
CI at 615 passed and 1 skipped.

### P0.1 Official scoring accepted unrelated generated arrays

Fix: sidecar schema flowforge-depth-generated-v2 with a complete
required-field set; per-symbol array digests in stored dtype
recomputed before scoring; checkpoint hash and step, experiment
and lineage identity, generator config hash, and sampling seed
required and well-formed; fixture and tiled exports rejected; the
report preserves the sidecar sampling seed. Export verifies the
checkpoint training, validation, and normalizer fingerprints
against the supplied data before generating, so a checkpoint
trained elsewhere cannot acquire this dataset's provenance.

Tests: test_official_scoring_accepts_bound_export,
test_official_rejects_reordered_generated_arrays,
test_official_rejects_modified_generated_value,
test_official_rejects_missing_checkpoint_identity,
test_official_rejects_missing_experiment_identity,
test_official_rejects_fixture_or_tiled_export,
test_export_rejects_wrong_training_fingerprint.

### P0.2 Gate approved without comparison identity

Fix: official evaluate_gate requires complete candidate and
baseline identities (manifest hash, split val, metric revision
depth-metrics-v2, extraction revision depth-extract-v2, ordered
window id hashes, conditioning hashes, exactly BTCUSDT and
ETHUSDT), candidate scoring_mode official, baseline mode baselines
or official. Empty or missing identities never validate.
Estimable flags are required explicitly; retrieval and chunk-copy
must be estimable; persistence keeps its auxiliary exception only
with an explicit flag and finite composite. Seed aggregation
enforces the registered panel exactly. The numerical comparison
is separate as evaluate_gate_numerical and cannot issue an
official decision.

Tests: test_gate_rejects_missing_both_identities,
test_gate_rejects_empty_identities,
test_gate_rejects_single_asset_official_comparison,
test_gate_rejects_conditioning_hash_mismatch,
test_gate_rejects_wrong_protocol_revision,
test_gate_rejects_exploratory_candidate,
test_gate_missing_estimable_flag_is_not_true,
test_gate_rejects_duplicate_seed_results.

### P0.3 Cache verification failed open on missing digests

Fix: one authoritative validate_cache_blob for every loader. The
expected array set is determined from the session list, never from
the cache's self-declared digest mapping; set(array_digests) must
equal it, the NPZ array set must match it excluding provenance,
and every digest is verified in both loading paths. Structural
checks: session indices in bounds, window session belongs to its
symbol, history precedes target by exactly 60 seconds, target is
exactly 60 sampled seconds, timestamps inside split UTC bounds,
window identities unique, reconciliation totals agree with the
arrays. Provenance schema is now
flowforge-depth-cache-provenance-v2; earlier caches are rejected.
Official loading requires the manifest alongside the cache;
manifest-free loading is explicitly exploratory only and still
runs the same structural validation.

Tests: test_reject_missing_array_digests,
test_reject_incomplete_array_digests,
test_reject_undeclared_cache_array,
test_reject_negative_session_index,
test_reject_duplicate_window_identity,
test_reject_wrong_symbol_session_reference,
test_reject_reconciliation_disagreement.

### P0.4 Recovery snapshots could introduce future book states

Fix: snapshot timing validated before reconstruction. A positive
snapshot timestamp is its as-of time: no sample earlier than it
uses the book, inconsistent sequences are rejected, recovery
starts a fresh segment, and the trade clamp is retained. The
recorder writes timestamp 0 for every snapshot, initial and
recovery alike (incidence below), so zero is the documented
sentinel for no as-of time recorded; availability is established
by journal sequence position plus update-ID synchronization
against last_update_id, and a snapshot without last_update_id
cannot synchronize. Journal sequence ordering is validated across
file boundaries, partial seq coverage is rejected, depth records
missing u_first or u_last break continuity and clear the book
until resynchronization, and equal-timestamp depth updates are
grouped across trade and session markers but never across a
snapshot.

Tests: test_snapshot_after_first_depth_timestamp_rejected,
test_recovery_snapshot_cannot_initialize_earlier_grid,
test_cross_file_journal_sequence_regression_rejected,
test_snapshot_timestamp_sentinel_documented_behavior,
test_equal_timestamp_depth_grouping,
test_missing_sequence_fields_break_continuity,
test_utc_boundary_no_preceding_partition_contribution.

Incidence on train and validation recordings only, test
untouched; sanitized aggregate in
examples/depth_incidence_report.json, bound to the manifest hash
and extraction revision. Train: 180 sessions, 184 snapshots, all
with zero sentinel timestamp, 0 snapshots later than the next
depth event, 0 cross-file journal sequence regressions, 0 depth
records missing update-sequence fields out of 6,373,708, 0
equal-timestamp depth groups and 0 separated by other journal
types. Validation: 48 sessions, 50 snapshots, all zero sentinel,
0 of each defect, 1,711,250 depth records. Cached values are
therefore unchanged by the timing rules; see the recomputation
note below for the one eligibility tightening that does move
counts if it binds.

### P0.5 Inestimable checkpoints could win selection

Fix: only an evaluation where every symbol is explicitly
estimable with finite components can become best.pt. Ineligible
evaluations are recorded in the registry with reasons and count
toward patience, so a collapsed generator stops instead of
training indefinitely. A run with no eligible checkpoint ends
with status no_eligible_checkpoint, null best composite, and no
best.pt, never a misleading success.

Tests: test_inestimable_lower_composite_cannot_replace_best,
test_valid_checkpoint_survives_invalid_evaluation,
test_no_eligible_checkpoint_has_explicit_status,
test_early_stopping_interruption_resume_extension.

### P1.1 Committed validation JSON was not strict JSON

Fix: open-ended bin bounds serialize as null, inestimable
numerics as null with reason fields, and every public JSON write
(report, sidecar, summary, heartbeat, registry, preflight) goes
through flowforge/bench/strict_json.py with allow_nan=False.
Committed reports are strict-parse tested and regenerated.

Tests: test_strict_json_no_infinity_tokens,
test_committed_benchmark_report_is_strict_json.

### P1.2 Zero-trade consistency precedence bug

Fix: (zero_count != zero_vol) | (zero_count & ~zero_signed), with
an exhaustive eight-combination truth-table test including the
audit fixture (count 0, volume 0, signed ratio 1 now reports
inconsistency rate 1.0). This changes physical-consistency
diagnostics only; the four-component composite formula is
unchanged. Recomputed aggregate changes are listed below.

Test: test_zero_trade_consistency_truth_table.

### P1.3 CUDA resume RNG device

Fix: checkpoints load to CPU, model and optimizer restore onto
their devices through load_state_dict, and generator states are
converted to CPU byte tensors before restore regardless of how
the checkpoint was mapped. The conversion logic is unit-tested on
CPU by simulating wrongly mapped state tensors. Honest limit: no
GPU is available in the build environment, so the interrupted
RTX 3070 resume path with AMP still needs on-PC verification;
the runbook states interrupted GPU runs are discarded and
restarted from their original seeds until that check passes, and
resumed GPU results stay out of the primary campaign.

Test: test_rng_restore_converts_generator_state_to_cpu_bytes.

### P1.4 Experiment IDs not immutable for a scaling study

Fix: three identities. Lineage id covers architecture, model
config, data fingerprints, seed, lineage hyperparameters,
precision, protocol revisions, and a source snapshot hash of the
benchmark and model code. Experiment id adds the full config
including budget, patience, and evaluation schedule, so 8k, 20k,
and 40k runs never share an identity. Attempt id identifies each
execution; resumes record parent attempt and, for budget or
schedule extensions, parent experiment. A fresh run into a
nonempty output directory is rejected.

Tests: test_experiment_identity_budget_and_fresh_dir,
test_early_stopping_interruption_resume_extension,
test_resume_exact_parity_cpu.

### P1.5 Preflight overstated its checks

Fix: unconditional checks replaced with measurable assertions:
test_partition_metadata_disjoint,
test_recordings_not_read_by_this_command (scoped to this command;
historical non-access is explicitly not claimed),
registered_protocol_hash_matches, frozen_manifest_hash_matches,
baseline_report_identity_matches, per-split
window_reconciliation_matches and required_symbol_set_matches.
Missing external anchors fail closed. Benchmark CLI scoring of
the test split requires a frozen confirmation authorization
artifact naming the manifest hash and protocol revisions, checked
before any test recording or cache loads.

Tests: test_preflight_measurable_checks,
test_test_split_requires_confirmation_authorization.

### Smaller qualifications

- UTC boundary: the first retained history sample must lie
  strictly inside the partition so its trade interval and return
  reference carry no preceding-partition contribution
  (test_utc_boundary_no_preceding_partition_contribution).
- Missing-support wording is deterministic scoring convention,
  not lower bound, in code and docs.
- Degenerate constant-series correlations in _acf and
  _corr_pairs are recorded with the collapsed side; a generated
  collapse against a non-degenerate real series is inestimable
  (test_degenerate_generated_series_recorded_and_inestimable).
- Unequal symbol populations are evaluated per symbol, never
  truncated to the smaller population
  (test_evaluate_unequal_symbol_populations_not_truncated).
- Sanitized aggregate incidence report committed at
  examples/depth_incidence_report.json.
- Manifest quarantine and invalid buckets must be explicit
  lists; missing metadata is never assumed empty.

## Recomputation note

Caches were rebuilt from the extracted train and validation
sessions under provenance schema
flowforge-depth-cache-provenance-v2. Every array in both rebuilt
caches is identical to the previous cache, and window counts are
unchanged (train 5,208 and validation 1,380 retained per symbol,
same reconciliation identity), so the stricter snapshot, sequence,
and UTC-boundary rules bind on no retained real sample. The
committed validation report was regenerated as strict JSON with
the full comparison identity. All 16 composites are unchanged,
including causal retrieval k=1 BTC 0.0232 and ETH 0.0705. The
only numeric changes are physical-consistency diagnostics from
the zero-trade precedence fix: projected VAR zero-trade
inconsistency BTC 0.2542 to 0.3527 and ETH 0.1456 to 0.2936.
Open-ended bin bounds that previously serialized as Infinity now
serialize as null, and degenerate-correlation records were added
(persistence rows). Test untouched.

## Remaining limitations, stated plainly

- CUDA interrupted-resume verification on the RTX 3070 is still
  required before resumed GPU runs enter the primary campaign.
- Snapshot availability for the recorded data rests on journal
  sequence position and update-ID synchronization because the
  recorder writes no snapshot as-of time; a future recorder
  revision should timestamp snapshots.
- One validation day and one regime week bound every claim.
- Preflight cannot establish historical non-access to the test
  split; that needs an access policy and logs.
- Chunk-copy seed sensitivity at seed 0 remains documented in
  the correction record; causal retrieval k=1 is the registered
  primary comparator.
