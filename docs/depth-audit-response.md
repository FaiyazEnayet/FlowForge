# Depth audit response: finding by finding

Three external audits of draft PR #90 returned FIX FIRST before
any official training. This record maps every finding to the fix
and the regression test that pins it, so a re-audit can verify
claims without re-deriving them. Test split sealed and untouched
throughout. Metric revision depth-metrics-v2, extraction revision
depth-extract-v3. The entrypoint inventory, invariant list, and
attack-test mapping live in docs/depth-official-path.md; the
adversarial suite is tests/test_depth_official_path.py. Each
third-audit fixture was reproduced against head f29b86b2 first
(all succeeded), then fixed until rejected.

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

## Third audit (head f29b86b2): structural official path

Every fixture below was reproduced against f29b86b2 first and
succeeded; each now flips to rejection in
tests/test_depth_official_path.py. The structural change is one
strict official path (docs/depth-official-path.md): optional
validation-skipping parameters were deleted rather than checked
beside, exploratory ancestry is recorded at creation and rejected
by construction, and the gate consumes complete reports only.

### P0.1 Stale update exposed snapshot before synchronization

Reproduced: snapshot last_update_id 100 with depth 98 at 0ms, 99
at 1000ms, 101 at 2000ms emitted samples at 0, 1000, and 2000.
Fix: duplicate-only groups are counted and ignored before the
grid or last accepted timestamp advances; pending_sync clears
only on the first accepted bridging update; initial and recovery
snapshots alike; duplicate-only groups cannot maintain
continuity across a silence. Extraction revision depth-extract-v3,
cache provenance v3. Incidence: zero stale groups and zero stale
updates before synchronization across 180 train and 48 validation
sessions; rebuilt caches array-identical to provenance-v2,
populations unchanged (train 5,208, validation 1,380 per symbol),
all 16 baseline composites unchanged.

Tests: test_stale_groups_before_sync_emit_no_samples,
test_stale_groups_after_recovery_snapshot_emit_no_samples,
test_duplicate_only_groups_cannot_maintain_continuity,
test_first_accepted_update_must_bridge_snapshot.

### P0.2 Gate permitted unregistered evidence

Reproduced: duplicate seed copies with no panel, identity missing
symbols, baseline mode official, stale score-row revision, and
duplicate aggregation followed by the gate all passed. Fix:
symbols required explicitly in both identities; baseline mode
must be baselines in report and identity; registered panel is a
required argument and duplicates are rejected unconditionally;
every score row revision is validated against its report; the
gate takes complete candidate and baseline reports, aggregates
internally by training seed, and enforces registered sampling
seed and architecture against the sidecar; training seed travels
separately from sampling seed through checkpoint, sidecar, and
report. The numerical helper output is labeled numerical only
with no passed field.

Tests: test_aggregate_requires_registered_panel_argument,
test_gate_rejects_duplicate_seed_reports,
test_gate_rejects_identity_missing_symbols,
test_gate_rejects_baseline_mode_official,
test_gate_rejects_stale_score_row_revision,
test_gate_rejects_detached_scores_and_identity,
test_numerical_helper_cannot_issue_official_approval.

### P0.3 Exploratory training acquired official status at export

Reproduced in structure: no input mode, training seed, or
checkpoint role existed in checkpoints, so identical caches made
exploratory and manifest exports indistinguishable. Fix:
immutable input_mode and verified training-manifest identity in
lineage, checkpoint, summary, registry, and sidecar v3;
exploratory ancestry rejected by official scoring and gate;
export of a best-role checkpoint verifies summary status, best
step, experiment, and file SHA-256, so a relabeled last.pt is
refused; last.pt exports carry role last and official scoring
and gate reject them, including when no eligible best exists.

Tests: test_exploratory_training_cannot_acquire_official_status,
test_last_checkpoint_cannot_substitute_for_registered_best,
test_no_eligible_best_means_no_official_export,
test_gate_rejects_exploratory_ancestry_and_last_checkpoint.

### P1.1 Eligibility accepted missing assets

Reproduced: empty and BTC-only evaluations were eligible. Fix:
symbol set must equal the registered set before per-symbol
checks, with explicit registered reason; ineligible evaluations
never update best.pt and consume patience.

Tests: test_evaluation_eligible_requires_registered_symbol_set,
test_empty_evaluation_never_updates_best.

### P1.2 Preflight self-referential protocol, weak baseline binding

Reproduced: protocol hash compared to itself; empty baseline
score bodies passed membership. Fix: frozen campaign manifest
(schema flowforge-depth-campaign-v1) anchors protocol hash,
split manifest SHA-256, train and validation array fingerprints
including target values, approved baseline report SHA-256, and
registered seed panel; baseline score bodies must be complete,
finite, revision-matched, and population-matched; baseline train
identity binds the fitting population. Optional hash and
baseline anchors were deleted; generation of a candidate anchor
approves nothing. Test authorization ordering unchanged.

Tests: test_preflight_accepts_frozen_campaign,
test_preflight_rejects_edited_protocol_constants,
test_preflight_rejects_empty_baseline_score_bodies,
test_preflight_rejects_changed_targets_same_ids.

### P1.3 Cache UTC validation weaker than extraction

Reproduced: predicate mismatch at midnight history. Fix: one
shared utc_window_eligible predicate in extraction and cache
validation. Test: test_cache_utc_predicate_matches_extraction
(midnight and midnight plus 1s rejected, first eligible accepted).

### Nonblocking items

Stronger early-stopping resume parity replaces the weaker claim:
interrupt immediately before patience expires, resume same policy,
identical stopping step, selected checkpoint, optimizer state,
loss and batch history, and stopping evaluation
(test_early_stopping_resume_parity_same_policy). Resume
extension copies and verifies the inherited registered best or
refuses (test_resume_extension_carries_registered_best); primary
budget comparisons use fresh runs per the runbook. CUDA
restriction stands: discard interrupted GPU attempts, preserve
the attempt registry, restart from the registered seed, exclude
GPU-resumed results until AMP equivalence on the RTX 3070.
Chronology wording corrected to registered before the official
corrected-model comparison, disclosing two discarded 250-step
pre-correction development measurements.

## Fourth audit: campaign-authoritative admission

The fourth audit of draft PR #90 at c84cdeac returned FIX FIRST.
Extraction and UTC leakage were verified fixed; the blockers
were official experiment admission, provenance, and frozen
protocol enforcement. Every accepted attack was reproduced
against c84cdeac first: the same experiment and checkpoint
approved under two seed labels, missing sampling seeds comparing
equal, boolean sampling seed False matching registered 0, a
baseline without training identity, and a minimal candidate
report omitting scorer-required fields. Extraction and metrics
were frozen for this round per the audit recommendation;
populations (train 5,208, validation 1,380 per symbol) and all
16 baseline composites are unchanged, causal retrieval k=1 BTC
0.0232 and ETH 0.0705, test untouched. The committed baseline
report was regenerated only to carry window-count identity;
every score value is identical.

Structural fix: one authoritative admission path in
bench/campaign.py. The approved campaign manifest
(flowforge-depth-campaign-v2) is the single source for panel,
sampling seed, candidate architectures, allowed configurations,
baseline identity, and fingerprints. Caller duplicates were
deleted: evaluate_gate takes candidate reports, baseline,
campaign, evidence ledger, selection artifacts, and the
candidate architecture selector only. The gate validates the
complete scorer schema (shared sidecar field list), genuine
integer seeds, distinct experiment/lineage/attempt/checkpoint
per seed, registered configuration per seed, exact approved
baseline including training identity, and campaign fingerprints
for both identities.

P0.2: RELATIVE_IMPROVEMENT and the comparison rules are inside
the frozen protocol hash, built from the live constants the
gate reads; relaxing the threshold to 0% fails preflight.
Official scoring requires the campaign manifest and evidence
ledger and binds admission to the same fingerprints preflight
checks, so a cache failing preflight cannot produce an official
report. Campaign hash is recorded in registry, summary,
selection artifact, sidecar, report, ledger, and gate
decision. A ten-seed campaign rejects a one-seed gate call;
there is no caller panel to shrink.

P0.3: training writes an independent selection artifact from
summary plus terminal registry event. Export verifies it,
copies it beside the generated npz, and removes stale selection
copies for non-best exports. Scoring and gate cross-check
sidecar against selection, so editing checkpoint_role after
export fails. The scorer appends the report digest to the
campaign evidence ledger; the gate verifies it, so detached
score edits fail.

P1.1: --exploratory combined with --manifest is rejected in
training and export, cache- and recording-backed. P1.2: each
campaign experiment freezes the full configuration including
eval_windows selection population, schedule, budget, and model
overrides under a config hash; subset-selected checkpoints are
rejected at training, export, scoring, and gate.

Nonblocking: resume extension tracks the inherited selected
checkpoint's original experiment identity through summary,
selection, and export, and an already-present best.pt is
verified rather than trusted. Early-stopping parity now
interrupts and resumes under the identical configuration and
compares full optimizer state. Direct train() calls with
reversed or hand-assembled official split dicts are rejected by
loader-provenance ancestry. Gate positive fixtures carry
complete scorer fields.

Adversarial self-check beyond the audit: strict JSON now
rejects duplicate keys and overflow floats; campaign,
selection, ledger, sidecar, identity, and report schemas reject
unknown fields; config type confusion (boolean eval_windows,
float max_steps, string lr), unknown config-file and
model-override keys, replayed reports and ledger entries, and
boolean aggregate seeds are rejected with attack tests.
Residual limits are stated in docs/depth-official-path.md:
campaign approval is human, wholesale fabrication of all
evidence artifacts together is not code-detectable, filesystem
path trust is operational, CUDA AMP resume remains unverified,
and historical test non-access is not provable by code.

## Fifth audit (head 9b0182a): live protocol, export receipt, actual arrays

The fifth audit verified duplicate-evidence, exploratory-plus-
manifest, selection-population, and resume fixes, and reproduced
three remaining admission defects. Each fixture was reproduced
against 9b0182a, then flipped to rejection.

P0.1: the gate accepted a campaign whose frozen protocol no
longer matched the live decision rule; relaxing the live
relative-improvement threshold flipped a narrow miss from
do_not_scale to scale under an unchanged campaign hash. Fix:
campaign_problems, shared by preflight, training, export,
scoring, and the gate, now requires the frozen protocol hash
to equal the live protocol built from current decision
constants, comparison rules (noninferiority margin explicit),
revisions, and a hash of the bench admission source, so editing
decision logic after approval fails admission before any
numerical evaluation. Test:
test_gate_rejects_live_protocol_drift_before_decision.

P0.2: generated arrays could be substituted before official
scoring by updating sidecar digests, and sidecar gen_steps
could be edited from the registered 20 to 999. Fix: export
appends an export receipt to the run registry before writing
any export file, binding campaign and selection digests,
checkpoint SHA-256, sampling seed, generation configuration,
generated-array digests, and the canonical sidecar digest. The
scorer requires the run registry (--export-registry) and
verifies the export exactly against the retained receipt
before appending its evidence-ledger entry, which now also
binds the receipt digest; the gate verifies that binding and
the registered gen_steps. The first receipt under an export
identity is authoritative: identical re-export is idempotent,
a different one is refused at export, and missing, conflicting,
or replayed receipts are rejected at scoring. Checkpoint
configuration is also verified field by field against the
registered experiment at export, not only by its stored hash.
Tests: test_substituted_arrays_updated_sidecar_digests_rejected,
test_edited_gen_steps_and_selection_copy_rejected,
test_export_receipt_missing_conflicting_and_replayed,
test_second_different_export_refused_at_export,
test_gate_rejects_gen_steps_drift_and_receipt_digest_edit.

P1.1: training admission trusted cached conditioning hashes;
mutating a validation regime after loading still admitted
under the approved campaign hash. Fix: campaign array
fingerprints and split fingerprints recompute conditioning and
ordered window id hashes from the actual regime arrays and
window ids in memory, stored hashes must agree with the
recomputed values, and export recomputes its sidecar identity
the same way. Mutating train or validation regimes, windows,
window ids, or stored hashes after loading fails admission
before optimization. Test:
test_training_admission_recomputes_actual_arrays.

Extraction, metrics, architectures, and baseline results remain
frozen: populations train 5,208 and validation 1,380 per symbol,
all 16 composites unchanged, test untouched. The campaign
candidate was regenerated after these fixes; its protocol hash
changed because the protocol identity now binds the admission
source and explicit comparison margins, so the candidate hash
changed with it. Approval remains the owner's decision.
Residual limits are stated in docs/depth-official-path.md.

## Sixth audit (head c2cea65): independently mutable imported bindings

The sixth audit verified all three fifth-audit fixes and the
regenerated campaign candidate, and reproduced one remaining
blocker: the gate imported PRIMARY_RETRIEVAL directly from the
campaign module, so rebinding the gate module's own copy to
chunk_copy flipped a narrow miss from do_not_scale to scale
while the frozen protocol hash, campaign, selection, ledger,
and reports were unchanged. The fixture was reproduced against
c2cea65, then flipped.

Fix, applied to the whole class rather than the one binding:
no module in flowforge/bench or flowforge/depth_models imports
names out of another official-path module. Every decision
constant, revision, schema field set, and admission function is
read through its authoritative module object at call time, so
there is no second copy to rebind. Shared constants that were
duplicated as literals or parallel definitions (gate comparison
roles, baseline conditioning labels, resume-mutable keys,
symbol set, model and training defaults, flow features, score
components) now have one definition, in the campaign, data, or
metrics module. The frozen protocol identity binds all of them
by value, plus split dates, extraction and metric constants,
and schema field sets, so rebinding or editing any authoritative
constant changes the live protocol hash and fails admission.
Decision containers are immutable mappings, feature indices are
resolved per call from the authoritative feature order, and
default arguments no longer capture decision constants at
function definition time. Package __init__ re-exports remain
public API only; no official-path code reads them, and rebinding
them has no effect on admission or the gate.

Tests: test_gate_local_comparator_rebinding_cannot_flip_decision,
test_no_imported_bindings_in_official_modules,
test_authoritative_constant_drift_rejected,
test_decision_containers_are_immutable,
test_importer_local_rebinding_has_no_effect,
test_decision_defaults_resolve_at_call_time.

Extraction, metrics, architectures, and baseline results remain
frozen: populations train 5,208 and validation 1,380 per symbol,
all 16 composites unchanged, test untouched. The campaign
candidate was regenerated; its hash changed because the
protocol identity now binds the full constant set and the
admission source changed. Approval remains the owner's
decision. Residual limits are stated in
docs/depth-official-path.md.

## Miniature-campaign correction (Dec 24, 2026, after clearance)

The miniature end-to-end campaign on the training PC, run after
the final audit returned clear to train and before any official
training, produced no eligible checkpoint: both flow evaluations
were ineligible for conditional missing support. Root cause was
in the metric, not the model. Real validation absolute returns
are 63.2 percent (BTCUSDT) and 61.3 percent (ETHUSDT) exact
zeros, so the depth-metrics-v2 tercile edges, quantiles of all
absolute returns, were [0.0, 0.1226] and [0.0, 0.2023]; the
first bin held exact zeros only and continuous generators
populate it with probability essentially zero. Eligibility was
structurally unreachable for both neural architectures at any
step count or evaluation size. Baselines escaped because they
copy real windows; synthetic test fixtures escaped because they
are continuous. Simulation on the real validation cache
confirmed continuous generated windows inestimable under v2 with
the sole missing component the zero tercile, real-copy control
estimable.

Fix, metric revision depth-metrics-v3: tercile edges are the
1/3 and 2/3 quantiles of the nonzero absolute returns, exact-zero
mass joining the lowest stratum. Continuous generators populate
every stratum with near-zero returns; a generator with no
near-zero returns still misses the lowest stratum and stays
ineligible; shifted spread is still penalized in the conditional
component. Regression tests use a zero-inflated real-like fixture
in tests/test_depth_bench.py. Validation baselines recomputed
under v3, populations unchanged, test untouched: causal
retrieval k=1 BTC 0.0232 to 0.0255, ETH 0.0705 to 0.0706;
chunk-copy BTC 0.0486 to 0.0559, ETH 0.1159 to 0.1233; full
table in examples/depth_benchmark_val_leaderboard.md. The
protocol hash changed, the previously approved campaign hash no
longer admits, and a regenerated candidate awaits owner
approval. No official training had run, so no official result
is affected.
