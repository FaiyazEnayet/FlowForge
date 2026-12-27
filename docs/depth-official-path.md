# Depth official path: entrypoints, invariants, attack tests

One authoritative admission path produces an official depth
result. The approved campaign manifest
(`flowforge-depth-campaign-v2`, bench/campaign.py) is the single
source from which preflight, training, export, scoring, and the
gate derive the seed panel, sampling seed, candidate
architectures, allowed experiment configurations, baseline
identity, and data fingerprints. Caller-supplied duplicates of
those facts were deleted from the official APIs, not validated
beside the manifest: `evaluate_gate` has no panel or
sampling-seed argument, official scoring has no identity
arguments, and training under a campaign freezes the exact
configuration including the checkpoint-selection population.

Evidence chain, each link independent of the artifact it checks:

1. Campaign manifest, approved and frozen before training:
   protocol hash (gate threshold and comparison rules inside),
   split manifest SHA-256, train/validation array fingerprints,
   approved baseline report file SHA-256 and canonical digest,
   seed panel, sampling seed, one allowed configuration per
   (architecture, training seed).
2. Selection artifact (`selection.json`), written by training
   from the completed summary plus terminal registry event:
   experiment and attempt, seed, architecture, manifest, data
   fingerprints, configuration and campaign hashes, selected
   step and checkpoint SHA-256, input mode.
3. Export receipt, appended to the run registry at export time
   before any export file is written: generated-array digests,
   generation configuration (gen_steps included), sampling seed,
   checkpoint, selection and campaign digests, and the canonical
   sidecar digest. The first receipt under an export identity
   (experiment, checkpoint, campaign, sampling seed, conditioning
   source) is authoritative; an identical re-export is idempotent
   and a different one is refused at export.
4. Export sidecar (schema `flowforge-depth-generated-v4`) plus a
   copy of the selection artifact beside the generated npz.
5. Official scoring report, produced only after campaign
   admission of both caches, cross-check of sidecar against
   selection artifact, and exact verification of the export
   against the receipt retained in the run registry
   (`--export-registry`); the scorer appends the report digest
   and export receipt digest to the campaign evidence ledger
   before returning the report.
6. Gate decision over complete reports, selection artifacts,
   and ledger entries, deriving panel, sampling seed, configs,
   baseline identity, and fingerprints from the campaign.
   Campaign hash is recorded in registry, summary, selection,
   export receipt, sidecar, report, ledger, and gate decision.

Every campaign admission (preflight, training, export, scoring,
gate) goes through `campaign_problems`, which requires the
frozen protocol hash to equal the live protocol built from the
current decision constants, comparison rules, revisions, and
admission source. Editing the gate threshold or the admission
logic after approval fails admission everywhere, before any
numerical decision reads the edited value. Training and export
fingerprints are recomputed from the actual arrays and window
ids in memory; stored metadata hashes must agree with the
recomputed values and never substitute for them.

No official-path module imports names out of another: decision
constants, revisions, schema field sets, and admission
functions are read through their authoritative module at call
time, so no module holds a separately rebindable copy that
could drift from the frozen protocol. The protocol identity
binds the full constant set by value; decision containers are
immutable; default arguments resolve decision constants at
call time. Package __init__ re-exports are public API only and
are never read by admission, scoring, training, export, or
gate code.

Extraction is frozen as of the fourth audit (depth-extract-v3).
Metrics moved to depth-metrics-v3 on Dec 24 2026 after the
miniature campaign found the v2 spread-by-volatility terciles
structurally ineligible for continuous generators under
zero-inflated returns (first edge exactly 0.0, first bin exact
zeros only); v3 edges are nonzero-return quantiles with the zero
mass in the lowest stratum. No official training had run, so no
official result is affected. Populations train 5,208 and
validation 1,380 windows per symbol, causal retrieval k=1
validation composites under v3 BTC 0.0255 and ETH 0.0706, test
untouched. The previously approved campaign hash no longer
admits; a regenerated candidate awaits owner approval.

## Entrypoint inventory

| Entrypoint | Official result reachable? | Guard |
|---|---|---|
| `python -m flowforge.bench` (baselines) | Baseline report only | Identity binds manifest, split, revisions, symbols, window counts, conditioning and target hashes for val and train; gate requires mode baselines and the exact approved baseline digest |
| `python -m flowforge.bench --synthetic-npz --official --campaign-manifest --evidence-ledger --export-registry` | Official candidate report | Campaign admission incl. live-protocol equality and both cache fingerprints; complete sidecar v4 with exact schema; selection artifact beside export cross-checked; export verified exactly against the receipt retained in the run registry; config hash, gen_steps, sampling seed, and campaign hash from the manifest; report and receipt digests appended to ledger |
| `python -m flowforge.bench --synthetic-npz` (no flag) | No, labeled exploratory | Gate rejects exploratory candidate reports |
| `python -m flowforge.bench --split test` | Confirmation only | Frozen authorization artifact checked before any test recording or cache loads; official candidate scoring is validation-only |
| `python -m flowforge.bench preflight` | No result, admission check | Frozen campaign v2 required: protocol hash including gate threshold, split manifest, array fingerprints, baseline file hash and digest, panel, sampling seed, frozen experiment configurations |
| `python -m flowforge.bench preflight --write-campaign-manifest` | Candidate anchor only | Generation approves nothing; the file becomes an anchor only once approved and recorded |
| `python -m flowforge.depth_models train --manifest --campaign-manifest` | Official training | Campaign admission: official ancestry, manifest, cache fingerprints, registered configuration exact; campaign and config hashes in registry, summary, checkpoint, selection |
| `python -m flowforge.depth_models train --manifest` (no campaign) | No official result | Ancestry is manifest-backed but campaign hash is absent; official scoring and gate reject |
| `python -m flowforge.depth_models train --exploratory` | No | Ancestry exploratory is immutable; combining `--exploratory` with `--manifest` is rejected in training and export, cache- and recording-backed |
| `python -m flowforge.depth_models smoke` / fixture | No | Fixture ancestry; sidecar fixture flag; official scoring rejects |
| `python -m flowforge.depth_models generate --campaign-manifest` | Export only | Fingerprints verified; best.pt summary and selection artifact verified; sampling seed and config from campaign; checkpoint config verified field by field against the registered experiment; export receipt appended to run registry before files are written; sidecar v4 plus selection copy beside npz; stale selection removed for non-best exports |
| `train(...)` direct call with hand-assembled split dicts | No | Official/exploratory entries must carry loader provenance for their split position; reversed train/val pairs and fabricated official dicts are rejected |
| `train(..., model_overrides=...)` | Only if registered | Overrides enter model config and config hash; unknown override keys are rejected; a campaign admits only its frozen configuration |
| `evaluate_gate(candidate_reports, baseline_report, campaign, evidence_ledger, selection_artifacts, candidate_method)` | Official decision | Complete scorer-schema reports; distinct experiment/lineage/attempt/checkpoint per seed; selection and ledger cross-checks; panel, sampling seed, configs, baseline, fingerprints derived from campaign |
| `evaluate_gate_numerical(...)` | No | Output labeled numerical only, official false, no passed field |
| `aggregate_seed_results(entries, registered_seeds)` | Aggregation only | Panel required; genuine integer seeds; duplicates rejected |
| `score_windows`, baseline constructors, oracle diagnostics | Numbers only | No identity, no gate admission; diagnostic names rejected by gate |
| `load_split_windows` manifest-free | No | Exploratory loading only, structural validation, split dates verified |

Removed surface in this revision: gate panel and sampling-seed
arguments, campaign v1 schema, sidecar v3 schema, optional
official-scoring admission, silent unknown config/model-override
keys, and boolean/float seed acceptance. Strict JSON parsing
rejects duplicate keys, NaN/Infinity tokens, and overflow
floats; campaign, selection, ledger, sidecar, identity, and
report schemas reject unknown fields.

## Invariants

| Invariant | Enforced in | Attack test |
|---|---|---|
| No sample before snapshot synchronization | bench/data.py pending_sync | test_stale_groups_before_sync_emit_no_samples and related |
| One UTC eligibility predicate | bench/data.py utc_window_eligible | test_cache_utc_predicate_matches_extraction |
| Same run cannot count as multiple seeds | bench/gate.py repeated experiment/lineage/attempt/checkpoint | test_gate_rejects_same_experiment_under_two_seed_labels |
| Genuine integer seeds only | bench/campaign.py is_genuine_int, gate, train, export, scorer | test_gate_rejects_non_integer_sampling_seed, test_gate_rejects_non_integer_training_seed, test_aggregate_rejects_bool_seed |
| Complete scorer schema at gate | bench/gate.py shared SIDECAR_REQUIRED_FIELDS | test_gate_rejects_minimal_candidate_schema |
| Exact approved baseline incl. training identity | campaign baseline digest and fingerprints | test_gate_rejects_baseline_without_training_identity |
| Panel and sampling seed from campaign only | evaluate_gate signature, campaign admission | test_gate_campaign_panel_cannot_be_shrunk_by_caller |
| Gate threshold inside frozen protocol | bench/campaign.py registered_protocol | test_preflight_rejects_edited_protocol_constants |
| Live protocol equals frozen campaign at every entrypoint | bench/campaign.py campaign_problems | test_gate_rejects_live_protocol_drift_before_decision |
| Generated arrays bound by retained export receipt | train.py export receipt in run registry, bench/cli.py verify_export_receipt | test_substituted_arrays_updated_sidecar_digests_rejected, test_export_receipt_missing_conflicting_and_replayed |
| Generation settings frozen per experiment | registered config gen_steps checked at export, scoring, gate | test_edited_gen_steps_and_selection_copy_rejected, test_gate_rejects_gen_steps_drift_and_receipt_digest_edit |
| Fingerprints recomputed from actual arrays and ids | train.py _split_array_fingerprint, depth_models/data.py split_fingerprint | test_training_admission_recomputes_actual_arrays |
| Scorer bound to preflight admission | bench/cli.py campaign admission | test_scorer_rejects_cache_failing_preflight |
| Post-export sidecar edit cannot upgrade role | selection artifact cross-check in scorer and gate | test_post_export_sidecar_role_edit_rejected |
| Edited report absent from ledger rejected | evidence ledger digest in gate | test_gate_rejects_edited_report_absent_from_ledger |
| Exploratory plus manifest never official | depth_models/data.py load_train_val | test_exploratory_plus_manifest_rejected_everywhere |
| Selection population and config frozen per experiment | campaign experiment config_hash | test_gate_rejects_subset_selected_config, test_campaign_training_rejects_subset_selection |
| Reversed/fabricated split ancestry rejected | depth_models/data.py split_ancestry provenance | test_split_ancestry_rejects_reversed_and_fabricated |
| Inherited best keeps original experiment identity | train.py resume verification incl. already-present best.pt | test_resume_extension_inherited_best_identity |
| Early-stopping resume parity, same configuration | train.py resume state | test_early_stopping_resume_parity_same_config |
| Unknown fields and duplicate JSON keys rejected | strict_json, exact schemas | test_strict_json_rejects_duplicate_keys_and_overflow, test_gate_rejects_unknown_fields_everywhere |
| Replay and duplicate evidence rejected | gate duplicate digest/experiment checks | test_gate_rejects_replayed_report_and_ledger |
| Config type confusion rejected | campaign experiment validation | test_campaign_config_type_confusion_rejected |
| Eligibility requires exactly both assets | train.py evaluation_eligible | test_evaluation_eligible_requires_registered_symbol_set |
| Test split authorization before any test load | bench/cli.py run_benchmark | test_test_split_requires_confirmation_authorization |

## Honest limits

- Campaign approval is a human step. Code verifies agreement
  with the approved manifest and records its hash everywhere;
  it cannot approve its own anchor, and a gate call supplied
  with a different self-consistent campaign is a different
  campaign, visible in the recorded campaign hash.
- The ledger, selection artifact, and export receipt are
  independent of the sidecar and report they check, so
  single-artifact edits, relabels, array substitution with
  updated sidecar digests, and detached score edits fail.
  Rewriting the export bundle and the run registry receipt
  together, or wholesale fabrication of campaign, selection,
  registry, ledger, and reports together, is not detectable
  by code; preserving the approved campaign hash, run
  registries, and ledger in the campaign record carries that
  burden. The gate also cannot prove no unregistered runs
  exist.
- Filesystem paths are trusted operationally: symlink targets
  for campaign, ledger, cache, and checkpoint directories are
  the operator's responsibility. Checkpoint summary and
  selection binding resolves the real checkpoint path and
  verifies file hashes.
- CUDA interrupted-resume with AMP is unverified on the RTX
  3070; interrupted GPU attempts are discarded, preserved in
  the registry, and restarted from the registered seed. A
  budget extension changes the configuration hash and needs a
  campaign that registers the extended configuration.
- Snapshot availability rests on journal position plus
  update-ID synchronization because the recorder writes no
  snapshot as-of time.
- Preflight and scoring cannot establish historical
  non-access to the test split.
- One validation day and one regime week bound every claim.
