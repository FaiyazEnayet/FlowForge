# FlowForge Study II Prospective Validation Amendment

Date: December 27, 2026
Status: Revised December 27, 2026 per the FIX FIRST verdict, before any access to the December 21, 2026 validation population under this amendment. Explicit access approval was given by FaiyazEnayet on December 27, 2026 at 10:03 AM EST, after the revised amendment was prepared and before access. This committed amendment records that approval; access itself begins only under the immutable run manifest in section 9.

Machine-readable manifest: `study2-validation-amendment-manifest.json`, beside this file. The manifest and this document must agree. If they disagree, access stops until the disagreement is resolved in a dated correction recorded before access.

## Approval record

- Approver: FaiyazEnayet
- Approval given: December 27, 2026 at 10:03 AM EST
- Scope: commit this amendment and manifest first, then access the December 21, 2026 validation population for exactly the one evaluation registered here.
- This approval was separate from approval of the draft amendment. It was not implied by the revision itself.

## 1. Background and Phase 1 status

Phase 1 recorded a green development decision. A subsequent mandatory diagnostic failed its registered F1 ETH trajectory-proximity clearance criterion. A separate implementation audit identified a pooled bootstrap resampling deviation. The original evidence is preserved. Corrected inference and trajectory-based sensitivity results must be recorded before validation access. Any unresolved concentration limitation remains explicit throughout validation and publication.

Phase 1 of Study II evaluated conditional predictive fidelity on development folds F1 and F2 inside the December 17 to 20, 2026 training period. Those folds were previously exposed during diagnostic development, the conditional pilot, and Study II itself. F1 and F2 are exploratory development evidence, not independent replications across market periods. F1's evaluation day also enters F2's training population.

The original Phase 1 point estimates are preserved unchanged: pooled conditional energy-score improvement of 7.25% over the predefined retrieval k8 comparator, positive in both folds, Monte Carlo stability confirmed, chunk-copy negative control inside its bound. The originally reported pooled 95% interval of 6.35% to 8.16% was computed with a pooled bootstrap that did not resample within folds as registered, so it must not be quoted as a registered stratified interval. A corrected stratified pooled interval must be recorded before validation access, under the bootstrap procedure in section 7.

The mandatory diagnostic completed on development data only. Its registered clearance gate failed, solely on the F1 ETH trajectory near-copy fraction: 19.45% of generated trajectories fell below the first percentile of real evaluation nearest-training distances, against a 1.01% real reference and a 5.04% cap. That clearance failure is preserved permanently. It is not retroactively cleared by any later threshold, sensitivity result, or validation outcome. Zero exact training-window duplicates were found among 444,480 generated trajectories. The prespecified summary-space suspicious-query exclusion retained pooled improvement of 7.23% against k8, positive in both folds. Retrieval saturation and pairing-destruction experiments also completed on development folds: flow was 0.63% ahead of k32 pooled and slightly behind k64 and k128 pooled, while full reassignment of forecast distributions left the aggregate composite unchanged and worsened flow conditional energy by 23.53%.

Following the registered Phase 1 advancement decision, this amendment covers exactly one fixed conditional-fidelity evaluation on the December 21, 2026 UTC validation population, subject to every proceed condition in section 9. Until those conditions are met and recorded, Dec 21 access does not proceed.

## 2. Status of December 21, 2026

December 21, 2026 was previously used for aggregate benchmark evaluation and checkpoint selection in the official campaign. Its conditional Study II endpoint has not previously been evaluated.

This comparison is therefore a prospective validation of a newly registered endpoint on previously used validation data. It is not a completely independent holdout, and it must never be described as one. Any publication must state this distinction plainly.

This evaluation consumes one remaining validation-informed decision under the original campaign budget. No model retraining, architecture selection, feature modification, comparator promotion, or scoring-rule revision is authorized from the resulting validation scores.

## 3. Population

- Training population: December 17 to 20, 2026, the frozen training split.
- Validation population: December 21, 2026 UTC, 1,380 eligible windows per symbol, BTCUSDT and ETHUSDT.
- Eligibility, window construction, causal conditioning information, and segment rules are identical to the registered benchmark. History plus target must be consecutive inside one session segment and inside split bounds.
- Summary definitions (the eight registered summaries), training-only standardization, retrieval pools, and support thresholds are fit using December 17 to 20, 2026 exclusively.
- If the eligible population does not match 1,380 windows per symbol exactly, the run stops and the mismatch is reported. No substitute population may be selected after inspection.

## 4. Model and checkpoints

- Model: the existing official ten-seed flow panel from the original 8,000-step campaign, training seeds 0 through 9, complete panel, no seed dropped.
- Checkpoint-selection rule: Before validation access, select the largest training step for which complete eligible checkpoint files exist for all ten registered seeds. Selection uses checkpoint availability and registered identity only. If no common eligible training step exists, use the original selected checkpoints from the registered aggregate campaign. Record all file digests, experiment identities, training steps, normalizer fingerprints and the selection rule branch in the immutable run manifest.
- If the fallback branch is taken, the run manifest also explicitly documents the prior aggregate validation selection that produced the original selected checkpoints.
- Checkpoint selection must not consult any Study II validation results, because none may exist before access, and must not consult conditional endpoint results of any kind.
- No replacement models may be trained to obtain cleaner checkpoint selection in this phase. No new training of any kind is authorized by this amendment.
- Generation: 20 Euler steps, identical sampling configuration to Phase 1 apart from the sample counts in section 5.
- Seed aggregation: primary scores are calculated separately for each training seed and then averaged (mean of independently scored seed results). Pooling all seeds into one predictive ensemble is prohibited, because it would silently change the evaluated model.

## 5. Sampling configuration and random streams

- Matched samples: 64 per query per seed.
- Donor samples: 64 per query per seed, paired noise slot by slot with the matched samples.
- Reassignments: 50 fixed derangements for the reassignment advantage and negative-control checks, fixed before access.
- Random-stream clause: Each sampling stream is uniquely identified by study, population, training seed, symbol, stream purpose and sample slot. Matched and donor generation share noise deliberately. All remaining stream identities must be unique. The 64 donor assignments and 50 reassignment permutations are generated and recorded separately before validation access.
- The 64 donor assignments are a separate recorded object from the 50 reassignment derangements. Donor generation indexes donor assignments by sample slot 0 through 63. Reassignment checks index the 50 derangements separately. No code path may index donor assignments into the derangement list or derangements into the donor assignment list.
- The full stream table, with one row per unique stream identity tuple, is frozen and recorded in the run manifest before scoring begins. Any duplicate stream identity outside the deliberate matched-versus-donor noise pairing stops the run before scoring.
- Historical development scores are not regenerated with new randomness. The unique-tuple rule applies prospectively to the correction diagnostics where streams are newly defined and to this validation evaluation.
- The higher sample count relative to Phase 1 is registered to reduce sampling uncertainty during the one authorized validation evaluation. Estimated compute is 1 to 3 GPU-hours, unmeasured.

## 6. Comparators and scoring

- Primary endpoint: eight-summary conditional energy score, lower is better, fair finite-ensemble estimator excluding self-pairs for Monte Carlo sample sets, exact finite weighted distribution form for retrieval.
- Primary comparator: causal retrieval k8, predefined, not selectable retrospectively.
- Mandatory robustness comparator: causal retrieval k32.
- Additional retrieval grid: k1, k4, k16, k64, k128, all scored as exact finite uniform distributions over the k nearest training windows with identical causal information and training pools. Retrieval distributions are never truncated to match the Monte Carlo sample count.
- Negative control: chunk-copy.
- Secondary scores: CRPS per summary dimension with the same fair finite-ensemble care, reassignment advantage, absolute matched and reassigned energy scores reported separately, diversity reported as nonzero within-condition variation, memorization and near-copy diagnostics carried over from the Phase 1 anomaly investigation.
- Symbol weighting: equal weighting of BTCUSDT and ETHUSDT in every pooled figure.
- Relative improvement is defined as I = 1 minus (flow energy score divided by retrieval energy score), against the named comparator.
- Wider-grid definition: The strongest wider retrieval comparator is the minimum-energy member of the fixed k16, k64 and k128 set. A reversal exceeding 1% means flow energy exceeds 1.01 times that comparator's energy. Superiority over retrieval as a class requires simultaneous inference across the registered grid. Failure to earn Gate B ends automatic research advancement.

## 7. Uncertainty procedure

- Bootstrap clause: Bootstrap resampling preserves the registered population structure, asset synchronization, method pairing and seed pairing. Each required fold is resampled independently at its original block count. Block construction respects session and segment discontinuities. Empty required strata invalidate a replicate. The primary improvement is computed from equally weighted asset scores. All intervals are conditional on the observed evaluation period.
- This clause governs both the corrected Phase 1 pooled interval required before access and the validation intervals. For the corrected Phase 1 interval, F1 blocks are resampled only from F1 at the original F1 block count and F2 blocks only from F2 at the original F2 block count, with BTCUSDT and ETHUSDT synchronized within each fold, method pairing and seed pairing preserved, each fold-symbol score computed from its sampled queries, the four fold-symbol scores averaged with equal weight, and relative improvement computed from those aggregated scores.
- For validation, paired block bootstrap uses 5,000 synchronized UTC block replicates inside the validation day. Blocks are synchronized across both assets, model pairing and seed pairing are preserved, and the same resampled queries are used for all methods and seeds. Block construction respects session and segment discontinuities: a clock block containing observations from multiple segments is split at the discontinuity, and resampling never crosses a segment discontinuity.
- Empty required strata invalidate a replicate. A replicate with an empty required fold, symbol, or fold-symbol population is rejected and redrawn or recorded as invalid under a prespecified rule recorded before access. No absent stratum may contribute an artificial zero-valued average, and no denominator guard may silently substitute a value for an empty population.
- Primary block length: 60 minutes. Sensitivity block lengths: 30 minutes and 120 minutes, reported for the primary comparison.
- Block-length sensitivity direction is defined by interval bounds, not by point-estimate sign, because ordinary bootstrap point estimates do not change when only the block length changes. The stronger validation confirmation in Gate A requires positive lower 95% bounds for the pooled improvement over k8 at 30, 60 and 120 minutes.
- Intervals are conditional on the observed recording period. They do not cover different recording weeks, market structure changes, alternative summary definitions, alternative retrieval specifications, or model-selection uncertainty, and publications must say so.
- For any superiority claim covering the entire retrieval grid, simultaneous inference across the registered comparisons is required. Selecting the strongest observed comparator retrospectively, including the strongest wider comparator defined in section 6, requires accounting for that selection. Descriptive energy ordering alone does not earn a superiority-over-retrieval claim.

## 8. Decision gates

### Unresolved-concentration clause

An unresolved trajectory-proximity warning does not automatically establish copying. Gate A may confirm the predefined k8 endpoint only when the trajectory-based sensitivity retains the registered improvement and no material copying explanation is established. Gate B additionally requires resolution of material trajectory-copy concerns across the development and validation evidence. A numerical pass without that resolution cannot authorize further research investment.

Compelling copying evidence sufficient to withhold Gate A pending resolution includes any of the following:

- Unexplained exact training trajectory reproduction.
- A confirmed checkpoint or indexing defect that exposes training targets improperly.
- Deterministic reproduction of substantial training subsequences beyond matched real-reference behavior.
- Strong concentration accompanied by disappearance of the registered advantage under the frozen trajectory-based exclusion sensitivity.

A failed sensitivity demonstrates dependence on suspicious observations. It does not independently prove memorization. It is nevertheless sufficient to withhold advancement.

### Gate A: confirmation of the primary finding

All of the following are required:

- At least 5% pooled conditional energy-score improvement over retrieval k8.
- Positive improvement on both assets.
- Paired 95% block-bootstrap interval for the pooled improvement excludes zero.
- Positive lower 95% bounds for the pooled improvement over k8 at 30, 60 and 120 minute block lengths.
- Positive improvement in at least eight of the ten training seeds.
- Absolute chunk-copy reassignment advantage at most 0.02.
- No implementation defect and no compelling copying explanation, under the unresolved-concentration clause above.
- The trajectory-based sensitivity retains the registered improvement on development evidence before access, and the corresponding validation trajectory diagnostics do not establish a material copying explanation.

Gate A confirms the predefined k8 finding on the validation endpoint. If unresolved concentration remains, the reportable claim is limited to confirmation of the predefined conditional energy-score improvement against eight-neighbor retrieval, with elevated trajectory concentration unresolved and limiting conclusions about sample novelty. Unrestricted validation success must not be reported while concentration remains unresolved.

### Gate B: exceptional result

In addition to every Gate A requirement:

- At least 3% pooled conditional energy-score improvement over retrieval k32.
- Paired 95% block-bootstrap interval against k32 excludes zero.
- No asset worse than k32 by more than 2%.
- No reversal against the strongest wider retrieval comparator, defined in section 6 as the minimum-energy member of the fixed k16, k64 and k128 set, exceeding 1%, meaning flow energy does not exceed 1.01 times that comparator's energy.
- No material CRPS deterioration against k32, using a predeclared 2% margin on average CRPS.
- The original F1 ETH clearance failure is disclosed permanently. A cleaner validation result does not erase it.
- Trajectory-based sensitivity passes on both development and validation evidence.
- No unexplained exact reproduction.
- Both validation assets pass the original trajectory proximity thresholds.
- No evidence that the development anomaly is driven by direct path reuse.
- A documented investigation explains the development concentration mechanism sufficiently to remove a material copying explanation.

Gate B is the threshold for authorizing a substantial new research investment, such as an independent replication recording. It does not authorize that investment by itself; a separate registration and approval are still required. Superiority over retrieval as a class additionally requires simultaneous inference across the registered grid, as stated in sections 6 and 7.

If every numerical Gate B condition is met but material trajectory-copy concerns remain unresolved, the recorded outcome is: numerical Gate B conditions met, exceptional research advancement withheld due to unresolved trajectory concentration. That outcome does not authorize further research investment.

Failure to earn Gate B ends automatic research advancement. A Gate A pass with a Gate B failure, including a wider-retrieval reversal, is a completed benchmark and measurement study outcome. It earns completion and publication, and any further work requires a separate decision.

### Gate C: close the campaign

The campaign closes if any of the following occurs:

- The primary validation improvement over k8 falls below 5%.
- Its paired 95% interval includes zero.
- The improvement depends on a single asset or on fewer than eight of ten seeds.
- A correctness or memorization issue invalidates the apparent advantage.
- Compelling copying evidence, as defined in the unresolved-concentration clause, is established and not resolved.

Broader retrieval eliminating the advantage while Gate A passes is not by itself a Gate C reversal. It is a Gate B failure, which ends automatic research advancement and leaves a completed benchmark and measurement study. A validation failure under Gate C is published as a development-to-validation reversal with the same prominence as a success.

## 9. Conditions before access

Access to the December 21, 2026 population under this amendment requires all of the following, in order. Condition 8 was separately given on December 27, 2026 at 10:03 AM EST and is recorded above.

1. The original Phase 1 evidence, the diagnostic evidence, and the original clearance failure are preserved unchanged and recorded as preserved.
2. Corrected inference is recorded before access: the stratified pooled bootstrap interval for Phase 1, computed under section 7 with within-fold resampling at original block counts, segment-aware block construction, and empty-stratum invalidation, excludes zero in the favorable direction, and the original Phase 1 numerical advancement requirements remain satisfied. The originally reported pooled interval is labeled as computed under the resampling deviation and is not quoted as the registered interval.
3. Numerical gates fail closed before any gate machinery is reused for the validation decision: finite numeric values required throughout, positive reference denominators required, explicit warning and evidence fields required, empty retained populations rejected, missing seed-symbol cells rejected, malformed probabilities and counts rejected, nonfinite values rejected on serialization and ingestion.
4. Trajectory-based sensitivity is recorded before access and retains the registered improvement: using existing development checkpoints and populations, the original 16-slot scoring stream, the existing independent eight-slot diagnostic stream, the same 720-dimensional standardized trajectory representation, the same cell-specific real evaluation p01 threshold, and the same seed-mean suspicious propensity cutoff of 0.25, exclusion of suspicious queries on a common retained query set scored for every method retains positive improvement in both folds and at least 5% pooled improvement against k8, with at least 50% of queries retained in every fold-symbol cell and at least 12 distinct hourly blocks retained in each cell, and no removal of individual generated samples. If the retained population is too small under those adequacy requirements, the sensitivity is classified inconclusive and this condition is not met.
5. No material checkpoint, split, normalization or numerical defect is established, no compelling evidence shows that copied training trajectories account for the improvement, and the remaining concentration evidence is explicitly classified and disclosed as unresolved conditional concentration, with no novelty or non-memorization claim permitted. The original clearance failure remains recorded as failed.
6. The retrieval saturation grid and pairing-destruction experiment on development folds are complete, so no development result can be selected after validation is seen. Even though wider retrieval slightly beat flow pooled on development folds, this registered validation comparison still runs if every other condition is met; the interpretation changes, not the execution.
7. This amendment and its machine-readable manifest are committed with a timestamp before access, and they agree with each other.
8. Explicit approval to access December 21, 2026 under this amendment was given by FaiyazEnayet on December 27, 2026 at 10:03 AM EST. Approval of the draft was not approval of access; the two were separate, and this revision did not itself grant or imply that approval.
9. The immutable run manifest records, before scoring begins: checkpoint file digests, experiment identities, training steps, normalizer fingerprints, and the checkpoint selection rule branch taken; the frozen random-stream table with unique stream identity tuples; the 64 donor assignments and 50 reassignment permutations recorded separately; and code version.

If corrected inference invalidates the primary development advancement result, if trajectory-based sensitivity loses the registered practical improvement threshold or is inconclusive on retained-population adequacy, if a confirmed implementation defect materially explains the advantage, or if the required investigation cannot be completed within the bounded correction budget, validation stops before access and the development evidence is published regardless.

## 10. Sealed and quarantined populations

- December 22 to 23, 2026 remains sealed. It is preserved even after a Gate A pass. Spending the sealed test on final confirmation is considered only if Gate B genuinely passes, including resolution of material trajectory-copy concerns, or an unusually strong, prospectively defined measurement result warrants the cost, under a separate authorization and registration. It is never opened simply because the project is nearly finished.
- December 24, 2026 remains quarantined.
- Neither population is authorized for loading, inspection, evaluation, or selection through this amendment.

## 11. Reporting commitments

- Results are reported regardless of direction, with the original Phase 1 development result, the diagnostic clearance failure, the corrected inference, the trajectory-based sensitivity, and this validation result presented separately.
- The publication states that December 21, 2026 was previously used for aggregate evaluation and checkpoint selection, that F1 and F2 were exploratory and repeatedly exposed, that the original pooled interval was computed under a resampling deviation and replaced by corrected stratified inference, that the registered F1 ETH trajectory-proximity clearance criterion failed and remains failed, and that intervals are conditional on the observed recording period.
- Safe claims after Gate A are limited to the predefined k8 comparison on this endpoint, with unresolved concentration disclosed where it remains. General superiority over historical retrieval, statistical equivalence to wider retrieval, independent replication, superior full-trajectory realism, demonstrated absence of memorization, better dependence modeling, and robustness beyond this recording period remain prohibited claims unless separately earned and registered.
- Any subsequent confirmation requires a separate authorization and registration. This amendment covers one evaluation only; a second run under changed settings is a new amendment, not a rerun.
