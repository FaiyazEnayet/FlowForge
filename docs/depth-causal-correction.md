# Depth benchmark causal conditioning correction

Registered Dec 24, 2026, before the official corrected-model
comparison. Two discarded 250-step development measurements on the
pre-correction cache were observed earlier that day; they are
infrastructure profiling only, never architecture selection, and no
claim is made that no earlier neural validation numbers were seen.
This record preserves the original protocol,
describes the flaw, and freezes the corrected protocol that replaces
it for the bake-off gate.

## Original protocol

- Implementation: benchmark commit b5337a4 and bake-off scaffolding
  commit 70cc383 on branch feat/depth-benchmark (local only at
  correction time, nothing pushed).
- Splits: frozen day splits, train Dec 17-20, validation Dec 21,
  test Dec 22-23, 2026 UTC, Dec 24 quarantined.
- Representation: 60 one-second steps, 12 features, non-overlapping
  windows inside sessions.
- Conditioning: a four-variable regime summary (mean spread, mean
  absolute log mid return, mean log trade count, mean top-5
  imbalance) computed over each target window itself.
- Original gate: beat chunk-copy and persistence on the validation
  composite, with conditional and temporal components each no worse
  than regime chunk-copy.

## The flaw

The regime summary was computed over the whole target window.
Retrieval matched train windows to that summary, and both model
tracks trained conditioned on each window's own summary while
generation sampled regimes from train. That is oracle conditioning:
at generation time no method can know the target window's own mean
spread, volatility, trade count, or imbalance. The strongest
baseline therefore had information the generators could not have,
and the gate compared methods under unequal information.

Affected original validation results (seed 0, 1416 windows per
symbol, subsampled 512-candidate search): regime chunk-copy
composite 0.0158 BTCUSDT and 0.0743 ETHUSDT. Those numbers describe
an oracle diagnostic, not an achievable causal baseline, and are
retired from the gate.

## Audit findings beyond the headline flaw

- The benchmark and depth-model regime vectors used different
  variable orders. They now share one definition and order.
- Generation sampled regimes from train while the baseline matched
  validation targets, a second information mismatch. Generation is
  now paired on validation causal regimes.
- The feature cache stored windows without session boundaries, so
  causal history could not be reconstructed from it. The causal
  cache stores regime vectors beside windows, and loaders reject
  pre-correction caches.
- A recovery snapshot did not reset sampling: seconds after a feed
  gap were backfilled from the post-recovery book, and the first
  post-recovery return was computed across the gap. Recovery
  snapshots and depth-event gaps over 5 seconds now break segments,
  with no backfilled samples and a zero first return per segment.
- A sample could include a depth event with event time after the
  sample second. Samples now use the book as of the sample time,
  covering the interval (t-1s, t] for trades and depth updates.
- Normalization and regime scaling were already fit on train only.
  Chunk-copy and the Gaussian VAR are unconditional and train-only.
  Persistence conditions on the first second of the target window
  and remains a labeled control, not a causal competitor.
  Target-derived statistics in the metrics (terciles, thresholds,
  normalization scales) are scoring-only and never conditioning.

## Corrected protocol

- History length: 60 seconds, matching the 60-second target, so
  conditioning and generation describe equal spans of market time.
- Regime vector: mean spread, mean absolute log mid return, mean
  log trade count, and mean top-5 imbalance over the 60 seconds
  strictly before the target window. The boundary sample belongs
  to the target, not the history.
- Eligibility: history plus target must lie inside one run of
  consecutive one-second samples in one session segment. The first
  window of each session or post-recovery segment is excluded and
  counted. Alignment restarts after a break.
- Retrieval: exact nearest train window by causal regime vector,
  same symbol, squared Euclidean distance standardized by train
  regime std, ties to the lowest train index. A stochastic variant
  draws uniformly among the eight nearest candidates, seeded.
- Models: training pairs each target with its causal regime vector;
  evaluation and export generation condition on validation causal
  regime vectors, paired window by window. Train-sampled regime
  generation remains available as an explicit option.
- Oracle baseline: kept only as oracle_regime_chunk_copy_diagnostic
  to quantify the flaw. It never enters the gate.
- Gate: beat chunk-copy and persistence on the validation
  composite, conditional and temporal components each no worse
  than causal regime retrieval, and at least 5 percent relative
  composite improvement over causal regime retrieval. The
  5 percent figure is a registered resource decision rule, not a
  scientific constant.
- Splits, features, metrics, and the test seal are unchanged. The
  test split was not touched for this correction.

## Recomputed validation baselines

Seed 0, validation split only, 1390 causal windows per symbol
(25 aligned windows per symbol excluded for lack of clean history;
train retains 5217 windows per symbol with 93 excluded). Lower is
better on every column.

| Symbol | Method | Composite | Marginal | Temporal | Conditional | Validity |
|---|---|---:|---:|---:|---:|---:|
| BTCUSDT | causal_regime_retrieval | 0.0217 | 0.0438 | 0.0199 | 0.0230 | 0.0000 |
| BTCUSDT | causal_regime_retrieval_k8 | 0.0215 | 0.0475 | 0.0250 | 0.0137 | 0.0000 |
| BTCUSDT | chunk_copy | 0.0292 | 0.0556 | 0.0302 | 0.0307 | 0.0000 |
| BTCUSDT | gaussian_var | 0.1915 | 0.4829 | 0.0698 | 0.0193 | 0.1942 |
| BTCUSDT | persistence | 1.5904 | 5.7149 | 0.4561 | 0.1906 | 0.0000 |
| BTCUSDT | oracle diagnostic | 0.0169 | 0.0421 | 0.0098 | 0.0158 | 0.0000 |
| ETHUSDT | causal_regime_retrieval | 0.0713 | 0.2400 | 0.0069 | 0.0385 | 0.0000 |
| ETHUSDT | causal_regime_retrieval_k8 | 0.0789 | 0.2405 | 0.0451 | 0.0299 | 0.0000 |
| ETHUSDT | chunk_copy | 0.0833 | 0.2719 | 0.0359 | 0.0255 | 0.0000 |
| ETHUSDT | gaussian_var | 0.1938 | 0.6195 | 0.0719 | 0.0370 | 0.0466 |
| ETHUSDT | persistence | 1.1829 | 4.0277 | 0.4748 | 0.2292 | 0.0000 |
| ETHUSDT | oracle diagnostic | 0.0689 | 0.2214 | 0.0132 | 0.0409 | 0.0000 |

How much oracle conditioning inflated the baseline, comparing exact
nearest-neighbor retrieval under both conditionings on the same
1390 windows: BTCUSDT composite 0.0169 oracle against 0.0217
causal, so the oracle score is about 22 percent lower than the
causal score. ETHUSDT composite 0.0689 oracle against 0.0713
causal, about 3 percent lower. The inflation is real, larger on
BTCUSDT, and concentrated in the temporal component on BTCUSDT
(0.0098 oracle against 0.0199 causal). Causal retrieval still beats
unconditional chunk-copy on both symbols, so regime history carries
usable signal without peeking at the target.

Two comparability notes. The recomputed population excludes the
first window of each session segment, so counts differ from the
original 1416. The persistence composite rose because depth-update
counts are now assigned to the correct second, which narrows that
feature's real standard deviation and raises its normalized
marginal error for a frozen book. Neither change favors any model
track.

## Verification

tests/test_depth_conditioning_causality.py pins the protocol:
future mutation leaves causal regimes and retrieval indices
unchanged while moving the oracle diagnostic, candidate keys ignore
continuations, the boundary sample belongs to the target, scaling
is train-only, retrieval pools are per symbol, and a recovery
snapshot breaks the segment with no backfilled samples.

## Audit revision: identity, exact metrics, causal persistence

Registered Dec 24, 2026 after an external audit of draft PR #90
(head b35abd4) returned FIX FIRST. No official training had started.
The oracle correction above was verified correct; the items below
close the remaining blockers before any official run. Preliminary
250-step development measurements had been observed earlier that
day; the gate is frozen before the official corrected-model
comparison.

What changed:

- Split and cache identity is enforced. Manifests are validated for
  session disjointness, frozen UTC dates, and quarantine exclusion.
  Caches embed provenance (manifest SHA-256, split, session list,
  feature schema hash, extraction revision depth-extract-v2,
  per-window session, segment, and timestamps, array digests) and
  loaders reject mismatched identity, including a validation cache
  copied into the training slot. Retained windows must lie, history
  plus target, inside their split's UTC dates, so the final session
  of a split cannot leak next-day seconds into a held-out day.
- Persistence is causal: it holds the last observable historical
  book state with flow at no-change values. The retired
  first-target-state version is a labeled diagnostic outside the
  gate.
- Wasserstein-1 is exact empirical CDF integration (metric revision
  depth-metrics-v2). The retired 2001-point quantile approximation
  returned 0.75 on A=[0,0], B=[0,1,1] where the exact distance is
  2/3. Results above remain the previous metric revision.
- Extraction edge cases: all equal-timestamp depth updates apply
  before a boundary sample; an invalid sample resets the midpoint
  and breaks continuity; the first post-recovery trade interval is
  clamped to the segment start; sequence gaps clear the book until
  a snapshot resynchronizes, while verified sequence-contiguous
  inactivity retains it; trade and journal ordering are validated.
- Checkpoint resume restores batcher, NumPy, torch CPU and CUDA
  RNG, AMP scaler, early-stopping state, elapsed budget, and data
  and normalizer fingerprints, and rejects incompatible resumes.
  last.pt is the continuation state; best.pt is selection only.
  Exact CPU parity between uninterrupted and interrupted-resumed
  training is regression-tested.
- The gate is implemented in flowforge/bench/gate.py with an
  auditable decision object, diagnostic rejection, comparison
  identity checks, and seed aggregation. Checkpoint selection
  evaluates all validation windows. Conditional missing support is
  recorded, marks a candidate gate-ineligible, and is charged a
  deterministic missing-support scoring convention instead of a silent zero. Raw versus
  projected validity and physical consistency residuals are
  reported. Generated exports carry a provenance sidecar and
  official scoring rejects unpaired arrays. A strict preflight
  command verifies identity and the test seal before training.

Incidence audit on the local train and validation recordings
(test untouched): zero equal-timestamp depth update pairs, zero
nonmonotonic trade timestamps, zero invalid sample seconds, and
zero sequence breaks after snapshot resynchronization in both
splits. Recovery breaks: 2 per symbol in train, 1 per symbol in
validation. The extraction fixes therefore change no retained
sample through those paths; counts change only through UTC
boundary eligibility.

Window reconciliation per symbol. Train: 90 sessions, 323,837
valid BTC seconds (323,854 ETH), potential 5,310 aligned windows,
1 lost to segmentation, 92 excluded for history, 9 excluded at the
UTC boundary, 5,208 retained. Validation: 24 sessions, 86,315
valid BTC seconds (86,298 ETH), potential 1,415, 0 lost to
segmentation, 25 excluded for history, 10 excluded at the UTC
boundary, 1,380 retained. The
identity potential = retained + history + segmentation + boundary
holds exactly in both splits. This also reconciles the earlier
1,416 versus 1,415 validation count: 1,415 is the aligned
potential inside sessions.

Recomputed validation baselines, seed 0, 1,380 windows per symbol,
metric revision depth-metrics-v2, extraction revision
depth-extract-v2, test untouched. Lower is better.

| Symbol | Method | Composite | Marginal | Temporal | Conditional | Validity |
|---|---|---:|---:|---:|---:|---:|
| BTCUSDT | causal_regime_retrieval | 0.0232 | 0.0445 | 0.0228 | 0.0256 | 0.0000 |
| BTCUSDT | causal_regime_retrieval_k8 | 0.0227 | 0.0474 | 0.0256 | 0.0178 | 0.0000 |
| BTCUSDT | chunk_copy | 0.0486 | 0.0616 | 0.0828 | 0.0501 | 0.0000 |
| BTCUSDT | gaussian_var | 0.1914 | 0.4800 | 0.0684 | 0.0202 | 0.1970 |
| BTCUSDT | persistence (causal) | 1.5884 | 5.7000 | 0.4563 | 0.1974 | 0.0000 |
| BTCUSDT | oracle diagnostic | 0.0165 | 0.0409 | 0.0099 | 0.0151 | 0.0000 |
| ETHUSDT | causal_regime_retrieval | 0.0705 | 0.2367 | 0.0069 | 0.0383 | 0.0000 |
| ETHUSDT | causal_regime_retrieval_k8 | 0.0766 | 0.2370 | 0.0455 | 0.0239 | 0.0000 |
| ETHUSDT | chunk_copy | 0.1159 | 0.2839 | 0.1014 | 0.0785 | 0.0000 |
| ETHUSDT | gaussian_var | 0.1900 | 0.6173 | 0.0717 | 0.0236 | 0.0473 |
| ETHUSDT | persistence (causal) | 1.1806 | 4.0175 | 0.4747 | 0.2303 | 0.0000 |
| ETHUSDT | oracle diagnostic | 0.0681 | 0.2187 | 0.0133 | 0.0404 | 0.0000 |

Chunk-copy at seed 0 is seed-sensitive under this population
(temporal component across seeds 0 to 9 ranges roughly 0.02 to
0.10 on BTCUSDT, driven by rare wide-spread windows in the pooled
autocorrelation). The registered primary comparator remains causal
retrieval k=1; chunk-copy is a sanity hurdle, not the gate margin.
Causal retrieval still beats chunk-copy and causal persistence on
both symbols, and the oracle diagnostic remains lower, as expected
for information no generator has.

## Re-audit addendum (head 9c02fe02)

A second external audit verified the corrections above and
reproduced fail-open safeguards in official scoring, gate
identity, cache digest completeness, snapshot timing, and
checkpoint-selection eligibility, plus strict-JSON, zero-trade
precedence, CUDA resume device, experiment identity, and
preflight findings. All are fixed with regression tests; the
finding-by-finding map, incidence counts, and recomputation note
are in docs/depth-audit-response.md. Rebuilt caches are
array-identical to the previous caches, window counts and all 16
validation composites are unchanged, and the only numeric changes
are zero-trade physical-consistency diagnostics for the projected
VAR diagnostic. Test untouched.

## Third audit addendum: structural official path

Registered Dec 24, 2026 after a third external audit of draft
PR #90 (head f29b86b2) returned FIX FIRST. No official training
had started; test untouched. Extraction revision is now
depth-extract-v3: duplicate-only depth groups before snapshot
synchronization emit no samples and cannot maintain continuity.
Incidence on train and validation: zero stale groups before
synchronization, rebuilt caches array-identical, populations and
all 16 validation baseline composites unchanged (causal retrieval
k=1 BTC 0.0232, ETH 0.0705). The gate now consumes complete
scoring reports over a registered training seed panel with a
registered sampling seed; exploratory training ancestry and
last.pt exports are structurally ineligible; checkpoint
eligibility requires exactly both registered assets; preflight
validates against a frozen campaign manifest anchoring protocol,
manifest, array fingerprints including target values, baseline
report hash, and seed panel. Entrypoints, invariants, and attack
tests: docs/depth-official-path.md and
tests/test_depth_official_path.py. Full mapping:
docs/depth-audit-response.md.


## Fourth audit addendum: campaign admission

The fourth audit at c84cdeac verified extraction and UTC
leakage fixed and returned FIX FIRST on experiment admission:
duplicated evidence under seed labels, missing-equals-missing
sampling seeds, gate threshold outside the protocol hash,
campaign-independent gate invocation, and post-export sidecar
role editing. Admission now derives solely from the approved
campaign manifest v2 with selection artifacts and an evidence
ledger; see docs/depth-audit-response.md and
docs/depth-official-path.md. Extraction, metrics, populations,
and baseline numbers are unchanged; no official training has
started and the test split remains untouched.
