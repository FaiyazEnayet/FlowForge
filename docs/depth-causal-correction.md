# Depth benchmark causal conditioning correction

Registered Dec 24, 2026, before any depth model was trained or any
model result inspected. This record preserves the original protocol,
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
