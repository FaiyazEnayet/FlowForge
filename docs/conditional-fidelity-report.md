# Conditional fidelity in generative order-book models: assignment sensitivity and retrieval breadth

## Abstract

Generative order-book models are frequently evaluated through
distributional properties of simulated trajectories. Such evaluation
can overlook whether a generated trajectory corresponds to its
supplied historical condition. This study investigates that
distinction using independently recorded BTCUSDT and ETHUSDT depth
observations and a causal benchmark comparing rectified flow matching
with historical retrieval.

In a controlled reassignment experiment on development data,
disrupting the correspondence between generated forecasts and
observed histories preserved the aggregate composite while increasing
conditional energy score by 23.53%. An unconditional resampling
control changed by 0.07%.

On a prospectively registered validation endpoint, flow achieved
8.23% lower conditional energy score than predefined eight-neighbor
retrieval across ten training seeds. Increasing retrieval breadth
reduced this advantage. Flow trailed 128-neighbor retrieval by
2.04%. The validation day had previously informed aggregate
checkpoint selection, and an earlier trajectory-concentration
diagnostic remained unresolved.

These findings demonstrate the importance of evaluating forecast
assignment and historical comparator breadth alongside aggregate
fidelity. The study covers a single recording period and does not
establish generalization across market regimes.

## Setup

Depth and trade data for BTCUSDT and ETHUSDT were independently
recorded from December 17 to December 24, 2026. Frozen splits by UTC
session start: training December 17 to 20, validation December 21,
sealed test December 22 to 23, quarantined December 24. The sealed
test remains untouched.

Each query is a 60-second order-book window summarized in eight
dimensions. Conditioning uses four causal regime summaries from the
60 seconds before the target window: mean spread, mean absolute log
mid-price return, mean log trade count, and mean imbalance. Flow
matching was trained jointly on both assets. Historical retrieval
returns whole training windows from the same symbol, scored as an
exact finite weighted distribution. Chunk-copy resamples training
windows unconditionally and serves as the negative control.

Conditional accuracy is measured with the energy score. Sampled
forecasts use the fair finite-ensemble estimator, which excludes
self-pairs from the diversity term. Retrieval uses the exact weighted
estimator, including the diagonal, because the k retrieved outcomes
are the stated forecast distribution. Uncertainty uses a paired,
stratified, segment-aware block bootstrap: blocks split at session
and segment discontinuities, symbols share block draws, and strata
are weighted equally. The reusable implementation is documented in
[conditional-evaluation.md](conditional-evaluation.md).

## Aggregate evaluation cannot see assignment

The original aggregate benchmark pooled generated windows, so its
score is invariant to reassigning generated forecasts to different
conditioning histories. The pairing-destruction experiment showed
this directly on development folds. Full reassignment left the
aggregate composite unchanged to floating-point precision, worsened
flow conditional energy by 23.53%, and moved the unconditional
chunk-copy control by 0.07%. Realistic samples assigned to the wrong
history score the same as realistic samples assigned to the right
one under aggregate evaluation.

That measurement gap is the central contribution. Conditional energy
scoring with fair finite-ensemble estimation, exact
finite-distribution retrieval comparators, a saturation grid,
negative controls, and trajectory diagnostics separates questions
that aggregate fidelity merges: whether samples look realistic,
whether they fit the moment they were conditioned on, and how much
historical breadth a learned model actually replaces.

## Aggregate result

On aggregate fidelity, causal retrieval led the original neural
comparison. Pooled composite on December 21, 2026, lower better:
causal retrieval 0.0480, flow matching 0.0660, chunk-copy 0.0896,
transformer 0.1433. Flow beat chunk-copy on both symbols and beat
the transformer in 10 of 10 paired seeds. Both neural tracks
returned the registered gate decision do_not_scale. Retrieval
preserves observed training trajectories, although their distribution
can differ from subsequent market observations. This aggregate null
stands unchanged alongside the conditional result.

## Development conditional result

Study II development folds inside the training period showed flow
improving pooled conditional energy over predefined eight-neighbor
retrieval by 7.25%, positive in both folds, with corrected stratified
bootstrap intervals excluding zero at 30, 60, and 120 minute block
lengths. The originally reported pooled interval was computed under
a bootstrap resampling deviation and was replaced by corrected
stratified inference before validation access.

Retrieval breadth narrowed the advantage on development data as well:
flow improved over k32 by 0.63%, and trailed k64 by 0.16% and k128
by 0.33%, with fold intervals including zero at wider breadths.

## Prospective validation

The December 21, 2026 conditional endpoint, comparators, sampling
streams, bootstrap procedure, and Gate A/B/C decision criteria were
registered before the evaluation was run
([study2-validation-amendment.md](study2-validation-amendment.md)).
Flow achieved lower energy score against k8 when conditioned on four
historical regime summaries. The observed improvement was 8.23% on
validation and 7.25% on development, under their respective
evaluation configurations. The configurations differ in checkpoint
population, seed count, sample count, and evaluation period, so the
numerical increase does not establish improved generalization.

| Method | Conditional energy | Mean CRPS | Flow improvement | 95% interval |
|---|---:|---:|---:|---:|
| Retrieval k1 | 2.9830 | 0.7873 | +45.81% | [44.50%, 47.17%] |
| Retrieval k4 | 1.9466 | 0.5124 | +16.96% | [15.57%, 18.50%] |
| Retrieval k8 | 1.7614 | 0.4648 | +8.23% | [7.04%, 9.50%] |
| Chunk-copy | 1.7420 | 0.4741 | +7.21% descriptive | not returned |
| Retrieval k16 | 1.6613 | 0.4387 | +2.70% | [1.91%, 3.58%] |
| Flow | 1.6165 | 0.4292 | reference | |
| Retrieval k32 | 1.6147 | 0.4264 | -0.11% | [-0.68%, 0.53%] |
| Retrieval k64 | 1.5935 | 0.4208 | -1.44% | [-1.86%, -1.01%] |
| Retrieval k128 | 1.5842 | 0.4185 | -2.04% | [-2.40%, -1.68%] |

Improvement against k8 was 10.63% on BTCUSDT and 6.35% on ETHUSDT.
All ten training seeds were positive against k8, and all twenty
seed-asset cells were positive. These are ten training seeds
evaluated on the same market day; they measure training variability,
with limited evidence about variation across market days. Paired
intervals excluded zero at 30, 60, and 120 minute block lengths.
Chunk-copy reassignment advantage remained near zero at -0.00014.

Unconditional chunk-copy also scored better than k8 on pooled
conditional energy, by approximately 1.10%, despite having almost
zero reassignment advantage. Flow scored approximately 7.21% better
than chunk-copy descriptively. No paired interval was returned for
the chunk-copy comparison, so no significance claim is made against
chunk-copy. The observation separates three properties: whether a
model uses conditioning, whether that conditioning improves
predictive accuracy, and whether the predicted distribution has
appropriate dispersion. A method can use conditioning information
and still achieve worse absolute predictive distribution scores than
an unconditional baseline.

## The limit is part of the result

The estimated difference against k32 was -0.11%, with a 95% interval
spanning zero. Flow trailed k64 by 1.44% and k128 by 2.04%, with
those intervals entirely below zero within this recording period.
Average CRPS gives the same ordering. Flow sits between sixteen and
thirty-two neighbors. Learned generation beats eight-neighbor
retrieval on conditional fidelity, and wider historical ensembles
remain ahead. Quoting the 8.23% without the saturation curve quotes
half the study.

Gate A passed and Gate B failed on numerical grounds: improvement
over k32 below 3%, the k32 interval includes zero, and the reversal
against the strongest wider comparator exceeded 1%. Gate C did not
trigger. The registered outcome is a completed benchmark and
measurement study. It does not earn automatic recording, depth
conditioning, or architecture scaling.

## Trajectory diagnostics and the unresolved clearance failure

On December 21, 2026, generated trajectories below the first
percentile of real evaluation nearest-training distances were 1.04%
for BTCUSDT and 1.93% for ETHUSDT, against a 1.01% real reference
and a 5.07% cap. Both assets passed. ETH remains approximately 1.9
times the real reference. Zero exact duplicates were found among
1,766,400 matched generated windows checked. Exact duplicate
detection cannot exclude partial or approximate reuse. The
validation sensitivity excluded zero queries, so it supplied no
additional robustness through actual exclusion.

The original development clearance failure remains failed and
unresolved. In the F1 ETH development cell, 19.45% of generated
trajectories fell below the first percentile of real evaluation
nearest-training distances, against a 1.01% real reference and a
5.04% cap, with zero exact duplicates among 444,480 generated
trajectories. Trajectory-based sensitivity retained 7.25% pooled
improvement after excluding suspicious queries. A cleaner validation
day does not erase the development failure. Unresolved concentration
limits conclusions about sample novelty. No
absence-of-memorization claim is made.

## Limitations

December 21, 2026 was previously used for aggregate evaluation and
checkpoint selection. This is prospective validation of a newly
registered endpoint, not an independent holdout. Development folds
were exploratory and repeatedly exposed. Intervals are conditional
on the observed recording period, one regime, and do not cover other
weeks or model-selection uncertainty. Segment-aware blocks split at
session and segment discontinuities, so realized resampling units
can be shorter than their nominal 30, 60, or 120 minute settings.
Per-dimension CRPS and complete matched and reassigned energy
reporting promised in the amendment were not fully returned in the
validation artifacts; mean CRPS and per-seed matched and reassigned
distances were returned. That reporting deviation is recorded here
rather than repaired by rerunning the evaluation. The sealed
December 22 to 23 test remains untouched, and December 24 remains
quarantined.

## Reproducing the published numbers

Aggregate evidence is published in
[evidence/validation-aggregate.json](evidence/validation-aggregate.json)
and can be reconciled independently:

```sh
python -m flowforge.evaluation.evidence docs/evidence/validation-aggregate.json
```

The verifier recomputes pooled scores, per-asset improvements, seed
consistency, comparator rankings, gate decisions, and interval
decision logic. It also checks the recorded amendment, validation
code, and stream table digests for format. Recomputing from
aggregates verifies the reported statistical calculation. It cannot
establish that the underlying market windows or generated
trajectories were produced correctly.

## Conclusion

FlowForge establishes a causal benchmark where evaluation choice
decides which method looks better. Aggregate fidelity favors
historical retrieval. Conditional fidelity favors flow over
eight-neighbor retrieval, descriptively over unconditional
chunk-copy, and favors wider retrieval over flow. Assignment
destruction shows why aggregate scores cannot detect the difference.
The reusable harness in `flowforge.evaluation` makes that measurement
available to other forecast generators, with the saturation curve,
the clearance failure, and the aggregate null all visible.
