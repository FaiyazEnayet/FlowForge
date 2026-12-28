# Conditional Generation of Limit Order Book Dynamics: Retrieval Strength, Evaluation Sensitivity, and Data Efficiency

## Headline result

**FlowForge improves conditional energy score by 8.23% over preregistered k8 historical retrieval on real BTC and ETH order-book data.** The improvement holds across both assets (BTCUSDT +10.63%, ETHUSDT +6.35%) and all ten validation seeds, with a paired 95% block-bootstrap interval of [7.04%, 9.50%] at 60-minute blocks. Lower energy is better: rectified flow scored 1.6165 against 1.7614 for eight-neighbor causal retrieval.

A retrieval saturation study and a separately registered 30-run learning-curve experiment (Study III) characterize how performance changes with comparator strength and training-data availability. Wider retrieval neighborhoods achieve lower energy scores, and doubling the training population from 50% to 100% closed 0.24 percentage points of the gap against 128-neighbor retrieval (95% interval [-0.41, +0.98] percentage points). The registered decision is yellow: publish the exploratory result and close active modeling. No further recording campaign is earned by this evidence.

## Abstract

We investigate whether rectified flow can generate synthetic limit order book dynamics that accurately reflect preceding market conditions. Using independently recorded BTCUSDT and ETHUSDT depth data, we compare conditional generation with causal historical retrieval and other statistical baselines. On the registered validation comparison, rectified flow improves conditional energy score by 8.23% over eight-neighbor historical retrieval, with a paired 95% block-bootstrap interval of 7.04% to 9.50% and positive improvements across both assets and all ten training seeds. A conditioning reassignment experiment demonstrates that the aggregate benchmark can remain unchanged while conditional energy deteriorates by 23.53%. Wider retrieval neighborhoods achieve lower energy scores, motivating a separately registered 30-run learning-curve experiment. Increasing the training population from 50% to 100% improves flow energy by 1.42% and closes 0.24 percentage points of the gap against 128-neighbor retrieval. The study identifies substantial trajectory concentration in several development conditions and leaves independent-period generalization unresolved. We provide a reusable evaluation framework for examining conditional fidelity, retrieval strength, uncertainty, and data efficiency in financial time-series generation.

## 1. Research question

Aggregate fidelity asks whether generated windows look like observed windows overall. Conditional fidelity asks the sharper question: given the preceding minute of market activity, does the generated distribution of the next minute match what actually followed similar conditions? FlowForge measures both, and shows they can disagree completely.

## 2. Data and reconstruction

BTCUSDT and ETHUSDT depth were independently recorded Dec 17-24, 2026 (346 sessions), reconstructed from snapshot plus diffs, and sampled once per second into 60-step windows. Frozen splits by UTC session start: train Dec 17-20, validation Dec 21, sealed test Dec 22-23, Dec 24 quarantined. The sealed test period remains untouched. Raw recordings, per-window data, generated trajectories, and weights stay private pending licensing review; this report publishes aggregate evidence only.

## 3. Experimental design

Rectified flow (3,743,500 parameters) is conditioned on four historical regime summaries from the preceding minute. Comparators are causal historical retrieval at neighborhood sizes k in {1, 4, 8, 16, 32, 64, 128}, unconditional chunk-copy, and a causal transformer. Scoring uses eight Study II summaries, fair Monte Carlo energy with 16 matched samples per query, exact retrieval scoring, and CRPS as a secondary measure. Uncertainty uses paired stratified segment-aware block bootstrap. The k8 comparator was the registered primary comparator for Study II conditional evaluation; Study III's primary endpoint was gap closure against k128.

## 4. Aggregate evaluation

On the original aggregate benchmark, causal retrieval led: retrieval k1 pooled 0.0480, flow 0.0660, chunk-copy 0.0896, transformer 0.1433. Both neural tracks returned the registered decision do_not_scale. Flow beat chunk-copy on both symbols and the transformer in 10 of 10 paired seeds.

## 5. Conditional evaluation

| Method | Conditional energy |
|---|---:|
| Historical retrieval, k=8 | 1.7614 |
| Rectified flow | 1.6165 |

Flow improved on k8 by 8.23% pooled, +10.63% on BTCUSDT and +6.35% on ETHUSDT, positive across 10 of 10 training seeds on the same validation population. Against wider retrieval the picture changes: k16 +2.70%, k32 -0.11% with an interval spanning zero (inconclusive, not equivalence), k64 -1.44%, k128 -2.04%. Flow also scored 7.21% better than unconditional chunk-copy descriptively, with no significance claim for that comparison. Zero exact duplicates were observed in 1,766,400 matched generated windows under the implemented comparison. Validation near-copy fractions were BTC 1.04% and ETH 1.93% against a 1.01% real reference and a 5.07% cap.

The validation day had previously been used for aggregate evaluation and checkpoint selection, so this is prospective validation of a newly registered endpoint, not an independent holdout.

![Conditional energy against retrieval neighborhood size](figures/retrieval-saturation.svg)

## 6. Evaluation sensitivity

Reassigning generated windows to different conditioning queries left the original aggregate composite unchanged while flow conditional energy deteriorated by 23.53% in the development experiment. The unconditional chunk-copy control changed by 0.07%. An aggregate benchmark alone cannot distinguish correct conditional assignment from reassignment; the reusable harness in `flowforge.evaluation` measures this difference directly.

![Conditioning reassignment sensitivity](figures/reassignment.svg)

## 7. Retrieval saturation

Flow sits between k16 and k32 on conditional energy. Narrow retrieval is beatable by a learned conditional generator; wide retrieval, which averages many historical continuations, remains ahead. Any conditional generation claim that reports only a narrow retrieval comparator is incomplete, which is why the full grid is published here.

## 8. Data efficiency (Study III)

Study III trained at 25%, 50%, and 100% of eligible training sessions in two folds, two panels, and three seeds: 30 runs, 8,000 successful updates each, 3.15 GPU-hours against a six-hour cap. Flow beat k8 at every fraction (+5.97%, +4.39%, +4.90%). Against k128, flow trailed by 0.82%, 3.11%, and 2.87% respectively. Doubling from 50% to 100% improved flow energy by 1.42% and closed 0.24 percentage points of the k128 gap, far below the registered 3-point green threshold. Full detail: [study-iii.md](study-iii.md).

![Learning curves](figures/learning-curves.svg)

![Gap closure and uncertainty](figures/gap-closure.svg)

## 9. Trajectory concentration

Development F1 ETH near-copy reached 19.45% against a 1.01% real reference; that original clearance failure remains unresolved and disclosed. In Study III, 47 of 60 trajectory cells exceeded the near-copy cap (18/24 at 25%, 20/24 at 50%, 9/12 at 100%), with a worst cell of 29.21% against a 5.04% cap. Exact duplicates were zero. Retained-query closure remained about +0.25 percentage points, supporting the limited-closure finding after filtering, without establishing that generated trajectories are free of training-path reuse.

![Trajectory concentration](figures/concentration.svg)

## 10. Conclusions

FlowForge earns its headline: a learned conditional generator beating its preregistered k8 historical retrieval comparator by 8.23%, replicated in direction across development, validation, and every Study III training fraction. The same program shows exactly where that advantage ends, why aggregate evaluation misses conditional failure, and that more within-period data at this scale does not close the gap against wide retrieval fast enough to earn another recording campaign. Active modeling closes here. The evaluation harness, registered protocols, and aggregate evidence remain as the reusable contribution.

Reopening requires new evidence, not more compute: independently obtained, lawfully usable data showing at least 3 percentage points of closure against k128 with the remaining green conditions met, a bounded external collaboration with licensed data and a concrete hypothesis, or repeated external demand on the evaluation harness. The sealed Dec 22-23 period remains sealed under the existing registration, and Dec 24 remains quarantined.

## Reproducibility

Published aggregates live in `examples/study-iii/aggregates.json` and `examples/study-iii/decision.json`. Verify the arithmetic and registered decision with:

```sh
python scripts/verify_study_iii.py
```

Public aggregate evidence verifies arithmetic and gate consistency. Independently reproducing the complete bootstrap and scoring process requires the private per-query evidence, which is not published.
