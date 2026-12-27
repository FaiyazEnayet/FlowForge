# Conditional evaluation harness

`flowforge.evaluation` is a compact, model-independent library for
evaluating generative forecasts against the conditions they were
supplied. It depends only on NumPy. No market data, model weights, or
neural generation stack are required, so the core mathematics can be
used on any paired forecast and observation summaries.

It answers three separate questions that aggregate fidelity merges:

1. Does the generator use its conditioning? Controlled assignment
   destruction corrupts the pairing between forecasts and histories
   while holding the generated collection fixed.
2. Does that conditioning improve predictive accuracy? Conditional
   energy score and CRPS score each forecast distribution against its
   own observation.
3. How much historical breadth does the generator replace? A causal
   retrieval saturation grid compares it against increasingly wide
   historical ensembles.

## Scoring definitions

For forecast distribution F and observation y, the energy score is

    ES(F, y) = E||X - y|| - 0.5 * E||X - X'||

with X and X' independent draws from F. Lower is better. CRPS is the
one-dimensional case applied per summary dimension.

Two estimators are kept distinct:

- Fair sampled (`fair_energy_scores`, `fair_crps`): forecasts are
  Monte Carlo draws. The diversity term excludes self-pairs, removing
  the finite-sample bias that penalizes methods scored with fewer
  samples.
- Exact weighted (`exact_weighted_energy`, `exact_weighted_crps`):
  the forecast is a finite weighted distribution, for example k
  retrieved historical outcomes with weight 1/k each. The diagonal is
  included because it is part of the stated distribution. Duplicated
  support points score exactly as their combined weight requires.

All inputs fail closed. Empty populations, nonfinite values,
mismatched dimensions, and weights that do not sum to one raise
`ValueError` instead of producing a score.

## Pairing destruction

`pairing_destruction` reports conditional energy at reassignment
fractions 0, 0.25, 0.5, 0.75, and 1.0. The multiset of forecast
distributions is identical at every fraction, so an aggregate
evaluation that pools generated samples is invariant by construction.
A conditioning-sensitive method deteriorates; an unconditional
control stays flat. In the FlowForge development experiment, full
reassignment worsened flow conditional energy by 23.53% while the
aggregate composite remained unchanged and the unconditional
chunk-copy control changed by 0.07%.

## Retrieval saturation

`retrieval_scores` scores exact k-nearest historical retrieval over a
grid such as (1, 4, 8, 16, 32, 64, 128). Conditioning summaries are
standardized with reference-population statistics only. Exact ties
resolve to the lowest reference index. When timestamps are supplied,
a reference row is eligible only when its outcome window ends at or
before the query conditioning time, so future observations cannot
change the candidate set for an earlier query.

Widening k changes both the neighborhood and the forecast
distribution. A generator that beats k8 but trails k128 has replaced
a narrow historical lookup, not retrieval as a class. Report the
full grid.

## Paired stratified block bootstrap

`paired_stratified_bootstrap` resamples blocks independently within
each stratum, preserving the original block count per stratum, and
applies the same block draws to every comparator. Strata are weighted
equally. `segment_aware_blocks` splits clock blocks at session or
segment discontinuities so no resampling unit spans a recording gap.
Nominal block lengths can therefore produce shorter realized units;
`block_summary` reports realized unit sizes, singleton counts, and
the singleton query fraction. Intervals are conditional on the
observed recording period.

## Example

```python
from flowforge.evaluation import evaluate_conditional

report = evaluate_conditional(
    observations=observed_summaries,      # (n_queries, dim)
    forecasts=generated_summaries,        # (n_queries, samples, dim)
    history=causal_conditions,            # (n_queries, cond_dim)
    reference={"conditions": reference_conditions,
               "outcomes": reference_outcomes},
    retrieval_k=(1, 4, 8, 16, 32, 64, 128),
)
print(report["conditional_energy"], report["saturation"])
```

A runnable synthetic example is in
`examples/conditional_evaluation_demo.py`. Synthetic fixtures verify
software correctness; they are not empirical validation.

## Verifying published evidence

Published aggregate results can be reconciled without weights or raw
recordings:

```sh
python -m flowforge.evaluation.evidence docs/evidence/validation-aggregate.json
```

The verifier recomputes pooled scores, per-asset improvements, seed
consistency, comparator rankings, gate decisions, and interval
decision logic from `docs/evidence/validation-aggregate.json`.
Recomputing from aggregates verifies the reported statistical
calculation. It cannot establish that the underlying market windows
or generated trajectories were produced correctly.
