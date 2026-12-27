# Depth diagnostic campaign registration

Registered Dec 25, 2026, after the official bake-off completed.

## V1 decision, recorded

The official 8,000-step matrix (campaign
`f674df773463a971774eb7d05dcb7f6b5509341b20eccd6d73d21e88a0becc8d`,
head `d1354fb9`, depth-metrics-v3, 10 seeds per architecture,
sampling seed 0) completed Dec 25, 2026. Official gate decision:
flow `do_not_scale`, transformer `do_not_scale`. Mean pooled
composite: causal retrieval k=1 0.0480, flow 0.0660, chunk-copy
0.0896, transformer 0.1433. Flow beat chunk-copy on both symbols
and trailed retrieval by 80% on BTC and 22% on ETH.

Per the registered benchmark protocol, if neither track clears
the gate inside the bake-off budget, neither scales, and the
null is reported with the same prominence as a win. Official
scaling is therefore closed. No 20k, 40k, or capacity campaign
runs under the official protocol. The transformer branch ends;
its 8k results stand as the registered comparison.

## Exploratory status

Everything in this campaign is exploratory follow-up, separately
registered here, with separate experiment identities. It cannot
enter the official gate, cannot reopen scaling, and produces no
December 21 feedback: development evaluation happens only on
chronological folds inside Dec 17-20, 2026. The Dec 22-23 test
split stays sealed. Dec 24 stays quarantined. V2 candidate
selection is not spent on this campaign; V3 test authorization
requires a legitimately eligible preregistered candidate meeting
every original gate criterion, which this campaign cannot
produce by construction.

## Development folds

| Fold | Training (UTC) | Development evaluation (UTC) |
|---|---|---|
| F1 | Dec 17-18, 2026 | Dec 19, 2026 |
| F2 | Dec 17-19, 2026 | Dec 20, 2026 |

A window enters a fold side only when its full 60-second causal
history and its 60-second target lie inside that side's UTC
bounds. Session boundaries, segment breaks, and causal regime
vectors carry through from extraction unchanged. Normalization,
retrieval pools, chunk-copy pools, and fitted transforms are
recomputed independently per fold from fold-train windows only.
Retrieval k=1 and chunk-copy baselines are computed per fold
before any training run.

## Queue

Seeds 0-4, 8,000 steps, batch 64, learning rate 0.0002,
evaluation every 1,000 steps on the full fold evaluation
population, patience 4, sampling seed derived as in the
official harness. Sequential and resumable; interrupted attempt
directories are preserved and the seed restarts fresh.

1. Original flow control, both folds (10 runs).
2. Sampling convergence: 20, 40, and 80 Euler steps from the
   control best checkpoints, no retraining.
3. EMA flow, decay 0.999 initialized from the original weights,
   evaluation and checkpoint export use EMA weights, raw
   optimizer trajectory unchanged (10 runs).
4. Train-fitted log spread transform before standardization,
   inverted before physical projection and scoring; metric
   definitions unchanged (10 runs).
5. Targeted feature-weighted flow loss: 2x on spread,
   imbalance5, log trade volume, and mid return, 1x elsewhere,
   weights normalized to mean one (10 runs).
6. Gated extension: the best intervention at 20,000 steps,
   seeds 0-4, both folds, only under the stop rule below.

## Stop rules, enforced by the queue runner

- Sampling: stop increasing Euler steps when doubling them
  improves mean pooled composite by less than 2%.
- Intervention: counts as a finding only if it improves pooled
  composite on both folds with at least 8% mean pooled gain
  against the fold controls.
- Extension: 20,000 steps runs only if an intervention improves
  mean pooled composite by at least 12%, improves on both
  folds, and worsens neither conditional nor temporal error on
  either fold. Otherwise the queue stops after step 5.
- Freeze: analysis freezes Dec 28, 2026. After the freeze, the
  decision is whether the exploratory findings warrant a
  separately registered future study. No queue edits after
  intermediate results except these rules.

## Runtime

Observed official matrix: 20 runs of 8,000 steps in about 71
minutes on the RTX 3070, about 3.5 minutes per run including
evaluation and scoring. This queue is 40 runs of 8,000 steps
(about 2.4 hours), sampling sweeps (minutes), and at most 10
extension runs of 20,000 steps (about 1.5 hours). Maximum about
4 GPU-hours. Electricity at roughly 300W whole PC is about
1.2 kWh, under $0.50.

## Chronology disclosure

Registration is before the official corrected-model comparison
only for the bake-off itself. Preliminary exposures before this
registration, disclosed in full: fixture smoke runs, discarded
250-step throughput preflights on a superseded cache, a
300-step miniature campaign that discovered the zero-mass
tercile metric bug corrected in depth-metrics-v3 before official
training, and the completed official matrix results summarized
above. The diagnostic interventions were chosen after seeing
official December 21 component results, which is exactly why
they are exploratory and evaluated only on Dec 17-20 folds.

## Depth conditioning

Deferred until after Jan 2, 2027. It deserves its own registered
study with a depth-aware retrieval comparator under information
parity, controlled conditioning ablations, and ideally an
independently recorded replication period. It is not part of
this queue.

## Jan 2, 2027 ship plan

- Dec 25: freeze the official negative result, register this
  diagnostic campaign.
- Dec 26: fold baselines, controls, sampling convergence.
- Dec 27: EMA and spread transform runs.
- Dec 28: feature weighting, extension decision, analysis
  freeze.
- Dec 29: paired uncertainty analysis and failure decomposition.
- Dec 30: research report and reproducibility verification.
- Dec 31: independent evidence audit and documentation.
- Jan 1: buffer.
- Jan 2: ship benchmark and findings.

Honest headline if retrieval remains ahead: on a held-out
validation day of independently recorded BTCUSDT and ETHUSDT
order-book data, neither conditional flow matching nor an
autoregressive transformer satisfied the preregistered
advancement criteria; flow matching improved on unconditional
historical resampling while causal regime-matched retrieval
remained the strongest primary comparator; marginal distribution
mismatch and asset-dependent temporal and conditional errors are
the principal remaining limitations; the confirmation split
remains sealed.
