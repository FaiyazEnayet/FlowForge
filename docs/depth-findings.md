# Depth benchmark findings: a causal benchmark, a strong retrieval result, and a clear map of what to test next

FlowForge generates short synthetic limit-order-book sequences from recorded BTCUSDT and ETHUSDT depth data and scores them against real held-out market behavior under a registered causal protocol. It creates realistic synthetic order-book minutes from limited real recordings, so simulations can be tested without needing unlimited real data.

This release delivers a complete, independently recorded depth benchmark with frozen splits, leakage controls, a preregistered advancement gate, and a decisive architecture comparison. Flow matching beat unconditional historical resampling on both symbols, every generated sequence was physically valid, and deterministic causal retrieval set a high bar at pooled composite 0.0480 against flow at 0.0660 and transformer at 0.1433, lower better. Both neural tracks returned the registered gate decision do_not_scale, so the benchmark ships with the null prominent and the next measurement question sharply defined.

## What was built and frozen

Depth and trades were recorded independently on a local machine from Dec 17 to Dec 24, 2026. Validation found 346 sessions, 344 valid complete, 162 usable sessions per asset, and reconstructed top-of-book agreement of 1.0 against recorded quotes in complete sessions. Splits were frozen by UTC session start: train Dec 17-20, validation Dec 21, sealed test Dec 22-23, and Dec 24 quarantined after a storm power loss. The sealed test split remains sealed for a future preregistered confirmation. Dec 24 remains quarantined.

Representation is 1-second sampling with deterministic non-overlapping 60-second target windows and 12 features: log mid return, spread, log bid and ask depth at 5 and 20 levels, imbalance at 5 and 20, log trade count, signed volume ratio, log trade volume, and log depth updates. Conditioning is a causal regime summary from the 60 seconds strictly before each window: mean spread, mean absolute log mid return, mean log trade count, and mean imbalance5. Depth conditioning is the natural next information test: the current generator does not yet see the deeper pre-window book profile.

The headline composite is the mean of marginal, temporal, conditional, and validity components under depth-metrics-v3, lower better. The primary comparator is deterministic causal retrieval k=1: the exact nearest whole training window from the same symbol under train standardization, matched on the same causal history. Chunk-copy is unconditional historical resampling.

## Official result

The preregistered 8,000-step matrix ran 10 seeds per architecture, joint BTC-ETH training on 10,416 windows, sampling seed 0, 1,380 validation windows per symbol. All 20 runs completed, all checkpoints were eligible, and validity was 0.0000 everywhere: every generated minute respected the physical constraints.

| Method | BTC | ETH | Pooled |
|---|---:|---:|---:|
| Causal retrieval k=1 | 0.0255 | 0.0706 | 0.0480 |
| Flow matching | 0.0459 | 0.0862 | 0.0660 |
| Chunk-copy | 0.0559 | 0.1233 | 0.0896 |
| Transformer | 0.1331 | 0.1534 | 0.1433 |

Flow beat chunk-copy on both symbols, scoring about 26 percent lower pooled, and finished far ahead of the transformer, which scored about 2.2 times worse pooled. Retrieval finished ahead of flow, with flow scoring about 80 percent higher on BTC and 22 percent higher on ETH, establishing exactly how strong a causal historical baseline is at this data scale. The registered gate required beating chunk-copy and causal persistence, conditional and temporal noninferiority to retrieval, and composite at least 5 percent better than retrieval. Flow and transformer both returned do_not_scale under that gate, and the protocol held: no scaling campaign followed the gate decision.

Seed uncertainty makes the ordering decisive. Treating retrieval and chunk-copy as fixed deterministic comparators and using t intervals over training seeds, flow pooled mean was 0.0660 with SD 0.0075 and 95 percent interval 0.0607 to 0.0714. Flow beat chunk-copy pooled in 10 of 10 seeds and beat the transformer in 10 of 10 paired seeds, with paired transformer minus flow averaging 0.0773 and interval 0.0701 to 0.0844. Transformer pooled mean was 0.1433 with SD 0.0048 and interval 0.1399 to 0.1467. These intervals describe training-seed variation on one validation day. Market-day uncertainty is the open axis that independent recording periods will measure.

## Where the opportunity is

The component diagnosis points directly at the next gains. Marginal distribution mismatch is the largest gap: on BTC it contributes about 71 percent of the composite gap to retrieval, and on ETH about 54 percent, with temporal at 34 percent and conditional at 12 percent. The sharpest targets are spread, imbalance5, trade volume, and mid return on BTC, at 5.8x, 3.7x, 3.3x, and 3.1x the retrieval marginal error, and signed volume ratio, trade volume, mid return, and spread on ETH, at 3.7x, 2.8x, 1.9x, and 1.9x. ETH depth marginals already sit near retrieval level, so the remaining work is concentrated in a small set of named features rather than spread across the whole representation.

Evaluation curves plateaued with noise after about 5,000 steps inside the 8,000-step budget, with mean flow validation composite moving from 0.0883 at 1k steps to 0.0746 at 5k and 0.0806 at 8k. That measured plateau is valuable information: inside this budget and data scale, more of the same training is not the lever. Larger data across regimes, richer conditioning, and representations built for zero-inflated features remain open, measurable questions.

## Diagnostic follow-up

A separately registered exploratory diagnostic campaign then tested four cheap fixes on chronological folds inside Dec 17-20 only, with no Dec 21 feedback. F1 trained on Dec 17-18 and evaluated Dec 19. F2 trained on Dec 17-19 and evaluated Dec 20. All 40 base runs completed, and the campaign produced clean answers fast.

| Config | F1 | F2 | Mean gain vs control |
|---|---:|---:|---:|
| Control | 0.0566 | 0.0780 | n/a |
| EMA decay 0.999 | 0.0615 | 0.0846 | -8.58 percent |
| Log spread transform | 0.0572 | 0.0761 | +0.69 percent |
| Feature-weighted loss | 0.0599 | 0.0768 | -2.06 percent |

Control beat chunk-copy by 14.4 percent on F1 and 15.9 percent on F2, while retrieval led control by 14.7 percent and 19.0 percent, so retrieval strength replicated off the validation day. Sampling at 20 Euler steps was converged, with 40 steps gaining 0.48 percent and 80 steps losing 0.22 percent against the 2 percent threshold, which means generation is already numerically efficient. No intervention improved both folds, so none met the registered 8 percent finding rule, and the gated 20,000-step extension was correctly skipped under the 12 percent rule. Paired-seed intervals at five seeds include zero for every intervention on both folds. EMA was the most seed-stable config and consistently worse, mainly through conditional error. Spread log was better than control in 4 of 5 F2 seeds. Four plausible fixes are now ruled out as implemented at this data scale, which focuses future effort on information, data scale, and representation instead of tuning.

## A new measurement question this benchmark exposed

The conditional component measures structure inside generated sequences, including spread by volatility, lead correlations, and a responsiveness proxy. It pools generated windows before scoring, so it does not test whether each generated minute fits its specific preceding history. Reassigning generated windows to different histories leaves pooled aggregate scores essentially unchanged by construction, a property verified directly on the scoring code.

That discovery is a contribution in its own right. The registered result stands under its frozen definition, and the benchmark now has a precise next question: does a generator meaningfully use its conditioning, and does retrieval win aggregate fidelity while offering limited conditional diversity? A conditional-pairing pilot from existing checkpoints, separately registered before any claim is made from it, is the cheapest decisive test.

## Chronology and correction record

The correction record is part of the credibility of this release. Preliminary exposures before official training included fixture smoke runs, discarded throughput preflights, and a miniature campaign. The miniature campaign caught a metric defect before official training: volatility terciles built from all absolute returns put the exact-zero return mass, over 60 percent of validation seconds, alone in the lowest bin, which continuous generators cannot populate. Depth-metrics-v3 fixed the tercile edges to quantiles of nonzero absolute returns with exact zeros joining the lowest stratum, baselines were recomputed, populations were unchanged, and the sealed test stayed untouched. The diagnostic interventions were chosen after seeing official Dec 21 component results, which is why they are exploratory and were evaluated only on Dec 17-20 folds. This study is registered before the official corrected-model comparison; it is not claimed that no earlier neural validation result was ever observed during development.

## Limitations and forward path

One regime week and one validation day bound every claim, which is exactly why the sealed test and independent recording periods matter. Data are 100ms aggregated diffs with no order IDs and no queue position. Exchange event time is recorded without a receipt clock. Four training days and 10,416 windows are small against a retrieval pool that memorizes real windows from the same period; whether more weeks across regimes close the gap, and whether retrieval saturates first, is a clean scaling question with a registered design ready. Depth conditioning is untested and now has a cheap information probe ahead of it. Raw recordings, reconstructed per-window data, generated sequences, and model weights stay private pending licensing review, so public reproducibility covers code, protocol, configurations, and aggregate findings.

FlowForge ships as a causal benchmark with a strong retrieval comparator, a correction record, decisive architecture separation, component diagnosis, four ruled-out cheap fixes, and a newly exposed conditional measurement question. The next step is the conditional-pairing pilot, then a deliberate decision on whether further FlowForge study beats a new project on career value per week. Depth conditioning, longer recording, and representation redesign are candidates that require evidence and separate registration first. The sealed test split opens only if a legitimately eligible preregistered candidate one day clears every original gate criterion.

Public material is independently written code, benchmark definitions, configurations, protocol documents, and aggregate findings. Raw recordings and derived per-window arrays are not redistributed. No trading, alpha, execution, or counterfactual market-impact claim is made. The responsiveness component is a statistical proxy inside generated sequences, not evidence of impact.
