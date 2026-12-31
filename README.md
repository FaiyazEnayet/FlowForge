<p align="center"><img src="docs/readme-banner.svg?v=type-20261017b" alt="FlowForge: Conditional diffusion for market microstructure" width="1200"></p>

<h1 align="center">FlowForge</h1>

<p align="center">
  <a href="https://github.com/FaiyazEnayet/FlowForge/actions/workflows/ci.yml"><img src="https://github.com/FaiyazEnayet/FlowForge/actions/workflows/ci.yml/badge.svg?label=CI&labelColor=24292f" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-fffbf0?labelColor=24292f" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?labelColor=24292f" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/built%20with-PyTorch%20%2B%20diffusion-301934?labelColor=24292f" alt="Built with PyTorch + diffusion">
</p>
<p align="center">
  <a href="https://faiyazenayet.github.io/FlowForge/docs/dashboard.html"><img src="https://img.shields.io/badge/Open-Demo-f4edda?style=for-the-badge&labelColor=0c1727" alt="Open Demo"></a>
  <a href="#method"><img src="https://img.shields.io/badge/Explore-Method-30475d?style=for-the-badge&labelColor=0c1727" alt="Explore Method"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Run-Locally-111f32?style=for-the-badge&labelColor=0c1727" alt="Run Locally"></a>
</p>

FlowForge generates short market-state sequences from recorded BTCUSDT data and tests how closely a model can reproduce observed market behavior. The result is synthetic data evaluated on the behavior it captures, with distributional and temporal checks that go well beyond a plausible price trace. It creates realistic synthetic order-book minutes from limited real recordings, so simulations can be tested without needing unlimited real data.


<p align="center"><a href="https://faiyazenayet.github.io/FlowForge/docs/dashboard.html"><img src="docs/demo.gif?v=market-windows-20261113" alt="FlowForge demo"></a></p>


Useful synthetic market data preserves local behavior alongside distributional and temporal structure. The sequence explorer connects all three views, so marginal fidelity and market dynamics can be read together in one place. Real and generated windows are independently sampled and compared by their relative time offsets.

## Research findings

FlowForge generates synthetic one-minute sequences of limit order book dynamics conditioned on the preceding minute of market activity.

On independently recorded BTCUSDT and ETHUSDT depth data, rectified flow improved conditional energy score by **8.23%** over the preregistered eight-neighbor historical retrieval baseline.

- BTCUSDT improvement: **10.63%**
- ETHUSDT improvement: **6.35%**
- Positive improvement across **10 of 10 training seeds**
- Paired 95% block-bootstrap interval: **[7.04%, 9.50%]**

### Conditional fidelity

Lower energy scores indicate better agreement with the observed conditional distribution of the evaluated market summaries.

| Method | Conditional energy |
|---|---:|
| Historical retrieval, k=8 | 1.7614 |
| Rectified flow | 1.6165 |

The registered comparison passed. Wider retrieval neighborhoods remained competitive, with k64 and k128 achieving lower scores than flow.

### What aggregate evaluation misses

Reassigning generated windows to different conditioning queries left the original aggregate composite unchanged while worsening conditional energy by 23.53% in the development experiment.

FlowForge includes reusable evaluation tools for measuring this difference, comparing retrieval neighborhoods, and estimating uncertainty with paired block bootstraps.

### Data efficiency

A separately registered 30-run experiment examined how performance changes with the amount of historical training data. Flow beat k8 retrieval at every training fraction.

Doubling the training population from 50% to 100% improved flow energy by 1.42%. The relative gap against k128 retrieval closed by 0.24 percentage points, with a 95% interval of [-0.41, +0.98] percentage points.

The experiment completed with a yellow decision under the registered criteria.

### Scope and limitations

The conditional validation day had previously been used for aggregate evaluation and checkpoint selection. Wider historical retrieval leads on the aggregate benchmark and at larger neighborhoods on conditional energy.

Trajectory concentration exceeded the diagnostic cap in 47 of 60 learning-curve cells. Independent-period generalization and the mechanism behind this concentration remain unresolved.

The sealed test period remains untouched.

[Research findings](docs/research-findings.md) · [Learning-curve study](docs/study-iii.md) · [Evaluation methodology](docs/conditional-evaluation.md) · [Reproducibility](REPRODUCE.md)

## Explore

- Select observed and generated windows independently and inspect them at a synchronized time cursor.
- Compare midprice, spread and imbalance, with synthetic sequences clearly labeled alongside real observations.
- Read marginal fidelity, discriminator and temporal diagnostics together.

## Method

Top-of-book quotes and signed trade flow become standardized windows. A regime-conditioned DDPM is evaluated against a conditional VAE using held-out discriminator tests, feature distributions, temporal autocorrelation and downstream prediction.

## Evidence at a glance

| Scope | Recorded result or contract |
| :--- | :--- |
| Recorded data | 14,378 seconds across eight sessions (3.99 hours, one BTCUSDT recording span) |
| Train / validation / test windows | 996 / 168 / 168 under the current session-disjoint split |
| Mean Wasserstein distance | DDPM 0.276; VAE 0.536 |
| Held-out discriminator AUC | DDPM 0.669; VAE 0.937 |
| Downstream direction task | DDPM-trained accuracy 0.626, equal to the majority baseline; VAE-trained 0.409 |

![Marginal fidelity against the VAE baseline](docs/results.png?v=market-windows-20261113)

### Model-family comparison (expanded corpus)

On the expanded 28-session corpus (train 18,468 / val 5,712 / test 5,712 windows, session-disjoint), the DDPM faces three challengers under identical splits, discriminators, tuning entitlement, and generation seeds: a compact causal GRU autoregressor, a history-conditioned DDPM, and rectified flow matching. Seed means on the 1,000-window strided test subsample:

| Method | Test W1 | Val joint | AUC | TSTR | NFE | s / 1k |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DDPM (retrained) | 0.138 | 0.024 | 0.734 | 0.476 | 100 | 29.8 |
| Autoregressive | 0.192 | 0.078 | 0.871 | 0.482 | 60 | 1.5 |
| Conditional diffusion forecast | 0.134 | 0.027 | 0.637 | 0.524 | 100 | 29.8 |
| Flow matching | 0.126 | 0.025 | 0.702 | 0.470 | 20 | 5.9 |

Flow matching and the history-conditioned DDPM show no measured W1 difference from the DDPM in the paired block-20 intervals, while the autoregressor reads a measurably higher W1 and the regime-matched chunk-copy reference reads lower still at 0.052. No TSTR difference survives the block-20 intervals. The full Pareto table, per-seed numbers, and paired intervals live in `examples/compare_families_results.json`, and the contract in `docs/model-family-challenge-contract.md`.

## Updating this project

Generator: `examples/build_dashboard.py`. The local interactive output is `docs/dashboard.html`.

## Run locally


```sh
python -m pip install -r requirements.txt
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
python examples/build_dashboard.py
```

## Technical design

Seven features describe each market-state window: log midprice return, transformed spread, bid and ask size, imbalance, signed flow and trade count. Regime conditioning uses a past lookback rather than the target window. The generator standardizes with training statistics and compares diffusion with a compact VAE baseline.

```mermaid
flowchart LR
  N0["Recorded quotes and trades"] --> N1["Market state windows"]
  N1["Market state windows"] --> N2["Session-disjoint splits"]
  N2["Chronological splits"] --> N3["DDPM"]
  N2["Chronological splits"] --> N4["Conditional VAE"]
  N3["DDPM"] --> N5["Held out diagnostics"]
  N4["Conditional VAE"] --> N5["Held out diagnostics"]
```

The denoiser is selectable: alongside the default convolutional stack, the model offers a dilated TCN, a compact 1-D U-Net and an attention variant, all held to the same parameter budget. An ablation harness (`examples/architecture_ablate.py`) measures theoretical and empirical receptive fields and compares the architectures in a single paired run. In that comparison the metrics split across fidelity, discrimination and validation loss, and that split supports a clear decision: the convolutional stack remains the default.

## Evaluation protocol

Splits are session-disjoint: whole recording sessions go to train, validation, or test, never split across them (six sessions train, one validation, one test). No raw second appears in more than one split by construction. Each session stands as its own segment, and the eight sessions together form consecutive ~30-minute recordings from a single ~5.6-hour span, which sets the scope for the evaluation. Evaluation asks separate questions about marginal distributions, temporal dependence, distinguishability and downstream utility, and answers each one on its own terms.

The model metrics below come from the previous split policy, and the next full retrain brings them onto the current split, building on the comparison layer described here.

The comparison layer is built for a rigorous headline comparison. Block resampling and the VAR baseline respect session and segment boundaries, so no copied block or fitted lag crosses a recording break, and every copied window traces back to a training index. Alongside the VAE, the DDPM also faces a regime-matched chunk-copy baseline (copy the training block whose regimes are closest to the target regimes, row by row) and a lightweight conditional autoregressive comparator. The legacy regime-matched reference uses offline block matching across multiple conditioning rows and is unsuitable for strictly causal per-query generation; the depth benchmark evaluates independent causal retrieval separately, and historical results produced before the tightened continuity checks retain their original provenance unless explicitly recomputed. All of them are scored under identical test conditions with repeated seeds and full latency and cost accounting. Wasserstein differences, discriminator AUC, and downstream TSTR differences carry block-bootstrap intervals at several block lengths; with a single test session, those intervals provide within-session evidence, ready to extend across days as more sessions are recorded.

The table above brings together two recorded populations: the recorded bundle (demo/metrics.json) reports 937 / 199 / 198 windows from the earlier study, while 996 / 168 / 168 is the current split population. The two studies also used different DDPM capacities (221,767 versus 480,775 parameters), so each set of figures stands as its own study, reported side by side for reference.

The diffusion result improves on the VAE in mean Wasserstein distance, and the held-out discriminator result shows how far that fidelity carries toward observations. The downstream direction task sits at the majority baseline level, which establishes a clear separation the design makes explicit: distributional fidelity and downstream predictive information measure different things, and FlowForge reports each one directly.

## Conditional fidelity findings

FlowForge generates synthetic one-minute order-book trajectories conditioned on recent market observations and evaluates them against independently recorded BTCUSDT and ETHUSDT depth data. The benchmark measures aggregate distributional fidelity, conditional predictive accuracy, and sensitivity to incorrect conditioning, with a rectified flow model, a causal transformer, historical retrieval baselines, and paired block-bootstrap uncertainty estimates.

In a controlled development experiment, reassigning generated forecasts to different market histories left the aggregate composite unchanged while conditional energy score deteriorated by 23.53%. The unconditional chunk-copy control changed by 0.07%.

On a prospectively registered conditional validation endpoint, flow achieved 8.23% lower energy score than eight-neighbor causal retrieval across ten training seeds, with a reported paired 95% interval of 7.04% to 9.50%. Flow also scored 7.21% better than unconditional chunk-copy descriptively, with no significance claim for that comparison. The advantage disappeared against broader historical retrieval: the estimated difference against 32-neighbor retrieval was -0.11% with an interval spanning zero, and 128-neighbor retrieval achieved the lowest pooled energy score among the evaluated methods, ahead of flow by 2.04%.

| Evaluation | Finding |
|---|---|
| Aggregate fidelity | Causal retrieval led the original neural comparison, pooled 0.0480 against flow 0.0660, both neural tracks do_not_scale |
| Conditional energy against k8 | Flow improved by 8.23% |
| Conditional energy against chunk-copy | Flow improved by 7.21% descriptively |
| Conditional energy against k32 | -0.11%, interval spanning zero |
| Conditional energy against k128 | Flow trailed by 2.04% |
| Training-seed consistency | 10/10 positive against k8 |
| Conditioning reassignment | Flow energy deteriorated by 23.53% in development |
| Unconditional control | Energy changed by 0.07% under reassignment |
| Trajectory diagnostics | Development F1 ETH concentration clearance failure remains unresolved |

The validation day had previously been used for aggregate evaluation and checkpoint selection, so this is prospective validation of a newly registered endpoint, not an independent holdout. The reusable harness in `flowforge.evaluation` provides fair sampled and exact weighted energy scoring, CRPS, pairing destruction, causal retrieval saturation, and paired stratified segment-aware block bootstrap for other forecast generators. Full report: [docs/conditional-fidelity-report.md](docs/conditional-fidelity-report.md). Harness guide: [docs/conditional-evaluation.md](docs/conditional-evaluation.md). Published aggregate evidence can be reconciled with `python -m flowforge.evaluation.evidence docs/evidence/validation-aggregate.json`.

## Depth benchmark findings

Independently recorded BTCUSDT and ETHUSDT depth data, frozen causal splits, and a preregistered advancement gate produced a decisive comparison. Pooled composite on the Dec 21, 2026 validation day, lower better: causal retrieval 0.0480, flow matching 0.0660, chunk-copy 0.0896, transformer 0.1433. Flow beat chunk-copy on both symbols and beat the transformer in 10 of 10 paired seeds, with validity 0.0000 everywhere. Causal retrieval set the high bar, and both neural tracks returned the registered gate decision do_not_scale. Full findings, component diagnosis, diagnostic follow-up, and correction record: [docs/depth-findings.md](docs/depth-findings.md).

### `lob-eval` parity and throughput

A standalone, zero-dependency Apache-2.0 evaluation crate ([`lob-eval/`](lob-eval/README.md)) mirrors FlowForge's `depth-metrics-v3` scoring, conditional estimators, and segment-aware paired stratified block bootstrap. Recorded parity verification on 40 windows per side (60 steps x 12 features):

| Engine | Time | Throughput | Max abs error |
| :--- | ---: | ---: | ---: |
| Reference (`score_windows`) | 8.612 ms | - | reference |
| `lob-eval` (compute-only) | 2.724 ms | 1.76M rows/sec | `1.83e-15` (tol `1e-10`) |

```sh
cd lob-eval && cargo test --locked && cargo build --release --locked
cd .. && python3 scripts/verify_lob_eval_parity.py
```

## Code and data

`flowforge/data.py` owns window construction and split discipline. `flowforge/models.py` defines the VAE and DDPM. `flowforge/evaluate.py` owns the evaluation. `demo/` contains the compact recorded result bundle. `flowforge/bench/` is the registered Depth benchmark for BTC and ETH order-book generators, specified in `docs/depth-benchmark.md` with validation baseline scores in `examples/depth_benchmark_val_leaderboard.md`.


## Package

Run FlowForge from the published container image `ghcr.io/faiyazenayet/flowforge` or download the standalone `lob-eval` binary and crate archive from the [`v1.6.0` release](https://github.com/FaiyazEnayet/FlowForge/releases/tag/v1.6.0).

```sh
docker pull ghcr.io/faiyazenayet/flowforge:latest
docker run --rm ghcr.io/faiyazenayet/flowforge:latest --help
```

Read the full [package manual](PACKAGE.md) for registry authentication, `lob-eval` release assets, and source builds.

## Limitations

- The sample covers a focused BTCUSDT recording period and top-of-book data, which together define the current scope.
- Generated windows are distinguishable from held-out observations at the measured discriminator level. Marginal distance is one measure among the distributional, temporal and downstream checks reported here, and each check is reported on its own terms.
- Small recording gaps are handled on a strict 1-second grid: a new segment starts at every missing second, the bar after a gap is dropped so no log return ever spans more than one second, and every 60-row window covers exactly 59 seconds of elapsed time.

## License

[Apache-2.0](LICENSE). Third-party datasets, libraries and fonts retain their own terms.
