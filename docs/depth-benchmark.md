# FlowForge Depth benchmark v1: specification

Status: registered Dec 24, 2026, before the official corrected-model comparison.
Headline metrics and splits are frozen for v1. Corrections registered
the same day, before any official model result existed: causal
conditioning replaced the original oracle regime summary, and an
external audit then required split and cache identity enforcement,
causal persistence, exact Wasserstein-1 (metric revision
depth-metrics-v2), extraction edge-case fixes (extraction revision
depth-extract-v3), complete checkpoint resume, and a
machine-enforced gate. A final correction the same day, also before
any official training: the miniature end-to-end campaign found the
spread-by-volatility terciles structurally ineligible for
continuous generators under zero-inflated returns, fixed as metric
revision depth-metrics-v3 below. All are recorded in
docs/depth-causal-correction.md. Preliminary 250-step development
measurements were observed before this revision; the gate below is
frozen before the official corrected-model comparison, and no claim
is made that no earlier neural validation numbers were seen.
Changing metrics, splits, or the gate after official model results
would turn the benchmark into a tuning target, so further changes
require a new version.

## Purpose

Score any generator of BTCUSDT and ETHUSDT limit-order-book dynamics
against held-out real days, on the structure industry actually checks:
marginal distributions, temporal dependence, conditional structure,
and physical validity. The benchmark is code plus protocol. Raw
recorded data is never redistributed through this repo.

## Data and splits

- Source: Dec 17-24, 2026 depth recording (Binance aggregated depth at
  100ms plus aggTrades, REST snapshot of 1000 levels per side),
  validated Dec 24, 2026: 346 sessions, 344 valid complete, 0 invalid,
  reconstructed top-of-book agreement 1.0 minimum across complete
  sessions.
- Frozen day splits by session start UTC date, valid complete sessions
  only: train Dec 17-20 (180 sessions), validation Dec 21 (48), test
  Dec 22-23 (96). All Dec 24 sessions are quarantined, including the
  storm-cut final partial session per asset.
- Leakage rules: normalization, regime scaling, baseline fitting,
  and model tuning use train only. Validation is for model selection.
  Test is touched once per model family for headline numbers. Windows
  and their history never cross session boundaries, recovery
  snapshots, event gaps over 5 seconds, or invalid samples, and a
  retained window's history plus target must lie inside its split's
  UTC dates. No random-window splits across days. Target-derived
  statistics appear in scoring only, never as conditioning.
- Identity rules: the manifest is validated for session
  disjointness across splits, frozen UTC dates, and quarantine
  exclusion. Feature caches embed provenance (manifest SHA-256,
  split, session list, feature schema hash, extraction revision,
  per-window session, segment, and timestamps, array digests) and
  loaders reject any cache whose identity does not match the
  request exactly. Shape compatibility never establishes identity.
  Generated exports carry a sidecar manifest binding them to the
  scored population and conditioning; official scoring rejects
  unpaired arrays, and exploratory scoring is labeled as such.
- Licensing: recorded Binance data is read from a local path only.
  Publish code, aggregate statistics, and findings. No raw data, and
  no synthetic data or model weights until a documented licensing
  review of the applicable Binance terms clears them.

## Known limits, stated plainly

- 100ms aggregated diffs: no order ids, no queue position, no cancel
  attribution. This is Level-2 depth, not LOBSTER or Level-3 data.
- Exchange event time only; no receipt clock, so latency is
  unrecoverable and no latency claim is made.
- Seven days is one market regime, two assets. Scores describe this
  population, not crypto markets in general.
- Fixture numbers are never mixed with real-data numbers. Every table
  states population, split, seed, and units.

## Representation

The book is reconstructed from snapshot plus diffs and sampled once
per second. A window is 60 steps. Features per step, in order:
log mid return (bps), spread (bps), log bid depth top 5, log ask
depth top 5, imbalance top 5, log bid depth top 20, log ask depth
top 20, imbalance top 20, log trade count, signed volume ratio,
log trade volume, log depth update count. Trade aggregates cover the
second ending at the sample time; the book state includes depth
events with event time at or before the sample time and none after.
Windows are non-overlapping and deterministic.

Conditioning is causal. Each 60-second target window carries a regime
vector summarizing the 60 seconds strictly before it: mean spread,
mean absolute log mid return, mean log trade count, and mean top-5
imbalance. The history length matches the target length, so the
conditioning summary and the generated window describe equal spans
and neither side of a comparison sees more market time than the
other. The first window of each session or post-recovery segment has
no clean history and is excluded, with counts reported. Retrieval
queries, retrieval candidates, and model inputs all use this same
causal vector, so every conditional method faces identical
information. A generator enters the benchmark by emitting windows in
this representation; the CLI scores an external npz with one array
per symbol and no code changes.

## Headline metrics (frozen)

All components are lower-better. The headline composite is their mean.

1. Marginal: mean per-feature exact empirical 1D Wasserstein-1
   distance between real and generated windows, normalized by the
   real feature std. Exact means CDF integration over the combined
   support; the retired 2001-point quantile approximation is
   preserved only as the previous metric revision.
2. Temporal: mean absolute autocorrelation error at lags 1, 5, 10
   seconds for returns, absolute returns, spread, and imbalance.
3. Conditional: mean of spread-by-volatility-tercile error, imbalance
   and signed-volume lead-correlation error, and a responsiveness
   proxy (signed 5s forward return after top-decile signed-volume
   seconds, threshold from real data). The proxy is a gate, not an
   impact claim: generated windows carry no agent orders, so true
   responsiveness is measured only in the simulator phase.
4. Validity: mean rate of nonpositive spread, out-of-range imbalance,
   negative depth, and nonfinite values in generated windows.

Missing-support policy: a volatility tercile with real support but
no generated support, or a responsiveness estimate with fewer than
10 qualifying seconds on either side, is recorded as missing
support and marks the method inestimable and ineligible for the
gate as a candidate. The numeric component follows a deterministic
missing-support scoring convention, never a silent zero: a missing
tercile is charged the distance to the nearest occupied generated
bin mean, and a missing responsiveness estimate is charged the full
real response magnitude. The convention is a registered imputed
discrepancy, not a proven mathematical bound. Degenerate
constant-series correlations are recorded explicitly; a generated
series that collapses where the real series does not is
inestimable. Frozen persistence, whose missing support is
definitional, therefore keeps a numeric composite for comparison
while remaining flagged. Tied tercile edges collapse bins
deterministically and are recorded. Nonfinite generated values
mark the composite NaN and inestimable.

Zero-mass terciles (depth-metrics-v3, Dec 24 2026): real
one-second absolute returns are zero-inflated, 63.2 percent exact
zeros for BTCUSDT and 61.3 percent for ETHUSDT on validation, so
tercile edges are the 1/3 and 2/3 quantiles of the nonzero
absolute returns and the exact-zero mass joins the lowest
stratum. Under depth-metrics-v2 the edges were quantiles of all
absolute returns, the first edge was exactly 0.0, and the first
bin held exact zeros only, which continuous generators cannot
populate; every neural checkpoint would have been ineligible
regardless of quality. The miniature campaign caught this before
official training, so no official result is affected. A generator
with no near-zero returns still misses the lowest stratum and is
ineligible, and the marginal return distribution charges any
missing zero mass. Validation baselines were recomputed under v3
(causal retrieval k=1 BTC 0.0255, ETH 0.0706); v2 composites are
preserved in docs/depth-causal-correction.md as the prior
revision.

Secondary diagnostics (per-feature marginals, per-series ACF errors,
conditional components, validity rates, depth-imbalance consistency
residuals, nested-depth violations, zero-trade consistency, and raw
versus projected validity for projected generators) are reported in
the JSON but never redefine a headline miss as a win. The physical
projection is part of the neural generator definition; its
correction frequency and magnitude are reported so validity is
never improved silently.

## Baselines (frozen set)

- Persistence: hold the last observable historical book state
  frozen, flow features at no-change values. Causal, and an
  auxiliary sanity control in the gate; it receives the last book
  state rather than the regime summary, so it is not an
  information-parity rival. The retired first-target-state version
  is a labeled diagnostic outside the gate.
- Chunk-copy: whole train windows, unconditional, seeded.
- Causal regime retrieval: exact nearest train window by causal
  regime vector, same symbol, distance standardized by train regime
  std, ties to the lowest train index. The conditional control a
  generator must beat under information parity. A stochastic variant
  draws uniformly among the eight nearest candidates, seeded.
- Gaussian VAR(1): linear dynamics on standardized features with
  Gaussian residuals, fit inside train windows only, scored raw.
  A projected variant is a labeled diagnostic so the validity
  asymmetry against projected neural generators is explicit.
- Oracle regime chunk-copy (diagnostic only): the retired baseline
  that matched on each target window's own regime summary. Reported
  solely to quantify the original conditioning flaw. It never enters
  the gate and is not an achievable causal baseline.

## Bake-off gate

Two model tracks maximum, small scale, identical splits and tuning
budget. A track scales only if, on validation, it beats chunk-copy
and persistence on the headline composite, its conditional and
temporal components are each no worse than causal regime retrieval,
and its composite improves on causal regime retrieval by at least
5 percent relative. The 5 percent figure is a resource decision
rule registered before the official corrected-model comparison, not a scientific constant: it
exists so substantial compute is not spent chasing negligible gains.
Generation for the gate is paired: each validation window is
generated conditional on its own causal regime vector, the same
information retrieval receives. Causal retrieval with k=1 is the
registered primary comparator; the k=8 stochastic variant is a
secondary comparator and is never substituted after results arrive.
The gate is implemented in flowforge/bench/gate.py as an auditable
decision object (per asset and pooled, every criterion with value,
comparator, and threshold), rejects oracle and diagnostic methods
categorically, and requires complete matched comparison identity:
manifest hash, validation split, registered metric and extraction
revisions, identical ordered window populations, and identical
conditioning hashes for both registered symbols. Missing identity
never passes, exploratory candidate scores are rejected, estimable
flags are required explicitly, retrieval and chunk-copy must
themselves be estimable, and seed aggregation enforces the
registered seed panel exactly. Checkpoint selection evaluates all
validation windows per symbol by default, and only an estimable
evaluation with finite components can become the selected
checkpoint.
If neither track clears the gate inside the bake-off budget,
neither scales, and the null is reported with the same prominence
as a win.

## Running

    python -m flowforge.bench --data-root <extracted-sessions> \
        --manifest split-manifest.json --split val --jobs 4 \
        --cache-dir /tmp/depth-cache \
        --out report.json --md leaderboard.md

Outputs are aggregate scores and counts only, serialized as
strict JSON (non-finite values are null with reason fields, never
bare Infinity or NaN tokens). The causal feature cache
(train-w60-causal.npz, val-w60-causal.npz) is a local convenience
outside the repo; delete it to force re-extraction. Cache
validation is fail-closed and shared by every loader: the expected
array set is determined independently of the cache, the digest
mapping must cover it exactly, undeclared arrays are rejected,
session references must be in bounds and belong to the symbol,
history and target timing must be exact, window identities must
be unique, and reconciliation totals must agree with the arrays.
Official training and export require the split manifest alongside
the cache; manifest-free loading is explicitly exploratory only.

Official synthetic scoring requires the approved campaign
manifest, the campaign evidence ledger, and the run registry
retaining the export receipt. Admission derives from the
campaign alone: protocol hash (gate threshold, comparison
rules, and admission source inside; every admission entrypoint
requires the frozen protocol to equal the live decision rule),
split manifest, train and validation array fingerprints
recomputed from the actual arrays and window ids, seed panel,
sampling seed, and the frozen configuration for the run's
architecture and training seed, checkpoint-selection population
and generation steps included. A cache that would fail
preflight cannot produce an official report. Scoring also
requires the complete sidecar (schema
flowforge-depth-generated-v4) and the independent selection
artifact beside the export, cross-checked field by field, so a
post-export sidecar edit cannot upgrade checkpoint role, and
verifies the export exactly against the receipt appended to
the run registry at export time, so substituting generated
arrays and updating sidecar digests is rejected. The scorer
appends the report digest and export receipt digest to the
evidence ledger before returning the report. The gate consumes complete scorer-schema
reports, selection artifacts, and ledger entries; derives
panel, sampling seed, configurations, baseline identity, and
fingerprints from the campaign with no caller duplicates;
rejects repeated experiment, lineage, attempt, or checkpoint
evidence under different seed labels; and requires the exact
approved baseline report including its training identity. The
numerical comparison helper is labeled numerical only and
cannot issue an official decision. Full inventory:
docs/depth-official-path.md. Scoring the sealed test split additionally requires
a frozen confirmation authorization artifact naming the manifest
hash and protocol revisions, checked before any test recording or
cache is loaded.

Before official training or scoring, run the strict preflight:

    python -m flowforge.bench preflight \
        --manifest split-manifest.json --cache-dir depth-cache \
        --campaign-manifest campaign-manifest.json \
        --baseline-report examples/depth_benchmark_val_results.json

Every check is a measurable assertion against a frozen campaign
manifest (schema flowforge-depth-campaign-v2) approved before
training: protocol hash including the gate threshold and
comparison rules, split manifest SHA-256, train and validation
array fingerprints (window ids, conditioning, and target
values), approved baseline report SHA-256 and canonical digest
with complete score bodies, registered training seed panel,
sampling seed, candidate architectures, and one frozen
configuration per experiment. Editing protocol constants, emptying baseline score
bodies, or changing target arrays while preserving window ids and
regimes fails preflight. Split and test-partition metadata
disjointness, cache provenance with complete digests, required
symbol sets, window reconciliation, and storage headroom are also
checked. A candidate campaign manifest can be generated with
--write-campaign-manifest, --registered-seeds, and
--sampling-seed; it becomes the
frozen anchor only once approved and recorded, and generation
alone approves nothing. It establishes that this command did not read
test recordings; historical non-access needs an access policy and
logs and is not claimed. Missing external anchors fail closed.
