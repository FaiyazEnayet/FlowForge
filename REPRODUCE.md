# Reproducing the FlowForge demo bundle

This documents the full pipeline from raw recordings to the shipped
`demo/` bundle. The bundle itself carries SHA256 hashes of its inputs
(see `demo/metrics.json` under `provenance`), so you can verify exactly
which run produced it.

## Raw data

The models train on limit-order-book recordings made with the toxicflow
recorder (sibling project). Each chunk is ~30 minutes of BTCUSDT top-of-book
data:

- `quotes.parquet`: time (ms), bid_px, bid_sz, ask_px, ask_sz at ~10 Hz
- `trades.parquet`: time (ms), price, qty, is_buyer_maker

The 8 chunks used for the published results are listed in
`data/split_manifest.json` with per-chunk full SHA-256 hashes of the raw
file bytes. Recordings are sequential in time with no overlap. Data
rights: recorded from public Binance market data (data.binance.vision);
no exchange account needed.

## Dataset provenance (C02)

The split manifest (schema v2) is the provenance record for the
dataset. It is committed to the repo, sanitized: chunk directories are
recorded as basenames only, never absolute local paths, so it contains
hashes and assignments, not raw data. The dataset NPZ stays gitignored;
rebuild it with step 1 below.

Each chunk entry records: session ID, directory basename, symbol,
combined SHA-256, per-file SHA-256 (quotes.parquet, trades.parquet),
split, seconds span / usable / missing, segment count, raw quote and
trade timestamp minima and maxima (ms), UTC day, recorder metadata and
recorder schema version. The manifest header records the schema
version, data transform version, random seed (null: the build is
deterministic, so no sampling seed exists), code SHA (repo HEAD at
build time, or null outside a git checkout), chunk and second counts,
the session split, and window counts.

The canonical hash is full SHA-256 of explicitly ordered raw file
contents: quotes.parquet bytes followed by trades.parquet bytes. The
manifest SHA is the canonical-JSON hash of the manifest content
excluding only the SHA itself and the wall-clock creation time, so the
same raw bytes built in separate processes yield the identical SHA.
Duplicate or overlapping raw sessions are detected before any chunk is
dropped, so a session whose bars are later dropped cannot hide a
duplicate.

Validation: `examples/demo.py` and `examples/sweep.py` validate before
training. A dataset built before this manifest loads only with
explicit `legacy=True`, is flagged legacy, and cannot publish new
benchmark evidence (metrics, sweep, or bundle artifacts built from it
would claim provenance the dataset cannot back). When a manifest file
is present on disk, demo and sweep cross-check it against the NPZ and
abort on mismatch; when it is absent, they proceed on the NPZ-embedded
manifest, and that embedded SHA is what gets cited. `examples/build_demo.py`
refuses to build when `runs/metrics.json` carries no split-manifest
SHA. `flowforge.data.validate_manifest` re-validates a manifest
against raw recording directories (recomputing every file hash and
timestamp range) for an independent check.

Limitation: the repo has no model checkpoint format, so the manifest
SHA is recorded in the NPZ, in `runs/metrics.json`, in
`runs/sweep.json`, and in the demo bundle provenance, but not in model
checkpoints. Rebuilding the dataset from the same recordings
reproduces the same manifest SHA; retraining is not bit-reproducible
across runs (see the README note on torch CPU training noise).

## Multi-session OOD plan and experiment (C05, parts 1 and 2)

Independent BTCUSDT recordings now span 26 distinct UTC days
(2026-10-30 to 2026-12-14), each a separate roughly 30-minute
top-of-book session recorded from public Binance market data. Three
further recording folders failed before flushing and are excluded,
never counted as sessions. `data/ood_manifest.json` is the committed
record: session identifiers, UTC days, time ranges, trade and quote
counts, and per-file SHA-256 hashes, plus a day-disjoint chronological
split plan (train 14 days, val 4, test 4, OOD 4). No UTC day and no
session appears in two splits, and the OOD split is the latest days.
Raw recordings stay local; the manifest contains hashes and counts
only, and its own SHA-256 covers the session list and split
assignment so any later edit is detectable.

The OOD sessions stay untouched until the model and config are
frozen: `flowforge.ood.OODHoldout` refuses access unless the config
hash matches the frozen hash recorded before any sweep. Regime
labels for subgroup fidelity come strictly from lookback aggregates
ending at each window's start, with thresholds fit on train lookbacks
only, and subgroup bins below the minimum window count report sample
sizes instead of metrics. Part 1 fixed this protocol and the plan;
part 2 ran the measured experiment under it, and cross-session
claims extend only as far as these 26 recorded days support.

Part 2 results (`examples/ood_experiment_results.json`, 99 KB) use
the config fixed in advance in `flowforge.ood.DEFAULT_OOD_CONFIG`:
the published baseline DDPM shape (ch 96, 3 blocks, 80 epochs, no
EMA), the demo VAE budget (25 epochs), regime-matched chunk-copy
with block length 4, seed 7 throughout. The config SHA-256
(`7923bc5b83d9d4a268d58390ab4ba6cb9dc0d6ffcb6862ef77c709c839212355`)
was recorded in a local freeze record before any test or OOD window
was built; no sweep or tuning touched test or OOD days. Models
trained on the 2,352 train windows only (val 672, test 672, OOD
672). Test was generated and scored first; OOD access was then
granted by the freeze guard under the frozen config, once.

Mean feature-group W1 (train-standardized units, bootstrap 95% CI,
200 resamples; lower is closer to real):

| split | DDPM | VAE | chunk-copy |
|---|---|---|---|
| test (Dec 2-7) | 0.189 [0.173, 0.211] | 0.502 [0.481, 0.527] | 0.206 [0.180, 0.233] |
| OOD (Dec 9-14) | 0.145 [0.134, 0.155] | 0.429 [0.417, 0.441] | 0.131 [0.125, 0.140] |

On test the DDPM edges out copying nearby real train windows; on
the later OOD days chunk-copy is ahead and the DDPM is close
behind, with overlapping intervals. The VAE trails both by a wide
margin on both splits. The OOD days are not harder in aggregate
than the test days for any method, even though their lookback
regimes sit far from train: every test and OOD window falls in the
wide-spread half against the train median, and 269 of 672 test
windows and 200 of 672 OOD windows sit above the train 90th
percentile of lookback volatility. Fidelity is weakest exactly
there: in the OOD volatility-tail bin, returns W1 is 0.58 for the
DDPM and 0.67 for chunk-copy against 0.11 and 0.38 in the
low-volatility bin. The DDPM's clearest OOD win is spread
(0.059 against chunk-copy 0.092), and its clearest loss is returns
(0.218 against 0.145). Two of the four test regime bins are scarce
(17 and 9 windows) and report sample sizes only, as designed.

Nearest-neighbor memorization ratios (generated median distance to
train over held-out val median distance; 1.0 means generated
windows sit as far from train as real held-out windows do): DDPM
0.99 on test and 0.91 on OOD, VAE 0.59 and 0.55, chunk-copy 0 by
construction. Tail coverage against val 1st/99th percentiles is in
the report per feature; the spread channel reads near 1.0 for
every method including chunk-copy, which records that val spreads
were systematically tighter than train, test, and OOD spreads
rather than a generator failure on its own. Four days per eval
split support these comparisons for the recorded days; they do not
establish regime robustness beyond the 26 sessions, and bootstrap
intervals resample overlapping windows, so they state within-split
precision rather than day-to-day variability. These numbers are a
different population and split from the published 8-chunk dataset
numbers and from any fixture number in tests.

```bash
python examples/ood_eval.py --check-manifest data/ood_manifest.json
# rebuild the manifest from local recordings:
python examples/ood_eval.py --sessions-root ~/path/to/BTCUSDT \
    --write-manifest data/ood_manifest.json
# run the frozen measured experiment (raw recordings stay local):
python examples/ood_eval.py --sessions-root ~/path/to/BTCUSDT \
    --manifest data/ood_manifest.json --run-experiment \
    --freeze-record runs/ood_freeze.json \
    --report examples/ood_experiment_results.json
```

## Data quantity, diversity and temporal quality (P01)

`flowforge/quality.py` audits each separate recording before it can
enter a dataset: timestamp monotonicity, quote crossing, source-time
alignment between trades, quotes and recorder metadata, missingness
on the one-second grid, trade and quote consistency, and one fixed
exchange symbol. Actual market dates and the gaps between sessions
are recorded as observed in `data/quality_report.json`; session
independence is never invented by relabeling chunks of one
recording. Effective coverage is stated in unique recorded seconds,
independent sessions and days, traded volume, and a volatility and
activity regime histogram, next to the window count and the overlap
factor relating the two. Building a dataset with
`examples/build_data.py` runs this audit automatically, refuses hard
violations, and writes the coverage section into the dataset card
from the same report, so the card always describes the recordings
actually built from.

The train-size comparison in `examples/data_scaling.py` uses only
the 14 train days frozen in `data/ood_manifest.json`
(2026-10-30 to 2026-11-23) as its pool. The manifest validation,
test, and OOD days (2026-11-25 to 2026-12-14) are excluded and stay
untouched: nothing here trains, tunes, or evaluates on them. Inside
the pool, the last two days are validation and the next two are
test, constant across arms, and the train arms are preregistered
nested prefixes: small 4 sessions, medium 7, large 10, so no UTC
day crosses partitions and train days precede validation days,
which precede test days. An overlap control arm samples the small
sessions at stride 4 instead of stride 10, matching the large arm's
window count from the same unique seconds. Model size, epochs,
paired seeds (0, 1, 2), and evaluation are frozen across arms:
DDPM, VAE, and regime-matched chunk-copy rows, generated windows
conditioned on the constant test regimes, scored by mean marginal
Wasserstein-1 with paired moving-block bootstrap intervals for
every arm difference. Standardization statistics come from the
large train arm for every arm, so the evaluation scale is identical
and no validation, test, or excluded day contributes to them.

Measured run (`examples/data_scaling_results.json`, plot in
`examples/data_scaling.svg`): the pool audit covers 14 sessions on
14 distinct days, 25,184 unique recorded seconds (7.00 independent
hours), 402,148 trades, activity from 2.38 to 44.09 trades per
second across sessions, with zero quality violations and zero
missing seconds. Test mean marginal W1 by arm (small, medium,
large, overlap): DDPM 0.801, 0.346, 0.255, 0.220; VAE 0.441,
0.438, 0.426, 0.402; chunk-copy 0.367, 0.186, 0.109, 0.338. The
large-minus-small paired block intervals exclude zero for every
method (DDPM -0.547, CI [-0.589, -0.482]; VAE -0.015, CI [-0.027,
-0.001]; chunk-copy -0.258, CI [-0.297, -0.194]), so added
independent days improve fidelity at this budget. The overlap
control keeps the comparison honest: at the large arm's window
count and optimizer-step count, denser sampling of the small
sessions matches or beats the large arm for the two neural methods
on test (large-minus-overlap +0.035 for DDPM, CI [+0.003, +0.067];
+0.024 for VAE, CI [+0.012, +0.037]), while chunk-copy, which has
no training to benefit from extra steps, is far worse from the
overlap arm than from genuine coverage (large-minus-overlap
-0.229, CI [-0.282, -0.151]). Validation ordering also favors the
large arm over overlap for both neural methods, and the validation
days are a different regime from test (mean realized volatility
1.19e-4 against 7.7e-5, activity 20.7 against 11.3 trades per
second), so that domain shift is reported in the results file
rather than pooled away. Read together: coverage gains are real,
and at fixed epochs part of the neural gain is training-step and
window-density gain, which a fixed-step rerun on more recorded
days can separate further. These numbers describe only the
recorded pool sessions; fixture numbers in tests are not
comparable to them.

```bash
PYTHONPATH=. python examples/data_scaling.py \
    --sessions-root ~/path/to/BTCUSDT
# writes examples/data_scaling_results.json,
# data/quality_report.json, and examples/data_scaling.svg
```

## Pipeline

All commands assume the repo root and `PYTHONPATH=.`.

### 1. Build the windowed dataset

```bash
python examples/build_data.py \
    ~/workspace/toxicflow/data/chunk1 \
    ... ~/workspace/toxicflow/data/chunk8 \
    --split "train:0,1,2,3,4 val:5 test:6,7"
```

Writes:
- `data/book_windows.npz` — standardized windows (gitignored)
- `data/split_manifest.json` — chunk hashes + split assignment (committed)
- `data/dataset_card.md`: sessions, hours, split tables, and the
  automatic temporal quality and effective-coverage section (committed)
- `data/quality_report.json`: per-session quality audit and coverage
  of the recordings built from (committed)

Splits are session-disjoint (FL3): whole chunks go to one split.

### 2. Sweep model configs (validation only)

```bash
python examples/sweep.py
```

Trains DDPM variants on train, scores on val (mean W1, discriminator
AUC), and compares against the moving-block and VAR(2) baselines (FL4)
with sampling latency. Writes `runs/sweep.json`. Test split untouched.

Measured compute (CPU): the 300-epoch DDPM configs take several hours
each. The baselines take seconds. See `runs/sweep.json` for per-config
train/sample times from the published run.

### 3. Train the winner and evaluate on test

```bash
python examples/demo.py
```

Trains the winning DDPM config (see `DDPM_*` at the top of
`examples/demo.py`) and the VAE baseline on train, generates for val/test
regimes, and prints the full report on test. Writes:
- `runs/metrics.json` — all metrics, including `split_manifest_sha256`
- `runs/eval_arrays.npz` — arrays for figures (gitignored)

### 4. Freeze the demo bundle

```bash
python examples/build_demo.py
```

Samples 64 real + 64 generated windows (seed 7) and writes:
- `demo/demo.npz` — ships with the repo
- `demo/metrics.json` — includes `provenance` with SHA256 of
  `runs/eval_arrays.npz` and `runs/metrics.json`, the split-manifest
  SHA, plus the DDPM config

### 5. Build the dashboard (optional)

```bash
python examples/build_dashboard.py
```

Writes `docs/dashboard.html` from the demo bundle.

## Offline smoke test

`tests/test_demo.py::test_demo_bundle_provenance` verifies the shipped
bundle: required keys exist, arrays are finite, and `provenance` has the
expected hashes and config. It does not need the raw data or a GPU.

```bash
python -m pytest tests/test_demo.py -q
```

## Environment

- Python 3.10+
- `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- `pip install -r requirements.txt`
- CPU only; no GPU required. The published DDPM was trained on CPU.

## What is NOT reproduced in CI

CI runs the unit tests only. Full training (sweep + demo) is documented
above with measured compute but not executed in CI. The shipped `demo/`
bundle is the precomputed output; its provenance hashes let you verify
it matches a documented run.

## Study III aggregate evidence

Published Study III aggregates live in `examples/study-iii/aggregates.json`, with the registered criteria and disposition in `examples/study-iii/decision.json`. Verify the arithmetic and decision with:

```sh
python scripts/verify_study_iii.py
python -m pytest tests/test_study_iii_publication.py -q
```

The verifier requires exact equality for identities, counts, and categorical decisions. Recomputed continuous bootstrap endpoints may differ by at most 1e-12 in native ratio units, absolute with zero relative tolerance, to absorb floating-point differences across numerical library versions. Tolerance never applies to gate thresholds.

Public aggregate evidence verifies arithmetic and gate consistency. Independently reproducing the complete bootstrap and scoring process requires the private per-query evidence. Raw recordings, per-query arrays, generated trajectories, checkpoints, and weights are not published. Dec 21, 2026 was not read by Study III, Dec 22-23 remains sealed, and Dec 24 remains quarantined.
