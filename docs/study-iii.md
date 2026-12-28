# Study III: Data Efficiency of Conditional Generation and Historical Retrieval

## Result in one paragraph

Flow beat k8 historical retrieval at every training fraction, consistent with the registered validation win of +8.23% against k8. Against the strongest comparator, k128, doubling the training population from 50% to 100% closed **0.24 percentage points** of the gap (95% interval [-0.41, +0.98] percentage points), against a registered green threshold of 3 percentage points. The decision is **yellow**: publish this exploratory result and close active modeling. No recording campaign is earned.

## Design

Separately registered exploratory learning-curve probe after validation Gate A passed and Gate B failed. It is not retroactive advancement, and the Gate B failure stands unchanged.

- F1: train Dec 17-18, 2026, evaluate Dec 19; 2,426 train and 1,390 eval windows per symbol.
- F2: train Dec 17-19, 2026, evaluate Dec 20; 3,818 train and 1,388 eval windows per symbol.
- Nested subsets at 25%, 50%, and 100% of eligible training sessions, whole sessions as the sampling unit, deterministic time-stratified allocation, BTC/ETH synchronized, two panels.
- Rectified flow, 3,743,500 parameters, seeds 0, 1, 2, batch 64, 8,000 successful updates per run, fixed final checkpoint, 20 Euler steps, 16 matched samples per query.
- 30 runs, 240,000 gradient updates, six GPU-hour cap. Recorded duration 3.15 hours.
- Retrieval grid k in {8, 16, 32, 64, 128}; primary closure against k128. Chunk-copy and relative-neighborhood controls included.
- Paired stratified segment-aware block bootstrap, 5,000 replicates, 30/60/120-minute sensitivity.
- Dec 21 was not read. Dec 22-23 remains sealed. Dec 24 remains quarantined.

## Energies

Lower is better. Equal fold-symbol weighting.

| Fraction | Flow | k8 | k16 | k32 | k64 | k128 | Chunk |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1.723598 | 1.833060 | 1.745077 | 1.703993 | 1.694798 | 1.709650 | 1.927157 |
| 50% | 1.724519 | 1.803661 | 1.723110 | 1.684027 | 1.669908 | 1.672512 | 1.921002 |
| 100% | 1.700021 | 1.787570 | 1.703739 | 1.668600 | 1.655429 | 1.652614 | 1.921873 |

Flow versus k8: +5.97% at 25%, +4.39% at 50%, +4.90% at 100%. Flow versus k128: -0.82%, -3.11%, -2.87%.

## Primary and secondary contrasts

- Primary closure 50% to 100% against k128: **+0.241 percentage points**.
- 60-minute paired bootstrap 95% interval: **[-0.412, +0.983] percentage points**. 30-minute: [-0.316, +0.799]. 120-minute: [-0.467, +1.010].
- Early closure 25% to 50%: -2.294 percentage points.
- Raw flow-energy improvement 50% to 100%: +1.421%.
- k64 closure +0.577 points; k32 closure +0.521 points.
- Matched-exposure closure +0.190 points. Retained-query closure +0.245 points. Robustness-scale closure +0.188 points.
- Monte Carlo subset closure -0.184 points at 16 samples and -0.130 points at 64; movement 0.054 points passes the registered stability rule, while both subset estimates have the opposite sign from the full-population primary estimate.
- Conservative scenario value -2.688%: it does not cross zero.

Closure by subgroup: fold F1 -0.702 points, F2 +1.168; BTCUSDT +0.343, ETHUSDT +0.140; panel A +0.294, panel B +0.188; seed 0 +0.313, seed 1 +2.298, seed 2 -1.889.

## Registered decision

Green required all of: at least 3 points of closure against k128, at least 3% raw flow improvement, positive closure in both folds, both assets, both panels, and all seeds, an interval excluding zero, k64 closure at least 2 points, k32 closure positive, favorable shape in both doublings, matched-exposure closure at least 1.5 points, full-data flow within 2% of k128, Monte Carlo stability, concentration control passing, and the conservative scenario crossing zero.

Eleven conditions failed: primary closure, raw improvement, both folds, all seeds, interval excluding zero, k64 closure, favorable shape, matched exposure, full-data within 2%, concentration, and scenario crossing. The result is yellow rather than red because primary closure is positive and full-data flow is not more than 5% behind k128.

Machine-readable criteria, thresholds, observed values, and dispositions: `examples/study-iii/decision.json`.

## Concentration

Exact duplicates: 0. Near-copy cap exceedances: 47 of 60 cells (18/24 at 25%, 20/24 at 50%, 9/12 at 100%). Worst cell 29.21% against a 5.04% cap (F1 ETHUSDT, full data, seed 0). The full-data arm also exhibits concentration, so small training subsets alone do not explain it. This defines the scope of the result; it does not invalidate the registered k8 success.

## Limitations

Denser sessions within one period estimate the value of density, not the value of independent weeks. Four training days may be insufficient, and this study does not establish a performance plateau. It establishes that the registered evidence needed to justify another two calendar weeks of recording did not materialize. Short segments can collapse bootstrap blocks toward singletons and narrow intervals. Subgroup positivity is correlated across folds, panels, and seeds. Near-copy exceedances are reported and were not a green veto in the registration.

## Verification

```sh
python scripts/verify_study_iii.py
```

The verifier recomputes improvements, closure arithmetic, and the registered decision from `examples/study-iii/aggregates.json`, with an explicitly documented absolute tolerance of 1e-12 in native ratio units for recomputed continuous bootstrap endpoints and zero relative tolerance. Tolerance never applies to gate thresholds. Hashes, identities, counts, and categorical decisions require exact equality. Public aggregates verify arithmetic and gate consistency; reproducing the full bootstrap and scoring requires the private per-query evidence.
