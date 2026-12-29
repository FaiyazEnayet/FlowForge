# lob-eval

Standalone, zero-dependency Rust evaluation crate matching FlowForge's `depth-metrics-v3` benchmark suite and conditional evaluation scoring definitions.

It computes exact empirical 1D Wasserstein-1 marginals, autocorrelation errors, zero-mass-aware conditional diagnostics, physical validity and cross-feature consistency checks, fair and exact weighted energy scores and CRPS, reassignment advantage, and segment-aware paired stratified block bootstrap intervals.

## Build and Test

```bash
cd lob-eval
cargo build --release
cargo test
```

## CLI Usage

Score generated depth windows against real depth windows (12 features per row, JSON `[n_windows][steps][12]` or CSV grouped by `--steps`):

```bash
./target/release/lob-eval score --real real.json --gen gen.json --steps 60
./target/release/lob-eval score --real real.csv --gen gen.csv --steps 60
```

Compute descriptive LOB summary statistics (mid-price return dispersion, spread quantiles, imbalance5, microprice tilt proxy, zero-return mass):

```bash
./target/release/lob-eval summary --input real.json --steps 60
```

Compute conditional scoring metrics (fair/exact energy score, CRPS, reassignment advantage):

```bash
./target/release/lob-eval conditional payload.json
```

Compute segment-aware paired stratified block bootstrap intervals:

```bash
./target/release/lob-eval bootstrap payload.json
```

Run the built-in synthetic throughput benchmark:

```bash
./target/release/lob-eval bench 200
```

## Python Parity Verification

From the FlowForge repository root:

```bash
python3 scripts/verify_lob_eval_parity.py
```

The script compares the compiled Rust binary directly against `flowforge.bench.metrics`, `flowforge.evaluation.scoring`, and `flowforge.evaluation.bootstrap`, asserting exact numerical agreement and reporting side-by-side timing.

## License

Apache-2.0
