# FlowForge Package Manual (`ghcr.io/faiyazenayet/flowforge`)

Run FlowForge from the published container image or use the standalone zero-dependency `lob-eval` evaluation engine directly from the [`v1.6.0` release](https://github.com/FaiyazEnayet/FlowForge/releases/tag/v1.6.0).

## Quick start

### Option A: Container image (`ghcr.io`)

Pull and run the latest container image from GitHub Container Registry:

```sh
docker pull ghcr.io/faiyazenayet/flowforge:latest
docker run --rm ghcr.io/faiyazenayet/flowforge:latest --help
```

If pulling a private image, authenticate first with a personal access token carrying `read:packages`:

```sh
echo "$GITHUB_TOKEN" | docker login ghcr.io -u <username> --password-stdin
```

Expected output: the container entrypoint prints available commands and exits cleanly.

### Option B: Standalone `lob-eval` binary and crate (`v1.6.0`)

Prebuilt release assets are attached directly to [`v1.6.0`](https://github.com/FaiyazEnayet/FlowForge/releases/tag/v1.6.0):

- [`lob-eval-v1.6.0-linux-x86_64.tar.gz`](https://github.com/FaiyazEnayet/FlowForge/releases/download/v1.6.0/lob-eval-v1.6.0-linux-x86_64.tar.gz) (prebuilt Linux x86_64 binary)
- [`lob-eval-0.1.0.crate`](https://github.com/FaiyazEnayet/FlowForge/releases/download/v1.6.0/lob-eval-0.1.0.crate) (source crate archive, versioned independently at `0.1.0`)

```sh
tar -xzf lob-eval-v1.6.0-linux-x86_64.tar.gz
./lob-eval --help
```

### Option C: Build and verify `lob-eval` from source

```sh
cd lob-eval && cargo test --locked && cargo build --release --locked
cd .. && python3 scripts/verify_lob_eval_parity.py
```

Expected output: tests pass and parity verification reports max absolute error within the registered tolerance (`1.83e-15` vs `1e-10`).

## What it includes

- **Distributional and temporal evaluation**: Scores synthetic limit-order-book windows against recorded baselines using `depth-metrics-v3`.
- **Conditional estimators**: Computes conditional energy score and segment-aware paired stratified block bootstrap intervals.
- **High-throughput standalone engine**: `lob-eval` processes 40 windows per side in `2.724 ms` (`1.76M rows/sec`, compute-only) with zero runtime dependencies.
