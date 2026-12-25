# Depth bake-off GPU runbook (RTX 3070, 8GB)

Two tracks, identical splits and step budget: state-sequence flow
matching (about 3.7M parameters) against a causal transformer over
per-second book tokens (about 4.8M parameters). Both condition on
symbol plus a causal regime vector from the 60 seconds strictly
before each target window. Validation selects the checkpoint, and
generation is paired on validation causal regimes. Test is never
loaded by training. See docs/depth-causal-correction.md.

Run one short command at a time. Stop and paste the output back if
any step errors.

## 1. Check the GPU

    nvidia-smi

Expect the RTX 3070 listed with about 8GB. Paste the top lines back
before installing anything.

## 2. Set up the environment (WSL)

    cd ~/flowforge-depth-benchmark
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    python -c "import torch; print(torch.cuda.is_available())"
    python -c "import torch; print(torch.cuda.get_device_name(0))"

The last two lines must print True and the RTX 3070 name.

## 3. Place the data cache

Copy these local files into a `depth-cache` folder in the repo root.
They are feature windows, not raw recordings, and stay off git.

    depth-cache/train-w60-causal.npz
    depth-cache/val-w60-causal.npz
    depth-cache/split-manifest.json
    depth-cache/campaign-manifest.json

## 4. Smoke test both tracks

    python -m flowforge.depth_models smoke --arch flow --out runs/smoke-flow
    python -m flowforge.depth_models smoke --arch transformer --out runs/smoke-transformer

Each prints a summary and npz shapes. Fixture data only, minutes at
most. Then check memory headroom in a second terminal:

    nvidia-smi

Expected training memory is under 2GB at batch 64 with mixed
precision. The 8GB card has room to spare; batch size stays 64 so
both tracks race under identical conditions.

## 5. Bake-off runs

    python -m flowforge.depth_models train --arch flow --cache-dir depth-cache --manifest depth-cache/split-manifest.json --campaign-manifest depth-cache/campaign-manifest.json --out runs/flow-seed0
    python -m flowforge.depth_models train --arch transformer --cache-dir depth-cache --manifest depth-cache/split-manifest.json --campaign-manifest depth-cache/campaign-manifest.json --out runs/transformer-seed0

Defaults are the frozen bake-off budget: 8000 steps, batch 64,
evaluation every 1000 steps on all validation windows per symbol,
early stop after 4 stale evaluations, hard cap 300 minutes per
track. Heartbeat lines print at every evaluation. Checkpoints save
atomically every 15 minutes, newest two kept, plus last.pt (the
resumable continuation state) and best.pt (model selection only).
Official training requires the split manifest alongside the cache;
manifest-free loading is exploratory only and cannot enter the
gate. Each run directory carries registry.jsonl plus lineage,
experiment, and attempt ids: the experiment id covers the full
config including budget and evaluation schedule, so 8k, 20k, and
40k runs never share an identity. A fresh run into a nonempty
output directory is rejected. Only an explicitly estimable
evaluation with finite components can become best.pt; ineligible
evaluations are recorded with reasons and count toward patience.
A run with no eligible checkpoint ends with status
no_eligible_checkpoint and no best.pt.

Before training, run the strict preflight and stop if it fails:

    python -m flowforge.bench preflight --manifest depth-cache/split-manifest.json --cache-dir depth-cache --campaign-manifest depth-cache/campaign-manifest.json --baseline-report examples/depth_benchmark_val_results.json

If power cuts or the run stops, resume from last.pt, never best.pt:

    ls runs/flow-seed0
    python -m flowforge.depth_models train --arch flow --cache-dir depth-cache --manifest depth-cache/split-manifest.json --campaign-manifest depth-cache/campaign-manifest.json --out runs/flow-seed0 --resume runs/flow-seed0/last.pt

Resume restores model, optimizer, batcher and torch RNG, AMP
scaler, early-stopping state, and elapsed budget, and rejects
changed lineage (data, architecture, seed, precision, source, or
lineage hyperparameters). Budget or schedule extensions (steps,
minutes, patience, eval and checkpoint cadence) create a new
experiment id under the same lineage, recorded as a parent
relationship in the registry.

CUDA resume warning: generator states are converted to CPU byte
tensors on restore and checkpoints load to CPU first, but the
interrupted-GPU-run path has not yet been verified on the RTX
3070 with AMP enabled. Until that on-PC check passes, discard
interrupted GPU runs and restart them from their registered
training seeds; do not include resumed GPU results in the primary
campaign. Keep the discarded attempt directory and its
registry.jsonl: the registry records the attempt, and the restart
is a fresh attempt under the same registered seed, never a silent
replacement. Primary budget comparisons use fresh runs; a resumed
extension carries its registered best checkpoint forward verified,
or refuses to resume.

## 6. Generate and score

    python -m flowforge.depth_models generate --checkpoint runs/flow-seed0/best.pt --cache-dir depth-cache --manifest depth-cache/split-manifest.json --campaign-manifest depth-cache/campaign-manifest.json --seed 0 --out runs/gen-flow.npz
    python -m flowforge.depth_models generate --checkpoint runs/transformer-seed0/best.pt --cache-dir depth-cache --manifest depth-cache/split-manifest.json --campaign-manifest depth-cache/campaign-manifest.json --seed 0 --out runs/gen-transformer.npz
    python -m flowforge.bench --data-root . --manifest depth-cache/split-manifest.json --split val --cache-dir depth-cache --synthetic-npz runs/gen-flow.npz --official --campaign-manifest depth-cache/campaign-manifest.json --evidence-ledger runs/evidence-ledger.jsonl --export-registry runs/flow-seed0/registry.jsonl --out runs/report-flow.json --md runs/leaderboard-flow.md
    python -m flowforge.bench --data-root . --manifest depth-cache/split-manifest.json --split val --cache-dir depth-cache --synthetic-npz runs/gen-transformer.npz --official --campaign-manifest depth-cache/campaign-manifest.json --evidence-ledger runs/evidence-ledger.jsonl --export-registry runs/transformer-seed0/registry.jsonl --out runs/report-transformer.json --md runs/leaderboard-transformer.md

Generation first verifies the checkpoint training, validation,
and normalizer fingerprints against the supplied data and the
campaign configuration, appends an export receipt binding the
generated arrays and generation settings to the run registry
(runs/flow-seed0/registry.jsonl), then writes a sidecar v4 beside
each npz (gen-flow.npz.manifest.json) plus the independent
selection artifact (gen-flow.npz.selection.json). The sampling
seed must equal the campaign sampling seed (0 in the candidate
campaign). Generate only from best.pt, the registered selected
checkpoint: official scoring rejects last.pt exports, post-export
sidecar edits, substituted arrays even with updated sidecar
digests, edited generation settings, exploratory ancestry,
reordered or modified arrays, incomplete sidecars, fixture
exports, tiled conditioning, and caches that would fail
preflight. Scoring verifies each export against the receipt in
its run registry and appends each report digest and receipt
digest to runs/evidence-ledger.jsonl; keep that file and the run
registries with the campaign record and send them back with the
reports. Export each registered checkpoint once under the
campaign seed: the first retained receipt is authoritative and
a second, different export is refused.

## 7. Send back

    runs/flow-seed0/summary.json
    runs/flow-seed0/heartbeat.jsonl
    runs/transformer-seed0/summary.json
    runs/transformer-seed0/heartbeat.jsonl
    runs/report-flow.json
    runs/report-transformer.json
    runs/evidence-ledger.jsonl
    runs/flow-seed0/selection.json
    runs/transformer-seed0/selection.json
    runs/flow-seed0/registry.jsonl
    runs/transformer-seed0/registry.jsonl
    runs/leaderboard-flow.md
    runs/leaderboard-transformer.md

Keep best.pt files on the PC until the licensing review decides
whether weights can move. The corrected bake-off gate from
docs/depth-benchmark.md decides scaling: beat chunk-copy and
persistence on the validation composite, conditional and temporal
components no worse than causal regime retrieval, and at least
5 percent relative composite improvement over causal regime
retrieval. If neither track clears it, neither scales. All earlier
cache files and bundles are obsolete; use only the provenance
cache files listed in step 3, rebuilt under extraction revision
depth-extract-v3.
