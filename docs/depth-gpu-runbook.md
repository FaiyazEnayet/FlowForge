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

    python -m flowforge.depth_models train --arch flow --cache-dir depth-cache --out runs/flow-seed0
    python -m flowforge.depth_models train --arch transformer --cache-dir depth-cache --out runs/transformer-seed0

Defaults are the frozen bake-off budget: 8000 steps, batch 64,
evaluation every 1000 steps on all validation windows per symbol,
early stop after 4 stale evaluations, hard cap 300 minutes per
track. Heartbeat lines print at every evaluation. Checkpoints save
atomically every 15 minutes, newest two kept, plus last.pt (the
resumable continuation state) and best.pt (model selection only).
Each run directory carries registry.jsonl and an immutable
experiment id derived from config, data fingerprints, and protocol
revisions; a different experiment cannot overwrite a completed run.

Before training, run the strict preflight and stop if it fails:

    python -m flowforge.bench preflight --manifest depth-cache/split-manifest.json --cache-dir depth-cache

If power cuts or the run stops, resume from last.pt, never best.pt:

    ls runs/flow-seed0
    python -m flowforge.depth_models train --arch flow --cache-dir depth-cache --out runs/flow-seed0 --resume runs/flow-seed0/last.pt

Resume restores model, optimizer, batcher and torch RNG, AMP
scaler, early-stopping state, and elapsed budget, and rejects
changed data, architecture, seed, or hyperparameters. Only budget
extensions (steps, minutes, patience, eval and checkpoint cadence)
may change.

## 6. Generate and score

    python -m flowforge.depth_models generate --checkpoint runs/flow-seed0/best.pt --cache-dir depth-cache --out runs/gen-flow.npz
    python -m flowforge.depth_models generate --checkpoint runs/transformer-seed0/best.pt --cache-dir depth-cache --out runs/gen-transformer.npz
    python -m flowforge.bench --data-root . --manifest depth-cache/split-manifest.json --split val --cache-dir depth-cache --synthetic-npz runs/gen-flow.npz --official --out runs/report-flow.json --md runs/leaderboard-flow.md
    python -m flowforge.bench --data-root . --manifest depth-cache/split-manifest.json --split val --cache-dir depth-cache --synthetic-npz runs/gen-transformer.npz --official --out runs/report-transformer.json --md runs/leaderboard-transformer.md

Generation writes a provenance sidecar beside each npz
(gen-flow.npz.manifest.json). Official scoring verifies it against
the scored population and conditioning and rejects unpaired
arrays.

## 7. Send back

    runs/flow-seed0/summary.json
    runs/flow-seed0/heartbeat.jsonl
    runs/transformer-seed0/summary.json
    runs/transformer-seed0/heartbeat.jsonl
    runs/report-flow.json
    runs/report-transformer.json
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
depth-extract-v2.
