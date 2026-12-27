"""Paired, stratified, segment-aware block bootstrap.

Resampling units are blocks, not queries, so temporal dependence
inside a block is preserved. Blocks are resampled independently
within each stratum (for example a fold), with the original block
count per stratum, and the same block draws apply to every method
and symbol. Strata are weighted equally in the pooled statistic.
An empty required stratum invalidates the run instead of silently
dropping it.

Segment-aware block construction splits clock blocks at recording
session or segment discontinuities, so no resampling unit spans a
gap. A nominal 120-minute setting can therefore produce shorter
realized units when sessions are shorter; report realized unit
sizes alongside the nominal length.
"""
from __future__ import annotations

import numpy as np

from .contracts import as_finite_array


def segment_aware_blocks(timestamps_ms, segment_ids, block_minutes):
    """Block key per query: clock block split at segment changes.

    A new block starts whenever the clock block changes or the
    segment changes, whichever comes first. Segment identity should
    combine session and segment so reused segment labels across
    sessions still split.
    """
    ts = as_finite_array(timestamps_ms, "timestamps_ms", ndim=1)
    seg = np.asarray(segment_ids)
    if seg.shape != ts.shape:
        raise ValueError("segment_ids must align with timestamps_ms")
    if np.any(np.diff(ts) < 0):
        raise ValueError("timestamps_ms must be nondecreasing")
    minutes = float(block_minutes)
    if not np.isfinite(minutes) or minutes <= 0:
        raise ValueError("block_minutes must be positive")
    clock = np.floor(ts / (minutes * 60_000.0)).astype(np.int64)
    keys = np.empty(ts.shape[0], dtype=np.int64)
    current = 0
    keys[0] = 0
    for i in range(1, ts.shape[0]):
        if clock[i] != clock[i - 1] or seg[i] != seg[i - 1]:
            current += 1
        keys[i] = current
    return keys


def block_summary(block_keys):
    keys = np.asarray(block_keys)
    if keys.size == 0:
        raise ValueError("block_keys must not be empty")
    _, counts = np.unique(keys, return_counts=True)
    return {
        "n_blocks": int(counts.size),
        "min_queries": int(counts.min()),
        "median_queries": float(np.median(counts)),
        "mean_queries": float(counts.mean()),
        "max_queries": int(counts.max()),
        "singleton_blocks": int(np.sum(counts == 1)),
        "singleton_query_fraction": float(np.sum(counts == 1) / keys.size),
    }


def paired_stratified_bootstrap(strata, reps=2000, seed=0):
    """Improvement intervals for a generator against comparators.

    strata: list of dicts, one per stratum, each with
      "blocks": block key per query,
      "generator": per-query generator scores,
      "comparators": {name: per-query comparator scores}.
    All arrays in a stratum align by query. The statistic per
    comparator is 1 - mean(generator) / mean(comparator), computed
    per stratum and averaged with equal stratum weight. The same
    block draws serve every comparator, preserving pairing.
    """
    if not strata:
        raise ValueError("at least one stratum is required")
    if int(reps) < 1:
        raise ValueError("reps must be positive")
    prepared = []
    names = None
    for s in strata:
        blocks = np.asarray(s["blocks"])
        gen = as_finite_array(s["generator"], "generator scores", ndim=1)
        if blocks.shape != gen.shape or gen.size == 0:
            raise ValueError("each stratum needs nonempty aligned scores")
        comps = {k: as_finite_array(v, f"comparator {k}", ndim=1)
                 for k, v in s["comparators"].items()}
        if not comps or any(v.shape != gen.shape for v in comps.values()):
            raise ValueError("comparators must align with generator scores")
        if names is None:
            names = sorted(comps)
        elif sorted(comps) != names:
            raise ValueError("every stratum must carry the same comparators")
        uniq, inverse = np.unique(blocks, return_inverse=True)
        sums = {"generator": np.bincount(inverse, weights=gen, minlength=uniq.size)}
        for k in names:
            sums[k] = np.bincount(inverse, weights=comps[k], minlength=uniq.size)
        counts = np.bincount(inverse, minlength=uniq.size).astype(float)
        prepared.append((uniq.size, counts, sums))

    def statistic(draws):
        out = {k: 0.0 for k in names}
        for (n_blocks, counts, sums), draw in zip(prepared, draws):
            w = np.bincount(draw, minlength=n_blocks).astype(float)
            total = float(w @ counts)
            if total <= 0:
                raise ValueError("empty stratum in bootstrap replicate")
            gen_mean = float(w @ sums["generator"]) / total
            for k in names:
                comp_mean = float(w @ sums[k]) / total
                if comp_mean <= 0:
                    raise ValueError("comparator mean must be positive")
                out[k] += (1.0 - gen_mean / comp_mean) / len(prepared)
        return out

    point = statistic([np.arange(p[0]) for p in prepared])
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in names}
    for _ in range(int(reps)):
        draws = [rng.integers(0, p[0], size=p[0]) for p in prepared]
        values = statistic(draws)
        for k in names:
            samples[k].append(values[k])
    return {
        k: {
            "point": point[k],
            "ci95": [float(np.percentile(samples[k], 2.5)),
                     float(np.percentile(samples[k], 97.5))],
            "reps": int(reps),
        }
        for k in names
    }
