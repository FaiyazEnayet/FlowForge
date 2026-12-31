use std::collections::BTreeMap;

use crate::error::{check_finite_nonempty, EvalError, EvalResult};
use crate::microstructure::quantile_sorted;

/// Deterministic SplitMix64 PRNG for reproducible bootstrap draws with zero external deps.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Block key per query: clock block split at segment discontinuities.
pub fn segment_aware_blocks(
    timestamps_ms: &[f64],
    segment_ids: &[i64],
    block_minutes: f64,
) -> EvalResult<Vec<i64>> {
    check_finite_nonempty(timestamps_ms, "timestamps_ms")?;
    if segment_ids.len() != timestamps_ms.len() {
        return Err(EvalError::ShapeMismatch(
            "segment_ids must align with timestamps_ms".to_string(),
        ));
    }
    if timestamps_ms.windows(2).any(|w| w[1] < w[0]) {
        return Err(EvalError::InvalidParameter(
            "timestamps_ms must be nondecreasing".to_string(),
        ));
    }
    if !block_minutes.is_finite() || block_minutes <= 0.0 {
        return Err(EvalError::InvalidParameter(
            "block_minutes must be positive".to_string(),
        ));
    }
    let width = block_minutes * 60_000.0;
    let mut keys = Vec::with_capacity(timestamps_ms.len());
    let mut current = 0i64;
    let mut prev_clock = (timestamps_ms[0] / width).floor() as i64;
    keys.push(current);
    for i in 1..timestamps_ms.len() {
        let clock = (timestamps_ms[i] / width).floor() as i64;
        if clock != prev_clock || segment_ids[i] != segment_ids[i - 1] {
            current += 1;
        }
        prev_clock = clock;
        keys.push(current);
    }
    Ok(keys)
}

#[derive(Debug, Clone)]
pub struct BlockSummary {
    pub n_blocks: usize,
    pub min_queries: usize,
    pub median_queries: f64,
    pub mean_queries: f64,
    pub max_queries: usize,
    pub singleton_blocks: usize,
    pub singleton_query_fraction: f64,
}

pub fn block_summary(block_keys: &[i64]) -> EvalResult<BlockSummary> {
    if block_keys.is_empty() {
        return Err(EvalError::EmptyInput("block_keys"));
    }
    let mut counts_map: BTreeMap<i64, usize> = BTreeMap::new();
    for &k in block_keys {
        *counts_map.entry(k).or_insert(0) += 1;
    }
    let mut counts: Vec<f64> = counts_map.values().map(|&c| c as f64).collect();
    counts.sort_by(|a, b| a.total_cmp(b));
    let n_blocks = counts.len();
    let singleton_blocks = counts_map.values().filter(|&&c| c == 1).count();
    Ok(BlockSummary {
        n_blocks,
        min_queries: counts[0] as usize,
        median_queries: quantile_sorted(&counts, 0.5),
        mean_queries: counts.iter().sum::<f64>() / n_blocks as f64,
        max_queries: counts[n_blocks - 1] as usize,
        singleton_blocks,
        singleton_query_fraction: singleton_blocks as f64 / block_keys.len() as f64,
    })
}

#[derive(Debug, Clone)]
pub struct StratumInput {
    pub blocks: Vec<i64>,
    pub generator: Vec<f64>,
    pub comparators: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct BootstrapInterval {
    pub point: f64,
    pub ci95: [f64; 2],
    pub reps: usize,
}

struct PreparedStratum {
    n_blocks: usize,
    counts: Vec<f64>,
    gen_sums: Vec<f64>,
    comp_sums: BTreeMap<String, Vec<f64>>,
}

/// Paired, stratified, block bootstrap matching `flowforge.evaluation.bootstrap.paired_stratified_bootstrap`.
pub fn paired_stratified_bootstrap(
    strata: &[StratumInput],
    reps: usize,
    seed: u64,
) -> EvalResult<BTreeMap<String, BootstrapInterval>> {
    if strata.is_empty() {
        return Err(EvalError::EmptyInput("strata"));
    }
    if reps == 0 {
        return Err(EvalError::InvalidParameter(
            "reps must be positive".to_string(),
        ));
    }
    let mut comp_names: Option<Vec<String>> = None;
    let mut prepared = Vec::with_capacity(strata.len());

    for s in strata {
        check_finite_nonempty(&s.generator, "generator scores")?;
        if s.blocks.len() != s.generator.len() {
            return Err(EvalError::ShapeMismatch(
                "each stratum needs nonempty aligned scores".to_string(),
            ));
        }
        if s.comparators.is_empty() {
            return Err(EvalError::EmptyInput("comparators"));
        }
        let keys: Vec<String> = s.comparators.keys().cloned().collect();
        match &comp_names {
            None => comp_names = Some(keys),
            Some(expected) if expected != &keys => {
                return Err(EvalError::ShapeMismatch(
                    "every stratum must carry the same comparators".to_string(),
                ));
            }
            _ => {}
        }
        let mut block_map: BTreeMap<i64, usize> = BTreeMap::new();
        for &b in &s.blocks {
            let next_id = block_map.len();
            block_map.entry(b).or_insert(next_id);
        }
        let n_blocks = block_map.len();
        let mut counts = vec![0.0; n_blocks];
        let mut gen_sums = vec![0.0; n_blocks];
        let mut comp_sums: BTreeMap<String, Vec<f64>> = s
            .comparators
            .keys()
            .map(|k| (k.clone(), vec![0.0; n_blocks]))
            .collect();

        for (i, &b) in s.blocks.iter().enumerate() {
            let bi = block_map[&b];
            counts[bi] += 1.0;
            gen_sums[bi] += s.generator[i];
        }
        for (name, values) in &s.comparators {
            check_finite_nonempty(values, "comparator scores")?;
            if values.len() != s.generator.len() {
                return Err(EvalError::ShapeMismatch(
                    "comparators must align with generator scores".to_string(),
                ));
            }
            let sums = comp_sums.get_mut(name).unwrap();
            for (i, &b) in s.blocks.iter().enumerate() {
                sums[block_map[&b]] += values[i];
            }
        }
        prepared.push(PreparedStratum {
            n_blocks,
            counts,
            gen_sums,
            comp_sums,
        });
    }

    let names = comp_names.unwrap();
    let n_strata = prepared.len() as f64;

    let eval_stat = |weights_per_stratum: &[Vec<f64>]| -> EvalResult<BTreeMap<String, f64>> {
        let mut out: BTreeMap<String, f64> = names.iter().map(|k| (k.clone(), 0.0)).collect();
        for (ps, w) in prepared.iter().zip(weights_per_stratum.iter()) {
            let total: f64 = w.iter().zip(ps.counts.iter()).map(|(a, b)| a * b).sum();
            if total <= 0.0 {
                return Err(EvalError::InvalidParameter(
                    "empty stratum in bootstrap replicate".to_string(),
                ));
            }
            let gen_mean = w
                .iter()
                .zip(ps.gen_sums.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / total;
            for name in &names {
                let comp_mean = w
                    .iter()
                    .zip(ps.comp_sums[name].iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / total;
                if comp_mean <= 0.0 {
                    return Err(EvalError::InvalidParameter(
                        "comparator mean must be positive".to_string(),
                    ));
                }
                *out.get_mut(name).unwrap() += (1.0 - gen_mean / comp_mean) / n_strata;
            }
        }
        Ok(out)
    };

    let unit_weights: Vec<Vec<f64>> = prepared.iter().map(|p| vec![1.0; p.n_blocks]).collect();
    let point = eval_stat(&unit_weights)?;

    let mut rng = SplitMix64::new(seed);
    let mut samples: BTreeMap<String, Vec<f64>> = names
        .iter()
        .map(|k| (k.clone(), Vec::with_capacity(reps)))
        .collect();
    let mut draw_weights: Vec<Vec<f64>> = prepared.iter().map(|p| vec![0.0; p.n_blocks]).collect();
    for _ in 0..reps {
        for (ps, w) in prepared.iter().zip(draw_weights.iter_mut()) {
            w.fill(0.0);
            for _ in 0..ps.n_blocks {
                w[rng.gen_range(ps.n_blocks)] += 1.0;
            }
        }
        let vals = eval_stat(&draw_weights)?;
        for name in &names {
            samples.get_mut(name).unwrap().push(vals[name]);
        }
    }

    let mut out = BTreeMap::new();
    for name in names {
        let mut s = samples.remove(&name).unwrap();
        s.sort_by(|a, b| a.total_cmp(b));
        let lo = quantile_sorted(&s, 0.025);
        let hi = quantile_sorted(&s, 0.975);
        out.insert(
            name.clone(),
            BootstrapInterval {
                point: point[&name],
                ci95: [lo, hi],
                reps,
            },
        );
    }
    Ok(out)
}
