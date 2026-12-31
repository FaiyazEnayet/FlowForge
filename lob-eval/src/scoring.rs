use crate::error::{check_finite_nonempty, check_weights, EvalError, EvalResult};

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn check_obs_and_forecasts(
    observations: &[Vec<f64>],
    forecasts: &[Vec<Vec<f64>>],
) -> EvalResult<(usize, usize, usize)> {
    if observations.is_empty() {
        return Err(EvalError::EmptyInput("observations"));
    }
    let dim = observations[0].len();
    if dim == 0 {
        return Err(EvalError::EmptyInput("observation dimension"));
    }
    for obs in observations {
        if obs.len() != dim {
            return Err(EvalError::ShapeMismatch(
                "all observations must share the same dimension".to_string(),
            ));
        }
        check_finite_nonempty(obs, "observations")?;
    }
    if forecasts.len() != observations.len() {
        return Err(EvalError::ShapeMismatch(format!(
            "forecasts length {} does not match observations {}",
            forecasts.len(),
            observations.len()
        )));
    }
    let n_samples = forecasts[0].len();
    if n_samples < 2 {
        return Err(EvalError::InvalidParameter(
            "fair sampled scoring requires at least 2 samples".to_string(),
        ));
    }
    for fq in forecasts {
        if fq.len() != n_samples {
            return Err(EvalError::ShapeMismatch(
                "all queries must have the same number of forecast samples".to_string(),
            ));
        }
        for s in fq {
            if s.len() != dim {
                return Err(EvalError::ShapeMismatch(format!(
                    "forecast sample dimension {} does not match observation dimension {dim}",
                    s.len()
                )));
            }
            check_finite_nonempty(s, "forecasts")?;
        }
    }
    Ok((observations.len(), n_samples, dim))
}

/// Fair sampled energy score per query matching `flowforge.evaluation.scoring.fair_energy_scores`.
pub fn fair_energy_scores(
    observations: &[Vec<f64>],
    forecasts: &[Vec<Vec<f64>>],
) -> EvalResult<Vec<f64>> {
    let (n_q, m, _) = check_obs_and_forecasts(observations, forecasts)?;
    let mut out = Vec::with_capacity(n_q);
    let denom = (m * (m - 1)) as f64;
    for i in 0..n_q {
        let y = &observations[i];
        let xs = &forecasts[i];
        let matched = xs.iter().map(|x| l2_dist(x, y)).sum::<f64>() / m as f64;
        let mut pair_sum = 0.0;
        for a in 0..m {
            for b in 0..m {
                if a != b {
                    pair_sum += l2_dist(&xs[a], &xs[b]);
                }
            }
        }
        let diversity = pair_sum / denom;
        out.push(matched - 0.5 * diversity);
    }
    Ok(out)
}

/// Exact weighted energy score for one finite discrete distribution.
pub fn exact_weighted_energy(
    observation: &[f64],
    support: &[Vec<f64>],
    weights: &[f64],
) -> EvalResult<f64> {
    if support.is_empty() {
        return Err(EvalError::EmptyInput("support"));
    }
    let dim = support[0].len();
    if dim == 0 || observation.len() != dim {
        return Err(EvalError::ShapeMismatch(
            "observation dimension must match support".to_string(),
        ));
    }
    check_finite_nonempty(observation, "observation")?;
    for row in support {
        if row.len() != dim {
            return Err(EvalError::ShapeMismatch(
                "all support vectors must share the same dimension".to_string(),
            ));
        }
        check_finite_nonempty(row, "support")?;
    }
    check_weights(weights, support.len())?;

    let matched: f64 = weights
        .iter()
        .zip(support.iter())
        .map(|(&w, s)| w * l2_dist(s, observation))
        .sum();
    let mut diversity = 0.0;
    for (i, si) in support.iter().enumerate() {
        for (j, sj) in support.iter().enumerate() {
            diversity += weights[i] * weights[j] * l2_dist(si, sj);
        }
    }
    Ok(matched - 0.5 * diversity)
}

/// Fair per-query, per-dimension CRPS matching `flowforge.evaluation.scoring.fair_crps`.
pub fn fair_crps(
    observations: &[Vec<f64>],
    forecasts: &[Vec<Vec<f64>>],
) -> EvalResult<Vec<Vec<f64>>> {
    let (n_q, m, dim) = check_obs_and_forecasts(observations, forecasts)?;
    let mut out = Vec::with_capacity(n_q);
    let denom = (m * (m - 1)) as f64;
    for i in 0..n_q {
        let y = &observations[i];
        let xs = &forecasts[i];
        let mut row = Vec::with_capacity(dim);
        for d in 0..dim {
            let matched = xs.iter().map(|x| (x[d] - y[d]).abs()).sum::<f64>() / m as f64;
            let mut pair_sum = 0.0;
            for a in 0..m {
                for b in 0..m {
                    if a != b {
                        pair_sum += (xs[a][d] - xs[b][d]).abs();
                    }
                }
            }
            row.push(matched - 0.5 * (pair_sum / denom));
        }
        out.push(row);
    }
    Ok(out)
}

/// Exact weighted per-dimension CRPS matching `flowforge.evaluation.scoring.exact_weighted_crps`.
pub fn exact_weighted_crps(
    observation: &[f64],
    support: &[Vec<f64>],
    weights: &[f64],
) -> EvalResult<Vec<f64>> {
    if support.is_empty() {
        return Err(EvalError::EmptyInput("support"));
    }
    let dim = support[0].len();
    if dim == 0 || observation.len() != dim {
        return Err(EvalError::ShapeMismatch(
            "observation dimension must match support".to_string(),
        ));
    }
    check_finite_nonempty(observation, "observation")?;
    for row in support {
        if row.len() != dim {
            return Err(EvalError::ShapeMismatch(
                "all support vectors must share the same dimension".to_string(),
            ));
        }
        check_finite_nonempty(row, "support")?;
    }
    check_weights(weights, support.len())?;

    let mut out = Vec::with_capacity(dim);
    for d in 0..dim {
        let matched: f64 = weights
            .iter()
            .zip(support.iter())
            .map(|(&w, s)| w * (s[d] - observation[d]).abs())
            .sum();
        let mut diversity = 0.0;
        for (i, si) in support.iter().enumerate() {
            for (j, sj) in support.iter().enumerate() {
                diversity += weights[i] * weights[j] * (si[d] - sj[d]).abs();
            }
        }
        out.push(matched - 0.5 * diversity);
    }
    Ok(out)
}

/// Matched advantage over derangement-reassigned forecasts:
/// `1 - matched_distance / reassigned_distance`.
pub fn reassignment_advantage(
    observations: &[Vec<f64>],
    forecasts: &[Vec<Vec<f64>>],
    permutation: &[usize],
) -> EvalResult<Vec<f64>> {
    let (n_q, m, _) = check_obs_and_forecasts(observations, forecasts)?;
    if permutation.len() != n_q {
        return Err(EvalError::InvalidPermutation(
            "permutation length must match query count".to_string(),
        ));
    }
    let mut seen = vec![false; n_q];
    for (i, &p) in permutation.iter().enumerate() {
        if p >= n_q || seen[p] {
            return Err(EvalError::InvalidPermutation(
                "permutation must permute all query indices".to_string(),
            ));
        }
        if p == i {
            return Err(EvalError::InvalidPermutation(
                "permutation must have no fixed points (derangement)".to_string(),
            ));
        }
        seen[p] = true;
    }

    let mut out = Vec::with_capacity(n_q);
    for i in 0..n_q {
        let y = &observations[i];
        let matched = forecasts[i].iter().map(|x| l2_dist(x, y)).sum::<f64>() / m as f64;
        let reassigned = forecasts[permutation[i]]
            .iter()
            .map(|x| l2_dist(x, y))
            .sum::<f64>()
            / m as f64;
        if reassigned <= 0.0 {
            return Err(EvalError::InvalidParameter(
                "reassigned distance must be positive".to_string(),
            ));
        }
        out.push(1.0 - matched / reassigned);
    }
    Ok(out)
}
