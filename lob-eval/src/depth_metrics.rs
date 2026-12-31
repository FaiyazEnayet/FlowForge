use std::collections::BTreeMap;

use crate::error::{check_finite_nonempty, EvalError, EvalResult};
use crate::features::{
    WindowSet, ACF_LAGS, ACF_SERIES, FEATURE_NAMES, IDX_IMBALANCE20, IDX_IMBALANCE5,
    IDX_LOG_ASK_DEPTH20, IDX_LOG_ASK_DEPTH5, IDX_LOG_BID_DEPTH20, IDX_LOG_BID_DEPTH5,
    IDX_LOG_MID_RETURN_BPS, IDX_LOG_TRADE_COUNT, IDX_LOG_TRADE_VOLUME, IDX_SIGNED_VOLUME_RATIO,
    IDX_SPREAD_BPS, METRIC_REVISION, MIN_RESPONSE_OBS, N_FEATURES,
};
use crate::microstructure::{mean, pearson_corr, quantile, quantile_sorted, std_pop};

#[derive(Debug, Clone)]
pub struct DegenerateCorr {
    pub series: String,
    pub lag: usize,
    pub real_degenerate: bool,
    pub generated_degenerate: bool,
}

#[derive(Debug, Clone)]
pub struct MissingSupport {
    pub component: String,
    pub bin: Option<[Option<f64>; 2]>,
    pub side: String,
    pub real_n: usize,
    pub gen_n: usize,
    pub min_obs: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct WindowScoreReport {
    pub composite: f64,
    pub marginal: f64,
    pub temporal: f64,
    pub conditional: f64,
    pub validity: f64,
    pub estimable: bool,
    pub inestimable_reasons: Vec<String>,
    pub metric_revision: &'static str,
    pub n_real_windows: usize,
    pub n_gen_windows: usize,
    pub marginal_per_feature: BTreeMap<String, f64>,
    pub temporal_per_series: BTreeMap<String, f64>,
    pub temporal_degenerate: Vec<DegenerateCorr>,
    pub spread_by_vol_tercile: f64,
    pub lead_correlations: f64,
    pub responsiveness_proxy: f64,
    pub tercile_edges: Vec<f64>,
    pub missing_support: Vec<MissingSupport>,
    pub conditional_degenerate: Vec<DegenerateCorr>,
    pub validity_rates: BTreeMap<String, f64>,
    pub physical_consistency: BTreeMap<String, f64>,
}

/// Exact empirical 1D Wasserstein-1 distance matching `flowforge.bench.metrics.wasserstein1`.
/// Uses a two-pointer merge over sorted copies of `a` and `b` for O(n log n + m log m).
pub fn wasserstein1(a: &[f64], b: &[f64]) -> EvalResult<f64> {
    check_finite_nonempty(a, "a")?;
    check_finite_nonempty(b, "b")?;
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));

    let na = sa.len() as f64;
    let nb = sb.len() as f64;
    let mut ia = 0usize;
    let mut ib = 0usize;

    let mut cur = sa[0].min(sb[0]);
    while ia < sa.len() && sa[ia] == cur {
        ia += 1;
    }
    while ib < sb.len() && sb[ib] == cur {
        ib += 1;
    }

    let mut dist = 0.0;
    while ia < sa.len() || ib < sb.len() {
        let next = match (sa.get(ia), sb.get(ib)) {
            (Some(&va), Some(&vb)) => va.min(vb),
            (Some(&va), None) => va,
            (None, Some(&vb)) => vb,
            (None, None) => break,
        };
        let cdf_a = ia as f64 / na;
        let cdf_b = ib as f64 / nb;
        dist += (cdf_a - cdf_b).abs() * (next - cur);
        cur = next;
        while ia < sa.len() && sa[ia] == cur {
            ia += 1;
        }
        while ib < sb.len() && sb[ib] == cur {
            ib += 1;
        }
    }
    Ok(dist)
}

pub fn marginal_score(
    real: &WindowSet,
    gen: &WindowSet,
) -> EvalResult<(f64, BTreeMap<String, f64>)> {
    let mut per = BTreeMap::new();
    let mut sum = 0.0;
    for (i, &name) in FEATURE_NAMES.iter().enumerate() {
        let r_col = real.column(i);
        let g_col = gen.column(i);
        let scale = std_pop(&r_col)? + 1e-12;
        let val = wasserstein1(&r_col, &g_col)? / scale;
        sum += val;
        per.insert(name.to_string(), val);
    }
    Ok((sum / N_FEATURES as f64, per))
}

fn acf_feature(
    windows: &WindowSet,
    idx: usize,
    lag: usize,
    absolute: bool,
) -> EvalResult<(f64, bool)> {
    if windows.steps <= lag {
        return Ok((0.0, true));
    }
    let cap = windows.n_windows * (windows.steps - lag);
    let mut a = Vec::with_capacity(cap);
    let mut b = Vec::with_capacity(cap);
    for w in 0..windows.n_windows {
        for t in 0..(windows.steps - lag) {
            let va = windows.get(w, t, idx);
            let vb = windows.get(w, t + lag, idx);
            if absolute {
                a.push(va.abs());
                b.push(vb.abs());
            } else {
                a.push(va);
                b.push(vb);
            }
        }
    }
    pearson_corr(&a, &b)
}

fn corr_pairs(
    windows: &WindowSet,
    x_idx: usize,
    y_idx: usize,
    lag: usize,
) -> EvalResult<(f64, bool)> {
    if windows.steps <= lag {
        return Ok((0.0, true));
    }
    let cap = windows.n_windows * (windows.steps - lag);
    let mut a = Vec::with_capacity(cap);
    let mut b = Vec::with_capacity(cap);
    for w in 0..windows.n_windows {
        for t in 0..(windows.steps - lag) {
            a.push(windows.get(w, t, x_idx));
            b.push(windows.get(w, t + lag, y_idx));
        }
    }
    pearson_corr(&a, &b)
}

pub fn temporal_score(
    real: &WindowSet,
    gen: &WindowSet,
) -> EvalResult<(f64, BTreeMap<String, f64>, Vec<DegenerateCorr>)> {
    let mut per = BTreeMap::new();
    let mut degenerate = Vec::new();
    let mut errs = Vec::new();

    for &name in &ACF_SERIES {
        let idx = FEATURE_NAMES
            .iter()
            .position(|&f| f == name)
            .expect("ACF_SERIES name must exist");
        let abs_modes: &[bool] = if name == "log_mid_return_bps" {
            &[false, true]
        } else {
            &[false]
        };
        for &absolute in abs_modes {
            let label = if absolute {
                format!("abs_{name}")
            } else {
                name.to_string()
            };
            for &lag in &ACF_LAGS {
                let (real_acf, real_deg) = acf_feature(real, idx, lag, absolute)?;
                let (gen_acf, gen_deg) = acf_feature(gen, idx, lag, absolute)?;
                let err = (real_acf - gen_acf).abs();
                errs.push(err);
                per.insert(format!("{label}_lag{lag}"), err);
                if real_deg || gen_deg {
                    degenerate.push(DegenerateCorr {
                        series: label.clone(),
                        lag,
                        real_degenerate: real_deg,
                        generated_degenerate: gen_deg,
                    });
                }
            }
        }
    }
    let score = errs.iter().sum::<f64>() / errs.len() as f64;
    Ok((score, per, degenerate))
}

fn responsiveness_estimate(windows: &WindowSet, threshold: f64) -> (Option<f64>, usize) {
    if windows.steps <= 5 {
        return (None, 0);
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for w in 0..windows.n_windows {
        for k in 0..(windows.steps - 5) {
            let sv = windows.get(w, k, IDX_SIGNED_VOLUME_RATIO);
            if sv.abs() >= threshold {
                let mut fwd = 0.0;
                for j in (k + 1)..(k + 6) {
                    fwd += windows.get(w, j, IDX_LOG_MID_RETURN_BPS);
                }
                let sign = if sv > 0.0 {
                    1.0
                } else if sv < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                sum += sign * fwd;
                count += 1;
            }
        }
    }
    if count < MIN_RESPONSE_OBS {
        (None, count)
    } else {
        (Some(sum / count as f64), count)
    }
}

pub struct ConditionalDetail {
    pub score: f64,
    pub estimable: bool,
    pub spread_by_vol_tercile: f64,
    pub lead_correlations: f64,
    pub responsiveness_proxy: f64,
    pub tercile_edges: Vec<f64>,
    pub missing_support: Vec<MissingSupport>,
    pub degenerate_correlations: Vec<DegenerateCorr>,
}

/// Conditional structure score matching `depth-metrics-v3` zero-mass handling.
pub fn conditional_score(real: &WindowSet, gen: &WindowSet) -> EvalResult<ConditionalDetail> {
    let r_ret = real.column(IDX_LOG_MID_RETURN_BPS);
    let g_ret = gen.column(IDX_LOG_MID_RETURN_BPS);
    let r_spread = real.column(IDX_SPREAD_BPS);
    let g_spread = gen.column(IDX_SPREAD_BPS);

    let abs_r: Vec<f64> = r_ret.iter().map(|v| v.abs()).collect();
    let abs_g: Vec<f64> = g_ret.iter().map(|v| v.abs()).collect();
    let mut nonzero_r: Vec<f64> = abs_r.iter().copied().filter(|&v| v > 0.0).collect();

    let mut edges = Vec::new();
    if !nonzero_r.is_empty() {
        nonzero_r.sort_by(|a, b| a.total_cmp(b));
        let e1 = quantile_sorted(&nonzero_r, 1.0 / 3.0);
        let e2 = quantile_sorted(&nonzero_r, 2.0 / 3.0);
        edges.push(e1);
        if (e2 - e1) != 0.0 {
            edges.push(e2);
        }
    }

    let mut bounds = Vec::with_capacity(edges.len() + 2);
    bounds.push(f64::NEG_INFINITY);
    bounds.extend_from_slice(&edges);
    bounds.push(f64::INFINITY);

    let spread_scale = std_pop(&r_spread)? + 1e-12;
    let mut bin_rows = Vec::with_capacity(bounds.len() - 1);
    let mut occupied_gen_means = Vec::new();

    for pair in bounds.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        let r_vals: Vec<f64> = abs_r
            .iter()
            .zip(r_spread.iter())
            .filter_map(|(&rv, &sv)| if rv > lo && rv <= hi { Some(sv) } else { None })
            .collect();
        let g_vals: Vec<f64> = abs_g
            .iter()
            .zip(g_spread.iter())
            .filter_map(|(&gv, &sv)| if gv > lo && gv <= hi { Some(sv) } else { None })
            .collect();
        if !g_vals.is_empty() {
            occupied_gen_means.push(mean(&g_vals)?);
        }
        bin_rows.push((lo, hi, r_vals, g_vals));
    }

    let mut tercile_errs = Vec::new();
    let mut missing = Vec::new();
    for (lo, hi, r_vals, g_vals) in bin_rows {
        let bin_label = Some([
            if lo.is_finite() { Some(lo) } else { None },
            if hi.is_finite() { Some(hi) } else { None },
        ]);
        if r_vals.is_empty() {
            missing.push(MissingSupport {
                component: "spread_by_vol_tercile".to_string(),
                bin: bin_label,
                side: "real".to_string(),
                real_n: 0,
                gen_n: g_vals.len(),
                min_obs: None,
            });
            continue;
        }
        let real_mean = mean(&r_vals)?;
        if g_vals.is_empty() {
            missing.push(MissingSupport {
                component: "spread_by_vol_tercile".to_string(),
                bin: bin_label,
                side: "generated".to_string(),
                real_n: r_vals.len(),
                gen_n: 0,
                min_obs: None,
            });
            let nearest = occupied_gen_means
                .iter()
                .copied()
                .min_by(|a, b| (a - real_mean).abs().total_cmp(&(b - real_mean).abs()))
                .unwrap_or(real_mean);
            tercile_errs.push((real_mean - nearest).abs() / spread_scale);
        } else {
            let gen_mean = mean(&g_vals)?;
            tercile_errs.push((real_mean - gen_mean).abs() / spread_scale);
        }
    }
    let spread_err = if tercile_errs.is_empty() {
        f64::NAN
    } else {
        tercile_errs.iter().sum::<f64>() / tercile_errs.len() as f64
    };

    let mut lead_errs = Vec::with_capacity(3);
    let mut degenerate = Vec::new();
    for &(x_name, x_idx, lag) in &[
        ("imbalance5", IDX_IMBALANCE5, 1usize),
        ("signed_volume_ratio", IDX_SIGNED_VOLUME_RATIO, 0usize),
        ("signed_volume_ratio", IDX_SIGNED_VOLUME_RATIO, 1usize),
    ] {
        let (rc, rd) = corr_pairs(real, x_idx, IDX_LOG_MID_RETURN_BPS, lag)?;
        let (gc, gd) = corr_pairs(gen, x_idx, IDX_LOG_MID_RETURN_BPS, lag)?;
        lead_errs.push((rc - gc).abs());
        if rd || gd {
            degenerate.push(DegenerateCorr {
                series: x_name.to_string(),
                lag,
                real_degenerate: rd,
                generated_degenerate: gd,
            });
        }
    }
    let lead_err = lead_errs.iter().sum::<f64>() / lead_errs.len() as f64;

    let abs_r_sv: Vec<f64> = real
        .column(IDX_SIGNED_VOLUME_RATIO)
        .into_iter()
        .map(|v| v.abs())
        .collect();
    let threshold = quantile(&abs_r_sv, 0.9)?;
    let ret_scale = std_pop(&r_ret)? + 1e-12;
    let (resp_r, n_r) = responsiveness_estimate(real, threshold);
    let (resp_g, n_g) = responsiveness_estimate(gen, threshold);
    let resp_err = match (resp_r, resp_g) {
        (Some(rr), Some(rg)) => (rr - rg).abs() / ret_scale,
        (Some(rr), None) => {
            missing.push(MissingSupport {
                component: "responsiveness_proxy".to_string(),
                bin: None,
                side: "generated".to_string(),
                real_n: n_r,
                gen_n: n_g,
                min_obs: Some(MIN_RESPONSE_OBS),
            });
            rr.abs() / ret_scale
        }
        (None, _) => {
            missing.push(MissingSupport {
                component: "responsiveness_proxy".to_string(),
                bin: None,
                side: "real".to_string(),
                real_n: n_r,
                gen_n: n_g,
                min_obs: Some(MIN_RESPONSE_OBS),
            });
            f64::NAN
        }
    };

    let all_finite = spread_err.is_finite() && lead_err.is_finite() && resp_err.is_finite();
    let estimable = !missing.iter().any(|m| m.side == "generated") && all_finite;
    let score = if all_finite {
        (spread_err + lead_err + resp_err) / 3.0
    } else {
        f64::NAN
    };

    Ok(ConditionalDetail {
        score,
        estimable,
        spread_by_vol_tercile: spread_err,
        lead_correlations: lead_err,
        responsiveness_proxy: resp_err,
        tercile_edges: edges,
        missing_support: missing,
        degenerate_correlations: degenerate,
    })
}

pub fn validity_score(gen: &WindowSet) -> (f64, BTreeMap<String, f64>) {
    let rows = gen.total_rows();
    let mut nonpos_spread = 0usize;
    let mut imb_oor = 0usize;
    let mut neg_depth = 0usize;
    for r in 0..rows {
        let base = r * gen.n_features;
        if gen.data[base + IDX_SPREAD_BPS] <= 0.0 {
            nonpos_spread += 1;
        }
        if gen.data[base + IDX_IMBALANCE5].abs() > 1.0
            || gen.data[base + IDX_IMBALANCE20].abs() > 1.0
        {
            imb_oor += 1;
        }
        if gen.data[base + IDX_LOG_BID_DEPTH5] < 0.0
            || gen.data[base + IDX_LOG_ASK_DEPTH5] < 0.0
            || gen.data[base + IDX_LOG_BID_DEPTH20] < 0.0
            || gen.data[base + IDX_LOG_ASK_DEPTH20] < 0.0
        {
            neg_depth += 1;
        }
    }
    let nonfinite = gen.data.iter().filter(|v| !v.is_finite()).count();
    let total_cells = gen.data.len().max(1) as f64;
    let denom_rows = rows.max(1) as f64;

    let mut rates = BTreeMap::new();
    let r1 = nonpos_spread as f64 / denom_rows;
    let r2 = imb_oor as f64 / denom_rows;
    let r3 = neg_depth as f64 / denom_rows;
    let r4 = nonfinite as f64 / total_cells;
    rates.insert("nonpositive_spread_rate".to_string(), r1);
    rates.insert("imbalance_out_of_range_rate".to_string(), r2);
    rates.insert("negative_depth_rate".to_string(), r3);
    rates.insert("nonfinite_rate".to_string(), r4);
    ((r1 + r2 + r3 + r4) / 4.0, rates)
}

pub fn physical_consistency(gen: &WindowSet) -> EvalResult<BTreeMap<String, f64>> {
    let rows = gen.total_rows();
    let mut out = BTreeMap::new();
    let mut resid5 = Vec::with_capacity(rows);
    let mut resid20 = Vec::with_capacity(rows);
    let mut nested_bid_viol = 0usize;
    let mut nested_ask_viol = 0usize;
    let mut nested_bid_shortfall = 0.0;
    let mut nested_ask_shortfall = 0.0;
    let mut zero_trade_inconsistent = 0usize;

    for r in 0..rows {
        let base = r * gen.n_features;
        let b5 = gen.data[base + IDX_LOG_BID_DEPTH5].exp_m1();
        let a5 = gen.data[base + IDX_LOG_ASK_DEPTH5].exp_m1();
        let b20 = gen.data[base + IDX_LOG_BID_DEPTH20].exp_m1();
        let a20 = gen.data[base + IDX_LOG_ASK_DEPTH20].exp_m1();
        let imp5 = (b5 - a5) / (b5 + a5 + 1e-12);
        let imp20 = (b20 - a20) / (b20 + a20 + 1e-12);
        resid5.push((gen.data[base + IDX_IMBALANCE5] - imp5).abs());
        resid20.push((gen.data[base + IDX_IMBALANCE20] - imp20).abs());
        if b20 < b5 {
            nested_bid_viol += 1;
            nested_bid_shortfall += b5 - b20;
        }
        if a20 < a5 {
            nested_ask_viol += 1;
            nested_ask_shortfall += a5 - a20;
        }
        let zc = gen.data[base + IDX_LOG_TRADE_COUNT] == 0.0;
        let zv = gen.data[base + IDX_LOG_TRADE_VOLUME] == 0.0;
        let zs = gen.data[base + IDX_SIGNED_VOLUME_RATIO] == 0.0;
        if (zc != zv) || (zc && !zs) {
            zero_trade_inconsistent += 1;
        }
    }
    let n = rows as f64;
    out.insert("imbalance5_residual_mean".to_string(), mean(&resid5)?);
    out.insert(
        "imbalance5_residual_p95".to_string(),
        quantile(&resid5, 0.95)?,
    );
    out.insert("imbalance20_residual_mean".to_string(), mean(&resid20)?);
    out.insert(
        "imbalance20_residual_p95".to_string(),
        quantile(&resid20, 0.95)?,
    );
    out.insert(
        "nested_bid_violation_rate".to_string(),
        nested_bid_viol as f64 / n,
    );
    out.insert(
        "nested_ask_violation_rate".to_string(),
        nested_ask_viol as f64 / n,
    );
    out.insert(
        "nested_bid_shortfall_mean".to_string(),
        nested_bid_shortfall / n,
    );
    out.insert(
        "nested_ask_shortfall_mean".to_string(),
        nested_ask_shortfall / n,
    );
    out.insert(
        "zero_trade_inconsistency_rate".to_string(),
        zero_trade_inconsistent as f64 / n,
    );
    Ok(out)
}

/// Full FlowForge `depth-metrics-v3` evaluation for one symbol.
pub fn score_windows(real: &WindowSet, gen: &WindowSet) -> EvalResult<WindowScoreReport> {
    if real.n_features != N_FEATURES || gen.n_features != N_FEATURES {
        return Err(EvalError::ShapeMismatch(format!(
            "expected {N_FEATURES} features, got real={} gen={}",
            real.n_features, gen.n_features
        )));
    }
    if real.n_windows == 0 {
        return Err(EvalError::EmptyInput("real windows"));
    }
    if !real.all_finite() {
        return Err(EvalError::NonFiniteValue("real windows"));
    }
    if gen.n_windows == 0 {
        return Ok(WindowScoreReport {
            composite: f64::NAN,
            marginal: f64::NAN,
            temporal: f64::NAN,
            conditional: f64::NAN,
            validity: f64::NAN,
            estimable: false,
            inestimable_reasons: vec!["no generated windows".to_string()],
            metric_revision: METRIC_REVISION,
            n_real_windows: real.n_windows,
            n_gen_windows: 0,
            marginal_per_feature: BTreeMap::new(),
            temporal_per_series: BTreeMap::new(),
            temporal_degenerate: Vec::new(),
            spread_by_vol_tercile: f64::NAN,
            lead_correlations: f64::NAN,
            responsiveness_proxy: f64::NAN,
            tercile_edges: Vec::new(),
            missing_support: Vec::new(),
            conditional_degenerate: Vec::new(),
            validity_rates: BTreeMap::new(),
            physical_consistency: BTreeMap::new(),
        });
    }
    if real.steps != gen.steps {
        return Err(EvalError::ShapeMismatch(format!(
            "steps mismatch real {} vs gen {}",
            real.steps, gen.steps
        )));
    }
    let (validity, validity_rates) = validity_score(gen);
    if !gen.all_finite() {
        return Ok(WindowScoreReport {
            composite: f64::NAN,
            marginal: f64::NAN,
            temporal: f64::NAN,
            conditional: f64::NAN,
            validity,
            estimable: false,
            inestimable_reasons: vec!["nonfinite generated values".to_string()],
            metric_revision: METRIC_REVISION,
            n_real_windows: real.n_windows,
            n_gen_windows: gen.n_windows,
            marginal_per_feature: BTreeMap::new(),
            temporal_per_series: BTreeMap::new(),
            temporal_degenerate: Vec::new(),
            spread_by_vol_tercile: f64::NAN,
            lead_correlations: f64::NAN,
            responsiveness_proxy: f64::NAN,
            tercile_edges: Vec::new(),
            missing_support: Vec::new(),
            conditional_degenerate: Vec::new(),
            validity_rates,
            physical_consistency: BTreeMap::new(),
        });
    }

    let consistency = physical_consistency(gen)?;
    let (marginal, marginal_per_feature) = marginal_score(real, gen)?;
    let (temporal, temporal_per_series, temporal_degenerate) = temporal_score(real, gen)?;
    let cond = conditional_score(real, gen)?;

    let mut reasons = Vec::new();
    if !cond.estimable {
        reasons.push(
            "conditional diagnostic missing generated support; method is gate-ineligible"
                .to_string(),
        );
    }
    let collapsed: Vec<_> = temporal_degenerate
        .iter()
        .chain(cond.degenerate_correlations.iter())
        .filter(|d| d.generated_degenerate && !d.real_degenerate)
        .collect();
    if !collapsed.is_empty() {
        reasons.push(format!(
            "generated series degenerate (constant) where real is not ({} pairs)",
            collapsed.len()
        ));
    }
    let composite = (marginal + temporal + cond.score + validity) / 4.0;
    Ok(WindowScoreReport {
        composite,
        marginal,
        temporal,
        conditional: cond.score,
        validity,
        estimable: reasons.is_empty(),
        inestimable_reasons: reasons,
        metric_revision: METRIC_REVISION,
        n_real_windows: real.n_windows,
        n_gen_windows: gen.n_windows,
        marginal_per_feature,
        temporal_per_series,
        temporal_degenerate,
        spread_by_vol_tercile: cond.spread_by_vol_tercile,
        lead_correlations: cond.lead_correlations,
        responsiveness_proxy: cond.responsiveness_proxy,
        tercile_edges: cond.tercile_edges,
        missing_support: cond.missing_support,
        conditional_degenerate: cond.degenerate_correlations,
        validity_rates,
        physical_consistency: consistency,
    })
}
