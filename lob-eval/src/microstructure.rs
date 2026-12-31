use crate::error::{check_finite_nonempty, EvalError, EvalResult};
use crate::features::{
    WindowSet, IDX_IMBALANCE5, IDX_LOG_ASK_DEPTH5, IDX_LOG_BID_DEPTH5, IDX_LOG_MID_RETURN_BPS,
    IDX_SIGNED_VOLUME_RATIO, IDX_SPREAD_BPS,
};

/// Population mean matching `np.mean`.
pub fn mean(values: &[f64]) -> EvalResult<f64> {
    check_finite_nonempty(values, "values")?;
    Ok(values.iter().sum::<f64>() / values.len() as f64)
}

/// Population standard deviation (`ddof = 0`) matching `np.std`.
pub fn std_pop(values: &[f64]) -> EvalResult<f64> {
    let m = mean(values)?;
    let var = values
        .iter()
        .map(|v| {
            let d = v - m;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64;
    Ok(var.sqrt())
}

/// Linear-interpolated quantile matching `np.quantile(values, q, method="linear")`.
pub fn quantile(values: &[f64], q: f64) -> EvalResult<f64> {
    check_finite_nonempty(values, "values")?;
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(EvalError::InvalidParameter(
            "quantile q must be finite and in [0, 1]".to_string(),
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    Ok(quantile_sorted(&sorted, q))
}

/// Linear-interpolated quantile on an already-sorted non-empty slice.
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Exact Pearson correlation between aligned slices `a` and `b`.
/// Returns `(0.0, true)` when either slice is degenerate (`std < 1e-12`).
pub fn pearson_corr(a: &[f64], b: &[f64]) -> EvalResult<(f64, bool)> {
    if a.len() != b.len() {
        return Err(EvalError::ShapeMismatch(format!(
            "correlation lengths differ: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    check_finite_nonempty(a, "a")?;
    check_finite_nonempty(b, "b")?;
    if a.len() < 2 {
        return Ok((0.0, true));
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (&xa, &yb) in a.iter().zip(b.iter()) {
        let da = xa - ma;
        let db = yb - mb;
        sxx += da * da;
        syy += db * db;
        sxy += da * db;
    }
    let std_a = (sxx / n).sqrt();
    let std_b = (syy / n).sqrt();
    if std_a < 1e-12 || std_b < 1e-12 {
        return Ok((0.0, true));
    }
    let denom = (sxx * syy).sqrt();
    if denom == 0.0 {
        return Ok((0.0, true));
    }
    Ok((sxy / denom, false))
}

/// Per-window Pearson correlation of `a[t]` with `b[t + lag]`.
/// Constant segments produce `f64::NAN`, matching FlowForge's `_per_window_corr`.
pub fn per_window_corr(a: &[f64], b: &[f64], steps: usize, lag: isize) -> EvalResult<Vec<f64>> {
    if a.len() != b.len() || steps == 0 || !a.len().is_multiple_of(steps) {
        return Err(EvalError::ShapeMismatch(
            "per_window_corr requires aligned (n_windows, steps) slices".to_string(),
        ));
    }
    let n_windows = a.len() / steps;
    let i0 = 0isize.max(-lag);
    let i1 = (steps as isize).min(steps as isize - lag);
    if i1 - i0 <= 1 {
        return Ok(vec![f64::NAN; n_windows]);
    }
    let len = (i1 - i0) as usize;
    let mut out = Vec::with_capacity(n_windows);
    for w in 0..n_windows {
        let base = w * steps;
        let mut ma = 0.0;
        let mut mb = 0.0;
        for k in 0..len {
            let i = (i0 as usize) + k;
            let j = (i0 + lag) as usize + k;
            ma += a[base + i];
            mb += b[base + j];
        }
        ma /= len as f64;
        mb /= len as f64;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for k in 0..len {
            let i = (i0 as usize) + k;
            let j = (i0 + lag) as usize + k;
            let da = a[base + i] - ma;
            let db = b[base + j] - mb;
            sxx += da * da;
            syy += db * db;
            sxy += da * db;
        }
        let denom = (sxx * syy).sqrt();
        if denom < 1e-12 || !denom.is_finite() {
            out.push(f64::NAN);
        } else {
            out.push(sxy / denom);
        }
    }
    Ok(out)
}

/// Summary statistics for a single LOB window tensor.
#[derive(Debug, Clone)]
pub struct LobSummary {
    pub n_windows: usize,
    pub steps: usize,
    pub mean_log_mid_return_bps: f64,
    pub std_log_mid_return_bps: f64,
    pub mean_spread_bps: f64,
    pub p95_spread_bps: f64,
    pub mean_imbalance5: f64,
    pub mean_abs_imbalance5: f64,
    pub zero_return_fraction: f64,
    pub mean_signed_volume_ratio: f64,
    pub implied_imbalance5_abs_err_mean: f64,
    pub microprice_tilt_mean: f64,
}

/// Computes descriptive LOB statistics including imbalance5, spread, return dispersion,
/// zero-return mass, and a normalized top-5 microprice tilt proxy `(spread_bps * 0.5 * imb)`.
pub fn summarize_lob(windows: &WindowSet) -> EvalResult<LobSummary> {
    if windows.n_windows == 0 || windows.steps == 0 {
        return Err(EvalError::EmptyInput("windows"));
    }
    if windows.n_features != 12 {
        return Err(EvalError::ShapeMismatch(format!(
            "expected 12 depth features, got {}",
            windows.n_features
        )));
    }
    if !windows.all_finite() {
        return Err(EvalError::NonFiniteValue("windows"));
    }
    let ret = windows.column(IDX_LOG_MID_RETURN_BPS);
    let spread = windows.column(IDX_SPREAD_BPS);
    let imb5 = windows.column(IDX_IMBALANCE5);
    let bid5 = windows.column(IDX_LOG_BID_DEPTH5);
    let ask5 = windows.column(IDX_LOG_ASK_DEPTH5);
    let svr = windows.column(IDX_SIGNED_VOLUME_RATIO);

    let zero_ret_count = ret.iter().filter(|&&v| v == 0.0).count();
    let mut implied_err_sum = 0.0;
    let mut micro_tilt_sum = 0.0;
    let mut abs_imb_sum = 0.0;
    for i in 0..ret.len() {
        let b = bid5[i].exp_m1();
        let a = ask5[i].exp_m1();
        let implied = (b - a) / (b + a + 1e-12);
        implied_err_sum += (imb5[i] - implied).abs();
        abs_imb_sum += imb5[i].abs();
        micro_tilt_sum += 0.5 * spread[i] * imb5[i];
    }
    let n = ret.len() as f64;
    Ok(LobSummary {
        n_windows: windows.n_windows,
        steps: windows.steps,
        mean_log_mid_return_bps: mean(&ret)?,
        std_log_mid_return_bps: std_pop(&ret)?,
        mean_spread_bps: mean(&spread)?,
        p95_spread_bps: quantile(&spread, 0.95)?,
        mean_imbalance5: mean(&imb5)?,
        mean_abs_imbalance5: abs_imb_sum / n,
        zero_return_fraction: zero_ret_count as f64 / n,
        mean_signed_volume_ratio: mean(&svr)?,
        implied_imbalance5_abs_err_mean: implied_err_sum / n,
        microprice_tilt_mean: micro_tilt_sum / n,
    })
}
