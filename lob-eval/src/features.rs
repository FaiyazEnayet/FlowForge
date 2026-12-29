use crate::error::{EvalError, EvalResult};

pub const METRIC_REVISION: &str = "depth-metrics-v3";
pub const WINDOW_STEPS: usize = 60;
pub const MIN_RESPONSE_OBS: usize = 10;

pub const FEATURE_NAMES: [&str; 12] = [
    "log_mid_return_bps",
    "spread_bps",
    "log_bid_depth5",
    "log_ask_depth5",
    "imbalance5",
    "log_bid_depth20",
    "log_ask_depth20",
    "imbalance20",
    "log_trade_count",
    "signed_volume_ratio",
    "log_trade_volume",
    "log_depth_updates",
];

pub const N_FEATURES: usize = FEATURE_NAMES.len();

pub const SCORE_COMPONENTS: [&str; 5] = [
    "composite",
    "marginal",
    "temporal",
    "conditional",
    "validity",
];

pub const ACF_SERIES: [&str; 3] = ["log_mid_return_bps", "spread_bps", "imbalance5"];
pub const ACF_LAGS: [usize; 3] = [1, 5, 10];

pub const IDX_LOG_MID_RETURN_BPS: usize = 0;
pub const IDX_SPREAD_BPS: usize = 1;
pub const IDX_LOG_BID_DEPTH5: usize = 2;
pub const IDX_LOG_ASK_DEPTH5: usize = 3;
pub const IDX_IMBALANCE5: usize = 4;
pub const IDX_LOG_BID_DEPTH20: usize = 5;
pub const IDX_LOG_ASK_DEPTH20: usize = 6;
pub const IDX_IMBALANCE20: usize = 7;
pub const IDX_LOG_TRADE_COUNT: usize = 8;
pub const IDX_SIGNED_VOLUME_RATIO: usize = 9;
pub const IDX_LOG_TRADE_VOLUME: usize = 10;
pub const IDX_LOG_DEPTH_UPDATES: usize = 11;

pub fn feature_index(name: &str) -> Option<usize> {
    FEATURE_NAMES.iter().position(|&f| f == name)
}

/// Contiguous row-major tensor of shape `(n_windows, steps, n_features)`.
#[derive(Debug, Clone)]
pub struct WindowSet {
    pub n_windows: usize,
    pub steps: usize,
    pub n_features: usize,
    pub data: Vec<f64>,
}

impl WindowSet {
    pub fn new(
        n_windows: usize,
        steps: usize,
        n_features: usize,
        data: Vec<f64>,
    ) -> EvalResult<Self> {
        let expected = n_windows
            .checked_mul(steps)
            .and_then(|v| v.checked_mul(n_features))
            .ok_or_else(|| EvalError::ShapeMismatch("window tensor size overflow".to_string()))?;
        if data.len() != expected {
            return Err(EvalError::ShapeMismatch(format!(
                "expected {expected} elements for shape ({n_windows}, {steps}, {n_features}), got {}",
                data.len()
            )));
        }
        Ok(Self {
            n_windows,
            steps,
            n_features,
            data,
        })
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        self.n_windows * self.steps
    }

    #[inline]
    pub fn get(&self, w: usize, t: usize, f: usize) -> f64 {
        self.data[(w * self.steps + t) * self.n_features + f]
    }

    #[inline]
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    pub fn column(&self, f: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.total_rows());
        for row in 0..self.total_rows() {
            out.push(self.data[row * self.n_features + f]);
        }
        out
    }

    pub fn slice_from_windows(windows: &[Vec<Vec<f64>>]) -> EvalResult<Self> {
        if windows.is_empty() {
            return Ok(Self {
                n_windows: 0,
                steps: 0,
                n_features: N_FEATURES,
                data: Vec::new(),
            });
        }
        let steps = windows[0].len();
        if steps == 0 {
            return Err(EvalError::EmptyInput("window steps"));
        }
        let n_features = windows[0][0].len();
        if n_features == 0 {
            return Err(EvalError::EmptyInput("window features"));
        }
        let mut data = Vec::with_capacity(windows.len() * steps * n_features);
        for (wi, win) in windows.iter().enumerate() {
            if win.len() != steps {
                return Err(EvalError::ShapeMismatch(format!(
                    "window {wi} has {len} steps, expected {steps}",
                    len = win.len()
                )));
            }
            for (ti, row) in win.iter().enumerate() {
                if row.len() != n_features {
                    return Err(EvalError::ShapeMismatch(format!(
                        "window {wi} step {ti} has {len} features, expected {n_features}",
                        len = row.len()
                    )));
                }
                data.extend_from_slice(row);
            }
        }
        Self::new(windows.len(), steps, n_features, data)
    }
}
