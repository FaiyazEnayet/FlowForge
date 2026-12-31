//! Standalone limit-order-book evaluation engine matching FlowForge's
//! `depth-metrics-v3` and conditional evaluation reference math.
//!
//! Zero external dependencies; all public entry points fail closed on
//! empty inputs, dimension mismatches, and non-finite values where
//! finite inputs are required.

pub mod bootstrap;
pub mod csv_io;
pub mod depth_metrics;
pub mod error;
pub mod features;
pub mod json;
pub mod microstructure;
pub mod scoring;

pub use error::{EvalError, EvalResult};
pub use features::{
    WindowSet, ACF_LAGS, ACF_SERIES, FEATURE_NAMES, METRIC_REVISION, MIN_RESPONSE_OBS, N_FEATURES,
    SCORE_COMPONENTS, WINDOW_STEPS,
};
