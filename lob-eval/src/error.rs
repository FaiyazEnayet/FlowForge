use std::fmt;

/// Error returned when evaluation inputs violate FlowForge's fail-closed contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    EmptyInput(&'static str),
    NonFiniteValue(&'static str),
    ShapeMismatch(String),
    InvalidWeights(String),
    InvalidPermutation(String),
    InvalidParameter(String),
    ParseError(String),
    IoError(String),
}

pub type EvalResult<T> = Result<T, EvalError>;

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::EmptyInput(name) => write!(f, "{name} must not be empty"),
            EvalError::NonFiniteValue(name) => {
                write!(f, "{name} must contain only finite values")
            }
            EvalError::ShapeMismatch(msg)
            | EvalError::InvalidWeights(msg)
            | EvalError::InvalidPermutation(msg)
            | EvalError::InvalidParameter(msg)
            | EvalError::ParseError(msg)
            | EvalError::IoError(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for EvalError {}

impl From<std::io::Error> for EvalError {
    fn from(err: std::io::Error) -> Self {
        EvalError::IoError(err.to_string())
    }
}

/// Ensures a slice is non-empty and contains only finite IEEE-754 values.
pub fn check_finite_nonempty(values: &[f64], name: &'static str) -> EvalResult<()> {
    if values.is_empty() {
        return Err(EvalError::EmptyInput(name));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(EvalError::NonFiniteValue(name));
    }
    Ok(())
}

/// Ensures forecast probability weights are finite, non-negative, match `n_support`,
/// and sum to 1 within 1e-9.
pub fn check_weights(weights: &[f64], n_support: usize) -> EvalResult<()> {
    check_finite_nonempty(weights, "weights")?;
    if weights.len() != n_support {
        return Err(EvalError::InvalidWeights(format!(
            "weights length {} must match support size {n_support}",
            weights.len()
        )));
    }
    if weights.iter().any(|&w| w < 0.0) {
        return Err(EvalError::InvalidWeights(
            "weights must be nonnegative".to_string(),
        ));
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || (total - 1.0).abs() > 1e-9 {
        return Err(EvalError::InvalidWeights(format!(
            "weights must sum to 1, got {total}"
        )));
    }
    Ok(())
}

/// Ensures a scalar value is a finite probability in [0, 1].
pub fn check_probability(value: f64, name: &'static str) -> EvalResult<f64> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(EvalError::InvalidParameter(format!(
            "{name} must be a finite probability in [0, 1]"
        )));
    }
    Ok(value)
}
