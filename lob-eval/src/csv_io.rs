use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{EvalError, EvalResult};
use crate::features::{WindowSet, N_FEATURES};

/// Streams a CSV file containing flat 12-feature FlowForge depth rows into a `WindowSet`.
/// Rows are chunked into contiguous windows of length `steps`.
/// If the CSV includes a header row with non-numeric tokens, it is skipped automatically.
pub fn load_windows_csv(path: &Path, steps: usize) -> EvalResult<WindowSet> {
    if steps == 0 {
        return Err(EvalError::InvalidParameter(
            "steps must be positive".to_string(),
        ));
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut data: Vec<f64> = Vec::new();
    let mut row_count = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if line_idx == 0 && fields[0].parse::<f64>().is_err() {
            continue;
        }
        if fields.len() != N_FEATURES {
            return Err(EvalError::ShapeMismatch(format!(
                "CSV line {} has {} columns, expected {N_FEATURES}",
                line_idx + 1,
                fields.len()
            )));
        }
        for (col_idx, raw) in fields.iter().enumerate() {
            let v: f64 = raw.parse().map_err(|_| {
                EvalError::ParseError(format!(
                    "CSV line {} col {} invalid float '{raw}'",
                    line_idx + 1,
                    col_idx + 1
                ))
            })?;
            data.push(v);
        }
        row_count += 1;
    }
    if row_count == 0 {
        return Err(EvalError::EmptyInput("CSV rows"));
    }
    if !row_count.is_multiple_of(steps) {
        return Err(EvalError::ShapeMismatch(format!(
            "CSV row count {row_count} is not divisible by window steps {steps}"
        )));
    }
    WindowSet::new(row_count / steps, steps, N_FEATURES, data)
}
