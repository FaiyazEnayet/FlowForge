use std::collections::BTreeMap;

use lob_eval::bootstrap::{
    block_summary, paired_stratified_bootstrap, segment_aware_blocks, StratumInput,
};
use lob_eval::depth_metrics::{
    conditional_score, score_windows, validity_score, wasserstein1,
};
use lob_eval::error::{check_probability, check_weights, EvalError};
use lob_eval::features::{WindowSet, N_FEATURES};
use lob_eval::json::parse_json;
use lob_eval::microstructure::{pearson_corr, quantile, summarize_lob};
use lob_eval::scoring::{
    exact_weighted_crps, exact_weighted_energy, fair_crps, fair_energy_scores,
    reassignment_advantage,
};

fn build_windows(n_windows: usize, steps: usize, shift: f64) -> WindowSet {
    let mut data = Vec::with_capacity(n_windows * steps * N_FEATURES);
    for w in 0..n_windows {
        for t in 0..steps {
            let x = (w * steps + t) as f64;
            let ret = if t % 3 == 0 {
                0.0
            } else {
                ((x * 0.37).sin()) * 1.5 + shift * 0.1
            };
            let spread = 1.5 + ((x * 0.19).cos()).abs() * 2.0 + shift.abs() * 0.05;
            let b5 = 80.0 + ((x * 0.23).sin() + 1.0) * 40.0;
            let a5 = 70.0 + ((x * 0.29).cos() + 1.0) * 45.0;
            let imb5 = (b5 - a5) / (b5 + a5 + 1e-12);
            let b20 = b5 + 120.0;
            let a20 = a5 + 110.0;
            let imb20 = (b20 - a20) / (b20 + a20 + 1e-12);
            let tc = (1.0 + (x % 7.0)).ln_1p();
            let svr = ((x * 0.41).sin()) * 0.9;
            let tv = (5.0 + (x % 11.0)).ln_1p();
            let du = (3.0 + (x % 5.0)).ln_1p();
            data.extend_from_slice(&[
                ret,
                spread,
                b5.ln_1p(),
                a5.ln_1p(),
                imb5,
                b20.ln_1p(),
                a20.ln_1p(),
                imb20,
                tc,
                svr,
                tv,
                du,
            ]);
        }
    }
    WindowSet::new(n_windows, steps, N_FEATURES, data).unwrap()
}

#[test]
fn wasserstein1_exact_properties() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![2.0, 3.0, 4.0];
    assert!((wasserstein1(&a, &a).unwrap() - 0.0).abs() < 1e-15);
    assert!((wasserstein1(&a, &b).unwrap() - 1.0).abs() < 1e-12);
    assert!((wasserstein1(&b, &a).unwrap() - 1.0).abs() < 1e-12);

    let c = vec![0.0, 0.0, 10.0];
    let d = vec![0.0, 10.0];
    let w = wasserstein1(&c, &d).unwrap();
    // F_c = 2/3 on [0, 10), F_d = 1/2 on [0, 10) -> |2/3 - 1/2| * 10 = 5/3
    assert!((w - 5.0 / 3.0).abs() < 1e-12);
}

#[test]
fn guards_reject_empty_and_nonfinite() {
    assert!(matches!(
        wasserstein1(&[], &[1.0]),
        Err(EvalError::EmptyInput(_))
    ));
    assert!(matches!(
        wasserstein1(&[f64::NAN], &[1.0]),
        Err(EvalError::NonFiniteValue(_))
    ));
    assert!(matches!(
        wasserstein1(&[f64::INFINITY], &[1.0]),
        Err(EvalError::NonFiniteValue(_))
    ));
    assert!(check_weights(&[0.5, 0.4], 2).is_err());
    assert!(check_weights(&[-0.1, 1.1], 2).is_err());
    assert!(check_weights(&[0.25, 0.75], 2).is_ok());
    assert!(check_probability(1.2, "p").is_err());
    assert!(check_probability(f64::NAN, "p").is_err());
    assert!(check_probability(0.5, "p").is_ok());
}

#[test]
fn identical_windows_score_zero_and_estimable() {
    let real = build_windows(6, 60, 0.0);
    let report = score_windows(&real, &real).unwrap();
    assert!(report.estimable);
    assert!(report.composite.abs() < 1e-12);
    assert!(report.marginal.abs() < 1e-12);
    assert!(report.temporal.abs() < 1e-12);
    assert!(report.conditional.abs() < 1e-12);
    assert!(report.validity.abs() < 1e-12);
    assert!(report.physical_consistency["nested_bid_violation_rate"] == 0.0);
    assert!(report.physical_consistency["imbalance5_residual_mean"] < 1e-12);
}

#[test]
fn nonfinite_generated_marks_inestimable() {
    let real = build_windows(4, 60, 0.0);
    let mut gen = build_windows(4, 60, 0.0);
    gen.data[0] = f64::NAN;
    let report = score_windows(&real, &gen).unwrap();
    assert!(!report.estimable);
    assert!(report.composite.is_nan());
    assert!(report.validity_rates["nonfinite_rate"] > 0.0);
}

#[test]
fn empty_generated_marks_inestimable() {
    let real = build_windows(4, 60, 0.0);
    let gen = WindowSet::new(0, 60, N_FEATURES, Vec::new()).unwrap();
    let report = score_windows(&real, &gen).unwrap();
    assert!(!report.estimable);
    assert!(report.composite.is_nan());
}

#[test]
fn zero_mass_tercile_edges_are_positive() {
    let real = build_windows(6, 60, 0.0);
    let gen = build_windows(6, 60, 0.5);
    let cond = conditional_score(&real, &gen).unwrap();
    assert!(cond.tercile_edges.iter().all(|&e| e > 0.0));
}

#[test]
fn validity_detects_violations() {
    let mut w = build_windows(2, 20, 0.0);
    w.data[1] = -0.5; // spread_bps <= 0
    w.data[4] = 1.5; // imbalance5 out of range
    w.data[2] = -1.0; // negative log_bid_depth5
    let (score, rates) = validity_score(&w);
    assert!(score > 0.0);
    assert!(rates["nonpositive_spread_rate"] > 0.0);
    assert!(rates["imbalance_out_of_range_rate"] > 0.0);
    assert!(rates["negative_depth_rate"] > 0.0);
}

#[test]
fn conditional_scoring_and_derangement_guards() {
    let obs = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
    let fc = vec![
        vec![vec![0.1, -0.1], vec![-0.1, 0.1], vec![0.0, 0.0]],
        vec![vec![9.9, 10.1], vec![10.1, 9.9], vec![10.0, 10.0]],
    ];
    let es = fair_energy_scores(&obs, &fc).unwrap();
    assert_eq!(es.len(), 2);
    assert!(es.iter().all(|v| v.is_finite()));

    let crps = fair_crps(&obs, &fc).unwrap();
    assert_eq!(crps.len(), 2);
    assert_eq!(crps[0].len(), 2);

    let adv = reassignment_advantage(&obs, &fc, &[1, 0]).unwrap();
    assert!(adv.iter().all(|&v| v > 0.9));

    // Fixed point must fail
    assert!(matches!(
        reassignment_advantage(&obs, &fc, &[0, 1]),
        Err(EvalError::InvalidPermutation(_))
    ));

    let ew = exact_weighted_energy(&[0.0], &[vec![0.0], vec![2.0]], &[0.5, 0.5]).unwrap();
    // matched = 0.5*0 + 0.5*2 = 1.0, diversity = 2 * 0.5*0.5 * 2 = 1.0 -> 0.5
    assert!((ew - 0.5).abs() < 1e-12);
    let ewc = exact_weighted_crps(&[0.0], &[vec![0.0], vec![2.0]], &[0.5, 0.5]).unwrap();
    assert!((ewc[0] - 0.5).abs() < 1e-12);
}

#[test]
fn bootstrap_and_segment_blocks() {
    let ts = vec![0.0, 1000.0, 60_000.0, 61_000.0, 62_000.0];
    let seg = vec![0, 0, 0, 1, 1];
    let keys = segment_aware_blocks(&ts, &seg, 1.0).unwrap();
    assert_eq!(keys, vec![0, 0, 1, 2, 2]);
    let summary = block_summary(&keys).unwrap();
    assert_eq!(summary.n_blocks, 3);
    assert_eq!(summary.singleton_blocks, 1);

    let mut comps = BTreeMap::new();
    comps.insert("baseline".to_string(), vec![2.0, 2.0, 2.0, 2.0, 2.0]);
    let strata = vec![StratumInput {
        blocks: keys,
        generator: vec![1.0, 1.0, 1.0, 1.0, 1.0],
        comparators: comps,
    }];
    let res = paired_stratified_bootstrap(&strata, 200, 7).unwrap();
    assert!((res["baseline"].point - 0.5).abs() < 1e-12);
    assert!((res["baseline"].ci95[0] - 0.5).abs() < 1e-12);
    assert!((res["baseline"].ci95[1] - 0.5).abs() < 1e-12);
}

#[test]
fn summary_and_json_roundtrip() {
    let w = build_windows(3, 60, 0.0);
    let s = summarize_lob(&w).unwrap();
    assert_eq!(s.n_windows, 3);
    assert_eq!(s.steps, 60);
    assert!(s.zero_return_fraction > 0.3);
    assert!(s.implied_imbalance5_abs_err_mean < 1e-12);

    let (r, deg) = pearson_corr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap();
    assert!(!deg && (r - 1.0).abs() < 1e-12);
    assert!((quantile(&[10.0, 20.0, 30.0], 0.25).unwrap() - 15.0).abs() < 1e-12);

    let parsed = parse_json("{\"a\":[1,2.5,-3],\"b\":true,\"c\":null}").unwrap();
    let encoded = parsed.to_json_string();
    let reparsed = parse_json(&encoded).unwrap();
    assert_eq!(parsed, reparsed);
}
