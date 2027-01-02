use std::collections::BTreeMap;

use lob_eval::bootstrap::{paired_stratified_bootstrap, segment_aware_blocks, StratumInput};
use lob_eval::depth_metrics::{score_windows, wasserstein1};
use lob_eval::features::{WindowSet, N_FEATURES};
use lob_eval::scoring::{
    exact_weighted_crps, exact_weighted_energy, fair_crps, fair_energy_scores,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() as f64) / (u64::MAX as f64)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn build_synthetic_windows(seed: u64, n_windows: usize, steps: usize, shift: f64) -> WindowSet {
    let mut rng = XorShift64(seed);
    let mut data = Vec::with_capacity(n_windows * steps * N_FEATURES);
    for _ in 0..n_windows {
        for _ in 0..steps {
            let ret = rng.uniform(-2.0, 2.0) + shift;
            let spread = rng.uniform(0.5, 4.0) + shift.abs() * 0.1;
            let b5 = rng.uniform(20.0, 120.0);
            let a5 = rng.uniform(20.0, 120.0);
            let imb5 = (b5 - a5) / (b5 + a5 + 1e-12);
            let b20 = b5 + rng.uniform(10.0, 150.0);
            let a20 = a5 + rng.uniform(10.0, 150.0);
            let imb20 = (b20 - a20) / (b20 + a20 + 1e-12);
            let tc = rng.uniform(0.5, 5.0).ln_1p();
            let svr = rng.uniform(-1.0, 1.0);
            let tv = rng.uniform(1.0, 10.0).ln_1p();
            let du = rng.uniform(0.5, 6.0).ln_1p();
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
fn wasserstein1_metric_axioms_over_seeded_samples() {
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    for _ in 0..25 {
        let nx = 5 + (rng.next_u64() % 30) as usize;
        let ny = 5 + (rng.next_u64() % 30) as usize;
        let nz = 5 + (rng.next_u64() % 30) as usize;
        let x: Vec<f64> = (0..nx).map(|_| rng.uniform(-10.0, 10.0)).collect();
        let y: Vec<f64> = (0..ny).map(|_| rng.uniform(-10.0, 10.0)).collect();
        let z: Vec<f64> = (0..nz).map(|_| rng.uniform(-10.0, 10.0)).collect();

        let w_xx = wasserstein1(&x, &x).unwrap();
        let w_xy = wasserstein1(&x, &y).unwrap();
        let w_yx = wasserstein1(&y, &x).unwrap();
        let w_yz = wasserstein1(&y, &z).unwrap();
        let w_xz = wasserstein1(&x, &z).unwrap();

        assert!(w_xx.abs() < 1e-12, "identity failed: {w_xx}");
        assert!(w_xy >= 0.0, "non-negativity failed: {w_xy}");
        assert!(
            (w_xy - w_yx).abs() < 1e-12,
            "symmetry failed: {w_xy} vs {w_yx}"
        );
        assert!(
            w_xz <= w_xy + w_yz + 1e-11,
            "triangle inequality failed: {w_xz} > {w_xy} + {w_yz}"
        );

        let c = rng.uniform(-5.0, 5.0);
        let xs: Vec<f64> = x.iter().map(|v| v + c).collect();
        let ys: Vec<f64> = y.iter().map(|v| v + c).collect();
        let w_shift_both = wasserstein1(&xs, &ys).unwrap();
        let w_shift_self = wasserstein1(&x, &xs).unwrap();
        assert!(
            (w_shift_both - w_xy).abs() < 1e-11,
            "translation invariance failed"
        );
        assert!(
            (w_shift_self - c.abs()).abs() < 1e-11,
            "self shift magnitude failed: {w_shift_self} vs {}",
            c.abs()
        );

        let a = rng.uniform(0.2, 4.0);
        let xa: Vec<f64> = x.iter().map(|v| v * a).collect();
        let ya: Vec<f64> = y.iter().map(|v| v * a).collect();
        let w_scaled = wasserstein1(&xa, &ya).unwrap();
        assert!(
            (w_scaled - a * w_xy).abs() < 1e-10,
            "positive homogeneity failed: {w_scaled} vs {}",
            a * w_xy
        );
    }
}

#[test]
fn scoring_rules_satisfy_permutation_and_translation_invariance() {
    let obs = vec![vec![1.0, -2.0, 0.5], vec![-3.0, 4.0, 1.5]];
    let fc = vec![
        vec![
            vec![0.8, -1.7, 0.4],
            vec![1.3, -2.2, 0.7],
            vec![0.9, -1.9, 0.3],
            vec![1.1, -2.1, 0.8],
        ],
        vec![
            vec![-2.8, 3.9, 1.1],
            vec![-3.3, 4.2, 1.8],
            vec![-3.1, 3.7, 1.4],
            vec![-2.9, 4.4, 1.6],
        ],
    ];
    let fc_perm = vec![
        vec![
            fc[0][2].clone(),
            fc[0][0].clone(),
            fc[0][3].clone(),
            fc[0][1].clone(),
        ],
        vec![
            fc[1][3].clone(),
            fc[1][1].clone(),
            fc[1][0].clone(),
            fc[1][2].clone(),
        ],
    ];
    let shift = [12.5, -7.25, 3.0];
    let obs_shift: Vec<Vec<f64>> = obs
        .iter()
        .map(|row| row.iter().zip(shift).map(|(v, s)| v + s).collect())
        .collect();
    let fc_shift: Vec<Vec<Vec<f64>>> = fc
        .iter()
        .map(|ens| {
            ens.iter()
                .map(|m| m.iter().zip(shift).map(|(v, s)| v + s).collect())
                .collect()
        })
        .collect();

    let es = fair_energy_scores(&obs, &fc).unwrap();
    let es_perm = fair_energy_scores(&obs, &fc_perm).unwrap();
    let es_shift = fair_energy_scores(&obs_shift, &fc_shift).unwrap();
    let crps = fair_crps(&obs, &fc).unwrap();
    let crps_perm = fair_crps(&obs, &fc_perm).unwrap();
    let crps_shift = fair_crps(&obs_shift, &fc_shift).unwrap();

    for i in 0..obs.len() {
        assert!((es[i] - es_perm[i]).abs() < 1e-12);
        assert!((es[i] - es_shift[i]).abs() < 1e-11);
        for d in 0..obs[i].len() {
            assert!((crps[i][d] - crps_perm[i][d]).abs() < 1e-12);
            assert!((crps[i][d] - crps_shift[i][d]).abs() < 1e-11);
        }
    }

    // Uniform-weight exact scoring is well-defined, non-negative, and permutation-invariant.
    let w_uni = vec![0.25; 4];
    let ew_a = exact_weighted_energy(&obs[0], &fc[0], &w_uni).unwrap();
    let ew_b = exact_weighted_energy(&obs[0], &fc_perm[0], &w_uni).unwrap();
    let ewc_a = exact_weighted_crps(&obs[0], &fc[0], &w_uni).unwrap();
    let ewc_b = exact_weighted_crps(&obs[0], &fc_perm[0], &w_uni).unwrap();
    assert!(ew_a >= 0.0 && (ew_a - ew_b).abs() < 1e-12);
    for (a, b) in ewc_a.iter().zip(ewc_b.iter()) {
        assert!(*a >= 0.0 && (a - b).abs() < 1e-12);
    }
}

#[test]
fn window_scoring_nested_depth_and_order_invariance() {
    let real = build_synthetic_windows(101, 5, 60, 0.0);
    let gen = build_synthetic_windows(202, 5, 60, 0.25);

    let stride = real.steps * N_FEATURES;
    let mut gen_rev_data = Vec::with_capacity(gen.data.len());
    for w in (0..gen.n_windows).rev() {
        gen_rev_data.extend_from_slice(&gen.data[w * stride..(w + 1) * stride]);
    }
    let gen_rev = WindowSet::new(gen.n_windows, gen.steps, N_FEATURES, gen_rev_data).unwrap();

    let r_ab = score_windows(&real, &gen).unwrap();
    let r_ab_rev = score_windows(&real, &gen_rev).unwrap();
    assert!(r_ab.estimable && r_ab_rev.estimable);
    assert!(r_ab.marginal >= 0.0 && r_ab.composite >= 0.0);
    assert!(
        (r_ab.marginal - r_ab_rev.marginal).abs() < 1e-12,
        "reference-scaled marginal W1 must be invariant to window ordering: {} vs {}",
        r_ab.marginal,
        r_ab_rev.marginal
    );
    assert!(
        (r_ab.composite - r_ab_rev.composite).abs() < 1e-12,
        "composite score must be invariant to window ordering: {} vs {}",
        r_ab.composite,
        r_ab_rev.composite
    );
    assert_eq!(r_ab.physical_consistency["nested_bid_violation_rate"], 0.0);
    assert_eq!(r_ab.physical_consistency["nested_ask_violation_rate"], 0.0);
    assert!(r_ab.physical_consistency["imbalance5_residual_mean"] < 1e-12);

    // Corrupting nested depth (log_bid_depth20 < log_bid_depth5) must trigger a violation.
    let mut bad = real.clone();
    bad.data[5] = (bad.data[2] - 0.5).max(0.0);
    let r_bad = score_windows(&real, &bad).unwrap();
    assert!(
        r_bad.physical_consistency["nested_bid_violation_rate"] > 0.0,
        "expected nested_bid_violation_rate > 0"
    );
}

#[test]
fn bootstrap_seed_reproducibility_and_point_estimate_invariance() {
    let ts: Vec<f64> = (0..24).map(|i| (i as f64) * 5_000.0).collect();
    let seg: Vec<i64> = (0..24).map(|i| (i / 12) as i64).collect();
    let blocks = segment_aware_blocks(&ts, &seg, 1.0).unwrap();

    let mut comps = BTreeMap::new();
    comps.insert(
        "baseline".to_string(),
        (0..24).map(|i| 1.5 + (i % 5) as f64 * 0.2).collect(),
    );
    let gen: Vec<f64> = (0..24).map(|i| 0.8 + (i % 4) as f64 * 0.15).collect();

    let strata = vec![StratumInput {
        blocks,
        generator: gen,
        comparators: comps,
    }];

    let r1 = paired_stratified_bootstrap(&strata, 500, 12345).unwrap();
    let r2 = paired_stratified_bootstrap(&strata, 500, 12345).unwrap();
    let r3 = paired_stratified_bootstrap(&strata, 500, 99999).unwrap();

    assert_eq!(
        r1["baseline"].point.to_bits(),
        r2["baseline"].point.to_bits()
    );
    assert_eq!(
        r1["baseline"].ci95[0].to_bits(),
        r2["baseline"].ci95[0].to_bits()
    );
    assert_eq!(
        r1["baseline"].ci95[1].to_bits(),
        r2["baseline"].ci95[1].to_bits()
    );
    assert_eq!(
        r1["baseline"].point.to_bits(),
        r3["baseline"].point.to_bits()
    );
}
