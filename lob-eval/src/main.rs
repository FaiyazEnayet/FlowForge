use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use lob_eval::bootstrap::{
    block_summary, paired_stratified_bootstrap, segment_aware_blocks, StratumInput,
};
use lob_eval::csv_io::load_windows_csv;
use lob_eval::depth_metrics::{score_windows, WindowScoreReport};
use lob_eval::error::{EvalError, EvalResult};
use lob_eval::features::{WindowSet, N_FEATURES, WINDOW_STEPS};
use lob_eval::json::{parse_json, JsonValue};
use lob_eval::microstructure::summarize_lob;
use lob_eval::scoring::{
    exact_weighted_crps, exact_weighted_energy, fair_crps, fair_energy_scores,
    reassignment_advantage,
};

fn num_or_null(v: f64) -> JsonValue {
    if v.is_finite() {
        JsonValue::Number(v)
    } else {
        JsonValue::Null
    }
}

fn map_to_json(map: &BTreeMap<String, f64>) -> JsonValue {
    let mut obj = BTreeMap::new();
    for (k, &v) in map {
        obj.insert(k.clone(), num_or_null(v));
    }
    JsonValue::Object(obj)
}

fn report_to_json(r: &WindowScoreReport) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert("composite".to_string(), num_or_null(r.composite));
    obj.insert("marginal".to_string(), num_or_null(r.marginal));
    obj.insert("temporal".to_string(), num_or_null(r.temporal));
    obj.insert("conditional".to_string(), num_or_null(r.conditional));
    obj.insert("validity".to_string(), num_or_null(r.validity));
    obj.insert("estimable".to_string(), JsonValue::Bool(r.estimable));
    obj.insert(
        "inestimable_reasons".to_string(),
        JsonValue::Array(
            r.inestimable_reasons
                .iter()
                .cloned()
                .map(JsonValue::String)
                .collect(),
        ),
    );
    obj.insert(
        "metric_revision".to_string(),
        JsonValue::String(r.metric_revision.to_string()),
    );
    obj.insert(
        "n_real_windows".to_string(),
        JsonValue::Number(r.n_real_windows as f64),
    );
    obj.insert(
        "n_gen_windows".to_string(),
        JsonValue::Number(r.n_gen_windows as f64),
    );

    let mut cond = BTreeMap::new();
    cond.insert(
        "spread_by_vol_tercile".to_string(),
        num_or_null(r.spread_by_vol_tercile),
    );
    cond.insert(
        "lead_correlations".to_string(),
        num_or_null(r.lead_correlations),
    );
    cond.insert(
        "responsiveness_proxy".to_string(),
        num_or_null(r.responsiveness_proxy),
    );
    cond.insert(
        "tercile_edges".to_string(),
        JsonValue::Array(r.tercile_edges.iter().copied().map(num_or_null).collect()),
    );
    cond.insert(
        "missing_support_count".to_string(),
        JsonValue::Number(r.missing_support.len() as f64),
    );

    let mut detail = BTreeMap::new();
    detail.insert(
        "marginal_per_feature".to_string(),
        map_to_json(&r.marginal_per_feature),
    );
    detail.insert(
        "temporal_per_series".to_string(),
        map_to_json(&r.temporal_per_series),
    );
    detail.insert(
        "conditional_components".to_string(),
        JsonValue::Object(cond),
    );
    detail.insert("validity_rates".to_string(), map_to_json(&r.validity_rates));
    detail.insert(
        "physical_consistency".to_string(),
        map_to_json(&r.physical_consistency),
    );
    obj.insert("detail".to_string(), JsonValue::Object(detail));
    JsonValue::Object(obj)
}

fn load_windows_any(path: &Path, steps: usize) -> EvalResult<WindowSet> {
    if path.extension().and_then(|s| s.to_str()) == Some("csv") {
        return load_windows_csv(path, steps);
    }
    let text = fs::read_to_string(path)?;
    let val = parse_json(&text)?;
    let tensor = val.as_f64_tensor3()?;
    WindowSet::slice_from_windows(&tensor)
}

fn cmd_score(args: &[String]) -> EvalResult<()> {
    let mut real_path = None;
    let mut gen_path = None;
    let mut steps = WINDOW_STEPS;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--real" => {
                real_path = args.get(i + 1).cloned();
                i += 2;
            }
            "--gen" => {
                gen_path = args.get(i + 1).cloned();
                i += 2;
            }
            "--steps" => {
                steps = args
                    .get(i + 1)
                    .ok_or_else(|| {
                        EvalError::InvalidParameter("missing --steps value".to_string())
                    })?
                    .parse()
                    .map_err(|_| {
                        EvalError::InvalidParameter("invalid --steps integer".to_string())
                    })?;
                i += 2;
            }
            other => {
                return Err(EvalError::InvalidParameter(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
    }
    let real_p =
        real_path.ok_or_else(|| EvalError::InvalidParameter("missing --real".to_string()))?;
    let gen_p = gen_path.ok_or_else(|| EvalError::InvalidParameter("missing --gen".to_string()))?;
    let real = load_windows_any(Path::new(&real_p), steps)?;
    let gen = load_windows_any(Path::new(&gen_p), steps)?;
    let report = score_windows(&real, &gen)?;
    println!("{}", report_to_json(&report).to_json_string());
    Ok(())
}

fn cmd_summary(args: &[String]) -> EvalResult<()> {
    let mut input_path = None;
    let mut steps = WINDOW_STEPS;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                input_path = args.get(i + 1).cloned();
                i += 2;
            }
            "--steps" => {
                steps = args
                    .get(i + 1)
                    .ok_or_else(|| {
                        EvalError::InvalidParameter("missing --steps value".to_string())
                    })?
                    .parse()
                    .map_err(|_| {
                        EvalError::InvalidParameter("invalid --steps integer".to_string())
                    })?;
                i += 2;
            }
            other => {
                return Err(EvalError::InvalidParameter(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
    }
    let p = input_path.ok_or_else(|| EvalError::InvalidParameter("missing --input".to_string()))?;
    let ws = load_windows_any(Path::new(&p), steps)?;
    let s = summarize_lob(&ws)?;
    let mut obj = BTreeMap::new();
    obj.insert(
        "n_windows".to_string(),
        JsonValue::Number(s.n_windows as f64),
    );
    obj.insert("steps".to_string(), JsonValue::Number(s.steps as f64));
    obj.insert(
        "mean_log_mid_return_bps".to_string(),
        num_or_null(s.mean_log_mid_return_bps),
    );
    obj.insert(
        "std_log_mid_return_bps".to_string(),
        num_or_null(s.std_log_mid_return_bps),
    );
    obj.insert(
        "mean_spread_bps".to_string(),
        num_or_null(s.mean_spread_bps),
    );
    obj.insert("p95_spread_bps".to_string(), num_or_null(s.p95_spread_bps));
    obj.insert(
        "mean_imbalance5".to_string(),
        num_or_null(s.mean_imbalance5),
    );
    obj.insert(
        "mean_abs_imbalance5".to_string(),
        num_or_null(s.mean_abs_imbalance5),
    );
    obj.insert(
        "zero_return_fraction".to_string(),
        num_or_null(s.zero_return_fraction),
    );
    obj.insert(
        "mean_signed_volume_ratio".to_string(),
        num_or_null(s.mean_signed_volume_ratio),
    );
    obj.insert(
        "implied_imbalance5_abs_err_mean".to_string(),
        num_or_null(s.implied_imbalance5_abs_err_mean),
    );
    obj.insert(
        "microprice_tilt_mean".to_string(),
        num_or_null(s.microprice_tilt_mean),
    );
    println!("{}", JsonValue::Object(obj).to_json_string());
    Ok(())
}

fn cmd_conditional(args: &[String]) -> EvalResult<()> {
    let input = args.first().ok_or_else(|| {
        EvalError::InvalidParameter("usage: lob-eval conditional <input.json>".to_string())
    })?;
    let text = fs::read_to_string(input)?;
    let val = parse_json(&text)?;
    let obj = val.as_object()?;
    let obs = obj
        .get("observations")
        .ok_or_else(|| EvalError::ParseError("missing observations".to_string()))?
        .as_f64_mat()?;
    let fc = obj
        .get("forecasts")
        .ok_or_else(|| EvalError::ParseError("missing forecasts".to_string()))?
        .as_f64_tensor3()?;
    let perm: Vec<usize> = obj
        .get("permutation")
        .ok_or_else(|| EvalError::ParseError("missing permutation".to_string()))?
        .as_array()?
        .iter()
        .map(|v| v.as_usize())
        .collect::<EvalResult<_>>()?;

    let fes = fair_energy_scores(&obs, &fc)?;
    let fcrps = fair_crps(&obs, &fc)?;
    let radv = reassignment_advantage(&obs, &fc, &perm)?;

    let mut out = BTreeMap::new();
    out.insert(
        "fair_energy_scores".to_string(),
        JsonValue::Array(fes.into_iter().map(num_or_null).collect()),
    );
    out.insert(
        "fair_crps".to_string(),
        JsonValue::Array(
            fcrps
                .into_iter()
                .map(|row| JsonValue::Array(row.into_iter().map(num_or_null).collect()))
                .collect(),
        ),
    );
    out.insert(
        "reassignment_advantage".to_string(),
        JsonValue::Array(radv.into_iter().map(num_or_null).collect()),
    );

    if let (Some(w_obs), Some(w_sup), Some(w_w)) = (
        obj.get("weighted_observation"),
        obj.get("weighted_support"),
        obj.get("weighted_weights"),
    ) {
        let yo = w_obs.as_f64_vec()?;
        let sup = w_sup.as_f64_mat()?;
        let ws = w_w.as_f64_vec()?;
        out.insert(
            "exact_weighted_energy".to_string(),
            num_or_null(exact_weighted_energy(&yo, &sup, &ws)?),
        );
        out.insert(
            "exact_weighted_crps".to_string(),
            JsonValue::Array(
                exact_weighted_crps(&yo, &sup, &ws)?
                    .into_iter()
                    .map(num_or_null)
                    .collect(),
            ),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string());
    Ok(())
}

fn cmd_bootstrap(args: &[String]) -> EvalResult<()> {
    let input = args.first().ok_or_else(|| {
        EvalError::InvalidParameter("usage: lob-eval bootstrap <input.json>".to_string())
    })?;
    let text = fs::read_to_string(input)?;
    let val = parse_json(&text)?;
    let obj = val.as_object()?;
    let reps = obj
        .get("reps")
        .map(|v| v.as_usize())
        .transpose()?
        .unwrap_or(2000);
    let seed = obj
        .get("seed")
        .map(|v| v.as_usize())
        .transpose()?
        .unwrap_or(0) as u64;

    let strata_vals = obj
        .get("strata")
        .ok_or_else(|| EvalError::ParseError("missing strata".to_string()))?
        .as_array()?;
    let mut strata = Vec::with_capacity(strata_vals.len());
    for s in strata_vals {
        let so = s.as_object()?;
        let blocks: Vec<i64> = so
            .get("blocks")
            .ok_or_else(|| EvalError::ParseError("missing blocks".to_string()))?
            .as_array()?
            .iter()
            .map(|v| v.as_i64())
            .collect::<EvalResult<_>>()?;
        let generator = so
            .get("generator")
            .ok_or_else(|| EvalError::ParseError("missing generator".to_string()))?
            .as_f64_vec()?;
        let comp_obj = so
            .get("comparators")
            .ok_or_else(|| EvalError::ParseError("missing comparators".to_string()))?
            .as_object()?;
        let mut comparators = BTreeMap::new();
        for (k, v) in comp_obj {
            comparators.insert(k.clone(), v.as_f64_vec()?);
        }
        strata.push(StratumInput {
            blocks,
            generator,
            comparators,
        });
    }

    let intervals = paired_stratified_bootstrap(&strata, reps, seed)?;
    let mut out = BTreeMap::new();
    for (k, iv) in intervals {
        let mut entry = BTreeMap::new();
        entry.insert("point".to_string(), num_or_null(iv.point));
        entry.insert(
            "ci95".to_string(),
            JsonValue::Array(vec![num_or_null(iv.ci95[0]), num_or_null(iv.ci95[1])]),
        );
        entry.insert("reps".to_string(), JsonValue::Number(iv.reps as f64));
        out.insert(k, JsonValue::Object(entry));
    }

    if let (Some(ts), Some(seg), Some(bm)) = (
        obj.get("timestamps_ms"),
        obj.get("segment_ids"),
        obj.get("block_minutes"),
    ) {
        let ts_v = ts.as_f64_vec()?;
        let seg_v: Vec<i64> = seg
            .as_array()?
            .iter()
            .map(|v| v.as_i64())
            .collect::<EvalResult<_>>()?;
        let keys = segment_aware_blocks(&ts_v, &seg_v, bm.as_f64()?)?;
        let bs = block_summary(&keys)?;
        let mut bs_obj = BTreeMap::new();
        bs_obj.insert(
            "n_blocks".to_string(),
            JsonValue::Number(bs.n_blocks as f64),
        );
        bs_obj.insert(
            "min_queries".to_string(),
            JsonValue::Number(bs.min_queries as f64),
        );
        bs_obj.insert("median_queries".to_string(), num_or_null(bs.median_queries));
        bs_obj.insert("mean_queries".to_string(), num_or_null(bs.mean_queries));
        bs_obj.insert(
            "max_queries".to_string(),
            JsonValue::Number(bs.max_queries as f64),
        );
        bs_obj.insert(
            "singleton_blocks".to_string(),
            JsonValue::Number(bs.singleton_blocks as f64),
        );
        bs_obj.insert(
            "singleton_query_fraction".to_string(),
            num_or_null(bs.singleton_query_fraction),
        );
        out.insert("block_summary".to_string(), JsonValue::Object(bs_obj));
    }

    println!("{}", JsonValue::Object(out).to_json_string());
    Ok(())
}

fn synthetic_windows(n_windows: usize, steps: usize, seed: u64) -> WindowSet {
    let mut s = seed;
    let mut next_u = || {
        s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let mut data = Vec::with_capacity(n_windows * steps * N_FEATURES);
    for _ in 0..(n_windows * steps) {
        let u = next_u();
        let ret = if u < 0.6 { 0.0 } else { (next_u() - 0.5) * 4.0 };
        let spread = 1.0 + next_u() * 3.0;
        let b5 = 50.0 + next_u() * 100.0;
        let a5 = 50.0 + next_u() * 100.0;
        let imb5 = (b5 - a5) / (b5 + a5 + 1e-12);
        let b20 = b5 + 100.0 + next_u() * 200.0;
        let a20 = a5 + 100.0 + next_u() * 200.0;
        let imb20 = (b20 - a20) / (b20 + a20 + 1e-12);
        let tc = (next_u() * 10.0).ln_1p();
        let svr = (next_u() - 0.5) * 2.0;
        let tv = (next_u() * 50.0).ln_1p();
        let du = (next_u() * 20.0).ln_1p();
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
    WindowSet::new(n_windows, steps, N_FEATURES, data).expect("valid synthetic tensor")
}

fn cmd_bench(args: &[String]) -> EvalResult<()> {
    let n_windows: usize = args
        .first()
        .map(|s| s.parse())
        .transpose()
        .map_err(|_| EvalError::InvalidParameter("invalid window count".to_string()))?
        .unwrap_or(100);
    let real = synthetic_windows(n_windows, WINDOW_STEPS, 42);
    let gen = synthetic_windows(n_windows, WINDOW_STEPS, 99);
    let t0 = Instant::now();
    let report = score_windows(&real, &gen)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_rows = (real.total_rows() + gen.total_rows()) as f64;
    let mut obj = BTreeMap::new();
    obj.insert(
        "n_windows_per_side".to_string(),
        JsonValue::Number(n_windows as f64),
    );
    obj.insert("steps".to_string(), JsonValue::Number(WINDOW_STEPS as f64));
    obj.insert("elapsed_ms".to_string(), num_or_null(elapsed_ms));
    obj.insert(
        "rows_per_sec".to_string(),
        num_or_null(total_rows / (elapsed_ms / 1000.0).max(1e-9)),
    );
    obj.insert("composite".to_string(), num_or_null(report.composite));
    println!("{}", JsonValue::Object(obj).to_json_string());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(String::as_str) {
        Some("score") => cmd_score(&args[2..]),
        Some("summary") => cmd_summary(&args[2..]),
        Some("conditional") => cmd_conditional(&args[2..]),
        Some("bootstrap") => cmd_bootstrap(&args[2..]),
        Some("bench") => cmd_bench(&args[2..]),
        _ => Err(EvalError::InvalidParameter(
            "usage: lob-eval <score|summary|conditional|bootstrap|bench> [args]".to_string(),
        )),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
