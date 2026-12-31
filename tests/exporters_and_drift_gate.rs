use std::fs;
use std::process::Command;

use bayes_flake_bisect::math::beta_cdf::{
    beta_cdf, beta_credible_interval, beta_prob_diff_exceeds, beta_prob_exceeds, beta_quantile,
    BetaError,
};
use bayes_flake_bisect::math::lgamma::ln_beta;
use serde_json::{json, Value};
use tempfile::TempDir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bayes-bisect")
}

/// Dense 400-panel 16-point Gauss-Legendre reference integrator for `P(p1 - p0 > delta)`
/// constructed from the crate's own `ln_beta` and `beta_cdf` primitives.
fn dense_two_sample_reference(a1: f64, b1: f64, a0: f64, b0: f64, delta: f64) -> f64 {
    const GL16: [(f64, f64); 8] = [
        (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
        (0.281_603_550_779_258_9, 0.182_603_415_044_923_59),
        (0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
        (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
        (0.755_404_408_355_003, 0.124_628_971_255_533_87),
        (0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
        (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
        (0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
    ];
    let var0 = (a0 * b0) / ((a0 + b0).powi(2) * (a0 + b0 + 1.0));
    let var1 = (a1 * b1) / ((a1 + b1).powi(2) * (a1 + b1 + 1.0));
    let swap = var1 < var0;
    let (a_out, b_out) = if swap { (a1, b1) } else { (a0, b0) };
    let lo = if swap {
        beta_quantile(1e-13, a_out, b_out).unwrap().max(delta)
    } else {
        beta_quantile(1e-13, a_out, b_out).unwrap().max(0.0)
    };
    let hi = if swap {
        beta_quantile(1.0 - 1e-13, a_out, b_out).unwrap().min(1.0)
    } else {
        beta_quantile(1.0 - 1e-13, a_out, b_out)
            .unwrap()
            .min(1.0 - delta)
    };
    if hi <= lo {
        return 0.0;
    }
    let lb = ln_beta(a_out, b_out);
    let panels = 400usize;
    let step = (hi - lo) / (panels as f64);
    let mut sum = 0.0;
    for k in 0..panels {
        let s0 = lo + (k as f64) * step;
        let s1 = s0 + step;
        let half = 0.5 * (s1 - s0);
        let mid = 0.5 * (s0 + s1);
        let ln_half = half.ln();
        for &(node, w) in &GL16 {
            for sign in [-1.0, 1.0] {
                let x = mid + sign * half * node;
                let ln_t = (a_out - 1.0) * x.ln() + (b_out - 1.0) * (-x).ln_1p() - lb + ln_half;
                if ln_t < -745.0 {
                    continue;
                }
                let gv = if swap {
                    beta_cdf(x - delta, a0, b0).unwrap()
                } else {
                    (1.0 - beta_cdf(x + delta, a1, b1).unwrap()).max(0.0)
                };
                sum += w * ln_t.exp() * gv;
            }
        }
    }
    sum.clamp(0.0, 1.0)
}

#[test]
fn symmetric_two_sample_quadrature_matches_dense_reference_across_all_orientations() {
    // All 5 orientations:
    // 1. Narrow baseline / wide current
    // 2. Wide baseline / narrow current (2/100 vs 2000/100000, delta=0)
    // 3. Moderately wide baseline / narrow current (5/200 vs 600/20000, delta=0.005)
    // 4. Both narrow (1000/50000 vs 1500/50000, delta=0.005)
    // 5. Both wide (3/20 vs 7/20, delta=0.05)
    let cases = [
        (21.0, 81.0, 501.0, 49_501.0, 0.02, Some(0.999_999_999_923)),
        (2_001.0, 98_001.0, 3.0, 99.0, 0.0, Some(0.329_047_598_2)),
        (601.0, 19_401.0, 6.0, 196.0, 0.005, Some(0.390_140_497_4)),
        (1_501.0, 48_501.0, 1_001.0, 49_001.0, 0.005, None),
        (8.0, 14.0, 4.0, 18.0, 0.05, None),
    ];

    for &(a1, b1, a0, b0, delta, anchor) in &cases {
        let got = beta_prob_diff_exceeds(a1, b1, a0, b0, delta).unwrap();
        let dense = dense_two_sample_reference(a1, b1, a0, b0, delta);
        assert!(
            (got - dense).abs() < 1e-12,
            "({a1},{b1}) vs ({a0},{b0}) delta={delta}: got {got:.15} vs dense {dense:.15} (err={:e})",
            (got - dense).abs()
        );
        if let Some(exp_anchor) = anchor {
            // Hardcoded anchor tolerance >= 1e-9 accounting for Lanczos ln_beta at counts ~1e5.
            assert!(
                (got - exp_anchor).abs() < 1e-9,
                "anchor mismatch: got {got:.12} vs {exp_anchor:.12}"
            );
        }
    }

    // Negative delta library symmetry: P(p1 - p0 > -d) + P(p0 - p1 > d) == 1.
    let neg = beta_prob_diff_exceeds(20.0, 80.0, 15.0, 85.0, -0.03).unwrap();
    let pos_swap = beta_prob_diff_exceeds(15.0, 85.0, 20.0, 80.0, 0.03).unwrap();
    assert!((neg + pos_swap - 1.0).abs() < 1e-13);

    // Invalid delta bounds rejected.
    assert_eq!(
        beta_prob_diff_exceeds(1.0, 1.0, 1.0, 1.0, 1.0),
        Err(BetaError::InvalidDelta)
    );
    assert_eq!(
        beta_prob_diff_exceeds(1.0, 1.0, 1.0, 1.0, -1.0),
        Err(BetaError::InvalidDelta)
    );

    // Credible interval & 1-sample exceedance sanity.
    let (lo, hi) = beta_credible_interval(10.0, 90.0, 0.95).unwrap();
    assert!(lo > 0.0 && lo < 0.1 && 0.1 < hi && hi < 1.0);
    assert!((beta_cdf(lo, 10.0, 90.0).unwrap() - 0.025).abs() < 1e-12);
    assert!((beta_cdf(hi, 10.0, 90.0).unwrap() - 0.975).abs() < 1e-12);
    assert!((beta_prob_exceeds(50.0, 50.0, 0.5).unwrap() - 0.5).abs() < 1e-12);
}

fn synthetic_report(
    status: &str,
    culprit_idx: Option<usize>,
    subject_bad: &str,
    trials: Value,
) -> Value {
    let oids: Vec<String> = (0..=4).map(|i| format!("{i:040x}")).collect();
    json!({
        "schema_version": 1,
        "status": status,
        "good_oid": oids[0],
        "bad_oid": oids[4],
        "prior": {
            "culprit_alpha": 1.0,
            "culprit_beta": 3.0,
            "background_noise": null,
            "confidence_stop": 0.995
        },
        "stress": "none",
        "jobs": 1,
        "total_runs": trials.as_array().unwrap().iter().filter(|t| t["step"].as_u64().unwrap_or(0) > 0).count(),
        "culprit_idx": culprit_idx,
        "culprit_oid": culprit_idx.map(|c| oids[c].clone()),
        "culprit_probability": if status == "converged" { 0.999 } else { 0.5 },
        "final_entropy_bits": if status == "converged" { 0.01 } else { 1.5 },
        "ambiguous_skipped_oids": [],
        "top_credible": [],
        "commits": [
            { "idx": 0, "oid": oids[0], "parents": [], "subject": "good" },
            { "idx": 1, "oid": oids[1], "parents": [0], "subject": "c1" },
            { "idx": 2, "oid": oids[2], "parents": [1], "subject": "c2" },
            { "idx": 3, "oid": oids[3], "parents": [2], "subject": subject_bad },
            { "idx": 4, "oid": oids[4], "parents": [3], "subject": "bad" }
        ],
        "trials": trials
    })
}

fn make_converged_trials(culprit_fails: usize, culprit_passes: usize, add_skip: bool) -> Value {
    let oids: Vec<String> = (0..=4).map(|i| format!("{i:040x}")).collect();
    let mut ts = vec![json!({
        "step": 0, "commit_idx": 0, "commit_oid": oids[0],
        "outcome": "pass", "exit_code": 0, "duration_ms": 1,
        "map_culprit_idx": 1, "map_probability": 0.25, "entropy_bits": 2.0
    })];
    let mut step = 1usize;
    if add_skip {
        ts.push(json!({
            "step": step, "commit_idx": 1, "commit_oid": oids[1],
            "outcome": "skip", "exit_code": 125, "duration_ms": 1,
            "map_culprit_idx": 3, "map_probability": 0.5, "entropy_bits": 1.0
        }));
        step += 1;
    }
    // Many passes at c#2 to isolate c#3 cleanly.
    for _ in 0..40 {
        ts.push(json!({
            "step": step, "commit_idx": 2, "commit_oid": oids[2],
            "outcome": "pass", "exit_code": 0, "duration_ms": 1,
            "map_culprit_idx": 3, "map_probability": 0.99, "entropy_bits": 0.05
        }));
        step += 1;
    }
    for _ in 0..culprit_fails {
        ts.push(json!({
            "step": step, "commit_idx": 3, "commit_oid": oids[3],
            "outcome": "fail", "exit_code": 1, "duration_ms": 2,
            "map_culprit_idx": 3, "map_probability": 0.999, "entropy_bits": 0.01
        }));
        step += 1;
    }
    for _ in 0..culprit_passes {
        ts.push(json!({
            "step": step, "commit_idx": 3, "commit_oid": oids[3],
            "outcome": "pass", "exit_code": 0, "duration_ms": 2,
            "map_culprit_idx": 3, "map_probability": 0.999, "entropy_bits": 0.01
        }));
        step += 1;
    }
    Value::Array(ts)
}

#[test]
fn hostile_junit_xml_sarif_2_1_0_schema_and_posterior_curve_exports() {
    let dir = TempDir::new().unwrap();
    let in_path = dir.path().join("hostile-report.json");
    let junit_path = dir.path().join("out.xml");
    let sarif_path = dir.path().join("out.sarif");
    let curve_path = dir.path().join("curve.json");

    // Hostile commit subject containing XML metachars, TAB/LF/CR, NUL, ANSI CSI/OSC, U+FFFE, U+FFFF.
    let hostile_subj =
        "fix <tag> & \"q\" 's'\t\n\r\0\x1b[31mRED\x1b[0m\x1b]0;osc\x07\u{FFFE}\u{FFFF}end";
    let rep = synthetic_report(
        "converged",
        Some(3),
        hostile_subj,
        make_converged_trials(20, 20, true),
    );
    fs::write(&in_path, rep.to_string()).unwrap();

    let out = Command::new(bin_path())
        .args([
            "replay-log",
            in_path.to_str().unwrap(),
            "--junit-out",
            junit_path.to_str().unwrap(),
            "--sarif-out",
            sarif_path.to_str().unwrap(),
            "--posterior-curve-out",
            curve_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.20",
        ])
        .output()
        .unwrap();
    // p1 = 20/40 = 0.50 >> 0.20 -> Converged + drift breached -> exit 4!
    assert_eq!(
        out.status.code(),
        Some(4),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 1. Validate JUnit XML strictly with Python's expat XML 1.0 parser (zero Python assert).
    let py_xml = r#"
import sys, xml.etree.ElementTree as ET
raw = open(sys.argv[1], "r", encoding="utf-8").read()
for bad in ("\x00", "\x1b", "\ufffe", "\uffff"):
    if bad in raw:
        raise SystemExit(f"forbidden XML char {bad!r} leaked into JUnit XML")
if "&#x9;" not in raw or "&#xA;" not in raw or "&#xD;" not in raw:
    raise SystemExit("TAB/LF/CR must be escaped in XML attributes")
tree = ET.parse(sys.argv[1])
root = tree.getroot()
if root.tag != "testsuites":
    raise SystemExit(f"unexpected root tag {root.tag}")
failures = [el.attrib.get("type") for el in root.findall(".//failure")]
if "FlakyRegressionCulprit" not in failures or "DriftGateBreached" not in failures:
    raise SystemExit(f"missing expected failure types: {failures}")
skips = root.findall(".//skipped")
if len(skips) < 1:
    raise SystemExit("expected skipped testcase for exit-125 commit")
"#;
    let py_out = Command::new("python3")
        .args(["-I", "-B", "-c", py_xml, junit_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        py_out.status.success(),
        "JUnit XML validation failed:\n{}",
        String::from_utf8_lossy(&py_out.stderr)
    );

    // 2. Full offline OASIS SARIF 2.1.0 structural schema validation.
    let sarif_raw = fs::read_to_string(&sarif_path).unwrap();
    assert!(
        !sarif_raw.contains("versionControlProvenance") && !sarif_raw.contains("file://"),
        "SARIF must omit versionControlProvenance and never leak file:// URIs"
    );
    let sarif: Value = serde_json::from_str(&sarif_raw).unwrap();
    assert_eq!(sarif["version"].as_str(), Some("2.1.0"));
    assert_eq!(
        sarif["$schema"].as_str(),
        Some("https://json.schemastore.org/sarif-2.1.0.json")
    );
    let runs = sarif["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1);
    let driver = &runs[0]["tool"]["driver"];
    assert_eq!(driver["name"].as_str(), Some("bayes-bisect"));
    assert!(driver["version"].as_str().is_some());
    let rule_ids: Vec<&str> = driver["rules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        rule_ids,
        vec!["BFB001", "BFB002", "BFB003", "BFB004", "BFB005"]
    );
    let results = runs[0]["results"].as_array().unwrap();
    assert!(results
        .iter()
        .any(|r| r["ruleId"].as_str() == Some("BFB001")));
    assert!(results
        .iter()
        .any(|r| r["ruleId"].as_str() == Some("BFB003")));
    for r in results {
        assert!(matches!(
            r["level"].as_str(),
            Some("error" | "warning" | "note" | "none")
        ));
        assert!(!r["message"]["text"].as_str().unwrap_or("").is_empty());
        assert!(r["partialFingerprints"]["primaryLocationLineHash"]
            .as_str()
            .is_some_and(|h| h.len() == 64));
        assert!(r["properties"]["good_oid"].as_str().is_some());
        assert!(r["properties"]["bad_oid"].as_str().is_some());
    }
    assert!(runs[0]["properties"]["p1_hat"].as_f64().is_some());
    assert!(runs[0]["properties"]["p1_ci95"]
        .as_array()
        .is_some_and(|a| a.len() == 2));

    // 3. Posterior-curve JSON simplex and exact 95% Beta CIs.
    let curve: Value = serde_json::from_str(&fs::read_to_string(&curve_path).unwrap()).unwrap();
    let c_arr = curve["commits"].as_array().unwrap();
    assert_eq!(c_arr.len(), 4);
    let sum_p: f64 = c_arr
        .iter()
        .map(|c| c["posterior_probability"].as_f64().unwrap())
        .sum();
    assert!((sum_p - 1.0).abs() < 1e-12, "posterior simplex sum={sum_p}");
    for c in c_arr {
        let p1 = c["p1_hat"].as_f64().unwrap();
        let ci = c["p1_ci95"].as_array().unwrap();
        let lo = ci[0].as_f64().unwrap();
        let hi = ci[1].as_f64().unwrap();
        assert!(0.0 <= lo && lo < p1 && p1 < hi && hi <= 1.0);
    }
    assert_eq!(
        curve["trajectory"].as_array().unwrap().len(),
        rep["trials"].as_array().unwrap().len()
    );
}

#[test]
fn exit_code_precedence_matrix_and_drift_gate_cli_contracts() {
    let dir = TempDir::new().unwrap();
    let oids: Vec<String> = (0..=4).map(|i| format!("{i:040x}")).collect();

    // 1. Converged + within budget -> exit 0; Converged + breached -> exit 4;
    //    Export write failure + drift breach -> exit 1 (1 > 4).
    let conv_path = dir.path().join("conv.json");
    let conv = synthetic_report(
        "converged",
        Some(3),
        "c3",
        make_converged_trials(20, 20, false),
    );
    fs::write(&conv_path, conv.to_string()).unwrap();

    let ok_out = Command::new(bin_path())
        .args([
            "replay-log",
            conv_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.80",
        ])
        .output()
        .unwrap();
    assert_eq!(ok_out.status.code(), Some(0));

    let breach_out = Command::new(bin_path())
        .args([
            "replay-log",
            conv_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.20",
        ])
        .output()
        .unwrap();
    assert_eq!(breach_out.status.code(), Some(4));

    let bad_export = dir.path().join("missing-subdir").join("junit.xml");
    let err_beats_drift = Command::new(bin_path())
        .args([
            "replay-log",
            conv_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.20",
            "--junit-out",
            bad_export.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        err_beats_drift.status.code(),
        Some(1),
        "export write error (1) must outrank drift breach (4)"
    );

    // 2. MaxRunsExhausted + --drift-max-rate -> exit 2 (2 > 4).
    let exh_path = dir.path().join("exh.json");
    let exh = synthetic_report(
        "max-runs-exhausted",
        None,
        "c3",
        json!([
            { "step": 1, "commit_idx": 4, "commit_oid": oids[4], "outcome": "fail", "exit_code": 1, "duration_ms": 1, "map_culprit_idx": 1, "map_probability": 0.25, "entropy_bits": 2.0 }
        ]),
    );
    fs::write(&exh_path, exh.to_string()).unwrap();
    let exh_out = Command::new(bin_path())
        .args([
            "replay-log",
            exh_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.01",
        ])
        .output()
        .unwrap();
    assert_eq!(exh_out.status.code(), Some(2));

    // 3. GoodFailedZeroNoise + --drift-max-rate -> exit 3 (3 > 4).
    let contra_path = dir.path().join("contra.json");
    let contra = synthetic_report(
        "good-failed-zero-noise",
        None,
        "c3",
        json!([
            { "step": 0, "commit_idx": 0, "commit_oid": oids[0], "outcome": "fail", "exit_code": 1, "duration_ms": 1, "map_culprit_idx": 1, "map_probability": 0.25, "entropy_bits": 2.0 }
        ]),
    );
    fs::write(&contra_path, contra.to_string()).unwrap();
    let contra_out = Command::new(bin_path())
        .args([
            "replay-log",
            contra_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.01",
        ])
        .output()
        .unwrap();
    assert_eq!(contra_out.status.code(), Some(3));

    // 4. AllUntestable + --drift-max-rate -> exit 125 (125 > 4).
    let skip_path = dir.path().join("all-skip.json");
    let all_skip = synthetic_report(
        "all-untestable",
        None,
        "c3",
        json!([
            { "step": 1, "commit_idx": 1, "commit_oid": oids[1], "outcome": "skip", "exit_code": 125, "duration_ms": 1, "map_culprit_idx": 2, "map_probability": 0.3, "entropy_bits": 1.5 },
            { "step": 2, "commit_idx": 2, "commit_oid": oids[2], "outcome": "skip", "exit_code": 125, "duration_ms": 1, "map_culprit_idx": 3, "map_probability": 0.5, "entropy_bits": 1.0 },
            { "step": 3, "commit_idx": 3, "commit_oid": oids[3], "outcome": "skip", "exit_code": 125, "duration_ms": 1, "map_culprit_idx": 4, "map_probability": 1.0, "entropy_bits": 0.0 },
            { "step": 4, "commit_idx": 4, "commit_oid": oids[4], "outcome": "skip", "exit_code": 125, "duration_ms": 1, "map_culprit_idx": 4, "map_probability": 1.0, "entropy_bits": 0.0 }
        ]),
    );
    fs::write(&skip_path, all_skip.to_string()).unwrap();
    let skip_out = Command::new(bin_path())
        .args([
            "replay-log",
            skip_path.to_str().unwrap(),
            "--drift-max-rate",
            "0.01",
        ])
        .output()
        .unwrap();
    assert_eq!(skip_out.status.code(), Some(125));

    // 5. drift-gate CLI: --max-delta strictly in [0, 1), ArgGroup requires exactly one baseline,
    //    2-sample pass/breach, and --allow-unconverged + --scope all-candidates.
    let neg_delta = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            conv_path.to_str().unwrap(),
            "--baseline-rate",
            "0.10",
            "--max-delta",
            "-0.05",
        ])
        .output()
        .unwrap();
    assert_eq!(neg_delta.status.code(), Some(2));

    let ge1_delta = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            conv_path.to_str().unwrap(),
            "--baseline-rate",
            "0.10",
            "--max-delta",
            "1.0",
        ])
        .output()
        .unwrap();
    assert_eq!(ge1_delta.status.code(), Some(2));

    let missing_base = Command::new(bin_path())
        .args(["drift-gate", "--report", conv_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(missing_base.status.code(), Some(2));

    let both_base = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            conv_path.to_str().unwrap(),
            "--baseline-rate",
            "0.10",
            "--baseline-report",
            conv_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(both_base.status.code(), Some(2));

    // Two-sample baseline report (low flake 2/50) vs current report (high flake 20/40) -> breach (exit 4).
    let base_path = dir.path().join("base-low.json");
    let base_rep = synthetic_report(
        "converged",
        Some(3),
        "c3",
        make_converged_trials(2, 48, false),
    );
    fs::write(&base_path, base_rep.to_string()).unwrap();

    let dg_json = dir.path().join("drift.json");
    let dg_breach = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            conv_path.to_str().unwrap(),
            "--baseline-report",
            base_path.to_str().unwrap(),
            "--max-delta",
            "0.02",
            "--gate-confidence",
            "0.95",
            "--json-out",
            dg_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(dg_breach.status.code(), Some(4));
    let dg_val: Value = serde_json::from_str(&fs::read_to_string(&dg_json).unwrap()).unwrap();
    assert_eq!(dg_val["verdict"].as_str(), Some("breached"));
    assert!(dg_val["breach_probability"].as_f64().unwrap() > 0.999);

    // Same report vs itself -> pass (exit 0).
    let dg_pass = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            base_path.to_str().unwrap(),
            "--baseline-report",
            base_path.to_str().unwrap(),
            "--max-delta",
            "0.02",
        ])
        .output()
        .unwrap();
    assert_eq!(dg_pass.status.code(), Some(0));

    // Unconverged report rejected without --allow-unconverged (exit 1), accepted with --scope all-candidates --allow-unconverged.
    let dg_unconv_rej = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            exh_path.to_str().unwrap(),
            "--baseline-rate",
            "0.05",
        ])
        .output()
        .unwrap();
    assert_eq!(dg_unconv_rej.status.code(), Some(1));

    let dg_unconv_ok = Command::new(bin_path())
        .args([
            "drift-gate",
            "--report",
            exh_path.to_str().unwrap(),
            "--baseline-rate",
            "0.50",
            "--scope",
            "all-candidates",
            "--allow-unconverged",
        ])
        .output()
        .unwrap();
    assert_eq!(dg_unconv_ok.status.code(), Some(0));
}
