use std::fs;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::cli::calibrate::{clopper_pearson_95, run_calibration_suite};
use bayes_flake_bisect::cli::journal::parse_and_verify_bytes;
use bayes_flake_bisect::git::dag::validate_rev_arg;
use bayes_flake_bisect::math::beta_cdf::{beta_cdf, beta_quantile};
use bayes_flake_bisect::math::dag_model::CommitDag;
use bayes_flake_bisect::math::lgamma::ln_beta;
use bayes_flake_bisect::math::multi_fault::{FaultModel, MultiFaultConfig, MultiFaultEngine};
use bayes_flake_bisect::math::posterior::PosteriorEngine;
use bayes_flake_bisect::math::prior::{PosteriorError, PriorConfig, MAX_PRIOR_PARAM};
use bayes_flake_bisect::math::scheduler::{plan_batch, SchedulerKind, MAX_LOOKAHEAD_WORK};
use proptest::prelude::*;
use tempfile::TempDir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bayes-bisect")
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .output()
        .expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

#[test]
fn fixed_budget_prior_predictive_calibration_clopper_pearson_edges_and_nan_safe_gates() {
    // 1. Clopper-Pearson exact edge handling (never calls beta_quantile on alpha=0 or beta=0).
    assert_eq!(clopper_pearson_95(0, 0), (0.0, 1.0));
    let (lo0, hi0) = clopper_pearson_95(0, 100);
    assert_eq!(lo0, 0.0);
    assert!(hi0 > 0.0 && hi0 < 0.05 && hi0.is_finite());
    let (lon, hin) = clopper_pearson_95(100, 100);
    assert_eq!(hin, 1.0);
    assert!(lon > 0.95 && lon < 1.0 && lon.is_finite());
    let (lom, him) = clopper_pearson_95(50, 100);
    assert!(lom > 0.39 && lom < 0.5 && him > 0.5 && him < 0.61);

    // 2. Run calibration suite (sized cleanly for debug suite budget).
    let report = run_calibration_suite(
        40,
        60,
        20261221,
        PriorConfig::default(),
        &["all".to_owned()],
        4,
        SchedulerKind::Adaptive,
    );

    assert!(report.prior_predictive_fixed_budget_ece.is_finite());
    assert!(
        report.prior_predictive_fixed_budget_ece <= 0.08,
        "prior-predictive fixed-budget ECE unexpectedly high: {}",
        report.prior_predictive_fixed_budget_ece
    );
    assert!(
        report.prior_predictive_false_id_rate <= 0.05,
        "prior-predictive false-ID rate too high: {}",
        report.prior_predictive_false_id_rate
    );

    // Fixed-budget snapshots populate multiple non-degenerate decile bins (not collapsed into [0.9, 1.0]).
    let pp = report
        .scenarios
        .iter()
        .find(|s| s.is_prior_predictive)
        .expect("prior-predictive scenario present");
    let non_empty_bins = pp.fixed_budget_bins.iter().filter(|b| b.count > 0).count();
    assert!(
        non_empty_bins >= 5,
        "expected non-degenerate fixed-budget calibration across >= 5 decile bins, got {non_empty_bins}"
    );
    assert_eq!(pp.budget_snapshots.len(), 4);

    // Rare-flake stress row (p = 0.02) is reported separately from prior-predictive ECE.
    let rare = report
        .scenarios
        .iter()
        .find(|s| s.fixed_rate == Some(0.02))
        .expect("rare-flake p=0.02 row present");
    assert!(!rare.is_prior_predictive);
    assert!(rare.mean_runs > 10.0 && rare.final_brier_score.is_finite());

    // Multi-fault confusion matrix includes the 3 core scenarios + harder escalation stress row.
    assert_eq!(report.confusion_matrix.len(), 4);
    assert!(
        report.core_model_selection_accuracy >= 0.85,
        "core 3-scenario multi-fault accuracy {:.3} < 0.85: {:?}",
        report.core_model_selection_accuracy,
        report.confusion_matrix
    );
    assert!(report
        .confusion_matrix
        .iter()
        .any(|r| !r.included_in_core_accuracy && r.scenario_name.contains("0.08->0.45")));

    // 3. CLI fail-closed NaN-safe and zero-scenario --assert-* checks.
    for bad_args in [
        &[
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "prior-predictive",
            "--assert-max-ece",
            "NaN",
        ][..],
        &[
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "prior-predictive",
            "--assert-max-false-id",
            "NaN",
        ][..],
        &[
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "prior-predictive",
            "--assert-min-model-accuracy",
            "NaN",
        ][..],
        &[
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "prior-predictive",
            "--assert-min-model-accuracy",
            "0.85",
        ][..],
        &[
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "prior-predictive",
            "--assert-max-ece",
            "0.0",
        ][..],
    ] {
        let out = Command::new(bin_path()).args(bad_args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected fail-closed exit 1 for {bad_args:?}"
        );
    }

    // Unknown --scenarios values must fail closed with clap usage exit 2 (never silently ignored).
    let bad_scenario = Command::new(bin_path())
        .args([
            "calibrate",
            "--commits",
            "20",
            "--trials",
            "10",
            "--scenarios",
            "multifault",
            "--assert-min-model-accuracy",
            "0.99",
        ])
        .output()
        .unwrap();
    assert_eq!(
        bad_scenario.status.code(),
        Some(2),
        "unknown --scenarios name must fail closed with exit 2"
    );

    // Direct API check: zero multi-fault rows produces NaN core accuracy, and converged + capped == trials.
    let pp_only = run_calibration_suite(
        20,
        10,
        20261221,
        PriorConfig::default(),
        &["prior-predictive".to_owned()],
        4,
        SchedulerKind::Adaptive,
    );
    assert!(pp_only.core_model_selection_accuracy.is_nan());
    assert_eq!(pp_only.scenarios.len(), 1);
    assert_eq!(
        pp_only.scenarios[0].converged_trials + pp_only.scenarios[0].capped_trials,
        pp_only.scenarios[0].trials
    );
    assert!(pp_only.scenarios[0].converged_false_id_count <= pp_only.scenarios[0].false_id_count);
}

#[test]
fn calibrate_json_is_bit_identical_across_rayon_thread_counts() {
    let run_with_threads = |threads: &str| -> String {
        let out = Command::new(bin_path())
            .env("RAYON_NUM_THREADS", threads)
            .args([
                "calibrate",
                "--commits",
                "30",
                "--trials",
                "24",
                "--seed",
                "20261221",
                "--json",
            ])
            .output()
            .expect("run calibrate");
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("utf8 json")
    };

    let t1 = run_with_threads("1");
    let t4 = run_with_threads("4");
    assert_eq!(
        t1, t4,
        "sequential reduction must make calibrate --json bit-identical for RAYON_NUM_THREADS=1 vs 4"
    );
}

#[test]
fn adversarial_dags_high_count_stability_boundary_priors_hostile_journals_and_rev_injection() {
    // 1. Minimal DAGs (M = 1 and M = 2).
    for m in [1usize, 2] {
        let mut p_eng = PosteriorEngine::linear(m, PriorConfig::default()).unwrap();
        p_eng.record_observation(m, true).unwrap();
        assert!((p_eng.posterior_distribution().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let mut mf = MultiFaultEngine::linear(
            m,
            MultiFaultConfig::new(FaultModel::Auto, PriorConfig::default()),
        )
        .unwrap();
        mf.record_observation(m, true).unwrap();
        assert!(mf.posterior_distribution().iter().all(|x| x.is_finite()));
    }

    // 2. 60-node criss-cross multi-merge DAG with untestable merge and fork commits.
    let mut oids = Vec::with_capacity(60);
    let mut parents = Vec::with_capacity(60);
    for i in 0..60usize {
        oids.push(format!("{i:040x}"));
        let p = if i == 0 {
            vec![]
        } else if i == 1 || i == 2 {
            vec![0]
        } else if i % 6 == 0 {
            // Criss-cross merge joining two previous lanes
            vec![i - 1, i - 2]
        } else if i % 6 == 3 {
            // Fork from previous merge
            vec![i - 3]
        } else {
            vec![i - 1]
        };
        parents.push(p);
    }
    let cc_dag = CommitDag::from_parents(oids, parents).unwrap();
    assert!(!cc_dag.is_linear());
    let mut cc_eng = PosteriorEngine::new(cc_dag.clone(), PriorConfig::default()).unwrap();
    cc_eng.mark_untestable(6).unwrap(); // merge commit untestable
    cc_eng.mark_untestable(9).unwrap(); // fork commit untestable
    cc_eng.record_observation(59, true).unwrap();
    cc_eng.record_observation(24, false).unwrap();
    cc_eng.record_observation(42, true).unwrap();
    let dist = cc_eng.posterior_distribution();
    assert!(dist.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!((dist.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let plan = plan_batch(&cc_eng, SchedulerKind::Adaptive, 4, 50, 0.15, 77, 1);
    assert!(!plan.recommendations.is_empty());
    assert!(plan
        .recommendations
        .iter()
        .all(|r| r.commit_idx != 6 && r.commit_idx != 9));

    // 3. AllCandidatesUntestable exact exit 125 on real git repo.
    let repo_tmp = TempDir::new().unwrap();
    let r = repo_tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);
    let mut repo_oids = Vec::new();
    for i in 0..=3 {
        fs::write(r.join("f.txt"), format!("{i}\n")).unwrap();
        git(r, &["add", "f.txt"]);
        git(r, &["commit", "-q", "-m", &format!("c{i}")]);
        repo_oids.push(git(r, &["rev-parse", "HEAD"]));
    }
    let all_skip_out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &repo_oids[0],
            "--bad",
            &repo_oids[3],
            "--max-runs",
            "20",
            "--quiet",
            "--",
            "sh",
            "-c",
            "if [ \"$(cat f.txt)\" = \"0\" ]; then exit 0; else exit 125; fi",
        ])
        .output()
        .unwrap();
    assert_eq!(all_skip_out.status.code(), Some(125));

    // 4. 50,000-observation high-count stability on PosteriorEngine AND MultiFaultEngine
    //    (M = 20, 8 distinct tested commits -> K <= 9 -> fast even in debug mode!).
    let mut big_p = PosteriorEngine::linear(20, PriorConfig::default()).unwrap();
    let mut big_mf = MultiFaultEngine::linear(
        20,
        MultiFaultConfig::new(FaultModel::Auto, PriorConfig::default()),
    )
    .unwrap();
    let probe_set = [3usize, 6, 9, 12, 14, 16, 18, 20];
    big_p.record_observation(0, false).unwrap();
    big_mf.record_observation(0, false).unwrap();
    for step in 0..50_000usize {
        let idx = probe_set[step % probe_set.len()];
        let failed = idx >= 12 && (step % 10 == 0);
        big_p.record_observation(idx, failed).unwrap();
        big_mf.record_observation(idx, failed).unwrap();
    }
    assert!(big_mf.block_count() <= 9);
    let dp = big_p.posterior_distribution();
    let dm = big_mf.posterior_distribution();
    assert!(dp.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!(dm.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!((dp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((dm.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 5. Boundary priors: 1e-3 and 1e6 accepted; 0.0, -0.1, NaN, Inf, 1e6 + 1.0 rejected.
    for &(a, b) in &[(1e-3, 1e-3), (MAX_PRIOR_PARAM, MAX_PRIOR_PARAM)] {
        let ok = PriorConfig {
            culprit_alpha: a,
            culprit_beta: b,
            background_noise: Some((a, b)),
            confidence_stop: 0.995,
        };
        assert!(ok.validate().is_ok());
    }
    for bad_val in [0.0, -0.1, f64::NAN, f64::INFINITY, MAX_PRIOR_PARAM + 1.0] {
        let bad = PriorConfig {
            culprit_alpha: bad_val,
            ..PriorConfig::default()
        };
        assert!(matches!(
            bad.validate(),
            Err(PosteriorError::InvalidPrior(_))
        ));
    }

    // 6. Hostile journals fail closed.
    let hostile_cases: &[&[u8]] = &[
        b"{\"v\":99,\"seq\":1,\"prev\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"hash\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"body\":{}}\n",
        b"{\"v\":1,\"seq\":2,\"prev\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"hash\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"body\":{}}\n",
        &[0x7b, 0xff, 0xfe, 0x80], // mid-UTF-8 EOF with no valid header
        b"{\"v\":1,\"seq\":1,\"prev\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"hash\":\"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\",\"body\":{\"kind\":\"header\"}}\n",
    ];
    for raw in hostile_cases {
        assert!(parse_and_verify_bytes(raw, false).is_err());
        assert!(parse_and_verify_bytes(raw, true).is_err());
    }

    // 7. Revision option/control-character injection rejected.
    for bad_rev in ["--exec=evil", "-n1", "bad\nrev", "bad\0rev", "bad rev", ""] {
        assert!(
            validate_rev_arg(bad_rev).is_err(),
            "revision {bad_rev:?} must be rejected"
        );
    }

    // 8. Explicit extreme subnormal-adjacent quantile check Q(0.5; 0.001, 1.0).
    let q = beta_quantile(0.5, 0.001, 1.0).unwrap();
    let exact = 0.5_f64.powf(1000.0);
    assert!((q - exact).abs() / exact < 1e-11);
}

fn seq_ll_ref(a: f64, b: f64, f: u64, s: u64) -> f64 {
    if f == 0 && s == 0 {
        0.0
    } else {
        ln_beta(a + f as f64, b + s as f64) - ln_beta(a, b)
    }
}

fn logsumexp_ref(vals: &[f64]) -> f64 {
    let m = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let s: f64 = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - m).exp())
        .sum();
    m + s.ln()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn proptest_multifault_block_compression_matches_brute_force(
        m in 4usize..=14,
        raw_obs in prop::collection::vec((1usize..=14, any::<bool>()), 2..=24),
        use_noise in any::<bool>(),
    ) {
        let prior = PriorConfig {
            culprit_alpha: 1.0,
            culprit_beta: 3.0,
            background_noise: if use_noise { Some((0.5, 50.0)) } else { None },
            confidence_stop: 0.995,
        };
        let obs: Vec<(usize, bool)> = raw_obs
            .into_iter()
            .map(|(j, f)| (((j - 1) % m) + 1, f))
            .collect();
        let mut eng = MultiFaultEngine::linear(m, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
        let mut fails = vec![0u64; m + 1];
        let mut passes = vec![0u64; m + 1];
        eng.record_observation(0, false).unwrap();
        passes[0] += 1;
        for &(j, f) in &obs {
            eng.record_observation(j, f).unwrap();
            if f { fails[j] += 1; } else { passes[j] += 1; }
        }

        let range_c = |lo: usize, hi: usize| -> (u64, u64) {
            let mut f = 0; let mut s = 0;
            for i in lo..hi { f += fails[i]; s += passes[i]; }
            (f, s)
        };
        let ell0 = |f0: u64, s0: u64| -> Option<f64> {
            match prior.background_noise {
                None if f0 > 0 => None,
                None => Some(0.0),
                Some((a0, b0)) => Some(seq_ll_ref(a0, b0, f0, s0)),
            }
        };
        let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);

        let mut lw2 = Vec::new();
        for c1 in 1..m {
            let (f0, s0) = range_c(0, c1);
            let Some(l0) = ell0(f0, s0) else { continue };
            for c2 in (c1 + 1)..=m {
                let (f1, s1) = range_c(c1, c2);
                let (f2, s2) = range_c(c2, m + 1);
                let id = (f1 + s1) >= 1 && (f2 + s2) >= 1 && (if use_noise { (f0 + s0) >= 1 } else { f1 >= 1 });
                if id {
                    lw2.push(l0 + seq_ll_ref(a1, b1, f1, s1) + seq_ll_ref(a1, b1, f2, s2));
                }
            }
        }
        let ref_l2 = logsumexp_ref(&lw2) - ((m * (m - 1) / 2) as f64).ln();
        let got_l2 = eng.log_evidence(FaultModel::TwoFault);
        if ref_l2.is_finite() {
            prop_assert!((got_l2 - ref_l2).abs() < 1e-12);
        } else {
            prop_assert!(!got_l2.is_finite());
        }

        let mut lw3 = Vec::new();
        for c1 in 1..(m - 1) {
            let (f0, s0) = range_c(0, c1);
            for c2 in (c1 + 1)..m {
                let (f1, s1) = range_c(c1, c2);
                if f1 < 1 { continue; }
                for c3 in (c2 + 1)..=m {
                    let (fg, sg) = range_c(c2, c3);
                    if sg < 1 { continue; }
                    let Some(l0) = ell0(f0 + fg, s0 + sg) else { continue };
                    let (f2, s2) = range_c(c3, m + 1);
                    if f2 < 1 { continue; }
                    lw3.push(l0 + seq_ll_ref(a1, b1, f1, s1) + seq_ll_ref(a1, b1, f2, s2));
                }
            }
        }
        let ref_l3 = logsumexp_ref(&lw3) - ((m * (m - 1) * (m - 2) / 6) as f64).ln();
        let got_l3 = eng.log_evidence(FaultModel::FixAndRegress);
        if ref_l3.is_finite() {
            prop_assert!((got_l3 - ref_l3).abs() < 1e-12);
        } else {
            prop_assert!(!got_l3.is_finite());
        }
    }

    #[test]
    fn proptest_beta_cdf_symmetry_monotonicity_and_quantile_roundtrip(
        a in 0.05_f64..=50.0,
        b in 0.05_f64..=50.0,
        x1 in 0.01_f64..=0.49,
        x2 in 0.51_f64..=0.99,
        p in 0.001_f64..=0.999,
    ) {
        let c1 = beta_cdf(x1, a, b).unwrap();
        let c2 = beta_cdf(x2, a, b).unwrap();
        prop_assert!(c1 <= c2 + 1e-14);

        // Reflection symmetry: I_x(a, b) + I_{1 - x}(b, a) == 1.
        let refl = beta_cdf(1.0 - x1, b, a).unwrap();
        prop_assert!(((c1 + refl) - 1.0).abs() < 1e-11);

        // Quantile round-trip: I_{Q(p; a, b)}(a, b) == p.
        let q = beta_quantile(p, a, b).unwrap();
        prop_assert!((0.0..=1.0).contains(&q));
        let rt = beta_cdf(q, a, b).unwrap();
        prop_assert!((rt - p).abs() < 1e-10);
    }

    #[test]
    fn proptest_adaptive_batch_plan_returns_valid_testable_commits(
        m in 4usize..=25,
        raw_obs in prop::collection::vec((1usize..=25, any::<bool>()), 1..=20),
        skip_raw in prop::collection::vec(1usize..=25, 0..=4),
        slots in 1usize..=6,
    ) {
        let mut eng = PosteriorEngine::linear(m, PriorConfig::default()).unwrap();
        for (j, f) in raw_obs {
            let idx = ((j - 1) % m) + 1;
            let _ = eng.record_observation(idx, f);
        }
        for s in skip_raw {
            let idx = ((s - 1) % m) + 1;
            if eng.mark_untestable(idx).is_err() {
                break;
            }
        }
        let plan = plan_batch(&eng, SchedulerKind::Adaptive, slots, 100, 0.15, 20261230, 1);
        prop_assert!(plan.work_ops <= MAX_LOOKAHEAD_WORK);
        if !eng.is_converged() {
            prop_assert!(!plan.recommendations.is_empty());
            prop_assert!(plan.recommendations.len() <= slots);
            for rec in &plan.recommendations {
                prop_assert!(rec.commit_idx >= 1 && rec.commit_idx <= m);
                prop_assert!(!eng.is_untestable(rec.commit_idx));
                prop_assert!(rec.expected_info_gain_bits >= -1e-12);
            }
        }
    }
}
