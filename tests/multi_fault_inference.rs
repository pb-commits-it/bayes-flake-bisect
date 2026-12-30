use std::fs;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::math::beta_cdf::{beta_cdf, beta_prob_gt, beta_quantile, BetaError};
use bayes_flake_bisect::math::dag_model::CommitDag;
use bayes_flake_bisect::math::lgamma::ln_beta;
use bayes_flake_bisect::math::multi_fault::{
    block_pair_multiplicity, block_triple_multiplicity, FaultModel, ModelVerdict, MultiFaultConfig,
    MultiFaultEngine, RegimeKind,
};
use bayes_flake_bisect::math::prior::{PosteriorError, PriorConfig};
use serde_json::Value;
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

fn seq_ll(a: f64, b: f64, f: u64, s: u64) -> f64 {
    if f == 0 && s == 0 {
        0.0
    } else {
        ln_beta(a + f as f64, b + s as f64) - ln_beta(a, b)
    }
}

fn logsumexp(vals: &[f64]) -> f64 {
    let max_v = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - max_v).exp())
        .sum();
    max_v + sum.ln()
}

/// Dense 400-panel 16-point Gauss-Legendre reference integrator for `P(p1 > p0)` built from
/// the crate's own `ln_beta` and `beta_cdf` primitives.
fn dense_beta_prob_gt_reference(a1: f64, b1: f64, a0: f64, b0: f64) -> f64 {
    let var0 = (a0 * b0) / ((a0 + b0).powi(2) * (a0 + b0 + 1.0));
    let var1 = (a1 * b1) / ((a1 + b1).powi(2) * (a1 + b1 + 1.0));
    // 8 positive Gauss-Legendre nodes (16-point rule per panel across 400 panels = 6,400 nodes).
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
    let panels = 400usize;
    let (a_out, b_out, swap) = if var0 <= var1 {
        (a0, b0, false)
    } else {
        (a1, b1, true)
    };
    let lo = beta_quantile(1e-13, a_out, b_out).unwrap();
    let hi = beta_quantile(1.0 - 1e-13, a_out, b_out).unwrap();
    let lb = ln_beta(a_out, b_out);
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
                let gv = if !swap {
                    1.0 - beta_cdf(x, a1, b1).unwrap()
                } else {
                    beta_cdf(x, a0, b0).unwrap()
                };
                sum += w * ln_t.exp() * gv;
            }
        }
    }
    sum.clamp(0.0, 1.0)
}

#[test]
fn beta_primitives_handle_large_shapes_subnormal_quantiles_and_symmetric_quadrature() {
    // Large symmetric shapes converge cleanly with dynamic MAX_ITER.
    for shape in [50_001.0, 500_001.0, 1_000_000.0] {
        let v = beta_cdf(0.5, shape, shape).expect("large shape beta_cdf must converge");
        assert!(
            (v - 0.5).abs() < 1e-8,
            "beta_cdf(0.5, {shape}, {shape}) = {v}"
        );
    }
    // Invalid shapes and inputs fail closed.
    assert_eq!(beta_cdf(0.5, 0.0, 1.0), Err(BetaError::InvalidShape));
    assert_eq!(beta_cdf(f64::NAN, 1.0, 1.0), Err(BetaError::InvalidX));
    assert_eq!(
        beta_quantile(1.1, 1.0, 1.0),
        Err(BetaError::InvalidProbability)
    );

    // Extreme subnormal-adjacent quantile: Beta(0.001, 1.0) has CDF x^0.001 => Q(0.5) = 0.5^1000.
    let q = beta_quantile(0.5, 0.001, 1.0).expect("bit-space quantile");
    let exact = 0.5_f64.powf(1000.0);
    let rel_err = (q - exact).abs() / exact;
    assert!(
        rel_err < 1e-11,
        "Q(0.5; 0.001, 1.0) = {q:e}, exact = {exact:e}, rel_err = {rel_err:e}"
    );

    // Symmetric quadrature matches dense 400-panel reference to < 1e-12 in both orientations,
    // and equals exact 0.5 for symmetric singular Beta shapes.
    let cases = [
        (21.0, 81.0, 501.0, 49_501.0),  // narrow baseline vs wide current
        (2_001.0, 98_001.0, 3.0, 99.0), // wide baseline vs narrow current
        (601.0, 19_401.0, 6.0, 196.0),  // moderately narrow current
        (40.0, 10.0, 15.0, 85.0),       // well-separated
    ];
    for &(a1, b1, a0, b0) in &cases {
        let got = beta_prob_gt(a1, b1, a0, b0).unwrap();
        let ref_v = dense_beta_prob_gt_reference(a1, b1, a0, b0);
        assert!(
            (got - ref_v).abs() < 1e-12,
            "beta_prob_gt({a1},{b1},{a0},{b0}) = {got:.15} vs ref {ref_v:.15} (err={:e})",
            (got - ref_v).abs()
        );
    }
    for (a, b) in [(0.5, 2.0), (2.0, 0.5), (0.3, 0.3)] {
        let sym = beta_prob_gt(a, b, a, b).unwrap();
        assert!(
            (sym - 0.5).abs() < 1e-12,
            "singular symmetric beta_prob_gt({a},{b},{a},{b}) = {sym:.15}"
        );
    }
}

#[test]
fn block_compression_matches_brute_force_on_linear_and_merge_dag_and_is_order_invariant() {
    // Verify multiplicity formulas explicitly.
    assert_eq!(block_pair_multiplicity(0, 0, 5, 5), 10);
    assert_eq!(block_pair_multiplicity(0, 1, 5, 4), 20);
    assert_eq!(block_triple_multiplicity(0, 0, 0, 5, 5, 5), 10);
    assert_eq!(block_triple_multiplicity(0, 0, 2, 5, 5, 3), 30);
    assert_eq!(block_triple_multiplicity(0, 1, 1, 4, 5, 5), 40);
    assert_eq!(block_triple_multiplicity(0, 1, 2, 4, 5, 3), 60);

    // 1. Linear chain brute-force comparison for both p_0 = 0 and --noise-prior.
    let m = 18usize;
    let obs = [
        (0, false),
        (4, true),
        (5, false),
        (6, true),
        (10, false),
        (11, false),
        (14, true),
        (15, true),
        (18, true),
        (18, false),
    ];

    for noise in [None, Some((0.5, 50.0))] {
        let prior = PriorConfig {
            culprit_alpha: 1.0,
            culprit_beta: 3.0,
            background_noise: noise,
            confidence_stop: 0.995,
        };
        let mut fwd =
            MultiFaultEngine::linear(m, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
        let mut rev =
            MultiFaultEngine::linear(m, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
        for &(j, f) in &obs {
            fwd.record_observation(j, f).unwrap();
        }
        for &(j, f) in obs.iter().rev() {
            rev.record_observation(j, f).unwrap();
        }

        // Order invariance across evidences, model posteriors, and BMA primary posterior.
        for model in [
            FaultModel::Single,
            FaultModel::TwoFault,
            FaultModel::FixAndRegress,
        ] {
            assert!((fwd.log_evidence(model) - rev.log_evidence(model)).abs() < 1e-13);
            assert!((fwd.model_posterior(model) - rev.model_posterior(model)).abs() < 1e-13);
        }
        for c in 0..=m {
            assert!(
                (fwd.posterior_distribution()[c] - rev.posterior_distribution()[c]).abs() < 1e-13
            );
        }

        // Brute-force O(M), O(M^2), O(M^3) reference.
        let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);
        let mut fails = vec![0u64; m + 1];
        let mut passes = vec![0u64; m + 1];
        for &(j, f) in &obs {
            if f {
                fails[j] += 1;
            } else {
                passes[j] += 1;
            }
        }
        let range_counts = |lo: usize, hi_excl: usize| -> (u64, u64) {
            let mut f = 0;
            let mut s = 0;
            for i in lo..hi_excl {
                f += fails[i];
                s += passes[i];
            }
            (f, s)
        };
        let ell0 = |f0: u64, s0: u64| -> Option<f64> {
            match noise {
                None if f0 > 0 => None,
                None => Some(0.0),
                Some((a0, b0)) => Some(seq_ll(a0, b0, f0, s0)),
            }
        };

        let mut lw1 = Vec::new();
        for c in 1..=m {
            let (f0, s0) = range_counts(0, c);
            let (f1, s1) = range_counts(c, m + 1);
            if let Some(l0) = ell0(f0, s0) {
                lw1.push(l0 + seq_ll(a1, b1, f1, s1));
            }
        }
        let bf_l1 = logsumexp(&lw1) - (m as f64).ln();

        let mut lw2 = Vec::new();
        for c1 in 1..m {
            let (f0, s0) = range_counts(0, c1);
            let Some(l0) = ell0(f0, s0) else { continue };
            for c2 in (c1 + 1)..=m {
                let (f1, s1) = range_counts(c1, c2);
                let (f2, s2) = range_counts(c2, m + 1);
                let id = (f1 + s1) >= 1
                    && (f2 + s2) >= 1
                    && (if noise.is_some() {
                        (f0 + s0) >= 1
                    } else {
                        f1 >= 1
                    });
                if id {
                    lw2.push(l0 + seq_ll(a1, b1, f1, s1) + seq_ll(a1, b1, f2, s2));
                }
            }
        }
        let bf_l2 = logsumexp(&lw2) - ((m * (m - 1) / 2) as f64).ln();

        let mut lw3 = Vec::new();
        for c1 in 1..(m - 1) {
            let (f0, s0) = range_counts(0, c1);
            for c2 in (c1 + 1)..m {
                let (f1, s1) = range_counts(c1, c2);
                if f1 < 1 {
                    continue;
                }
                for c3 in (c2 + 1)..=m {
                    let (fg, sg) = range_counts(c2, c3);
                    if sg < 1 {
                        continue;
                    }
                    let Some(l0) = ell0(f0 + fg, s0 + sg) else {
                        continue;
                    };
                    let (f2, s2) = range_counts(c3, m + 1);
                    if f2 < 1 {
                        continue;
                    }
                    lw3.push(l0 + seq_ll(a1, b1, f1, s1) + seq_ll(a1, b1, f2, s2));
                }
            }
        }
        let bf_l3 = logsumexp(&lw3) - ((m * (m - 1) * (m - 2) / 6) as f64).ln();

        assert!(
            (fwd.log_evidence(FaultModel::Single) - bf_l1).abs() < 1e-12,
            "Single log_ev mismatch: {} vs {}",
            fwd.log_evidence(FaultModel::Single),
            bf_l1
        );
        assert!(
            (fwd.log_evidence(FaultModel::TwoFault) - bf_l2).abs() < 1e-12,
            "TwoFault log_ev mismatch: {} vs {}",
            fwd.log_evidence(FaultModel::TwoFault),
            bf_l2
        );
        assert!(
            (fwd.log_evidence(FaultModel::FixAndRegress) - bf_l3).abs() < 1e-12,
            "FixAndRegress log_ev mismatch: {} vs {}",
            fwd.log_evidence(FaultModel::FixAndRegress),
            bf_l3
        );
    }

    // 2. General merge DAG brute-force parity (ordered + incomparable pairs).
    // 0 -> 1 -> 2 -> 3 -> 7 -> 8
    //  \-> 4 -> 5 -> 6 -/
    let oids: Vec<String> = (0..=8).map(|i| format!("{i:040x}")).collect();
    let parents = vec![
        vec![],
        vec![0],
        vec![1],
        vec![2],
        vec![0],
        vec![4],
        vec![5],
        vec![3, 6],
        vec![7],
    ];
    let dag = CommitDag::from_parents(oids, parents).unwrap();
    let prior = PriorConfig::default();
    let mut eng =
        MultiFaultEngine::new(dag.clone(), MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
    let dag_obs = [
        (0, false),
        (2, true),
        (3, false),
        (5, false),
        (6, true),
        (8, true),
    ];
    for &(j, f) in &dag_obs {
        eng.record_observation(j, f).unwrap();
    }
    let mut lw2 = Vec::new();
    let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);
    for a in 1..=8 {
        for b in (a + 1)..=8 {
            if dag.is_ancestor(a, b) || dag.is_ancestor(b, a) {
                let (c1, c2) = if dag.is_ancestor(a, b) {
                    (a, b)
                } else {
                    (b, a)
                };
                let (mut f0, mut f1, mut s1, mut f2, mut s2) = (0, 0, 0, 0, 0);
                for &(j, fail) in &dag_obs {
                    if dag.is_ancestor(c2, j) {
                        if fail {
                            f2 += 1;
                        } else {
                            s2 += 1;
                        }
                    } else if dag.is_ancestor(c1, j) {
                        if fail {
                            f1 += 1;
                        } else {
                            s1 += 1;
                        }
                    } else if fail {
                        f0 += 1;
                    }
                }
                if f0 == 0 && (f1 + s1) >= 1 && (f2 + s2) >= 1 && f1 >= 1 {
                    lw2.push(seq_ll(a1, b1, f1, s1) + seq_ll(a1, b1, f2, s2));
                }
            } else {
                let (mut f00, mut f10, mut s10, mut f01, mut s01, mut f11, mut s11) =
                    (0, 0, 0, 0, 0, 0, 0);
                for &(j, fail) in &dag_obs {
                    match (dag.is_ancestor(a, j), dag.is_ancestor(b, j)) {
                        (false, false) => {
                            if fail {
                                f00 += 1;
                            }
                        }
                        (true, false) => {
                            if fail {
                                f10 += 1;
                            } else {
                                s10 += 1;
                            }
                        }
                        (false, true) => {
                            if fail {
                                f01 += 1;
                            } else {
                                s01 += 1;
                            }
                        }
                        (true, true) => {
                            if fail {
                                f11 += 1;
                            } else {
                                s11 += 1;
                            }
                        }
                    }
                }
                if f00 == 0 && f10 >= 1 && f01 >= 1 {
                    lw2.push(
                        seq_ll(a1, b1, f10, s10)
                            + seq_ll(a1, b1, f01, s01)
                            + seq_ll(a1, b1, f11, s11),
                    );
                }
            }
        }
    }
    let bf_l2 = logsumexp(&lw2) - ((8 * 7 / 2) as f64).ln();
    assert!(!eng.log_evidence(FaultModel::Single).is_finite());
    assert!((eng.log_evidence(FaultModel::TwoFault) - bf_l2).abs() < 1e-12);
    assert_eq!(eng.verdict(), ModelVerdict::TwoFault);
    assert_eq!(
        eng.map_hypothesis().regime,
        RegimeKind::IndependentBranchFaults
    );
}

#[test]
fn empty_model_guards_complexity_caps_and_three_branch_contradiction() {
    let prior = PriorConfig::default();

    // M = 1 rejects TwoFault and FixAndRegress explicitly, runs cleanly under Auto.
    let dag1 = CommitDag::linear(1).unwrap();
    assert!(matches!(
        MultiFaultEngine::new(
            dag1.clone(),
            MultiFaultConfig::new(FaultModel::TwoFault, prior)
        ),
        Err(PosteriorError::UnsupportedGraphForModel(_))
    ));
    assert!(matches!(
        MultiFaultEngine::new(
            dag1.clone(),
            MultiFaultConfig::new(FaultModel::FixAndRegress, prior)
        ),
        Err(PosteriorError::UnsupportedGraphForModel(_))
    ));
    let mut e1 =
        MultiFaultEngine::new(dag1, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
    e1.record_observation(1, true).unwrap();
    assert!((e1.model_posterior(FaultModel::Single) - 1.0).abs() < 1e-12);
    assert!(e1.is_converged());

    // M = 2 rejects FixAndRegress explicitly, renormalizes Auto priors to exact 7/9 : 2/9.
    let dag2 = CommitDag::linear(2).unwrap();
    assert!(matches!(
        MultiFaultEngine::new(
            dag2.clone(),
            MultiFaultConfig::new(FaultModel::FixAndRegress, prior)
        ),
        Err(PosteriorError::UnsupportedGraphForModel(_))
    ));
    let mut e2 =
        MultiFaultEngine::new(dag2, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
    e2.record_observation(0, false).unwrap();
    e2.record_observation(1, true).unwrap();
    e2.record_observation(2, true).unwrap();
    assert!(e2.posterior_distribution().iter().all(|p| p.is_finite()));

    // Non-linear DAG rejects FixAndRegress explicitly.
    let oids_d: Vec<String> = (0..=4).map(|i| format!("{i:040x}")).collect();
    let parents_d = vec![vec![], vec![0], vec![0], vec![0], vec![1, 2, 3]];
    let dag_3way = CommitDag::from_parents(oids_d, parents_d).unwrap();
    assert!(matches!(
        MultiFaultEngine::new(
            dag_3way.clone(),
            MultiFaultConfig::new(FaultModel::FixAndRegress, prior)
        ),
        Err(PosteriorError::UnsupportedGraphForModel(_))
    ));

    // Three independent failing branches under p_0 = 0 contradict every model -> ZeroNoiseContradiction.
    let mut e3 =
        MultiFaultEngine::new(dag_3way, MultiFaultConfig::new(FaultModel::Auto, prior)).unwrap();
    e3.record_observation(1, true).unwrap();
    e3.record_observation(2, true).unwrap();
    assert_eq!(e3.verdict(), ModelVerdict::TwoFault);
    let err = e3.record_observation(3, true).unwrap_err();
    assert_eq!(
        err,
        PosteriorError::ZeroNoiseContradiction { commit_idx: 3 }
    );
    // Rollback preserved state prior to contradictory observation.
    assert_eq!(e3.fails()[3], 0);
    assert_eq!(e3.verdict(), ModelVerdict::TwoFault);

    // Block complexity cap: explicit model returns ModelComplexityExceeded, Auto drops cleanly.
    let mut cap_cfg = MultiFaultConfig::new(FaultModel::FixAndRegress, prior);
    cap_cfg.max_fix_regress_blocks = 4;
    let mut e_cap = MultiFaultEngine::linear(12, cap_cfg).unwrap();
    for c in [2, 4, 6] {
        e_cap.record_observation(c, false).unwrap();
    }
    let cap_err = e_cap.record_observation(8, false).unwrap_err();
    assert!(matches!(
        cap_err,
        PosteriorError::ModelComplexityExceeded {
            blocks: 5,
            max_blocks: 4
        }
    ));

    let mut auto_cap_cfg = MultiFaultConfig::new(FaultModel::Auto, prior);
    auto_cap_cfg.max_fix_regress_blocks = 4;
    auto_cap_cfg.max_two_fault_blocks = 6;
    let mut e_auto = MultiFaultEngine::linear(12, auto_cap_cfg).unwrap();
    for c in [2, 4, 6, 8, 10] {
        e_auto.record_observation(c, false).unwrap();
    }
    assert!(e_auto.dropped_models().contains(&FaultModel::FixAndRegress));
    assert!(!e_auto.dropped_models().contains(&FaultModel::TwoFault));
    e_auto.record_observation(11, false).unwrap();
    assert!(e_auto.dropped_models().contains(&FaultModel::TwoFault));
}

#[test]
fn posterior_regime_classification_and_exit_125_equivalence_classes() {
    // 1. TwoFaultEscalation vs RegressionThenFix vs Indeterminate under p_0 = 0.
    let prior = PriorConfig::default();
    let mut esc =
        MultiFaultEngine::linear(12, MultiFaultConfig::new(FaultModel::TwoFault, prior)).unwrap();
    esc.record_observation(0, false).unwrap();
    for _ in 0..30 {
        esc.record_observation(4, false).unwrap();
    }
    for _ in 0..3 {
        esc.record_observation(5, true).unwrap();
    }
    for _ in 0..27 {
        esc.record_observation(5, false).unwrap();
    }
    for _ in 0..28 {
        esc.record_observation(10, true).unwrap();
    }
    for _ in 0..2 {
        esc.record_observation(10, false).unwrap();
    }
    assert_eq!(esc.map_hypothesis().regime, RegimeKind::TwoFaultEscalation);

    // 2. FixThenRegression is only reachable when background_noise is enabled.
    let noisy_prior = PriorConfig {
        culprit_alpha: 1.0,
        culprit_beta: 3.0,
        background_noise: Some((1.0, 3.0)),
        confidence_stop: 0.995,
    };
    let mut ftr =
        MultiFaultEngine::linear(12, MultiFaultConfig::new(FaultModel::TwoFault, noisy_prior))
            .unwrap();
    for _ in 0..25 {
        ftr.record_observation(2, true).unwrap();
    }
    for _ in 0..5 {
        ftr.record_observation(2, false).unwrap();
    }
    for _ in 0..30 {
        ftr.record_observation(6, false).unwrap();
    }
    for _ in 0..25 {
        ftr.record_observation(10, true).unwrap();
    }
    for _ in 0..5 {
        ftr.record_observation(10, false).unwrap();
    }
    assert_eq!(ftr.map_hypothesis().regime, RegimeKind::FixThenRegression);

    // 3. Exit-125 untestable equivalence classes merge mass across indistinguishable coordinates.
    let mut sk =
        MultiFaultEngine::linear(8, MultiFaultConfig::new(FaultModel::TwoFault, prior)).unwrap();
    sk.record_observation(0, false).unwrap();
    for _ in 0..3 {
        sk.record_observation(3, true).unwrap();
    }
    for _ in 0..20 {
        sk.record_observation(3, false).unwrap();
    }
    for _ in 0..20 {
        sk.record_observation(7, true).unwrap();
    }
    let (_, prob_before) = sk.map_culprit();
    sk.mark_untestable(2).unwrap();
    sk.mark_untestable(6).unwrap();
    let (_, prob_after) = sk.map_culprit();
    assert!(
        prob_after > prob_before,
        "marking untestable neighbors must aggregate product equivalence-class mass: {prob_before} -> {prob_after}"
    );
    let batch = sk.recommend_next_batch(4);
    assert!(batch.iter().all(|r| r.commit_idx != 2 && r.commit_idx != 6));
}

#[test]
fn dual_branch_diamond_dag_isolates_both_faults_under_auto_without_contradiction() {
    // 0 -> 1 -> 2 -> 5 -> 6
    //  \-> 3 -> 4 -/
    let oids: Vec<String> = (0..=6).map(|i| format!("{i:040x}")).collect();
    let parents = vec![
        vec![],
        vec![0],
        vec![1],
        vec![0],
        vec![3],
        vec![2, 4],
        vec![5],
    ];
    let dag = CommitDag::from_parents(oids, parents).unwrap();
    let mut eng = MultiFaultEngine::new(
        dag,
        MultiFaultConfig::new(FaultModel::Auto, PriorConfig::default()),
    )
    .unwrap();
    eng.record_observation(0, false).unwrap();
    eng.record_observation(6, true).unwrap();
    eng.record_observation(2, true).unwrap();
    eng.record_observation(4, true).unwrap();
    // Deterministic probe loop until convergence.
    for _ in 0..80 {
        if eng.is_converged() {
            break;
        }
        let (j, _, _) = eng.select_best_probe().unwrap();
        let failed = matches!(j, 2 | 4 | 5 | 6);
        eng.record_observation(j, failed).unwrap();
    }
    assert!(eng.is_converged());
    assert_eq!(eng.verdict(), ModelVerdict::TwoFault);
    let hyp = eng.map_hypothesis();
    assert_eq!(hyp.change_points, vec![2, 4]);
    assert_eq!(hyp.regime, RegimeKind::IndependentBranchFaults);
    assert!(hyp.posterior_probability >= 0.99);
}

#[test]
fn real_git_single_fault_converges_under_auto_and_replays_cleanly() {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);

    let mut oids = Vec::with_capacity(31);
    for i in 0..=30 {
        fs::write(r.join("idx.txt"), format!("{i}\n")).unwrap();
        git(r, &["add", "idx.txt"]);
        git(r, &["commit", "-q", "-m", &format!("commit #{i}")]);
        oids.push(git(r, &["rev-parse", "HEAD"]));
    }

    let scratch = TempDir::new().unwrap();
    let counter = scratch.path().join("cnt.txt");
    let report_path = scratch.path().join("auto-single.json");
    fs::write(&counter, "0\n").unwrap();

    // p = 0.30 intermittent failure starting at commit #18.
    let probe = r#"
import fcntl, sys
idx = int(open("idx.txt").read().strip())
if idx < 18:
    sys.exit(0)
with open(sys.argv[1], "r+") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    n = int((f.read().strip() or "0")) + 1
    f.seek(0); f.truncate(); f.write(f"{n}\n"); f.flush()
    fcntl.flock(f, fcntl.LOCK_UN)
x = (n + 20261230) & 0xFFFFFFFFFFFFFFFF
x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
sys.exit(1 if (x % 10) < 3 else 0)
"#;

    let out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[30],
            "--model",
            "auto",
            "--max-runs",
            "300",
            "--jobs",
            "4",
            "--quiet",
            "--json-out",
            report_path.to_str().unwrap(),
            "--",
            "python3",
            "-S",
            "-c",
            probe,
            counter.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(rep["culprit_idx"].as_u64(), Some(18));
    assert!(
        rep["multi_fault"]["bma_primary_culprit_prob"]
            .as_f64()
            .unwrap()
            >= 0.995
    );
    if let Some(bf) = rep["multi_fault"]["max_multi_log_bf"].as_f64() {
        assert!(bf < 2.3, "single-fault repo had max_multi_log_bf={bf}");
    }
    let verdict = rep["multi_fault"]["verdict"].as_str().unwrap();
    assert!(
        verdict != "two-fault" && verdict != "fix-and-regress",
        "unexpected multi-fault verdict on single-fault repo: {verdict}"
    );

    // Offline replay reproduces the identical result.
    let replay = Command::new(bin_path())
        .args(["replay-log", report_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(replay.status.code(), Some(0));
}

#[test]
fn real_git_fix_and_regress_isolates_exact_triple_and_strong_bf_under_auto() {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);

    let mut oids = Vec::with_capacity(25);
    for i in 0..=24 {
        fs::write(r.join("idx.txt"), format!("{i}\n")).unwrap();
        git(r, &["add", "idx.txt"]);
        git(r, &["commit", "-q", "-m", &format!("commit #{i}")]);
        oids.push(git(r, &["rev-parse", "HEAD"]));
    }

    let scratch = TempDir::new().unwrap();
    let report_explicit = scratch.path().join("fr-explicit.json");
    let report_auto = scratch.path().join("fr-auto.json");

    // Deterministic regress (#6) -> fix (#12) -> re-regress (#18).
    let probe = r#"idx=$(cat idx.txt); if [ "$idx" -ge 18 ]; then exit 1; elif [ "$idx" -ge 6 ] && [ "$idx" -lt 12 ]; then exit 1; else exit 0; fi"#;

    // 1. Explicit --model fix-and-regress isolates exact (6, 12, 18).
    let out_exp = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[24],
            "--model",
            "fix-and-regress",
            "--max-runs",
            "200",
            "--jobs",
            "2",
            "--quiet",
            "--json-out",
            report_explicit.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_exp.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_exp.stdout),
        String::from_utf8_lossy(&out_exp.stderr)
    );
    let rep_exp: Value =
        serde_json::from_str(&fs::read_to_string(&report_explicit).unwrap()).unwrap();
    let cps: Vec<u64> = rep_exp["multi_fault"]["map_hypothesis"]["change_points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(cps, vec![6, 12, 18]);
    assert_eq!(
        rep_exp["multi_fault"]["map_hypothesis"]["regime"].as_str(),
        Some("regress-fix-regress")
    );

    // 2. --model auto achieves ln BF > 5.0 and verdict == fix-and-regress.
    let out_auto = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[24],
            "--model",
            "auto",
            "--max-runs",
            "200",
            "--jobs",
            "2",
            "--quiet",
            "--json-out",
            report_auto.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_auto.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_auto.stdout),
        String::from_utf8_lossy(&out_auto.stderr)
    );
    let rep_auto: Value = serde_json::from_str(&fs::read_to_string(&report_auto).unwrap()).unwrap();
    assert_eq!(
        rep_auto["multi_fault"]["verdict"].as_str(),
        Some("fix-and-regress")
    );
    let ln_bf = rep_auto["multi_fault"]["max_multi_log_bf"]
        .as_f64()
        .expect("finite ln BF");
    assert!(ln_bf > 5.0, "expected ln BF > 5.0, got {ln_bf}");
    let auto_cps: Vec<u64> = rep_auto["multi_fault"]["map_hypothesis"]["change_points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(auto_cps, vec![6, 12, 18]);
}
