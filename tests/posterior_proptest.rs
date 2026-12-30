use bayes_flake_bisect::math::dag_model::CommitDag;
use bayes_flake_bisect::math::lgamma::{ln_beta, ln_gamma};
use bayes_flake_bisect::math::posterior::{PosteriorEngine, PosteriorError, PriorConfig};
use proptest::prelude::*;

fn build_diamond_dag() -> CommitDag {
    // 0 (good) -> 1 (A1) -> 2 (A2) -> 5 (merge) -> 6 (bad)
    //          \-> 3 (B1) -> 4 (B2) -/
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
    CommitDag::from_parents(oids, parents).expect("valid diamond dag")
}

#[test]
fn lgamma_matches_exact_factorials_and_half_integers() {
    let mut fact = 1.0_f64;
    for n in 1..=20 {
        if n > 1 {
            fact *= (n - 1) as f64;
        }
        assert!((ln_gamma(n as f64) - fact.ln()).abs() < 1e-12);
    }
    assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-13);
    let large = ln_beta(1.0 + 1200.0, 3.0 + 12_000.0);
    assert!(large.is_finite() && large < 0.0);
}

#[test]
fn pooled_likelihood_matches_closed_form_formula_on_diamond_dag() {
    let dag = build_diamond_dag();
    let prior = PriorConfig {
        culprit_alpha: 1.0,
        culprit_beta: 3.0,
        background_noise: Some((0.5, 50.0)),
        confidence_stop: 0.995,
    };
    let mut engine = PosteriorEngine::new(dag.clone(), prior).unwrap();
    let obs = [(2, true), (4, false), (5, true), (6, false), (1, false)];
    for (idx, failed) in obs {
        engine.record_observation(idx, failed).unwrap();
    }

    let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);
    let (a0, b0) = prior.background_noise.unwrap();
    let mut log_w = [f64::NEG_INFINITY; 7];
    for (c, lw_slot) in log_w.iter_mut().enumerate().skip(1) {
        let (mut f_ge, mut s_ge, mut f_no, mut s_no) = (0u64, 0u64, 0u64, 0u64);
        for &(j, failed) in &obs {
            match (dag.is_ancestor(c, j), failed) {
                (true, true) => f_ge += 1,
                (true, false) => s_ge += 1,
                (false, true) => f_no += 1,
                (false, false) => s_no += 1,
            }
        }
        *lw_slot = (ln_beta(a1 + f_ge as f64, b1 + s_ge as f64) - ln_beta(a1, b1))
            + (ln_beta(a0 + f_no as f64, b0 + s_no as f64) - ln_beta(a0, b0));
    }
    let max_lw = log_w[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_w
        .iter()
        .map(|&x| {
            if x.is_finite() {
                (x - max_lw).exp()
            } else {
                0.0
            }
        })
        .collect();
    let z: f64 = weights.iter().sum();
    let got = engine.posterior_distribution();
    for c in 0..=6 {
        assert!((got[c] - weights[c] / z).abs() < 1e-13);
    }
}

#[test]
fn zero_noise_hard_prunes_non_ancestors_and_rejects_good_failure() {
    let dag = build_diamond_dag();
    let mut engine = PosteriorEngine::new(dag, PriorConfig::default()).unwrap();
    engine.record_observation(2, true).unwrap();
    let p = engine.posterior_distribution();
    assert_eq!(p[0], 0.0);
    assert!(p[1] > 0.0 && p[2] > 0.0);
    for pruned in [3, 4, 5, 6] {
        assert_eq!(p[pruned], 0.0);
    }
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let err = engine.record_observation(0, true).unwrap_err();
    assert!(matches!(
        err,
        PosteriorError::ZeroNoiseContradiction { commit_idx: 0 }
    ));
}

#[test]
fn untestable_commit_exit_125_preserves_simplex_merges_class_and_avoids_reprobe() {
    let mut engine = PosteriorEngine::linear(10, PriorConfig::default()).unwrap();
    engine.record_observation(6, true).unwrap();
    engine.mark_untestable(4).unwrap();
    engine.mark_untestable(5).unwrap();
    let p = engine.posterior_distribution();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(engine.equivalence_class(6), vec![4, 5, 6]);
    assert_eq!(engine.ambiguous_skipped_ancestors(6), vec![4, 5]);
    let (rep, class_prob) = engine.map_culprit();
    assert_eq!(rep, 6);
    assert!((class_prob - (p[4] + p[5] + p[6])).abs() < 1e-12);
    let batch = engine.recommend_next_batch(4);
    assert!(!batch.is_empty());
    assert!(batch
        .iter()
        .all(|rec| rec.commit_idx != 4 && rec.commit_idx != 5));
}

/// Regression: Fail at `u` followed by exit 125 (Skip) at `u` must never drop `u` as a hypothesis
/// or converge falsely on `u - 1`.
#[test]
fn fail_then_skip_on_same_commit_preserves_true_culprit() {
    let mut engine = PosteriorEngine::linear(10, PriorConfig::default()).unwrap();
    engine.record_observation(6, true).unwrap();
    engine.mark_untestable(6).unwrap();
    for _ in 0..110 {
        engine.record_observation(5, false).unwrap();
    }
    let p = engine.posterior_distribution();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(p[6] >= 0.995, "expected p[6] >= 0.995, got {}", p[6]);
    assert!(engine.is_converged());
    let (map_idx, map_prob) = engine.map_culprit();
    assert_eq!(map_idx, 6, "must isolate true culprit 6, never 5");
    assert!(map_prob >= 0.995);
    assert!(engine.ambiguous_skipped_ancestors(6).is_empty());
    let batch = engine.recommend_next_batch(4);
    assert!(batch.iter().all(|rec| rec.commit_idx != 6));
}

/// Regression: an untestable branch point in a merge DAG remains identifiable when both
/// downstream branches fail.
#[test]
fn untestable_fork_point_in_dag_remains_identifiable_via_children() {
    // 0 -> 1 -> 2 -> 4
    //       \-> 3 -/
    let oids: Vec<String> = (0..=4).map(|i| format!("{i:040x}")).collect();
    let parents = vec![vec![], vec![0], vec![1], vec![1], vec![2, 3]];
    let dag = CommitDag::from_parents(oids, parents).unwrap();
    let mut engine = PosteriorEngine::new(dag, PriorConfig::default()).unwrap();
    engine.mark_untestable(1).unwrap();
    engine.record_observation(2, true).unwrap();
    engine.record_observation(3, true).unwrap();
    let (map_idx, map_prob) = engine.map_culprit();
    assert_eq!(map_idx, 1);
    assert!((map_prob - 1.0).abs() < 1e-12);
    assert!(engine.is_converged());

    // Extreme prior shape parameters are rejected cleanly instead of overflowing ln_gamma
    let bad = PriorConfig {
        culprit_alpha: 1e308,
        ..PriorConfig::default()
    };
    assert!(bad.validate().is_err());
}

#[test]
fn linear_fast_path_eig_matches_general_dag_eig_and_high_trial_stability() {
    let prior = PriorConfig::default();
    let mut lin = PosteriorEngine::linear(30, prior).unwrap();
    let oids: Vec<String> = (0..=30).map(|i| format!("{i:040x}")).collect();
    let parents: Vec<Vec<usize>> = (0..=30)
        .map(|i| if i == 0 { vec![] } else { vec![i - 1] })
        .collect();
    let dag = CommitDag::from_parents_force_general(oids, parents).unwrap();
    let mut gen = PosteriorEngine::new(dag, prior).unwrap();
    for &(idx, fail) in &[
        (20, true),
        (10, false),
        (15, false),
        (18, false),
        (19, true),
    ] {
        lin.record_observation(idx, fail).unwrap();
        gen.record_observation(idx, fail).unwrap();
    }
    let rec_lin = lin.recommend_next_batch(1);
    let rec_gen = gen.recommend_next_batch(1);
    assert_eq!(rec_lin[0].commit_idx, rec_gen[0].commit_idx);
    assert!(
        (rec_lin[0].expected_info_gain_bits - rec_gen[0].expected_info_gain_bits).abs() < 1e-11
    );

    let mut big = PosteriorEngine::linear(25, prior).unwrap();
    for step in 0..10_500 {
        let idx = if step % 3 == 0 { 15 } else { 14 };
        big.record_observation(idx, idx == 15 && step % 12 == 0)
            .unwrap();
    }
    let p = big.posterior_distribution();
    assert!(p.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

proptest! {
    #[test]
    fn simplex_and_order_invariance_hold_for_arbitrary_observations(
        m in 2usize..=40,
        raw_obs in prop::collection::vec((1usize..=40, any::<bool>()), 1..=60),
        use_noise in any::<bool>(),
    ) {
        let prior = PriorConfig {
            culprit_alpha: 1.0,
            culprit_beta: 3.0,
            background_noise: if use_noise { Some((0.5, 50.0)) } else { None },
            confidence_stop: 0.995,
        };
        let obs: Vec<(usize, bool)> = raw_obs.into_iter().map(|(j, f)| (((j - 1) % m) + 1, f)).collect();
        let mut fwd = PosteriorEngine::linear(m, prior).unwrap();
        let mut rev = PosteriorEngine::linear(m, prior).unwrap();
        for &(j, f) in &obs {
            fwd.record_observation(j, f).unwrap();
        }
        for &(j, f) in obs.iter().rev() {
            rev.record_observation(j, f).unwrap();
        }
        let pf = fwd.posterior_distribution();
        let pr = rev.posterior_distribution();
        prop_assert!((pf.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        prop_assert!((pr.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        prop_assert_eq!(pf[0], 0.0);
        for c in 0..=m {
            prop_assert!((pf[c] - pr[c]).abs() < 1e-13);
        }
        let batch = fwd.recommend_next_batch(4);
        prop_assert!(!batch.is_empty() && batch.len() <= 4);
        for rec in &batch {
            prop_assert!(rec.commit_idx >= 1 && rec.commit_idx <= m);
            prop_assert!(rec.expected_info_gain_bits >= -1e-12);
            prop_assert!(rec.entropy_bits >= -1e-12);
        }
    }
}
