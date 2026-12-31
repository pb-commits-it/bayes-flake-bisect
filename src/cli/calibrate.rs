//! Reproducible fixed-budget Monte-Carlo posterior calibration diagnostics (`bayes-bisect calibrate`).
//!
//! All parallel trial vectors are collected in deterministic `0..trials` index order and reduced
//! strictly sequentially so every reported `f64` is bit-identical across `RAYON_NUM_THREADS`.

use std::process::ExitCode;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::scheduler::{derive_probe_seed, derive_trial_seed, plan_batch};
use crate::math::{
    beta_quantile, FaultModel, MultiFaultConfig, MultiFaultEngine, PosteriorEngine, PriorConfig,
    SchedulerKind,
};

use super::args::CalibrateArgs;
use super::bench_sim::SplitMix64;
use super::calibrate_svg::emit_calibration_plates;

/// Fixed probe-budget snapshot checkpoints for non-degenerate decile reliability calibration.
pub const CALIBRATION_BUDGETS: [usize; 4] = [5, 10, 20, 40];

const NUM_RELIABILITY_BINS: usize = 10;

/// Single decile bin in a reliability diagram (`[lower, upper)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    pub bin_index: usize,
    pub lower: f64,
    pub upper: f64,
    pub count: usize,
    pub mean_confidence: f64,
    pub empirical_accuracy: f64,
    pub accuracy_ci95: (f64, f64),
    pub abs_gap: f64,
}

/// Posterior calibration metrics evaluated at one fixed probe budget `k` (or pooled across budgets).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BudgetSnapshotCalibration {
    pub probe_budget: usize,
    pub samples: usize,
    pub ece: f64,
    pub brier_score: f64,
    pub log_loss: f64,
    pub mean_confidence: f64,
    pub empirical_accuracy: f64,
    pub accuracy_ci95: (f64, f64),
    pub bins: Vec<CalibrationBin>,
}

/// Stopped-posterior and fixed-budget summary for a single-fault scenario.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioCalibration {
    pub name: String,
    pub is_prior_predictive: bool,
    pub fixed_rate: Option<f64>,
    pub trials: usize,
    pub converged_trials: usize,
    pub capped_trials: usize,
    pub mean_runs: f64,
    pub median_runs: f64,
    pub false_id_count: usize,
    pub false_id_rate: f64,
    pub false_id_ci95: (f64, f64),
    pub converged_false_id_count: usize,
    pub converged_false_id_rate: f64,
    pub converged_false_id_ci95: (f64, f64),
    pub final_ece: f64,
    pub final_brier_score: f64,
    pub final_log_loss: f64,
    pub fixed_budget_pooled_ece: f64,
    pub fixed_budget_pooled_brier: f64,
    pub fixed_budget_pooled_log_loss: f64,
    pub fixed_budget_bins: Vec<CalibrationBin>,
    pub budget_snapshots: Vec<BudgetSnapshotCalibration>,
}

/// One row of the multi-fault model-selection confusion matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfusionRow {
    pub scenario_name: String,
    pub truth: FaultModel,
    pub included_in_core_accuracy: bool,
    pub trials: usize,
    pub pred_single: usize,
    pub pred_two_fault: usize,
    pub pred_fix_and_regress: usize,
    pub accuracy: f64,
    pub accuracy_ci95: (f64, f64),
    pub mean_runs: f64,
    pub converged_count: usize,
}

/// Parallel adaptive-vs-modal overshoot comparison row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParallelComparisonRow {
    pub rate: f64,
    pub jobs: usize,
    pub trials: usize,
    pub adaptive_mean_runs: f64,
    pub modal_mean_runs: f64,
    pub adaptive_mean_waves: f64,
    pub modal_mean_waves: f64,
    pub adaptive_tail_overshoot: f64,
    pub modal_tail_overshoot: f64,
    pub adaptive_false_id_rate: f64,
    pub modal_false_id_rate: f64,
}

/// Full structured calibration report emitted by `bayes-bisect calibrate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrateReport {
    pub schema_version: u32,
    pub commits: usize,
    pub trials: usize,
    pub seed: u64,
    pub confidence: f64,
    pub prior_alpha: f64,
    pub prior_beta: f64,
    pub jobs: usize,
    pub scheduler: SchedulerKind,
    pub prior_predictive_fixed_budget_ece: f64,
    pub prior_predictive_false_id_rate: f64,
    pub prior_predictive_false_id_ci95: (f64, f64),
    pub core_model_selection_accuracy: f64,
    pub core_model_selection_ci95: (f64, f64),
    pub scenarios: Vec<ScenarioCalibration>,
    pub confusion_matrix: Vec<ConfusionRow>,
    pub parallel_comparison: Vec<ParallelComparisonRow>,
}

/// Computes exact Clopper-Pearson equal-tailed 95% binomial confidence interval with safe edge
/// handling (`x == 0 -> lower = 0.0`, `x == n -> upper = 1.0`, never calling `beta_quantile` on `0.0`).
pub fn clopper_pearson_95(x: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let clamped_x = x.min(n);
    let lower = if clamped_x == 0 {
        0.0
    } else {
        beta_quantile(0.025, clamped_x as f64, (n - clamped_x + 1) as f64).unwrap_or(0.0)
    };
    let upper = if clamped_x >= n {
        1.0
    } else {
        beta_quantile(0.975, (clamped_x + 1) as f64, (n - clamped_x) as f64).unwrap_or(1.0)
    };
    (lower.clamp(0.0, 1.0), upper.clamp(0.0, 1.0))
}

#[derive(Clone, Debug)]
struct SnapshotSample {
    map_prob: f64,
    correct: bool,
    brier: f64,
    log_loss: f64,
}

#[derive(Clone, Debug)]
struct TrialCalOutcome {
    runs: usize,
    converged: bool,
    wrong: bool,
    final_sample: SnapshotSample,
    budget_samples: [SnapshotSample; 4],
}

fn capture_snapshot(engine: &PosteriorEngine, true_culprit: usize) -> SnapshotSample {
    let dist = engine.posterior_distribution();
    let (map_idx, map_prob) = engine.map_culprit();
    let correct = map_idx == true_culprit;
    let mut brier = 0.0_f64;
    for (c, &p) in dist.iter().enumerate().skip(1) {
        let target = if c == true_culprit { 1.0 } else { 0.0 };
        let diff = p - target;
        brier += diff * diff;
    }
    let p_true = dist.get(true_culprit).copied().unwrap_or(0.0);
    let log_loss = -(p_true.max(1.0e-15)).ln();
    SnapshotSample {
        map_prob: map_prob.clamp(0.0, 1.0),
        correct,
        brier,
        log_loss,
    }
}

fn reduce_samples_to_bins(
    samples: &[SnapshotSample],
) -> (f64, f64, f64, f64, f64, Vec<CalibrationBin>) {
    let n = samples.len();
    if n == 0 {
        let bins = (0..NUM_RELIABILITY_BINS)
            .map(|b| CalibrationBin {
                bin_index: b,
                lower: (b as f64) / (NUM_RELIABILITY_BINS as f64),
                upper: ((b + 1) as f64) / (NUM_RELIABILITY_BINS as f64),
                count: 0,
                mean_confidence: 0.0,
                empirical_accuracy: 0.0,
                accuracy_ci95: (0.0, 1.0),
                abs_gap: 0.0,
            })
            .collect();
        return (0.0, 0.0, 0.0, 0.0, 0.0, bins);
    }

    let mut counts = [0usize; NUM_RELIABILITY_BINS];
    let mut conf_sums = [0.0_f64; NUM_RELIABILITY_BINS];
    let mut acc_counts = [0usize; NUM_RELIABILITY_BINS];
    let mut total_brier = 0.0_f64;
    let mut total_ll = 0.0_f64;
    let mut total_conf = 0.0_f64;
    let mut total_correct = 0usize;

    // Strictly sequential index-order accumulation for cross-core bit-identicity.
    for s in samples {
        let b = ((s.map_prob * (NUM_RELIABILITY_BINS as f64)).floor() as usize)
            .min(NUM_RELIABILITY_BINS - 1);
        counts[b] += 1;
        conf_sums[b] += s.map_prob;
        if s.correct {
            acc_counts[b] += 1;
            total_correct += 1;
        }
        total_brier += s.brier;
        total_ll += s.log_loss;
        total_conf += s.map_prob;
    }

    let nf = n as f64;
    let mut ece = 0.0_f64;
    let mut bins = Vec::with_capacity(NUM_RELIABILITY_BINS);
    for b in 0..NUM_RELIABILITY_BINS {
        let cnt = counts[b];
        let (mc, ea, ci, gap) = if cnt == 0 {
            (0.0, 0.0, (0.0, 1.0), 0.0)
        } else {
            let mc = conf_sums[b] / (cnt as f64);
            let ea = (acc_counts[b] as f64) / (cnt as f64);
            let gap = (ea - mc).abs();
            ece += ((cnt as f64) / nf) * gap;
            (mc, ea, clopper_pearson_95(acc_counts[b], cnt), gap)
        };
        bins.push(CalibrationBin {
            bin_index: b,
            lower: (b as f64) / (NUM_RELIABILITY_BINS as f64),
            upper: ((b + 1) as f64) / (NUM_RELIABILITY_BINS as f64),
            count: cnt,
            mean_confidence: mc,
            empirical_accuracy: ea,
            accuracy_ci95: ci,
            abs_gap: gap,
        });
    }

    (
        ece,
        total_brier / nf,
        total_ll / nf,
        total_conf / nf,
        (total_correct as f64) / nf,
        bins,
    )
}

fn simulate_single_scenario(
    name: &str,
    commits: usize,
    trials: usize,
    seed: u64,
    scenario_idx: u64,
    prior: PriorConfig,
    fixed_rate: Option<f64>,
) -> ScenarioCalibration {
    let max_steps = (commits * 8).max(4000);
    // Rayon preserves input index order 0..trials when collecting into Vec.
    let outcomes: Vec<TrialCalOutcome> = (0..trials)
        .into_par_iter()
        .map(|t| {
            let trial_seed = derive_trial_seed(seed, scenario_idx, t as u64);
            let mut rng = SplitMix64::new(trial_seed);
            let culprit = rng.next_usize_inclusive(1, commits);
            let rate = match fixed_rate {
                Some(r) => r,
                None => {
                    let u = rng.next_f64().clamp(1.0e-6, 1.0 - 1.0e-6);
                    beta_quantile(u, prior.culprit_alpha, prior.culprit_beta)
                        .unwrap_or(0.25)
                        .clamp(1.0e-4, 1.0 - 1.0e-9)
                }
            };

            let mut engine = PosteriorEngine::linear(commits, prior).expect("valid prior");
            let mut runs = 0usize;
            let mut snapshots: [Option<SnapshotSample>; 4] = [None, None, None, None];

            while !engine.is_converged() && runs < max_steps {
                let Some((idx, _, _)) = engine.select_best_single() else {
                    break;
                };
                runs += 1;
                let failed = idx >= culprit && rng.next_f64() < rate;
                let _ = engine.record_observation(idx, failed);
                for (bi, &k) in CALIBRATION_BUDGETS.iter().enumerate() {
                    if runs == k {
                        snapshots[bi] = Some(capture_snapshot(&engine, culprit));
                    }
                }
            }

            let final_sample = capture_snapshot(&engine, culprit);
            let budget_samples = [
                snapshots[0].take().unwrap_or_else(|| final_sample.clone()),
                snapshots[1].take().unwrap_or_else(|| final_sample.clone()),
                snapshots[2].take().unwrap_or_else(|| final_sample.clone()),
                snapshots[3].take().unwrap_or_else(|| final_sample.clone()),
            ];
            let (map_idx, _) = engine.map_culprit();
            TrialCalOutcome {
                runs,
                converged: engine.is_converged(),
                wrong: map_idx != culprit,
                final_sample,
                budget_samples,
            }
        })
        .collect();

    // Sequential index-ordered reduction for guaranteed bit-identicity across core counts.
    let mut runs_sorted: Vec<usize> = Vec::with_capacity(trials);
    let mut runs_sum = 0usize;
    let mut converged_trials = 0usize;
    let mut false_id_count = 0usize;
    let mut converged_false_id_count = 0usize;
    let mut final_samples = Vec::with_capacity(trials);
    let mut per_budget: [Vec<SnapshotSample>; 4] = [
        Vec::with_capacity(trials),
        Vec::with_capacity(trials),
        Vec::with_capacity(trials),
        Vec::with_capacity(trials),
    ];
    let mut pooled_samples = Vec::with_capacity(trials * CALIBRATION_BUDGETS.len());

    for out in outcomes {
        runs_sorted.push(out.runs);
        runs_sum += out.runs;
        if out.converged {
            converged_trials += 1;
            if out.wrong {
                converged_false_id_count += 1;
            }
        }
        if out.wrong {
            false_id_count += 1;
        }
        final_samples.push(out.final_sample);
        for (bi, snap) in out.budget_samples.into_iter().enumerate() {
            pooled_samples.push(snap.clone());
            per_budget[bi].push(snap);
        }
    }

    runs_sorted.sort_unstable();
    let median_runs = if runs_sorted.is_empty() {
        0.0
    } else {
        let mid = runs_sorted.len() / 2;
        if runs_sorted.len() % 2 == 1 {
            runs_sorted[mid] as f64
        } else {
            0.5 * ((runs_sorted[mid - 1] + runs_sorted[mid]) as f64)
        }
    };

    let (final_ece, final_brier, final_ll, _, _, _) = reduce_samples_to_bins(&final_samples);
    let (pooled_ece, pooled_brier, pooled_ll, _, _, pooled_bins) =
        reduce_samples_to_bins(&pooled_samples);

    let mut budget_snapshots = Vec::with_capacity(CALIBRATION_BUDGETS.len());
    for (bi, &k) in CALIBRATION_BUDGETS.iter().enumerate() {
        let (ece, brier, ll, mc, ea, bins) = reduce_samples_to_bins(&per_budget[bi]);
        let correct_cnt = per_budget[bi].iter().filter(|s| s.correct).count();
        budget_snapshots.push(BudgetSnapshotCalibration {
            probe_budget: k,
            samples: per_budget[bi].len(),
            ece,
            brier_score: brier,
            log_loss: ll,
            mean_confidence: mc,
            empirical_accuracy: ea,
            accuracy_ci95: clopper_pearson_95(correct_cnt, per_budget[bi].len()),
            bins,
        });
    }

    let nf = trials.max(1) as f64;
    let capped_trials = trials.saturating_sub(converged_trials);
    let converged_false_id_rate = if converged_trials > 0 {
        (converged_false_id_count as f64) / (converged_trials as f64)
    } else {
        0.0
    };
    ScenarioCalibration {
        name: name.to_owned(),
        is_prior_predictive: fixed_rate.is_none(),
        fixed_rate,
        trials,
        converged_trials,
        capped_trials,
        mean_runs: (runs_sum as f64) / nf,
        median_runs,
        false_id_count,
        false_id_rate: (false_id_count as f64) / nf,
        false_id_ci95: clopper_pearson_95(false_id_count, trials),
        converged_false_id_count,
        converged_false_id_rate,
        converged_false_id_ci95: clopper_pearson_95(converged_false_id_count, converged_trials),
        final_ece,
        final_brier_score: final_brier,
        final_log_loss: final_ll,
        fixed_budget_pooled_ece: pooled_ece,
        fixed_budget_pooled_brier: pooled_brier,
        fixed_budget_pooled_log_loss: pooled_ll,
        fixed_budget_bins: pooled_bins,
        budget_snapshots,
    }
}

#[derive(Clone, Copy)]
enum MultiFaultTruthSpec {
    Single { rate: f64 },
    TwoFaultEscalation { p1: f64, p2: f64 },
    FixAndRegress { p1: f64, p2: f64 },
}

#[allow(clippy::too_many_arguments)]
fn simulate_multifault_row(
    scenario_name: &str,
    spec: MultiFaultTruthSpec,
    truth: FaultModel,
    included_in_core_accuracy: bool,
    commits: usize,
    trials: usize,
    seed: u64,
    scenario_idx: u64,
    prior: PriorConfig,
) -> ConfusionRow {
    let m = commits.clamp(12, 48);
    let max_runs = 320usize;

    let outcomes: Vec<(FaultModel, usize, bool)> = (0..trials)
        .into_par_iter()
        .map(|t| {
            let trial_seed = derive_trial_seed(seed, scenario_idx, t as u64);
            let mut rng = SplitMix64::new(trial_seed);
            let (c1, c2, c3) = match spec {
                MultiFaultTruthSpec::Single { .. } => {
                    let lo = (m / 5).clamp(2, m - 1);
                    let hi = ((4 * m) / 5).clamp(lo, m - 1);
                    let c = rng.next_usize_inclusive(lo, hi);
                    (c, m + 1, m + 1)
                }
                MultiFaultTruthSpec::TwoFaultEscalation { .. } => {
                    let a_lo = (m / 5).clamp(2, m - 3);
                    let a_hi = ((2 * m) / 5).clamp(a_lo, m - 3);
                    let a = rng.next_usize_inclusive(a_lo, a_hi);
                    let b_lo = ((3 * m) / 5).clamp(a + 2, m - 1);
                    let b_hi = ((4 * m) / 5).clamp(b_lo, m - 1);
                    let b = rng.next_usize_inclusive(b_lo, b_hi);
                    (a, b, m + 1)
                }
                MultiFaultTruthSpec::FixAndRegress { .. } => {
                    let a_lo = (m / 6).clamp(2, m - 6);
                    let a_hi = (m / 3).clamp(a_lo, m - 6);
                    let a = rng.next_usize_inclusive(a_lo, a_hi);
                    let b_lo = (a + (m / 5).max(2)).min(m - 4);
                    let b_hi = (a + (m / 3).max(3)).clamp(b_lo, m - 3);
                    let b = rng.next_usize_inclusive(b_lo, b_hi);
                    let c_lo = (b + (m / 5).max(2)).min(m - 1);
                    let c_hi = ((5 * m) / 6).clamp(c_lo, m - 1);
                    let c = rng.next_usize_inclusive(c_lo, c_hi);
                    (a, b, c)
                }
            };

            let eval_rate = |j: usize| -> f64 {
                match spec {
                    MultiFaultTruthSpec::Single { rate } => {
                        if j >= c1 {
                            rate
                        } else {
                            0.0
                        }
                    }
                    MultiFaultTruthSpec::TwoFaultEscalation { p1, p2 } => {
                        if j >= c2 {
                            p2
                        } else if j >= c1 {
                            p1
                        } else {
                            0.0
                        }
                    }
                    MultiFaultTruthSpec::FixAndRegress { p1, p2 } => {
                        if j >= c3 {
                            p2
                        } else if j >= c2 {
                            0.0
                        } else if j >= c1 {
                            p1
                        } else {
                            0.0
                        }
                    }
                }
            };

            let mut eng =
                MultiFaultEngine::linear(m, MultiFaultConfig::new(FaultModel::Auto, prior))
                    .expect("valid linear multi-fault config");
            let _ = eng.record_observation(0, false);
            // Bad-tip preflight (step 1).
            let mut runs = 1usize;
            let bad_fail = rng.next_f64() < eval_rate(m);
            let _ = eng.record_observation(m, bad_fail);

            while !eng.is_converged() && runs < max_runs {
                let Some((j, _, _)) = eng.select_best_probe() else {
                    break;
                };
                runs += 1;
                let failed = rng.next_f64() < eval_rate(j);
                let _ = eng.record_observation(j, failed);
            }

            // Jeffreys strong-evidence decision rule:
            // ln BF >= 2.3 -> argmax(P(TwoFault), P(FixAndRegress)), else Single.
            let bf2 = eng.log_bf_vs_single(FaultModel::TwoFault);
            let bf3 = eng.log_bf_vs_single(FaultModel::FixAndRegress);
            let max_bf = bf2.max(bf3);
            let pred = if max_bf >= eng.config().bf_threshold {
                if bf2 >= bf3 {
                    FaultModel::TwoFault
                } else {
                    FaultModel::FixAndRegress
                }
            } else {
                FaultModel::Single
            };
            (pred, runs, eng.is_converged())
        })
        .collect();

    // Sequential reduction in 0..trials order.
    let mut pred_single = 0usize;
    let mut pred_two_fault = 0usize;
    let mut pred_fix_regress = 0usize;
    let mut runs_sum = 0usize;
    let mut converged_count = 0usize;

    for (pred, r, conv) in outcomes {
        match pred {
            FaultModel::Single | FaultModel::Auto => pred_single += 1,
            FaultModel::TwoFault => pred_two_fault += 1,
            FaultModel::FixAndRegress => pred_fix_regress += 1,
        }
        runs_sum += r;
        if conv {
            converged_count += 1;
        }
    }

    let correct = match truth {
        FaultModel::Single | FaultModel::Auto => pred_single,
        FaultModel::TwoFault => pred_two_fault,
        FaultModel::FixAndRegress => pred_fix_regress,
    };
    let nf = trials.max(1) as f64;
    ConfusionRow {
        scenario_name: scenario_name.to_owned(),
        truth,
        included_in_core_accuracy,
        trials,
        pred_single,
        pred_two_fault,
        pred_fix_and_regress: pred_fix_regress,
        accuracy: (correct as f64) / nf,
        accuracy_ci95: clopper_pearson_95(correct, trials),
        mean_runs: (runs_sum as f64) / nf,
        converged_count,
    }
}

fn simulate_parallel_comparison_row(
    commits: usize,
    rate: f64,
    jobs: usize,
    trials: usize,
    seed: u64,
    scenario_idx: u64,
    prior: PriorConfig,
) -> ParallelComparisonRow {
    struct ParTrialRow {
        ar: usize,
        aw: usize,
        at: usize,
        ae: bool,
        mr: usize,
        mw: usize,
        mt: usize,
        me: bool,
    }

    let eff_jobs = jobs.max(2);
    let rows: Vec<ParTrialRow> = (0..trials)
        .into_par_iter()
        .map(|t| {
            let trial_seed = derive_trial_seed(seed, scenario_idx, t as u64);
            let mut rng_c = SplitMix64::new(trial_seed);
            let culprit = rng_c.next_usize_inclusive(1, commits);

            let run_one = |sched: SchedulerKind| -> (usize, usize, usize, bool) {
                let mut eng = PosteriorEngine::linear(commits, prior).expect("valid prior");
                let mut visits = vec![0u64; commits + 1];
                let max_steps = (commits * 8).max(4000);
                let mut runs = 0usize;
                let mut waves = 0usize;
                let mut tail_waste = 0usize;
                while !eng.is_converged() && runs < max_steps {
                    waves += 1;
                    let plan = plan_batch(
                        &eng,
                        sched,
                        eff_jobs,
                        max_steps - runs,
                        0.15,
                        trial_seed,
                        waves as u64,
                    );
                    if plan.recommendations.is_empty() {
                        break;
                    }
                    let mut outs = Vec::with_capacity(plan.recommendations.len());
                    for rec in &plan.recommendations {
                        visits[rec.commit_idx] += 1;
                        let ds = derive_probe_seed(
                            trial_seed,
                            visits[rec.commit_idx],
                            rec.commit_idx as u64,
                        );
                        let u = ((ds >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                        outs.push((rec.commit_idx, rec.commit_idx >= culprit && u < rate));
                    }
                    let mut first_conv = None;
                    for (si, &(idx, failed)) in outs.iter().enumerate() {
                        runs += 1;
                        let _ = eng.record_observation(idx, failed);
                        if first_conv.is_none() && eng.is_converged() {
                            first_conv = Some(si);
                        }
                    }
                    if let Some(ci) = first_conv {
                        tail_waste += outs.len() - 1 - ci;
                    }
                }
                let (map_idx, _) = eng.map_culprit();
                (runs, waves, tail_waste, map_idx != culprit)
            };

            let (ar, aw, at, ae) = run_one(SchedulerKind::Adaptive);
            let (mr, mw, mt, me) = run_one(SchedulerKind::Modal);
            ParTrialRow {
                ar,
                aw,
                at,
                ae,
                mr,
                mw,
                mt,
                me,
            }
        })
        .collect();

    // Sequential reduction.
    let (mut ar_s, mut aw_s, mut at_s, mut ae_s) = (0usize, 0usize, 0usize, 0usize);
    let (mut mr_s, mut mw_s, mut mt_s, mut me_s) = (0usize, 0usize, 0usize, 0usize);
    for r in rows {
        ar_s += r.ar;
        aw_s += r.aw;
        at_s += r.at;
        ae_s += usize::from(r.ae);
        mr_s += r.mr;
        mw_s += r.mw;
        mt_s += r.mt;
        me_s += usize::from(r.me);
    }
    let nf = trials.max(1) as f64;
    ParallelComparisonRow {
        rate,
        jobs: eff_jobs,
        trials,
        adaptive_mean_runs: (ar_s as f64) / nf,
        modal_mean_runs: (mr_s as f64) / nf,
        adaptive_mean_waves: (aw_s as f64) / nf,
        modal_mean_waves: (mw_s as f64) / nf,
        adaptive_tail_overshoot: (at_s as f64) / nf,
        modal_tail_overshoot: (mt_s as f64) / nf,
        adaptive_false_id_rate: (ae_s as f64) / nf,
        modal_false_id_rate: (me_s as f64) / nf,
    }
}

/// Runs the complete reproducible calibration suite and returns a structured [`CalibrateReport`].
#[allow(clippy::too_many_arguments)]
pub fn run_calibration_suite(
    commits: usize,
    trials: usize,
    seed: u64,
    prior: PriorConfig,
    scenarios_filter: &[String],
    jobs: usize,
    scheduler: SchedulerKind,
) -> CalibrateReport {
    let want_all = scenarios_filter.is_empty()
        || scenarios_filter
            .iter()
            .any(|s| s.eq_ignore_ascii_case("all"));
    let want = |key: &str| -> bool {
        want_all || scenarios_filter.iter().any(|s| s.eq_ignore_ascii_case(key))
    };

    let mut scenarios = Vec::new();
    let pp = simulate_single_scenario("prior-predictive", commits, trials, seed, 1, prior, None);
    let pp_ece = pp.fixed_budget_pooled_ece;
    let pp_false_id = pp.false_id_rate;
    let pp_false_id_ci = pp.false_id_ci95;
    if want("prior-predictive") {
        scenarios.push(pp);
    }
    if want("fixed-rates") {
        let fixed_trials = trials.min(100);
        for (idx, &(label, rate)) in [
            ("fixed-p=0.02", 0.02_f64),
            ("fixed-p=0.0833", 0.0833_f64),
            ("fixed-p=0.30", 0.30_f64),
        ]
        .iter()
        .enumerate()
        {
            scenarios.push(simulate_single_scenario(
                label,
                commits,
                fixed_trials,
                seed,
                10 + idx as u64,
                prior,
                Some(rate),
            ));
        }
    }

    let mut confusion_matrix = Vec::new();
    if want("multi-fault") {
        let mf_trials = if trials >= 60 {
            (trials / 4).clamp(15, 60)
        } else {
            trials.clamp(1, 15)
        };
        confusion_matrix.push(simulate_multifault_row(
            "single (p=0.30)",
            MultiFaultTruthSpec::Single { rate: 0.30 },
            FaultModel::Single,
            true,
            commits,
            mf_trials,
            seed,
            100,
            prior,
        ));
        confusion_matrix.push(simulate_multifault_row(
            "two-fault (0.12->0.80)",
            MultiFaultTruthSpec::TwoFaultEscalation { p1: 0.12, p2: 0.80 },
            FaultModel::TwoFault,
            true,
            commits,
            mf_trials,
            seed,
            101,
            prior,
        ));
        confusion_matrix.push(simulate_multifault_row(
            "fix-and-regress (0.65/0.65)",
            MultiFaultTruthSpec::FixAndRegress { p1: 0.65, p2: 0.65 },
            FaultModel::FixAndRegress,
            true,
            commits,
            mf_trials,
            seed,
            102,
            prior,
        ));
        // Harder escalation diagnostic row (reported alongside the 3 core rows).
        confusion_matrix.push(simulate_multifault_row(
            "two-fault-hard (0.08->0.45)",
            MultiFaultTruthSpec::TwoFaultEscalation { p1: 0.08, p2: 0.45 },
            FaultModel::TwoFault,
            false,
            commits,
            mf_trials,
            seed,
            103,
            prior,
        ));
    }

    let mut core_ok = 0usize;
    let mut core_tot = 0usize;
    for row in &confusion_matrix {
        if row.included_in_core_accuracy {
            let ok = match row.truth {
                FaultModel::Single | FaultModel::Auto => row.pred_single,
                FaultModel::TwoFault => row.pred_two_fault,
                FaultModel::FixAndRegress => row.pred_fix_and_regress,
            };
            core_ok += ok;
            core_tot += row.trials;
        }
    }
    let core_acc = if core_tot > 0 {
        (core_ok as f64) / (core_tot as f64)
    } else {
        f64::NAN
    };
    let core_ci = clopper_pearson_95(core_ok, core_tot);

    let mut parallel_comparison = Vec::new();
    if want("parallel") {
        let par_trials = trials.min(80);
        parallel_comparison.push(simulate_parallel_comparison_row(
            commits,
            0.0833,
            jobs.max(4),
            par_trials,
            seed,
            200,
            prior,
        ));
        parallel_comparison.push(simulate_parallel_comparison_row(
            commits,
            0.50,
            jobs.max(4),
            par_trials,
            seed,
            201,
            prior,
        ));
    }

    CalibrateReport {
        schema_version: 1,
        commits,
        trials,
        seed,
        confidence: prior.confidence_stop,
        prior_alpha: prior.culprit_alpha,
        prior_beta: prior.culprit_beta,
        jobs,
        scheduler,
        prior_predictive_fixed_budget_ece: pp_ece,
        prior_predictive_false_id_rate: pp_false_id,
        prior_predictive_false_id_ci95: pp_false_id_ci,
        core_model_selection_accuracy: core_acc,
        core_model_selection_ci95: core_ci,
        scenarios,
        confusion_matrix,
        parallel_comparison,
    }
}

/// CLI entrypoint for `bayes-bisect calibrate`.
pub fn execute_calibrate(args: &CalibrateArgs) -> ExitCode {
    let prior = PriorConfig {
        culprit_alpha: args.prior_alpha,
        culprit_beta: args.prior_beta,
        background_noise: None,
        confidence_stop: args.confidence,
    };
    if let Err(e) = prior.validate() {
        eprintln!("error: {e}");
        return ExitCode::from(1);
    }

    let report = run_calibration_suite(
        args.commits,
        args.trials,
        args.seed,
        prior,
        &args.scenarios,
        args.jobs,
        args.scheduler,
    );

    if let Some(dir) = &args.emit_svg_dir {
        if let Err(e) = emit_calibration_plates(dir, &report) {
            eprintln!("error: failed to generate calibration SVG plates: {e}");
            return ExitCode::from(1);
        }
    }

    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        print_calibration_table(&report);
    }

    // Fail-closed NaN-safe threshold assertions.
    if let Some(max_ece) = args.assert_max_ece {
        let ece = report.prior_predictive_fixed_budget_ece;
        if ece.is_nan() || !max_ece.is_finite() || ece > max_ece {
            eprintln!("FAIL: prior-predictive fixed-budget ECE {ece:.4} > allowed {max_ece:.4}");
            return ExitCode::from(1);
        }
    }
    if let Some(max_fid) = args.assert_max_false_id {
        let fid = report.prior_predictive_false_id_rate;
        if fid.is_nan() || !max_fid.is_finite() || fid > max_fid {
            eprintln!("FAIL: prior-predictive false-ID rate {fid:.4} > allowed {max_fid:.4}");
            return ExitCode::from(1);
        }
    }
    if let Some(min_acc) = args.assert_min_model_accuracy {
        let acc = report.core_model_selection_accuracy;
        if acc.is_nan() || !min_acc.is_finite() || acc < min_acc {
            eprintln!(
                "FAIL: core multi-fault model-selection accuracy {acc:.4} < required {min_acc:.4}"
            );
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

fn print_calibration_table(r: &CalibrateReport) {
    println!(
        "bayes-bisect calibration | M={} commits | trials={} | seed={} | conf={:.3} | Beta({:.1},{:.1})",
        r.commits, r.trials, r.seed, r.confidence, r.prior_alpha, r.prior_beta
    );
    if !r.scenarios.is_empty() {
        println!(
            "{:<18} {:>6} {:>7} {:>8} {:>16} {:>8} {:>8} {:>8}",
            "Scenario", "Trials", "MeanR", "FalseID", "95% CP CI", "FB-ECE", "FB-Brier", "FB-LogL"
        );
        println!("{}", "-".repeat(88));
        for s in &r.scenarios {
            println!(
                "{:<18} {:>6} {:>7.1} {:>7.2}% [{:>5.2}%,{:>5.2}%] {:>8.4} {:>8.4} {:>8.4}",
                s.name,
                s.trials,
                s.mean_runs,
                s.false_id_rate * 100.0,
                s.false_id_ci95.0 * 100.0,
                s.false_id_ci95.1 * 100.0,
                s.fixed_budget_pooled_ece,
                s.fixed_budget_pooled_brier,
                s.fixed_budget_pooled_log_loss
            );
        }
        if let Some(pp) = r.scenarios.iter().find(|s| s.is_prior_predictive) {
            println!(
                "Prior-predictive converged false-ID: {:.2}% ({}/{} converged, 95% CP CI [{:.2}%, {:.2}%]); {}/{} capped at probe limit ({:.2}% overall MAP error)",
                pp.converged_false_id_rate * 100.0,
                pp.converged_false_id_count,
                pp.converged_trials,
                pp.converged_false_id_ci95.0 * 100.0,
                pp.converged_false_id_ci95.1 * 100.0,
                pp.capped_trials,
                pp.trials,
                pp.false_id_rate * 100.0,
            );
        }
    }
    if !r.confusion_matrix.is_empty() {
        println!("\nMulti-fault model-selection confusion matrix (Jeffreys ln BF >= 2.3):");
        println!(
            "{:<28} {:>6} {:>7} {:>7} {:>7} {:>8} {:>16}",
            "Truth Scenario", "Trials", "Single", "TwoFlt", "FixReg", "Acc%", "95% CP CI"
        );
        println!("{}", "-".repeat(88));
        for row in &r.confusion_matrix {
            let tag = if row.included_in_core_accuracy {
                ""
            } else {
                "*"
            };
            println!(
                "{:<28} {:>6} {:>7} {:>7} {:>7} {:>7.1}% [{:>5.1}%,{:>5.1}%]",
                format!("{}{tag}", row.scenario_name),
                row.trials,
                row.pred_single,
                row.pred_two_fault,
                row.pred_fix_and_regress,
                row.accuracy * 100.0,
                row.accuracy_ci95.0 * 100.0,
                row.accuracy_ci95.1 * 100.0
            );
        }
        println!(
            "Core 3-scenario accuracy: {:.2}% (95% CI [{:.2}%, {:.2}%]); * = harder stress row",
            r.core_model_selection_accuracy * 100.0,
            r.core_model_selection_ci95.0 * 100.0,
            r.core_model_selection_ci95.1 * 100.0
        );
    }
    if !r.parallel_comparison.is_empty() {
        println!("\nParallel scheduler comparison (adaptive vs modal):");
        for p in &r.parallel_comparison {
            println!(
                "  p={:.4} jobs={}: adaptive {:.1} runs / {:.1} waves ({:.2} tail waste) vs modal {:.1} runs / {:.1} waves ({:.2} tail waste)",
                p.rate,
                p.jobs,
                p.adaptive_mean_runs,
                p.adaptive_mean_waves,
                p.adaptive_tail_overshoot,
                p.modal_mean_runs,
                p.modal_mean_waves,
                p.modal_tail_overshoot
            );
        }
    }
}
