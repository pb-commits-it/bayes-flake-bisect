//! Deterministic Monte-Carlo simulator comparing Bayesian bisection against `repeat-N` baselines.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{PosteriorEngine, PriorConfig};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RateBenchResult {
    pub rate: f64,
    pub repeat_n_fixed: usize,
    pub repeat_n_oracle: usize,
    pub shannon_lower_bound: f64,
    pub bayes_mean_runs: f64,
    pub bayes_median_runs: f64,
    pub bayes_p10_runs: f64,
    pub bayes_p90_runs: f64,
    pub bayes_false_id_count: usize,
    pub bayes_false_id_rate: f64,
    pub repeat_fixed_es_mean_runs: f64,
    pub repeat_fixed_es_false_id_rate: f64,
    pub repeat_oracle_es_mean_runs: f64,
    pub repeat_oracle_es_false_id_rate: f64,
    pub repeat_oracle_full_mean_runs: f64,
    pub speedup_vs_fixed_es: f64,
    pub speedup_vs_oracle_es: f64,
    pub speedup_vs_oracle_full: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchSuiteReport {
    pub commits: usize,
    pub trials_per_rate: usize,
    pub seed: u64,
    pub confidence: f64,
    pub prior_alpha: f64,
    pub prior_beta: f64,
    pub geomean_speedup_vs_fixed_es: f64,
    pub mean_speedup_vs_fixed_es: f64,
    pub geomean_speedup_vs_oracle_es: f64,
    pub geomean_speedup_vs_oracle_full: f64,
    pub mean_bayes_false_id_rate: f64,
    pub max_bayes_false_id_rate: f64,
    pub mean_fixed_es_false_id_rate: f64,
    pub max_fixed_es_false_id_rate: f64,
    pub rates: Vec<RateBenchResult>,
}

/// Deterministic SplitMix64 PRNG so parallel trial runs are bit-for-bit reproducible.
#[derive(Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_usize_inclusive(&mut self, lo: usize, hi: usize) -> usize {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }
}

/// Computes `N = ceil(ln(alpha / log2(M)) / ln(1 - p))` for matched `<= alpha` false-ID rate.
pub fn repeat_n_for_rate(commits: usize, rate: f64, error_budget: f64) -> usize {
    let steps = (commits as f64).log2().max(1.0);
    let per_step_err = (error_budget / steps).clamp(1e-12, 0.5);
    let n = (per_step_err.ln() / (1.0 - rate).ln()).ceil();
    (n.max(1.0)) as usize
}

#[inline]
fn binary_entropy(x: f64) -> f64 {
    if x <= 0.0 || x >= 1.0 {
        0.0
    } else {
        -(x * x.log2() + (1.0 - x) * (1.0 - x).log2())
    }
}

/// Fano Z-channel information-theoretic lower bound `((1 - delta) * log2(M) - h2(delta)) / C_Z(p)`.
pub fn shannon_z_channel_lower_bound(commits: usize, rate: f64, error_budget: f64) -> f64 {
    let qp = 1.0 / (1.0 + 2.0_f64.powf(binary_entropy(rate) / rate));
    let q = qp / rate;
    let cap = (binary_entropy(qp) - q * binary_entropy(rate)).max(1e-12);
    let delta = error_budget.clamp(0.0, 0.5);
    let fano_bits = ((1.0 - delta) * (commits as f64).log2() - binary_entropy(delta)).max(0.0);
    fano_bits / cap
}

fn simulate_repeat_n(
    commits: usize,
    culprit: usize,
    rate: f64,
    n_repeats: usize,
    early_stop: bool,
    rng: &mut SplitMix64,
) -> (usize, bool) {
    let (mut lo, mut hi) = (1usize, commits);
    let mut runs = 0usize;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let mut failed = false;
        for _ in 0..n_repeats {
            runs += 1;
            if mid >= culprit && rng.next_f64() < rate {
                failed = true;
                if early_stop {
                    break;
                }
            }
        }
        if failed {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    (runs, lo != culprit)
}

fn simulate_bayes(
    commits: usize,
    culprit: usize,
    rate: f64,
    prior: PriorConfig,
    rng: &mut SplitMix64,
) -> (usize, bool) {
    let mut engine = PosteriorEngine::linear(commits, prior).expect("valid linear prior");
    let max_steps = (commits * 8).max(4000);
    let mut runs = 0usize;
    while !engine.is_converged() && runs < max_steps {
        let Some((idx, _, _)) = engine.select_best_single() else {
            break;
        };
        runs += 1;
        let failed = idx >= culprit && rng.next_f64() < rate;
        let _ = engine.record_observation(idx, failed);
    }
    let (map_idx, _) = engine.map_culprit();
    (runs, map_idx != culprit)
}

fn percentile(sorted: &[usize], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = pct.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    (sorted[lo] as f64) * (1.0 - frac) + (sorted[hi] as f64) * frac
}

pub fn run_bench_suite(
    commits: usize,
    rates: &[f64],
    trials: usize,
    seed: u64,
    prior: PriorConfig,
) -> BenchSuiteReport {
    let error_budget = (1.0 - prior.confidence_stop).clamp(1e-6, 0.25);
    let min_rate = rates.iter().copied().fold(f64::INFINITY, f64::min);
    let n_fixed = repeat_n_for_rate(commits, min_rate, error_budget);

    let results: Vec<RateBenchResult> = rates
        .iter()
        .enumerate()
        .map(|(rate_idx, &rate)| {
            let n_oracle = repeat_n_for_rate(commits, rate, error_budget);
            let trial_rows: Vec<(usize, bool, usize, bool, usize, bool, usize)> = (0..trials)
                .into_par_iter()
                .map(|t| {
                    let s = seed
                        ^ ((rate_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        ^ ((t as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                    let mut rng = SplitMix64::new(s);
                    let culprit = rng.next_usize_inclusive(1, commits);
                    let (b_runs, b_wrong) = simulate_bayes(commits, culprit, rate, prior, &mut rng);
                    let (f_runs, f_wrong) =
                        simulate_repeat_n(commits, culprit, rate, n_fixed, true, &mut rng);
                    let (oe_runs, oe_wrong) =
                        simulate_repeat_n(commits, culprit, rate, n_oracle, true, &mut rng);
                    let (of_runs, _) =
                        simulate_repeat_n(commits, culprit, rate, n_oracle, false, &mut rng);
                    (b_runs, b_wrong, f_runs, f_wrong, oe_runs, oe_wrong, of_runs)
                })
                .collect();

            let mut b_sorted: Vec<usize> = trial_rows.iter().map(|r| r.0).collect();
            b_sorted.sort_unstable();
            let b_mean = (b_sorted.iter().sum::<usize>() as f64) / (trials as f64);
            let b_wrong_cnt = trial_rows.iter().filter(|r| r.1).count();
            let f_mean = (trial_rows.iter().map(|r| r.2).sum::<usize>() as f64) / (trials as f64);
            let f_wrong = (trial_rows.iter().filter(|r| r.3).count() as f64) / (trials as f64);
            let oe_mean = (trial_rows.iter().map(|r| r.4).sum::<usize>() as f64) / (trials as f64);
            let oe_wrong = (trial_rows.iter().filter(|r| r.5).count() as f64) / (trials as f64);
            let of_mean = (trial_rows.iter().map(|r| r.6).sum::<usize>() as f64) / (trials as f64);

            RateBenchResult {
                rate,
                repeat_n_fixed: n_fixed,
                repeat_n_oracle: n_oracle,
                shannon_lower_bound: shannon_z_channel_lower_bound(commits, rate, error_budget),
                bayes_mean_runs: b_mean,
                bayes_median_runs: percentile(&b_sorted, 0.50),
                bayes_p10_runs: percentile(&b_sorted, 0.10),
                bayes_p90_runs: percentile(&b_sorted, 0.90),
                bayes_false_id_count: b_wrong_cnt,
                bayes_false_id_rate: (b_wrong_cnt as f64) / (trials as f64),
                repeat_fixed_es_mean_runs: f_mean,
                repeat_fixed_es_false_id_rate: f_wrong,
                repeat_oracle_es_mean_runs: oe_mean,
                repeat_oracle_es_false_id_rate: oe_wrong,
                repeat_oracle_full_mean_runs: of_mean,
                speedup_vs_fixed_es: f_mean / b_mean,
                speedup_vs_oracle_es: oe_mean / b_mean,
                speedup_vs_oracle_full: of_mean / b_mean,
            }
        })
        .collect();

    let geomean = |vals: Vec<f64>| -> f64 {
        let n = vals.len().max(1) as f64;
        (vals.into_iter().map(f64::ln).sum::<f64>() / n).exp()
    };
    let n_rates = results.len().max(1) as f64;
    let mean_spd = results.iter().map(|r| r.speedup_vs_fixed_es).sum::<f64>() / n_rates;
    let geo_fixed = geomean(results.iter().map(|r| r.speedup_vs_fixed_es).collect());
    let geo_oe = geomean(results.iter().map(|r| r.speedup_vs_oracle_es).collect());
    let geo_of = geomean(results.iter().map(|r| r.speedup_vs_oracle_full).collect());
    let mean_b_err = results.iter().map(|r| r.bayes_false_id_rate).sum::<f64>() / n_rates;
    let max_b_err = results
        .iter()
        .map(|r| r.bayes_false_id_rate)
        .fold(0.0_f64, f64::max);
    let mean_f_err = results
        .iter()
        .map(|r| r.repeat_fixed_es_false_id_rate)
        .sum::<f64>()
        / n_rates;
    let max_f_err = results
        .iter()
        .map(|r| r.repeat_fixed_es_false_id_rate)
        .fold(0.0_f64, f64::max);

    BenchSuiteReport {
        commits,
        trials_per_rate: trials,
        seed,
        confidence: prior.confidence_stop,
        prior_alpha: prior.culprit_alpha,
        prior_beta: prior.culprit_beta,
        geomean_speedup_vs_fixed_es: geo_fixed,
        mean_speedup_vs_fixed_es: mean_spd,
        geomean_speedup_vs_oracle_es: geo_oe,
        geomean_speedup_vs_oracle_full: geo_of,
        mean_bayes_false_id_rate: mean_b_err,
        max_bayes_false_id_rate: max_b_err,
        mean_fixed_es_false_id_rate: mean_f_err,
        max_fixed_es_false_id_rate: max_f_err,
        rates: results,
    }
}
