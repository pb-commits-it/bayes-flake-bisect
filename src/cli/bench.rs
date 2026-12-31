//! CLI entrypoint for `bayes-bisect bench` and formatted tabular/JSON output.

use std::process::ExitCode;

use crate::math::PriorConfig;

use super::args::BenchArgs;
use super::bench_sim::{run_bench_suite_with_parallel, BenchSuiteReport};
use super::waterfall::emit_waterfall_plates;

const MAX_BENCH_RATES: usize = 32;

pub fn execute_bench(args: &BenchArgs) -> ExitCode {
    if args.rates.is_empty() || args.rates.len() > MAX_BENCH_RATES {
        eprintln!(
            "error: --rates must specify between 1 and {MAX_BENCH_RATES} failure rates (got {})",
            args.rates.len()
        );
        return ExitCode::from(1);
    }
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

    let report = run_bench_suite_with_parallel(
        args.commits,
        &args.rates,
        args.trials,
        args.seed,
        prior,
        args.jobs,
        args.scheduler,
    );

    if let Some(dir) = &args.emit_waterfall_dir {
        if let Err(e) = emit_waterfall_plates(dir, &report) {
            eprintln!("error: failed to generate SVG plates: {e}");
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
        print_table(&report);
    }

    if let Some(min_speedup) = args.assert_speedup {
        if report.geomean_speedup_vs_fixed_es < min_speedup {
            eprintln!(
                "FAIL: geomean speedup {:.2}x < required {:.2}x",
                report.geomean_speedup_vs_fixed_es, min_speedup
            );
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

fn print_table(r: &BenchSuiteReport) {
    if let (Some(jobs), Some(sched)) = (r.jobs, r.scheduler) {
        println!(
            "bayes-bisect Monte-Carlo benchmark | M={} commits | trials={}/rate | seed={} | jobs={} ({}) | conf={:.3} | Beta({:.1},{:.1})",
            r.commits, r.trials_per_rate, r.seed, jobs, sched, r.confidence, r.prior_alpha, r.prior_beta
        );
    } else {
        println!(
            "bayes-bisect Monte-Carlo benchmark | M={} commits | trials={}/rate | seed={} | conf={:.3} | Beta({:.1},{:.1})",
            r.commits, r.trials_per_rate, r.seed, r.confidence, r.prior_alpha, r.prior_beta
        );
    }
    println!(
        "{:>7} {:>5} {:>5} {:>7} {:>18} {:>7} {:>8} {:>7} {:>8} {:>7} {:>8} {:>8}",
        "p",
        "N_fix",
        "N_orc",
        "FanoLB",
        "Bayes mean(p10-90)",
        "ByErr%",
        "Fix-ES",
        "FxErr%",
        "Orc-ES",
        "OrErr%",
        "OrcFull",
        "Spd(Fix)"
    );
    println!("{}", "-".repeat(112));
    for row in &r.rates {
        let bayes_col = format!(
            "{:.1} ({:.0}-{:.0})",
            row.bayes_mean_runs, row.bayes_p10_runs, row.bayes_p90_runs
        );
        println!(
            "{:>7.4} {:>5} {:>5} {:>7.1} {:>18} {:>6.2}% {:>8.1} {:>6.2}% {:>8.1} {:>6.2}% {:>8.1} {:>7.2}x",
            row.rate,
            row.repeat_n_fixed,
            row.repeat_n_oracle,
            row.shannon_lower_bound,
            bayes_col,
            row.bayes_false_id_rate * 100.0,
            row.repeat_fixed_es_mean_runs,
            row.repeat_fixed_es_false_id_rate * 100.0,
            row.repeat_oracle_es_mean_runs,
            row.repeat_oracle_es_false_id_rate * 100.0,
            row.repeat_oracle_full_mean_runs,
            row.speedup_vs_fixed_es
        );
    }
    println!("{}", "-".repeat(112));
    println!(
        "Aggregate speedup vs unknown-p repeat-N (early-stop, N={}): {:.2}x geomean ({:.2}x mean)",
        r.rates.first().map(|x| x.repeat_n_fixed).unwrap_or(0),
        r.geomean_speedup_vs_fixed_es,
        r.mean_speedup_vs_fixed_es
    );
    println!(
        "Aggregate speedup vs oracle-p repeat-N: {:.2}x (early-stop), {:.2}x (full-N) | false-ID avg: Bayes {:.2}% vs Fix-ES {:.2}% (max {:.2}% / {:.2}%)",
        r.geomean_speedup_vs_oracle_es,
        r.geomean_speedup_vs_oracle_full,
        r.mean_bayes_false_id_rate * 100.0,
        r.mean_fixed_es_false_id_rate * 100.0,
        r.max_bayes_false_id_rate * 100.0,
        r.max_fixed_es_false_id_rate * 100.0
    );
    if let (Some(jobs), Some(sched)) = (r.jobs, r.scheduler) {
        let mean_waves: f64 = r
            .rates
            .iter()
            .filter_map(|x| x.bayes_mean_waves)
            .sum::<f64>()
            / (r.rates.len().max(1) as f64);
        let mean_over: f64 = r
            .rates
            .iter()
            .filter_map(|x| x.bayes_overshoot_ratio)
            .sum::<f64>()
            / (r.rates.len().max(1) as f64);
        println!(
            "Parallel summary (jobs={jobs}, scheduler={sched}): avg waves={mean_waves:.1} | avg overshoot vs sequential={mean_over:.3}x"
        );
    }
}
