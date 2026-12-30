//! Offline audit log replay and prior/model sensitivity inspection (`bayes-bisect replay-log`).

use std::process::ExitCode;

use crate::math::{
    CommitDag, FaultModel, MultiFaultConfig, MultiFaultEngine, PosteriorEngine, PosteriorError,
    PriorConfig,
};
use crate::runner::RunOutcome;

use super::args::ReplayLogArgs;
use super::display::{print_summary, render_sparkline};
use super::report::{
    build_multi_fault_report, build_report, read_report_json, status_exit_code, write_report_json,
    BisectStatus, TrialRecord,
};

pub fn execute_replay(args: &ReplayLogArgs) -> ExitCode {
    let saved = match read_report_json(&args.report_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let prior = PriorConfig {
        culprit_alpha: args.prior_alpha.unwrap_or(saved.prior.culprit_alpha),
        culprit_beta: args.prior_beta.unwrap_or(saved.prior.culprit_beta),
        background_noise: args.noise_prior.or(saved.prior.background_noise),
        confidence_stop: args.confidence.unwrap_or(saved.prior.confidence_stop),
    };
    if let Err(e) = prior.validate() {
        eprintln!("error: {e}");
        return ExitCode::from(1);
    }

    let effective_model = args
        .model
        .or(saved.fault_model)
        .unwrap_or(FaultModel::Single);

    let oids: Vec<String> = saved.commits.iter().map(|c| c.oid.clone()).collect();
    let parents: Vec<Vec<usize>> = saved.commits.iter().map(|c| c.parents.clone()).collect();
    let subjects: Vec<String> = saved.commits.iter().map(|c| c.subject.clone()).collect();
    let dag = match CommitDag::from_parents(oids, parents) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: invalid commit graph in report: {e}");
            return ExitCode::from(1);
        }
    };

    if effective_model == FaultModel::Single {
        let mut engine = match PosteriorEngine::new(dag, prior) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };

        let mut status = BisectStatus::MaxRunsExhausted;
        let mut replayed_trials = Vec::with_capacity(saved.trials.len());
        let mut candidate_runs = 0usize;

        for t in &saved.trials {
            let update_res = match t.outcome {
                RunOutcome::Skip => engine.mark_untestable(t.commit_idx),
                RunOutcome::Pass => engine.record_observation(t.commit_idx, false),
                RunOutcome::Fail | RunOutcome::Timeout => {
                    engine.record_observation(t.commit_idx, true)
                }
                RunOutcome::Interrupted => {
                    status = BisectStatus::Interrupted;
                    break;
                }
            };
            match update_res {
                Ok(()) => {}
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    status = BisectStatus::GoodFailedZeroNoise;
                    break;
                }
                Err(PosteriorError::AllCandidatesUntestable) => {
                    status = BisectStatus::AllUntestable;
                    break;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
            if t.step > 0 {
                candidate_runs += 1;
            }
            let (map_idx, map_prob) = engine.map_culprit();
            replayed_trials.push(TrialRecord {
                step: t.step,
                commit_idx: t.commit_idx,
                commit_oid: t.commit_oid.clone(),
                outcome: t.outcome,
                exit_code: t.exit_code,
                duration_ms: t.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            });
        }

        if status == BisectStatus::MaxRunsExhausted && engine.is_converged() {
            status = BisectStatus::Converged;
        }

        let spark = render_sparkline(engine.posterior_distribution(), 40);
        println!(
            "Replayed {} events ({} candidate runs) | posterior: {}",
            replayed_trials.len(),
            candidate_runs,
            spark
        );
        let report = build_report(
            &engine,
            &subjects,
            status,
            saved.stress,
            saved.jobs,
            candidate_runs,
            replayed_trials,
        );
        print_summary(&report);

        if let Some(path) = &args.json_out {
            if let Err(e) = write_report_json(path, &report) {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
        return status_exit_code(status);
    }

    let mut engine = match MultiFaultEngine::new(dag, MultiFaultConfig::new(effective_model, prior))
    {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let mut status = BisectStatus::MaxRunsExhausted;
    let mut replayed_trials = Vec::with_capacity(saved.trials.len());
    let mut candidate_runs = 0usize;

    for t in &saved.trials {
        let update_res = match t.outcome {
            RunOutcome::Skip => engine.mark_untestable(t.commit_idx),
            RunOutcome::Pass => engine.record_observation(t.commit_idx, false),
            RunOutcome::Fail | RunOutcome::Timeout => engine.record_observation(t.commit_idx, true),
            RunOutcome::Interrupted => {
                status = BisectStatus::Interrupted;
                break;
            }
        };
        match update_res {
            Ok(()) => {}
            Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                status = BisectStatus::GoodFailedZeroNoise;
                break;
            }
            Err(PosteriorError::AllCandidatesUntestable) => {
                status = BisectStatus::AllUntestable;
                break;
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
        if t.step > 0 {
            candidate_runs += 1;
        }
        let (map_idx, map_prob) = engine.map_culprit();
        replayed_trials.push(TrialRecord {
            step: t.step,
            commit_idx: t.commit_idx,
            commit_oid: t.commit_oid.clone(),
            outcome: t.outcome,
            exit_code: t.exit_code,
            duration_ms: t.duration_ms,
            map_culprit_idx: map_idx,
            map_probability: map_prob,
            entropy_bits: engine.entropy_bits(),
        });
    }

    if status == BisectStatus::MaxRunsExhausted && engine.is_converged() {
        status = BisectStatus::Converged;
    }

    let spark = render_sparkline(engine.posterior_distribution(), 40);
    println!(
        "Replayed {} events ({} candidate runs, model={}) | posterior: {}",
        replayed_trials.len(),
        candidate_runs,
        effective_model,
        spark
    );
    let report = build_multi_fault_report(
        &engine,
        &subjects,
        status,
        saved.stress,
        saved.jobs,
        candidate_runs,
        replayed_trials,
    );
    print_summary(&report);

    if let Some(path) = &args.json_out {
        if let Err(e) = write_report_json(path, &report) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    status_exit_code(status)
}
