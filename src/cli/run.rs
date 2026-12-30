//! Live parallel Bayesian bisection orchestration (`bayes-bisect run`).

use std::process::ExitCode;
use std::thread;

use crate::git::dag::{load_commit_dag, load_commit_subjects, repo_toplevel};
use crate::git::worktree_pool::WorktreePool;
use crate::math::{
    FaultModel, MultiFaultConfig, MultiFaultEngine, PosteriorEngine, PosteriorError,
    StepRecommendation,
};
use crate::runner::exec::{
    run_command_in_dir, RunConfig, RunOutcome, RunResult, DEFAULT_MAX_OUTPUT_BYTES,
};
use crate::runner::signals::{install_signal_handlers, is_interrupted};

use super::args::RunArgs;
use super::display::{print_step_line, print_step_line_dist, print_summary};
use super::report::{
    build_multi_fault_report, build_report, signal_exit_code, status_exit_code, write_report_json,
    BisectStatus, TrialRecord,
};

pub fn execute_run(args: &RunArgs) -> ExitCode {
    install_signal_handlers();
    let (prior, repo_root, dag) = match setup_inputs(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(1);
        }
    };
    let good_oid = dag.oid(0).to_owned();
    let bad_oid = dag.oid(dag.len() - 1).to_owned();
    let subj_map = load_commit_subjects(&repo_root, &good_oid, &bad_oid);
    let subjects: Vec<String> = dag
        .oids()
        .iter()
        .map(|oid| subj_map.get(oid).cloned().unwrap_or_default())
        .collect();

    if args.model == FaultModel::Single {
        return execute_run_single(args, prior, &repo_root, dag, &bad_oid, &subjects);
    }
    execute_run_multi(args, prior, &repo_root, dag, &bad_oid, &subjects)
}

fn execute_run_single(
    args: &RunArgs,
    prior: crate::math::PriorConfig,
    repo_root: &std::path::Path,
    dag: crate::math::CommitDag,
    bad_oid: &str,
    subjects: &[String],
) -> ExitCode {
    let mut engine = match PosteriorEngine::new(dag, prior) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let pool = match WorktreePool::new(repo_root, args.jobs, bad_oid) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return if is_interrupted() {
                signal_exit_code()
            } else {
                ExitCode::from(1)
            };
        }
    };

    let mut trials = Vec::new();
    let mut status = match run_good_preflight(args, &pool, &mut engine, &mut trials) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let mut candidate_runs = 0usize;

    if status == BisectStatus::MaxRunsExhausted {
        match run_bisect_waves(args, &pool, &mut engine, &mut trials, &mut candidate_runs) {
            Ok(s) => status = s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    drop(pool);
    let report = build_report(
        &engine,
        subjects,
        status,
        args.stress,
        args.jobs,
        candidate_runs,
        trials,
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

fn execute_run_multi(
    args: &RunArgs,
    prior: crate::math::PriorConfig,
    repo_root: &std::path::Path,
    dag: crate::math::CommitDag,
    bad_oid: &str,
    subjects: &[String],
) -> ExitCode {
    let config = MultiFaultConfig::new(args.model, prior);
    let mut engine = match MultiFaultEngine::new(dag, config) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let pool = match WorktreePool::new(repo_root, args.jobs, bad_oid) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return if is_interrupted() {
                signal_exit_code()
            } else {
                ExitCode::from(1)
            };
        }
    };

    let mut trials = Vec::new();
    let mut candidate_runs = 0usize;
    let mut status =
        match run_multi_preflight(args, &pool, &mut engine, &mut trials, &mut candidate_runs) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };

    if status == BisectStatus::MaxRunsExhausted {
        match run_multi_waves(args, &pool, &mut engine, &mut trials, &mut candidate_runs) {
            Ok(s) => status = s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    drop(pool);
    let report = build_multi_fault_report(
        &engine,
        subjects,
        status,
        args.stress,
        args.jobs,
        candidate_runs,
        trials,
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

fn setup_inputs(
    args: &RunArgs,
) -> Result<
    (
        crate::math::PriorConfig,
        std::path::PathBuf,
        crate::math::CommitDag,
    ),
    String,
> {
    let prior = args.prior_config()?;
    let repo_root = repo_toplevel(&args.repo).map_err(|e| e.to_string())?;
    let dag = load_commit_dag(&repo_root, &args.good, &args.bad).map_err(|e| e.to_string())?;
    Ok((prior, repo_root, dag))
}

fn run_good_preflight(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut PosteriorEngine,
    trials: &mut Vec<TrialRecord>,
) -> Result<BisectStatus, String> {
    let good_oid = engine.dag().oid(0).to_owned();
    let slot_dir = pool
        .checkout_slot(0, &good_oid)
        .map_err(|e| e.to_string())?;
    let cfg = RunConfig {
        timeout_ms: args.timeout_ms,
        stress: args.stress,
        core_id: 0,
        max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
    };
    let res = run_command_in_dir(slot_dir, &args.test_cmd[0], &args.test_cmd[1..], &cfg)
        .map_err(|e| e.to_string())?;
    match res.outcome {
        RunOutcome::Interrupted => Ok(BisectStatus::Interrupted),
        RunOutcome::Skip => Ok(BisectStatus::MaxRunsExhausted),
        RunOutcome::Pass | RunOutcome::Fail | RunOutcome::Timeout => {
            let failed = matches!(res.outcome, RunOutcome::Fail | RunOutcome::Timeout);
            let contradiction = matches!(
                engine.record_observation(0, failed),
                Err(PosteriorError::ZeroNoiseContradiction { .. })
            );
            let (map_idx, map_prob) = engine.map_culprit();
            trials.push(TrialRecord {
                step: 0,
                commit_idx: 0,
                commit_oid: good_oid,
                outcome: res.outcome,
                exit_code: res.exit_code,
                duration_ms: res.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            });
            Ok(if contradiction {
                BisectStatus::GoodFailedZeroNoise
            } else {
                BisectStatus::MaxRunsExhausted
            })
        }
    }
}

/// Multi-fault preflight: probes `good` (idx 0, step 0) AND `bad` tip (idx M, step 1)
/// so the unprobed tail block starts empty and multi-fault regimes become identifiable.
fn run_multi_preflight(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut MultiFaultEngine,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
) -> Result<BisectStatus, String> {
    let cfg = RunConfig {
        timeout_ms: args.timeout_ms,
        stress: args.stress,
        core_id: 0,
        max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
    };

    // 1. Good preflight (commit 0, step 0).
    let good_oid = engine.dag().oid(0).to_owned();
    let slot_dir = pool
        .checkout_slot(0, &good_oid)
        .map_err(|e| e.to_string())?;
    let res = run_command_in_dir(slot_dir, &args.test_cmd[0], &args.test_cmd[1..], &cfg)
        .map_err(|e| e.to_string())?;
    match res.outcome {
        RunOutcome::Interrupted => return Ok(BisectStatus::Interrupted),
        RunOutcome::Skip => {}
        RunOutcome::Pass | RunOutcome::Fail | RunOutcome::Timeout => {
            let failed = matches!(res.outcome, RunOutcome::Fail | RunOutcome::Timeout);
            let contradiction = match engine.record_observation(0, failed) {
                Ok(()) => false,
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => true,
                Err(e) => return Err(e.to_string()),
            };
            let (map_idx, map_prob) = engine.map_culprit();
            trials.push(TrialRecord {
                step: 0,
                commit_idx: 0,
                commit_oid: good_oid,
                outcome: res.outcome,
                exit_code: res.exit_code,
                duration_ms: res.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            });
            if contradiction {
                return Ok(BisectStatus::GoodFailedZeroNoise);
            }
        }
    }

    if *candidate_runs >= args.max_runs {
        return Ok(BisectStatus::MaxRunsExhausted);
    }

    // 2. Bad-tip preflight (commit M, step 1 candidate run).
    let bad_idx = engine.dag().len() - 1;
    let bad_oid = engine.dag().oid(bad_idx).to_owned();
    let slot_dir = pool.checkout_slot(0, &bad_oid).map_err(|e| e.to_string())?;
    let res = run_command_in_dir(slot_dir, &args.test_cmd[0], &args.test_cmd[1..], &cfg)
        .map_err(|e| e.to_string())?;
    if res.outcome == RunOutcome::Interrupted || is_interrupted() {
        return Ok(BisectStatus::Interrupted);
    }
    *candidate_runs += 1;
    let update_res = match res.outcome {
        RunOutcome::Skip => engine.mark_untestable(bad_idx),
        RunOutcome::Pass => engine.record_observation(bad_idx, false),
        RunOutcome::Fail | RunOutcome::Timeout => engine.record_observation(bad_idx, true),
        RunOutcome::Interrupted => unreachable!(),
    };
    match update_res {
        Ok(()) => {}
        Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
            return Ok(BisectStatus::GoodFailedZeroNoise);
        }
        Err(PosteriorError::AllCandidatesUntestable) => {
            return Ok(BisectStatus::AllUntestable);
        }
        Err(e) => return Err(e.to_string()),
    }
    let (map_idx, map_prob) = engine.map_culprit();
    let trial = TrialRecord {
        step: *candidate_runs,
        commit_idx: bad_idx,
        commit_oid: bad_oid,
        outcome: res.outcome,
        exit_code: res.exit_code,
        duration_ms: res.duration_ms,
        map_culprit_idx: map_idx,
        map_probability: map_prob,
        entropy_bits: engine.entropy_bits(),
    };
    if !args.quiet {
        print_step_line_dist(&trial, engine.posterior_distribution());
    }
    trials.push(trial);

    if engine.is_converged() {
        Ok(BisectStatus::Converged)
    } else {
        Ok(BisectStatus::MaxRunsExhausted)
    }
}

fn run_bisect_waves(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut PosteriorEngine,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
) -> Result<BisectStatus, String> {
    while *candidate_runs < args.max_runs {
        if is_interrupted() {
            return Ok(BisectStatus::Interrupted);
        }
        if engine.is_converged() {
            return Ok(BisectStatus::Converged);
        }
        let wave_slots = args.jobs.min(args.max_runs - *candidate_runs);
        let batch = engine.recommend_next_batch(wave_slots);
        if batch.is_empty() {
            return Ok(BisectStatus::AllUntestable);
        }
        let wave_results = execute_wave(args, pool, &batch);
        for (rec, outcome_res) in batch.into_iter().zip(wave_results) {
            let res = outcome_res?;
            if res.outcome == RunOutcome::Interrupted || is_interrupted() {
                return Ok(BisectStatus::Interrupted);
            }
            *candidate_runs += 1;
            let update_res = match res.outcome {
                RunOutcome::Skip => engine.mark_untestable(rec.commit_idx),
                RunOutcome::Pass => engine.record_observation(rec.commit_idx, false),
                RunOutcome::Fail | RunOutcome::Timeout => {
                    engine.record_observation(rec.commit_idx, true)
                }
                RunOutcome::Interrupted => unreachable!(),
            };
            match update_res {
                Ok(()) => {}
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    return Ok(BisectStatus::GoodFailedZeroNoise);
                }
                Err(PosteriorError::AllCandidatesUntestable) => {
                    return Ok(BisectStatus::AllUntestable);
                }
                Err(e) => return Err(e.to_string()),
            }
            let (map_idx, map_prob) = engine.map_culprit();
            let trial = TrialRecord {
                step: *candidate_runs,
                commit_idx: rec.commit_idx,
                commit_oid: rec.commit_oid,
                outcome: res.outcome,
                exit_code: res.exit_code,
                duration_ms: res.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            };
            if !args.quiet {
                print_step_line(&trial, engine);
            }
            trials.push(trial);
        }
        if engine.is_converged() {
            return Ok(BisectStatus::Converged);
        }
    }
    Ok(BisectStatus::MaxRunsExhausted)
}

fn run_multi_waves(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut MultiFaultEngine,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
) -> Result<BisectStatus, String> {
    while *candidate_runs < args.max_runs {
        if is_interrupted() {
            return Ok(BisectStatus::Interrupted);
        }
        if engine.is_converged() {
            return Ok(BisectStatus::Converged);
        }
        let wave_slots = args.jobs.min(args.max_runs - *candidate_runs);
        let batch = engine.recommend_next_batch(wave_slots);
        if batch.is_empty() {
            return Ok(BisectStatus::AllUntestable);
        }
        let wave_results = execute_wave(args, pool, &batch);
        for (rec, outcome_res) in batch.into_iter().zip(wave_results) {
            let res = outcome_res?;
            if res.outcome == RunOutcome::Interrupted || is_interrupted() {
                return Ok(BisectStatus::Interrupted);
            }
            *candidate_runs += 1;
            let update_res = match res.outcome {
                RunOutcome::Skip => engine.mark_untestable(rec.commit_idx),
                RunOutcome::Pass => engine.record_observation(rec.commit_idx, false),
                RunOutcome::Fail | RunOutcome::Timeout => {
                    engine.record_observation(rec.commit_idx, true)
                }
                RunOutcome::Interrupted => unreachable!(),
            };
            match update_res {
                Ok(()) => {}
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    return Ok(BisectStatus::GoodFailedZeroNoise);
                }
                Err(PosteriorError::AllCandidatesUntestable) => {
                    return Ok(BisectStatus::AllUntestable);
                }
                Err(e) => return Err(e.to_string()),
            }
            let (map_idx, map_prob) = engine.map_culprit();
            let trial = TrialRecord {
                step: *candidate_runs,
                commit_idx: rec.commit_idx,
                commit_oid: rec.commit_oid,
                outcome: res.outcome,
                exit_code: res.exit_code,
                duration_ms: res.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            };
            if !args.quiet {
                print_step_line_dist(&trial, engine.posterior_distribution());
            }
            trials.push(trial);
        }
        if engine.is_converged() {
            return Ok(BisectStatus::Converged);
        }
    }
    Ok(BisectStatus::MaxRunsExhausted)
}

fn execute_wave(
    args: &RunArgs,
    pool: &WorktreePool,
    batch: &[StepRecommendation],
) -> Vec<Result<RunResult, String>> {
    let program = &args.test_cmd[0];
    let cmd_args = &args.test_cmd[1..];
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(batch.len());
        for (slot, rec) in batch.iter().enumerate() {
            let oid = rec.commit_oid.as_str();
            let cfg = RunConfig {
                timeout_ms: args.timeout_ms,
                stress: args.stress,
                core_id: slot,
                max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            };
            handles.push(scope.spawn(move || {
                if is_interrupted() {
                    return Ok(RunResult {
                        outcome: RunOutcome::Interrupted,
                        exit_code: None,
                        timed_out: false,
                        duration_ms: 0,
                        stdout: String::new(),
                        stderr: String::new(),
                    });
                }
                let dir = pool.checkout_slot(slot, oid).map_err(|e| e.to_string())?;
                run_command_in_dir(dir, program, cmd_args, &cfg).map_err(|e| e.to_string())
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("worker thread panicked".into()))
            })
            .collect()
    })
}
