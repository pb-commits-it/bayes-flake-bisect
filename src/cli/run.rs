//! Live parallel Bayesian bisection orchestration (`bayes-bisect run`), with durable
//! crash-safe JSONL session journaling and `--resume` support.

use std::process::ExitCode;
use std::thread;

use crate::git::dag::{load_commit_dag, load_commit_subjects, repo_toplevel};
use crate::git::worktree_pool::WorktreePool;
use crate::math::{
    CommitDag, FaultModel, MultiFaultConfig, MultiFaultEngine, PosteriorEngine, PosteriorError,
    PriorConfig, StepRecommendation,
};
use crate::runner::exec::{
    run_command_in_dir, RunConfig, RunOutcome, RunResult, DEFAULT_MAX_OUTPUT_BYTES,
};
use crate::runner::signals::{install_signal_handlers, is_interrupted};

use super::args::RunArgs;
use super::display::{print_step_line_dist, print_summary};
use super::journal::{
    dag_fingerprint, generate_session_id, validate_resume_header_match, JournalHeader,
    JournalSummary, JournalWriter,
};
use super::report::{
    build_multi_fault_report, build_report, signal_exit_code, status_exit_code, write_report_json,
    BisectReport, BisectStatus, CommitNode, TrialRecord,
};

enum ActiveEngine {
    Single(Box<PosteriorEngine>),
    Multi(Box<MultiFaultEngine>),
}

impl ActiveEngine {
    fn new(model: FaultModel, dag: CommitDag, prior: PriorConfig) -> Result<Self, PosteriorError> {
        if model == FaultModel::Single {
            Ok(Self::Single(Box::new(PosteriorEngine::new(dag, prior)?)))
        } else {
            Ok(Self::Multi(Box::new(MultiFaultEngine::new(
                dag,
                MultiFaultConfig::new(model, prior),
            )?)))
        }
    }

    fn is_multi(&self) -> bool {
        matches!(self, Self::Multi(_))
    }

    fn dag(&self) -> &CommitDag {
        match self {
            Self::Single(e) => e.dag(),
            Self::Multi(e) => e.dag(),
        }
    }

    fn record_observation(
        &mut self,
        commit_idx: usize,
        failed: bool,
    ) -> Result<(), PosteriorError> {
        match self {
            Self::Single(e) => e.record_observation(commit_idx, failed),
            Self::Multi(e) => e.record_observation(commit_idx, failed),
        }
    }

    fn mark_untestable(&mut self, commit_idx: usize) -> Result<(), PosteriorError> {
        match self {
            Self::Single(e) => e.mark_untestable(commit_idx),
            Self::Multi(e) => e.mark_untestable(commit_idx),
        }
    }

    fn map_culprit(&self) -> (usize, f64) {
        match self {
            Self::Single(e) => e.map_culprit(),
            Self::Multi(e) => e.map_culprit(),
        }
    }

    fn entropy_bits(&self) -> f64 {
        match self {
            Self::Single(e) => e.entropy_bits(),
            Self::Multi(e) => e.entropy_bits(),
        }
    }

    fn posterior_distribution(&self) -> &[f64] {
        match self {
            Self::Single(e) => e.posterior_distribution(),
            Self::Multi(e) => e.posterior_distribution(),
        }
    }

    fn is_converged(&self) -> bool {
        match self {
            Self::Single(e) => e.is_converged(),
            Self::Multi(e) => e.is_converged(),
        }
    }

    fn recommend_next_batch(&self, slots: usize) -> Vec<StepRecommendation> {
        match self {
            Self::Single(e) => e.recommend_next_batch(slots),
            Self::Multi(e) => e.recommend_next_batch(slots),
        }
    }

    fn build_report(
        &self,
        subjects: &[String],
        status: BisectStatus,
        args: &RunArgs,
        total_runs: usize,
        trials: Vec<TrialRecord>,
    ) -> BisectReport {
        match self {
            Self::Single(e) => build_report(
                e,
                subjects,
                status,
                args.stress,
                args.jobs,
                total_runs,
                trials,
            ),
            Self::Multi(e) => build_multi_fault_report(
                e,
                subjects,
                status,
                args.stress,
                args.jobs,
                total_runs,
                trials,
            ),
        }
    }

    fn dropped_models(&self) -> Vec<FaultModel> {
        match self {
            Self::Single(_) => Vec::new(),
            Self::Multi(e) => e.dropped_models().to_vec(),
        }
    }
}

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
    let dag_fp = dag_fingerprint(&dag);
    let subj_map = load_commit_subjects(&repo_root, &good_oid, &bad_oid);
    let subjects: Vec<String> = dag
        .oids()
        .iter()
        .map(|oid| subj_map.get(oid).cloned().unwrap_or_default())
        .collect();
    let commit_nodes: Vec<CommitNode> = (0..dag.len())
        .map(|idx| CommitNode {
            idx,
            oid: dag.oid(idx).to_owned(),
            parents: dag.parents(idx).to_vec(),
            subject: subjects.get(idx).cloned().unwrap_or_default(),
        })
        .collect();

    let mut engine = match ActiveEngine::new(args.model, dag, prior) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let mut journal_writer: Option<JournalWriter> = None;
    let mut trials: Vec<TrialRecord> = Vec::new();
    let mut candidate_runs = 0usize;
    let mut has_good_preflight = false;
    let mut has_bad_preflight = false;
    let mut pre_existing_terminal: Option<BisectStatus> = None;

    if let Some(resume_path) = &args.resume {
        let (writer, parsed) =
            match JournalWriter::open_for_resume(resume_path, args.recover_truncated) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
        if parsed.truncated_tail_bytes > 0 {
            eprintln!(
                "recovered truncated journal tail: discarded {} unterminated bytes",
                parsed.truncated_tail_bytes
            );
        }
        if let Err(e) = validate_resume_header_match(
            &parsed.header,
            &dag_fp,
            &good_oid,
            &bad_oid,
            &args.test_cmd,
            args.model,
            prior,
            args.timeout_ms,
            args.stress,
        ) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }

        // Sweep stale ephemeral worktrees registered in THIS repository before allocating a pool.
        let _ = WorktreePool::sweep_dead_pid_ephemeral_worktrees(&repo_root);

        // Replay persisted trials into the math engine.
        let mut replay_status = BisectStatus::MaxRunsExhausted;
        for t in parsed.trials {
            if t.step == 0 && t.commit_idx == 0 {
                has_good_preflight = true;
            }
            if t.step > 0 {
                candidate_runs += 1;
                has_bad_preflight = true;
            }
            let upd = match t.outcome {
                RunOutcome::Skip => engine.mark_untestable(t.commit_idx),
                RunOutcome::Pass => engine.record_observation(t.commit_idx, false),
                RunOutcome::Fail | RunOutcome::Timeout => {
                    engine.record_observation(t.commit_idx, true)
                }
                RunOutcome::Interrupted => {
                    replay_status = BisectStatus::Interrupted;
                    trials.push(t);
                    break;
                }
            };
            trials.push(t);
            match upd {
                Ok(()) => {}
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    replay_status = BisectStatus::GoodFailedZeroNoise;
                    break;
                }
                Err(PosteriorError::AllCandidatesUntestable) => {
                    replay_status = BisectStatus::AllUntestable;
                    break;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        if replay_status == BisectStatus::MaxRunsExhausted && engine.is_converged() {
            replay_status = BisectStatus::Converged;
        }

        if let Some(last_sum) = &parsed.last_summary {
            match last_sum.status {
                BisectStatus::Converged
                | BisectStatus::GoodFailedZeroNoise
                | BisectStatus::AllUntestable => {
                    pre_existing_terminal = Some(last_sum.status);
                }
                BisectStatus::MaxRunsExhausted | BisectStatus::Interrupted => {
                    if args.max_runs <= candidate_runs
                        || matches!(
                            replay_status,
                            BisectStatus::Converged
                                | BisectStatus::GoodFailedZeroNoise
                                | BisectStatus::AllUntestable
                        )
                    {
                        pre_existing_terminal = Some(
                            if matches!(
                                replay_status,
                                BisectStatus::Converged
                                    | BisectStatus::GoodFailedZeroNoise
                                    | BisectStatus::AllUntestable
                            ) {
                                replay_status
                            } else {
                                last_sum.status
                            },
                        );
                    }
                }
            }
        } else if matches!(
            replay_status,
            BisectStatus::Converged
                | BisectStatus::GoodFailedZeroNoise
                | BisectStatus::AllUntestable
        ) {
            let mut w = writer;
            let report = finalize_with_journal(
                &engine,
                &subjects,
                replay_status,
                args,
                candidate_runs,
                trials,
                Some(&mut w),
                true,
            );
            return emit_final_report(args, report);
        }

        journal_writer = Some(writer);
    } else if let Some(journal_path) = &args.journal {
        let header = JournalHeader {
            session_id: generate_session_id(&dag_fp),
            dag_fingerprint: dag_fp,
            good_oid: good_oid.clone(),
            bad_oid: bad_oid.clone(),
            test_cmd: args.test_cmd.clone(),
            fault_model: args.model,
            prior,
            timeout_ms: args.timeout_ms,
            stress: args.stress,
            jobs: args.jobs,
            commits: commit_nodes,
        };
        match JournalWriter::create_new(journal_path, &header) {
            Ok(w) => journal_writer = Some(w),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    if let Some(term_status) = pre_existing_terminal {
        let report = finalize_with_journal(
            &engine,
            &subjects,
            term_status,
            args,
            candidate_runs,
            trials,
            journal_writer.as_mut(),
            false,
        );
        return emit_final_report(args, report);
    }

    let pool = match WorktreePool::new(&repo_root, args.jobs, &bad_oid) {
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

    let mut status = BisectStatus::MaxRunsExhausted;
    if !has_good_preflight {
        status = match run_good_preflight(
            args,
            &pool,
            &mut engine,
            &mut trials,
            journal_writer.as_mut(),
        ) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
    }

    if status == BisectStatus::MaxRunsExhausted && engine.is_multi() && !has_bad_preflight {
        status = match run_bad_tip_preflight(
            args,
            &pool,
            &mut engine,
            &mut trials,
            &mut candidate_runs,
            journal_writer.as_mut(),
        ) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
    }

    if status == BisectStatus::MaxRunsExhausted {
        match run_bisect_waves(
            args,
            &pool,
            &mut engine,
            &mut trials,
            &mut candidate_runs,
            journal_writer.as_mut(),
        ) {
            Ok(s) => status = s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    drop(pool);
    let report = finalize_with_journal(
        &engine,
        &subjects,
        status,
        args,
        candidate_runs,
        trials,
        journal_writer.as_mut(),
        true,
    );
    emit_final_report(args, report)
}

#[allow(clippy::too_many_arguments)]
fn finalize_with_journal(
    engine: &ActiveEngine,
    subjects: &[String],
    status: BisectStatus,
    args: &RunArgs,
    candidate_runs: usize,
    trials: Vec<TrialRecord>,
    journal: Option<&mut JournalWriter>,
    write_summary_record: bool,
) -> Result<BisectReport, String> {
    let mut report = engine.build_report(subjects, status, args, candidate_runs, trials);
    if let Some(writer) = journal {
        if write_summary_record {
            let summary = JournalSummary {
                status: report.status,
                total_runs: report.total_runs,
                culprit_idx: report.culprit_idx,
                culprit_oid: report.culprit_oid.clone(),
                culprit_probability: report.culprit_probability,
                final_entropy_bits: report.final_entropy_bits,
                dropped_models: engine.dropped_models(),
                multi_fault: report.multi_fault.clone(),
            };
            writer.append_summary(&summary).map_err(|e| e.to_string())?;
        }
        report.session_id = Some(writer.session_id().to_owned());
        report.journal_head_hash = Some(writer.head_hash().to_owned());
    }
    Ok(report)
}

fn emit_final_report(args: &RunArgs, report_res: Result<BisectReport, String>) -> ExitCode {
    let report = match report_res {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    print_summary(&report);
    if let Some(head) = &report.journal_head_hash {
        println!("journal_head_hash={head}");
    }
    if let Some(path) = &args.json_out {
        if let Err(e) = write_report_json(path, &report) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    status_exit_code(report.status)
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
    engine: &mut ActiveEngine,
    trials: &mut Vec<TrialRecord>,
    journal: Option<&mut JournalWriter>,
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
            let contradiction = match engine.record_observation(0, failed) {
                Ok(()) => false,
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => true,
                Err(e) => return Err(e.to_string()),
            };
            let (map_idx, map_prob) = engine.map_culprit();
            let trial = TrialRecord {
                step: 0,
                commit_idx: 0,
                commit_oid: good_oid,
                outcome: res.outcome,
                exit_code: res.exit_code,
                duration_ms: res.duration_ms,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: engine.entropy_bits(),
            };
            if let Some(writer) = journal {
                writer.append_trial(&trial).map_err(|e| e.to_string())?;
            }
            trials.push(trial);
            Ok(if contradiction {
                BisectStatus::GoodFailedZeroNoise
            } else {
                BisectStatus::MaxRunsExhausted
            })
        }
    }
}

fn run_bad_tip_preflight(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut ActiveEngine,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
    journal: Option<&mut JournalWriter>,
) -> Result<BisectStatus, String> {
    if *candidate_runs >= args.max_runs {
        return Ok(BisectStatus::MaxRunsExhausted);
    }
    let bad_idx = engine.dag().len() - 1;
    let bad_oid = engine.dag().oid(bad_idx).to_owned();
    let slot_dir = pool.checkout_slot(0, &bad_oid).map_err(|e| e.to_string())?;
    let cfg = RunConfig {
        timeout_ms: args.timeout_ms,
        stress: args.stress,
        core_id: 0,
        max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
    };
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
    if let Some(writer) = journal {
        writer.append_trial(&trial).map_err(|e| e.to_string())?;
    }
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
    engine: &mut ActiveEngine,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
    mut journal: Option<&mut JournalWriter>,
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
            if let Some(writer) = journal.as_deref_mut() {
                writer.append_trial(&trial).map_err(|e| e.to_string())?;
            }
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
