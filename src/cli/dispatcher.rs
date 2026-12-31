//! Asynchronous channel-driven worktree dispatcher with early-stop straggler cancellation
//! and lockstep deterministic wave dispatcher.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

use crate::git::worktree_pool::WorktreePool;
use crate::math::scheduler::{
    derive_probe_seed, plan_batch, plan_next_async_probe, LookaheadEngine,
};
use crate::math::{PosteriorError, SchedulerKind, StepRecommendation};
use crate::runner::exec::{
    run_command_in_dir_with_options, RunConfig, RunExecOptions, RunOutcome, RunResult,
    DEFAULT_MAX_OUTPUT_BYTES,
};
use crate::runner::signals::is_interrupted;

use super::args::RunArgs;
use super::display::print_step_line_dist;
use super::journal::JournalWriter;
use super::report::{BisectStatus, TrialRecord};

/// Result returned by async or wave parallel bisection dispatch.
#[derive(Clone, Copy, Debug)]
pub struct DispatchOutcome {
    pub status: BisectStatus,
    pub cancelled_runs: usize,
}

/// Trait unifying single-fault and multi-fault engines inside the dispatcher.
pub trait BisectDispatchEngine: LookaheadEngine {
    fn mark_untestable(&mut self, commit_idx: usize) -> Result<(), PosteriorError>;
    fn posterior_distribution(&self) -> &[f64];
}

impl BisectDispatchEngine for crate::math::PosteriorEngine {
    fn mark_untestable(&mut self, commit_idx: usize) -> Result<(), PosteriorError> {
        crate::math::PosteriorEngine::mark_untestable(self, commit_idx)
    }
    fn posterior_distribution(&self) -> &[f64] {
        crate::math::PosteriorEngine::posterior_distribution(self)
    }
}

impl BisectDispatchEngine for crate::math::MultiFaultEngine {
    fn mark_untestable(&mut self, commit_idx: usize) -> Result<(), PosteriorError> {
        crate::math::MultiFaultEngine::mark_untestable(self, commit_idx)
    }
    fn posterior_distribution(&self) -> &[f64] {
        crate::math::MultiFaultEngine::posterior_distribution(self)
    }
}

struct WorkerJob {
    step_ticket: u64,
    commit_idx: usize,
    commit_oid: String,
    probe_seed: u64,
}

struct WorkerResult {
    slot: usize,
    job: WorkerJob,
    run: Result<RunResult, String>,
}

/// Builds the deterministic `BAYES_BISECT_*` child environment variables for a probe.
pub fn build_probe_env(
    base_seed: u64,
    step_ticket: u64,
    commit_idx: usize,
    commit_oid: &str,
    slot: usize,
) -> (u64, Vec<(String, String)>) {
    let probe_seed = derive_probe_seed(base_seed, step_ticket, commit_idx as u64);
    let env = vec![
        ("BAYES_BISECT_SEED".to_owned(), probe_seed.to_string()),
        ("BAYES_BISECT_STEP".to_owned(), step_ticket.to_string()),
        ("BAYES_BISECT_COMMIT_IDX".to_owned(), commit_idx.to_string()),
        ("BAYES_BISECT_COMMIT_OID".to_owned(), commit_oid.to_owned()),
        ("BAYES_BISECT_SLOT".to_owned(), slot.to_string()),
    ];
    (probe_seed, env)
}

/// Executes parallel bisection asynchronously using a single coordinator thread and `K` scoped
/// worktree workers communicating over bounded `mpsc::sync_channel(1)` channels.
///
/// On convergence, exhaustion, contradiction, or interrupt, raises the shared cancellation flag,
/// drains in-flight workers (never recording `Cancelled` trials), and explicitly drops all
/// `SyncSender` handles before joining worker threads.
#[allow(clippy::too_many_arguments)]
pub fn execute_async_bisect<E: BisectDispatchEngine>(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut E,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
    effective_seed: u64,
    mut journal: Option<&mut JournalWriter>,
) -> Result<DispatchOutcome, String> {
    if engine.is_converged() {
        return Ok(DispatchOutcome {
            status: BisectStatus::Converged,
            cancelled_runs: 0,
        });
    }
    if *candidate_runs >= args.max_runs {
        return Ok(DispatchOutcome {
            status: BisectStatus::MaxRunsExhausted,
            cancelled_runs: 0,
        });
    }

    let k = args.jobs.min(pool.slot_count()).max(1);
    let program = &args.test_cmd[0];
    let cmd_args = &args.test_cmd[1..];
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut next_ticket = trials
        .iter()
        .map(|t| t.step as u64)
        .max()
        .unwrap_or(*candidate_runs as u64);

    let mut final_status = BisectStatus::MaxRunsExhausted;
    let mut cancelled_runs = 0usize;
    let mut first_err: Option<String> = None;

    thread::scope(|scope| {
        let (res_tx, res_rx) = mpsc::channel::<WorkerResult>();
        let mut job_txs: Vec<mpsc::SyncSender<WorkerJob>> = Vec::with_capacity(k);

        for slot in 0..k {
            let (job_tx, job_rx) = mpsc::sync_channel::<WorkerJob>(1);
            job_txs.push(job_tx);
            let res_tx_worker = res_tx.clone();
            let cancel_worker = Arc::clone(&cancel_flag);
            let timeout_ms = args.timeout_ms;
            let stress = args.stress;

            scope.spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if is_interrupted() {
                        let _ = res_tx_worker.send(WorkerResult {
                            slot,
                            job,
                            run: Ok(RunResult {
                                outcome: RunOutcome::Interrupted,
                                exit_code: None,
                                timed_out: false,
                                duration_ms: 0,
                                stdout: String::new(),
                                stderr: String::new(),
                            }),
                        });
                        continue;
                    }
                    if cancel_worker.load(Ordering::Acquire) {
                        let _ = res_tx_worker.send(WorkerResult {
                            slot,
                            job,
                            run: Ok(RunResult {
                                outcome: RunOutcome::Cancelled,
                                exit_code: None,
                                timed_out: false,
                                duration_ms: 0,
                                stdout: String::new(),
                                stderr: String::new(),
                            }),
                        });
                        continue;
                    }

                    let cfg = RunConfig {
                        timeout_ms,
                        stress,
                        core_id: slot,
                        max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
                    };
                    let (probe_seed, extra_env) = build_probe_env(
                        effective_seed,
                        job.step_ticket,
                        job.commit_idx,
                        &job.commit_oid,
                        slot,
                    );
                    let opts = RunExecOptions {
                        extra_env: &extra_env,
                        jitter_seed: Some(probe_seed),
                        cancel: Some(cancel_worker.as_ref()),
                    };

                    let run = match pool.checkout_slot(slot, &job.commit_oid) {
                        Ok(dir) => {
                            run_command_in_dir_with_options(dir, program, cmd_args, &cfg, &opts)
                                .map_err(|e| e.to_string())
                        }
                        Err(e) => Err(e.to_string()),
                    };
                    let _ = res_tx_worker.send(WorkerResult { slot, job, run });
                }
            });
        }
        drop(res_tx);

        let mut idle_slots: VecDeque<usize> = (0..k).collect();
        let mut in_flight: Vec<(usize, usize)> = Vec::with_capacity(k);
        let mut stopping = false;
        let mut dispatch_step = 0u64;

        loop {
            if !stopping && is_interrupted() {
                final_status = BisectStatus::Interrupted;
                cancel_flag.store(true, Ordering::Release);
                stopping = true;
            }

            // Fill available worker slots using budgeted hedged lookahead.
            while !stopping && !idle_slots.is_empty() {
                let remaining = args
                    .max_runs
                    .saturating_sub(*candidate_runs + in_flight.len());
                if remaining == 0 {
                    break;
                }
                let in_flight_commits: Vec<usize> = in_flight.iter().map(|&(_, c)| c).collect();
                dispatch_step += 1;
                let next_rec = plan_next_async_probe(
                    engine,
                    args.scheduler,
                    &in_flight_commits,
                    k,
                    remaining,
                    args.min_batch_efficiency,
                    effective_seed,
                    dispatch_step,
                );
                let Some(rec) = next_rec else {
                    if in_flight.is_empty() {
                        final_status = if engine.is_converged() {
                            BisectStatus::Converged
                        } else {
                            BisectStatus::AllUntestable
                        };
                        stopping = true;
                    }
                    break;
                };
                let Some(slot) = idle_slots.pop_front() else {
                    break;
                };
                next_ticket += 1;
                let probe_seed =
                    derive_probe_seed(effective_seed, next_ticket, rec.commit_idx as u64);
                let job = WorkerJob {
                    step_ticket: next_ticket,
                    commit_idx: rec.commit_idx,
                    commit_oid: rec.commit_oid,
                    probe_seed,
                };
                if job_txs[slot].send(job).is_err() {
                    first_err = Some("worker channel unexpectedly closed".to_owned());
                    cancel_flag.store(true, Ordering::Release);
                    stopping = true;
                    break;
                }
                in_flight.push((slot, rec.commit_idx));
            }

            if in_flight.is_empty() {
                if !stopping {
                    final_status = if engine.is_converged() {
                        BisectStatus::Converged
                    } else if *candidate_runs >= args.max_runs {
                        BisectStatus::MaxRunsExhausted
                    } else {
                        BisectStatus::AllUntestable
                    };
                }
                break;
            }

            let Ok(wres) = res_rx.recv() else {
                first_err = Some("worker result channel disconnected".to_owned());
                break;
            };

            if let Some(pos) = in_flight.iter().position(|&(s, _)| s == wres.slot) {
                in_flight.remove(pos);
            }
            idle_slots.push_back(wres.slot);

            match wres.run {
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    cancel_flag.store(true, Ordering::Release);
                    stopping = true;
                }
                Ok(res) => {
                    let _ = wres.job.probe_seed;
                    if res.outcome == RunOutcome::Interrupted || is_interrupted() {
                        final_status = BisectStatus::Interrupted;
                        cancel_flag.store(true, Ordering::Release);
                        stopping = true;
                        continue;
                    }
                    if res.outcome == RunOutcome::Cancelled || stopping {
                        // Cancelled (or post-stop drained) probes are never recorded in trials/journal.
                        cancelled_runs += 1;
                        continue;
                    }

                    *candidate_runs += 1;
                    let update_res = match res.outcome {
                        RunOutcome::Skip => engine.mark_untestable(wres.job.commit_idx),
                        RunOutcome::Pass => engine.record_observation(wres.job.commit_idx, false),
                        RunOutcome::Fail | RunOutcome::Timeout => {
                            engine.record_observation(wres.job.commit_idx, true)
                        }
                        RunOutcome::Interrupted | RunOutcome::Cancelled => unreachable!(),
                    };
                    let terminal_err_status = match update_res {
                        Ok(()) => None,
                        Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                            Some(BisectStatus::GoodFailedZeroNoise)
                        }
                        Err(PosteriorError::AllCandidatesUntestable) => {
                            Some(BisectStatus::AllUntestable)
                        }
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(e.to_string());
                            }
                            cancel_flag.store(true, Ordering::Release);
                            stopping = true;
                            continue;
                        }
                    };

                    let (map_idx, map_prob) = engine.map_culprit();
                    let trial = TrialRecord {
                        step: wres.job.step_ticket as usize,
                        commit_idx: wres.job.commit_idx,
                        commit_oid: wres.job.commit_oid,
                        outcome: res.outcome,
                        exit_code: res.exit_code,
                        duration_ms: res.duration_ms,
                        map_culprit_idx: map_idx,
                        map_probability: map_prob,
                        entropy_bits: engine.entropy_bits(),
                    };
                    if let Some(writer) = journal.as_deref_mut() {
                        if let Err(e) = writer.append_trial(&trial) {
                            if first_err.is_none() {
                                first_err = Some(e.to_string());
                            }
                            cancel_flag.store(true, Ordering::Release);
                            stopping = true;
                            continue;
                        }
                    }
                    if !args.quiet {
                        print_step_line_dist(&trial, engine.posterior_distribution());
                    }
                    trials.push(trial);

                    if let Some(st) = terminal_err_status {
                        final_status = st;
                        cancel_flag.store(true, Ordering::Release);
                        stopping = true;
                    } else if engine.is_converged() {
                        final_status = BisectStatus::Converged;
                        cancel_flag.store(true, Ordering::Release);
                        stopping = true;
                    } else if *candidate_runs >= args.max_runs {
                        final_status = BisectStatus::MaxRunsExhausted;
                        cancel_flag.store(true, Ordering::Release);
                        stopping = true;
                    }
                }
            }
        }

        // Explicitly drop all SyncSender handles before thread::scope joins workers so no worker
        // blocks forever in `job_rx.recv()`.
        drop(job_txs);
    });

    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(DispatchOutcome {
        status: final_status,
        cancelled_runs,
    })
}

/// Executes parallel bisection in lockstep deterministic waves joined in canonical slot order.
///
/// Bit-for-bit deterministic for a given `--seed` when the child test command's outcome depends
/// only on the checked-out commit and injected `BAYES_BISECT_*` environment variables.
#[allow(clippy::too_many_arguments)]
pub fn execute_wave_bisect<E: BisectDispatchEngine>(
    args: &RunArgs,
    pool: &WorktreePool,
    engine: &mut E,
    trials: &mut Vec<TrialRecord>,
    candidate_runs: &mut usize,
    effective_seed: u64,
    mut journal: Option<&mut JournalWriter>,
) -> Result<DispatchOutcome, String> {
    let mut wave_step = 0u64;
    let mut next_ticket = trials
        .iter()
        .map(|t| t.step as u64)
        .max()
        .unwrap_or(*candidate_runs as u64);

    while *candidate_runs < args.max_runs {
        if is_interrupted() {
            return Ok(DispatchOutcome {
                status: BisectStatus::Interrupted,
                cancelled_runs: 0,
            });
        }
        if engine.is_converged() {
            return Ok(DispatchOutcome {
                status: BisectStatus::Converged,
                cancelled_runs: 0,
            });
        }
        wave_step += 1;
        let remaining = args.max_runs - *candidate_runs;
        let plan = plan_batch(
            engine,
            args.scheduler,
            args.jobs,
            remaining,
            args.min_batch_efficiency,
            effective_seed,
            wave_step,
        );
        let batch = plan.recommendations;
        if batch.is_empty() {
            return Ok(DispatchOutcome {
                status: BisectStatus::AllUntestable,
                cancelled_runs: 0,
            });
        }

        let tickets: Vec<u64> = (0..batch.len())
            .map(|_| {
                next_ticket += 1;
                next_ticket
            })
            .collect();
        let wave_results = execute_one_wave(args, pool, &batch, &tickets, effective_seed);

        for ((rec, ticket), outcome_res) in batch.into_iter().zip(tickets).zip(wave_results) {
            let res = outcome_res?;
            if res.outcome == RunOutcome::Interrupted {
                return Ok(DispatchOutcome {
                    status: BisectStatus::Interrupted,
                    cancelled_runs: 0,
                });
            }
            if res.outcome == RunOutcome::Cancelled {
                continue;
            }
            *candidate_runs += 1;
            let update_res = match res.outcome {
                RunOutcome::Skip => engine.mark_untestable(rec.commit_idx),
                RunOutcome::Pass => engine.record_observation(rec.commit_idx, false),
                RunOutcome::Fail | RunOutcome::Timeout => {
                    engine.record_observation(rec.commit_idx, true)
                }
                RunOutcome::Interrupted | RunOutcome::Cancelled => unreachable!(),
            };
            let terminal_err_status = match update_res {
                Ok(()) => None,
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    Some(BisectStatus::GoodFailedZeroNoise)
                }
                Err(PosteriorError::AllCandidatesUntestable) => Some(BisectStatus::AllUntestable),
                Err(e) => return Err(e.to_string()),
            };

            let (map_idx, map_prob) = engine.map_culprit();
            let trial = TrialRecord {
                step: ticket as usize,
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

            if let Some(st) = terminal_err_status {
                return Ok(DispatchOutcome {
                    status: st,
                    cancelled_runs: 0,
                });
            }
        }

        if is_interrupted() {
            return Ok(DispatchOutcome {
                status: BisectStatus::Interrupted,
                cancelled_runs: 0,
            });
        }
        if engine.is_converged() {
            return Ok(DispatchOutcome {
                status: BisectStatus::Converged,
                cancelled_runs: 0,
            });
        }
    }

    Ok(DispatchOutcome {
        status: BisectStatus::MaxRunsExhausted,
        cancelled_runs: 0,
    })
}

fn execute_one_wave(
    args: &RunArgs,
    pool: &WorktreePool,
    batch: &[StepRecommendation],
    tickets: &[u64],
    effective_seed: u64,
) -> Vec<Result<RunResult, String>> {
    let program = &args.test_cmd[0];
    let cmd_args = &args.test_cmd[1..];
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(batch.len());
        for (slot, (rec, &ticket)) in batch.iter().zip(tickets.iter()).enumerate() {
            let oid = rec.commit_oid.as_str();
            let commit_idx = rec.commit_idx;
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
                let (probe_seed, extra_env) =
                    build_probe_env(effective_seed, ticket, commit_idx, oid, slot);
                let opts = RunExecOptions {
                    extra_env: &extra_env,
                    jitter_seed: Some(probe_seed),
                    cancel: None,
                };
                run_command_in_dir_with_options(dir, program, cmd_args, &cfg, &opts)
                    .map_err(|e| e.to_string())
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

/// Convenience helper for checking whether `SchedulerKind` is adaptive (for callers).
pub fn is_adaptive(kind: SchedulerKind) -> bool {
    kind == SchedulerKind::Adaptive
}
