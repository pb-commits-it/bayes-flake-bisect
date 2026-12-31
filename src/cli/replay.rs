//! Offline audit log and JSONL journal replay with prior/model sensitivity inspection
//! (`bayes-bisect replay-log`).

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

use crate::math::{
    CommitDag, FaultModel, MultiFaultConfig, MultiFaultEngine, PosteriorEngine, PosteriorError,
    PriorConfig,
};
use crate::runner::RunOutcome;

use super::args::ReplayLogArgs;
use super::display::{print_summary, render_sparkline};
use super::drift::evaluate_inline_drift_gate;
use super::export::{write_junit_xml, write_posterior_curve_json, write_sarif_json};
use super::journal::{looks_like_journal, parse_and_verify_bytes};
use super::report::{
    build_multi_fault_report, build_report, status_exit_code, validate_report_schema,
    write_report_json, BisectReport, BisectStatus, TrialRecord, MAX_REPORT_BYTES,
};

/// Loads either a JSON audit report or a hash-chained JSONL session journal strictly read-only.
pub fn load_report_or_journal_readonly(
    path: &Path,
    recover_truncated: bool,
) -> Result<(BisectReport, usize), String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut raw = Vec::new();
    file.take(MAX_REPORT_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.len() as u64 > MAX_REPORT_BYTES {
        return Err(format!(
            "input file {} exceeds safety cap of {} bytes",
            path.display(),
            MAX_REPORT_BYTES
        ));
    }

    if looks_like_journal(&raw) {
        let parsed = parse_and_verify_bytes(&raw, recover_truncated)
            .map_err(|e| format!("journal verification failed for {}: {e}", path.display()))?;
        let truncated = parsed.truncated_tail_bytes;
        let report = parsed.into_replay_report()?;
        Ok((report, truncated))
    } else {
        let report: BisectReport = serde_json::from_slice(&raw)
            .map_err(|e| format!("invalid audit report JSON in {}: {e}", path.display()))?;
        validate_report_schema(&report)?;
        Ok((report, 0))
    }
}

pub fn execute_replay(args: &ReplayLogArgs) -> ExitCode {
    let (saved, truncated_tail_bytes) =
        match load_report_or_journal_readonly(&args.report_path, args.recover_truncated) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
    if truncated_tail_bytes > 0 {
        eprintln!(
            "warning: ignored {truncated_tail_bytes} unterminated trailing bytes in read-only replay"
        );
    }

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

    let (mut report, posterior_vec) = if effective_model == FaultModel::Single {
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
                RunOutcome::Cancelled => {
                    eprintln!("error: unexpected cancelled trial in audit log");
                    return ExitCode::from(1);
                }
            };
            let terminal_err = match update_res {
                Ok(()) => None,
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    Some(BisectStatus::GoodFailedZeroNoise)
                }
                Err(PosteriorError::AllCandidatesUntestable) => Some(BisectStatus::AllUntestable),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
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
            if let Some(st) = terminal_err {
                status = st;
                break;
            }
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
        let r = build_report(
            &engine,
            &subjects,
            status,
            saved.stress,
            saved.jobs,
            candidate_runs,
            replayed_trials,
        );
        (r, engine.posterior_distribution().to_vec())
    } else {
        let mut engine =
            match MultiFaultEngine::new(dag, MultiFaultConfig::new(effective_model, prior)) {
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
                RunOutcome::Cancelled => {
                    eprintln!("error: unexpected cancelled trial in audit log");
                    return ExitCode::from(1);
                }
            };
            let terminal_err = match update_res {
                Ok(()) => None,
                Err(PosteriorError::ZeroNoiseContradiction { .. }) => {
                    Some(BisectStatus::GoodFailedZeroNoise)
                }
                Err(PosteriorError::AllCandidatesUntestable) => Some(BisectStatus::AllUntestable),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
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
            if let Some(st) = terminal_err {
                status = st;
                break;
            }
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
        let r = build_multi_fault_report(
            &engine,
            &subjects,
            status,
            saved.stress,
            saved.jobs,
            candidate_runs,
            replayed_trials,
        );
        (r, engine.posterior_distribution().to_vec())
    };

    report.session_id = saved.session_id;
    report.journal_head_hash = saved.journal_head_hash;
    report.seed = saved.seed;
    report.scheduler = saved.scheduler;
    report.dispatch = saved.dispatch;
    report.cancelled_runs = saved.cancelled_runs;

    print_summary(&report);
    if let Some(head) = &report.journal_head_hash {
        println!("journal_head_hash={head}");
    }

    let drift = if report.status == BisectStatus::Converged {
        if let Some(max_rate) = args.drift_max_rate {
            match evaluate_inline_drift_gate(&report, max_rate, args.drift_confidence) {
                Ok(d) => {
                    println!(
                        "  drift-gate: {} (P(p1 > {:.4}) = {:.6}, threshold {:.4})",
                        d.verdict, max_rate, d.breach_probability, d.gate_confidence
                    );
                    Some(d)
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    if let Some(path) = &args.json_out {
        if let Err(e) = write_report_json(path, &report) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(path) = &args.junit_out {
        if let Err(e) = write_junit_xml(path, &report, drift.as_ref()) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(path) = &args.sarif_out {
        if let Err(e) = write_sarif_json(path, &report, drift.as_ref()) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(path) = &args.posterior_curve_out {
        if let Err(e) = write_posterior_curve_json(path, &report, &posterior_vec) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }

    if report.status != BisectStatus::Converged {
        return status_exit_code(report.status);
    }
    if drift.as_ref().is_some_and(|d| d.breached) {
        ExitCode::from(4)
    } else {
        ExitCode::SUCCESS
    }
}
