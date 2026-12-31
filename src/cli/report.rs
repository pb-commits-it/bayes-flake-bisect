//! Structured JSON audit report schema, report builder, strict validation, and bounded I/O.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

use serde::{Deserialize, Serialize};

use crate::git::dag::validate_oid;
use crate::math::dag_model::MAX_LINEAR_NODES;
use crate::math::{
    DispatchMode, FaultModel, MultiFaultEngine, MultiFaultSummary, PosteriorEngine, PriorConfig,
    SchedulerKind,
};
use crate::runner::signals::last_signal;
use crate::runner::{RunOutcome, StressMode};

/// Hard cap (`64 MiB`) on replay-log input size to bound memory on untrusted JSON files.
pub const MAX_REPORT_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on replayed trials matching `--max-runs` (`100,000` + preflight step).
pub const MAX_REPLAY_TRIALS: usize = 100_001;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BisectStatus {
    Converged,
    MaxRunsExhausted,
    GoodFailedZeroNoise,
    AllUntestable,
    Interrupted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitNode {
    pub idx: usize,
    pub oid: String,
    pub parents: Vec<usize>,
    pub subject: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrialRecord {
    pub step: usize,
    pub commit_idx: usize,
    pub commit_oid: String,
    pub outcome: RunOutcome,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub map_culprit_idx: usize,
    pub map_probability: f64,
    pub entropy_bits: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CredibleCandidate {
    pub commit_idx: usize,
    pub commit_oid: String,
    pub probability: f64,
    pub subject: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BisectReport {
    pub schema_version: u32,
    pub status: BisectStatus,
    pub good_oid: String,
    pub bad_oid: String,
    pub prior: PriorConfig,
    pub stress: StressMode,
    pub jobs: usize,
    pub total_runs: usize,
    pub culprit_idx: Option<usize>,
    pub culprit_oid: Option<String>,
    pub culprit_probability: f64,
    pub final_entropy_bits: f64,
    pub ambiguous_skipped_oids: Vec<String>,
    pub top_credible: Vec<CredibleCandidate>,
    pub commits: Vec<CommitNode>,
    pub trials: Vec<TrialRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fault_model: Option<FaultModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_fault: Option<MultiFaultSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_head_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<SchedulerKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_runs: Option<usize>,
}

pub fn build_report(
    engine: &PosteriorEngine,
    subjects: &[String],
    status: BisectStatus,
    stress: StressMode,
    jobs: usize,
    total_runs: usize,
    trials: Vec<TrialRecord>,
) -> BisectReport {
    let dag = engine.dag();
    let (map_idx, map_prob) = engine.map_culprit();
    let top_credible = engine
        .top_k_credible(5)
        .into_iter()
        .map(|(idx, probability)| CredibleCandidate {
            commit_idx: idx,
            commit_oid: dag.oid(idx).to_owned(),
            probability,
            subject: subjects.get(idx).cloned().unwrap_or_default(),
        })
        .collect();
    let ambiguous_skipped_oids = engine
        .ambiguous_skipped_ancestors(map_idx)
        .into_iter()
        .map(|idx| dag.oid(idx).to_owned())
        .collect();
    let commits = (0..dag.len())
        .map(|idx| CommitNode {
            idx,
            oid: dag.oid(idx).to_owned(),
            parents: dag.parents(idx).to_vec(),
            subject: subjects.get(idx).cloned().unwrap_or_default(),
        })
        .collect();
    let culprit_found = matches!(status, BisectStatus::Converged);
    BisectReport {
        schema_version: 1,
        status,
        good_oid: dag.oid(0).to_owned(),
        bad_oid: dag.oid(dag.len() - 1).to_owned(),
        prior: engine.prior(),
        stress,
        jobs,
        total_runs,
        culprit_idx: culprit_found.then_some(map_idx),
        culprit_oid: culprit_found.then(|| dag.oid(map_idx).to_owned()),
        culprit_probability: map_prob,
        final_entropy_bits: engine.entropy_bits(),
        ambiguous_skipped_oids,
        top_credible,
        commits,
        trials,
        fault_model: None,
        multi_fault: None,
        session_id: None,
        journal_head_hash: None,
        seed: None,
        scheduler: None,
        dispatch: None,
        cancelled_runs: None,
    }
}

pub fn build_multi_fault_report(
    engine: &MultiFaultEngine,
    subjects: &[String],
    status: BisectStatus,
    stress: StressMode,
    jobs: usize,
    total_runs: usize,
    trials: Vec<TrialRecord>,
) -> BisectReport {
    let dag = engine.dag();
    let (map_idx, map_prob) = engine.map_culprit();
    let top_credible = engine
        .top_k_credible(5)
        .into_iter()
        .map(|(idx, probability)| CredibleCandidate {
            commit_idx: idx,
            commit_oid: dag.oid(idx).to_owned(),
            probability,
            subject: subjects.get(idx).cloned().unwrap_or_default(),
        })
        .collect();
    let ambiguous_skipped_oids = engine
        .ambiguous_skipped_ancestors(map_idx)
        .into_iter()
        .map(|idx| dag.oid(idx).to_owned())
        .collect();
    let commits = (0..dag.len())
        .map(|idx| CommitNode {
            idx,
            oid: dag.oid(idx).to_owned(),
            parents: dag.parents(idx).to_vec(),
            subject: subjects.get(idx).cloned().unwrap_or_default(),
        })
        .collect();
    let culprit_found = matches!(status, BisectStatus::Converged);
    let summary = engine.summary();
    BisectReport {
        schema_version: 1,
        status,
        good_oid: dag.oid(0).to_owned(),
        bad_oid: dag.oid(dag.len() - 1).to_owned(),
        prior: engine.prior(),
        stress,
        jobs,
        total_runs,
        culprit_idx: culprit_found.then_some(map_idx),
        culprit_oid: culprit_found.then(|| dag.oid(map_idx).to_owned()),
        culprit_probability: map_prob,
        final_entropy_bits: engine.entropy_bits(),
        ambiguous_skipped_oids,
        top_credible,
        commits,
        trials,
        fault_model: Some(engine.config().model),
        multi_fault: Some(summary),
        session_id: None,
        journal_head_hash: None,
        seed: None,
        scheduler: None,
        dispatch: None,
        cancelled_runs: None,
    }
}

pub fn status_exit_code(status: BisectStatus) -> ExitCode {
    match status {
        BisectStatus::Converged => ExitCode::SUCCESS,
        BisectStatus::MaxRunsExhausted => ExitCode::from(2),
        BisectStatus::GoodFailedZeroNoise => ExitCode::from(3),
        BisectStatus::AllUntestable => ExitCode::from(125),
        BisectStatus::Interrupted => signal_exit_code(),
    }
}

pub fn signal_exit_code() -> ExitCode {
    let sig = last_signal();
    if sig > 0 && sig < 128 {
        ExitCode::from(128 + sig as u8)
    } else {
        ExitCode::from(130)
    }
}

pub fn write_report_json(path: &Path, report: &BisectReport) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize audit report: {e}"))?;
    fs::write(path, json).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

pub fn validate_report_schema(report: &BisectReport) -> Result<(), String> {
    if report.schema_version != 1 {
        return Err(format!(
            "unsupported audit report schema_version {} (expected 1)",
            report.schema_version
        ));
    }
    report.prior.validate().map_err(|e| e.to_string())?;
    if report.commits.len() < 2 || report.commits.len() > MAX_LINEAR_NODES {
        return Err(format!(
            "audit report commit count {} out of bounds (2..={MAX_LINEAR_NODES})",
            report.commits.len()
        ));
    }
    if report.trials.len() > MAX_REPLAY_TRIALS {
        return Err(format!(
            "audit report trial count {} exceeds safety cap ({MAX_REPLAY_TRIALS})",
            report.trials.len()
        ));
    }
    validate_oid(&report.good_oid).map_err(|e| e.to_string())?;
    validate_oid(&report.bad_oid).map_err(|e| e.to_string())?;
    for (i, node) in report.commits.iter().enumerate() {
        if node.idx != i {
            return Err(format!(
                "commit entry at position {i} has mismatched idx {}",
                node.idx
            ));
        }
        validate_oid(&node.oid).map_err(|e| e.to_string())?;
    }
    if report.good_oid != report.commits[0].oid {
        return Err("report good_oid does not match commits[0].oid".to_owned());
    }
    if report.bad_oid != report.commits[report.commits.len() - 1].oid {
        return Err("report bad_oid does not match final commit oid".to_owned());
    }
    for (pos, trial) in report.trials.iter().enumerate() {
        if trial.outcome == RunOutcome::Cancelled {
            return Err(format!(
                "trial {pos} has forbidden outcome 'cancelled' (cancelled runs must never be recorded)"
            ));
        }
        let Some(node) = report.commits.get(trial.commit_idx) else {
            return Err(format!(
                "trial {pos} references out-of-bounds commit_idx {}",
                trial.commit_idx
            ));
        };
        validate_oid(&trial.commit_oid).map_err(|e| e.to_string())?;
        if trial.commit_oid != node.oid {
            return Err(format!(
                "trial {pos} commit_oid does not match commits[{}].oid",
                trial.commit_idx
            ));
        }
    }
    Ok(())
}

pub fn read_report_json(path: &Path) -> Result<BisectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut limited = file.take(MAX_REPORT_BYTES + 1);
    let mut raw = Vec::new();
    limited
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.len() as u64 > MAX_REPORT_BYTES {
        return Err(format!(
            "report file {} exceeds safety cap of {} bytes",
            path.display(),
            MAX_REPORT_BYTES
        ));
    }
    let report: BisectReport = serde_json::from_slice(&raw)
        .map_err(|e| format!("invalid audit report JSON in {}: {e}", path.display()))?;
    validate_report_schema(&report)?;
    Ok(report)
}
