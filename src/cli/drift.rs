//! Exact Bayesian failure-rate drift gate (`bayes-bisect drift-gate` and inline `--drift-max-rate`).

use std::fmt;
use std::fs;
use std::process::ExitCode;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::math::{
    beta_credible_interval, beta_prob_diff_exceeds, beta_prob_exceeds, CommitDag, FaultModel,
};
use crate::runner::RunOutcome;

use super::args::DriftGateArgs;
use super::export::{write_junit_xml, write_sarif_json};
use super::replay::load_report_or_journal_readonly;
use super::report::{BisectReport, BisectStatus};

/// Observation pooling scope for failure-rate drift evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DriftScope {
    /// Pool counts strictly across tested descendants of the active isolated culprit regime.
    #[default]
    Culprit,
    /// Pool counts across all candidate commits `1..=M` (excluding commit `0` preflight and `Skip`).
    AllCandidates,
}

impl fmt::Display for DriftScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Culprit => write!(f, "culprit"),
            Self::AllCandidates => write!(f, "all-candidates"),
        }
    }
}

impl FromStr for DriftScope {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "culprit" => Ok(Self::Culprit),
            "all-candidates" => Ok(Self::AllCandidates),
            other => Err(format!(
                "invalid drift scope {other:?}; expected culprit or all-candidates"
            )),
        }
    }
}

/// Outcome verdict of a CI failure-rate drift gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DriftVerdict {
    Pass,
    Breached,
}

impl fmt::Display for DriftVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass => write!(f, "pass"),
            Self::Breached => write!(f, "breached"),
        }
    }
}

/// Structured output of a 1-sample or 2-sample Bayesian failure-rate drift evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub schema_version: u32,
    pub verdict: DriftVerdict,
    pub breached: bool,
    pub scope: DriftScope,
    pub current_fails: u64,
    pub current_passes: u64,
    pub current_rate_mean: f64,
    pub current_ci95: (f64, f64),
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fails: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_passes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_rate_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_ci95: Option<(f64, f64)>,
    pub max_delta: f64,
    pub gate_confidence: f64,
    pub breach_probability: f64,
    pub prior_alpha: f64,
    pub prior_beta: f64,
}

/// Extracts exact pooled `(fails, passes)` over the active post-culprit regime of a converged report.
///
/// - `Single` (or `Auto` winning `Single`): all tested descendants `j >= c*`.
/// - `TwoFault` ordered `(c1, c2)`: all tested descendants `j >= c2`.
/// - `TwoFault` incomparable `{ca, cb}`: union of tested descendants of `ca` or `cb`.
/// - `FixAndRegress` `(c1, c2, c3)`: all tested descendants `j >= c3`.
pub fn extract_post_culprit_counts(report: &BisectReport) -> Result<(u64, u64), String> {
    if report.status != BisectStatus::Converged {
        return Err(format!(
            "drift gate with --scope culprit requires a converged report (got status {:?})",
            report.status
        ));
    }
    let oids: Vec<String> = report.commits.iter().map(|c| c.oid.clone()).collect();
    let parents: Vec<Vec<usize>> = report.commits.iter().map(|c| c.parents.clone()).collect();
    let dag = CommitDag::from_parents(oids, parents)
        .map_err(|e| format!("invalid commit graph in report: {e}"))?;

    let mut active_anchors: Vec<usize> = Vec::new();
    if let Some(mf) = &report.multi_fault {
        match mf.winning_model {
            FaultModel::TwoFault => {
                if mf.map_hypothesis.incomparable_pair {
                    active_anchors.extend_from_slice(&mf.map_hypothesis.change_points);
                } else if let Some(&c2) = mf.map_hypothesis.change_points.get(1) {
                    active_anchors.push(c2);
                }
            }
            FaultModel::FixAndRegress => {
                if let Some(&c3) = mf.map_hypothesis.change_points.get(2) {
                    active_anchors.push(c3);
                }
            }
            FaultModel::Single | FaultModel::Auto => {
                if let Some(c) = report.culprit_idx {
                    active_anchors.push(c);
                }
            }
        }
    } else if let Some(c) = report.culprit_idx {
        active_anchors.push(c);
    }

    if active_anchors.is_empty() {
        return Err("converged report is missing culprit_idx for drift gate evaluation".to_owned());
    }

    let mut fails = 0u64;
    let mut passes = 0u64;
    for t in &report.trials {
        if t.commit_idx == 0 || t.commit_idx >= dag.len() {
            continue;
        }
        let in_active = active_anchors
            .iter()
            .any(|&anc| anc < dag.len() && dag.is_ancestor(anc, t.commit_idx));
        if !in_active {
            continue;
        }
        match t.outcome {
            RunOutcome::Fail | RunOutcome::Timeout => fails += 1,
            RunOutcome::Pass => passes += 1,
            RunOutcome::Skip | RunOutcome::Interrupted | RunOutcome::Cancelled => {}
        }
    }

    if fails + passes == 0 {
        return Err("zero post-culprit observations available for drift gate".to_owned());
    }
    Ok((fails, passes))
}

/// Extracts aggregated `(fails, passes)` across all candidate commits `1..=M`
/// (excluding commit `0` preflight and `Skip` outcomes).
pub fn extract_all_candidate_counts(report: &BisectReport) -> Result<(u64, u64), String> {
    let mut fails = 0u64;
    let mut passes = 0u64;
    for t in &report.trials {
        if t.commit_idx == 0 {
            continue;
        }
        match t.outcome {
            RunOutcome::Fail | RunOutcome::Timeout => fails += 1,
            RunOutcome::Pass => passes += 1,
            RunOutcome::Skip | RunOutcome::Interrupted | RunOutcome::Cancelled => {}
        }
    }
    if fails + passes == 0 {
        return Err("zero candidate observations available for drift gate".to_owned());
    }
    Ok((fails, passes))
}

fn extract_counts_for_scope(
    report: &BisectReport,
    scope: DriftScope,
    allow_unconverged: bool,
) -> Result<(u64, u64), String> {
    if report.status != BisectStatus::Converged {
        if !allow_unconverged {
            return Err(format!(
                "report is not converged (status {:?}); pass --allow-unconverged with --scope all-candidates to evaluate aggregate counts",
                report.status
            ));
        }
        if scope == DriftScope::Culprit {
            return Err(
                "--scope culprit cannot evaluate an unconverged report; use --scope all-candidates --allow-unconverged"
                    .to_owned(),
            );
        }
    }
    match scope {
        DriftScope::Culprit => extract_post_culprit_counts(report),
        DriftScope::AllCandidates => extract_all_candidate_counts(report),
    }
}

/// Evaluates the inline one-sample `--drift-max-rate` gate on a converged report.
pub fn evaluate_inline_drift_gate(
    report: &BisectReport,
    max_rate: f64,
    confidence: f64,
) -> Result<DriftReport, String> {
    let (f1, s1) = extract_post_culprit_counts(report)?;
    let a = report.prior.culprit_alpha;
    let b = report.prior.culprit_beta;
    let a1 = a + f1 as f64;
    let b1 = b + s1 as f64;
    let ci1 = beta_credible_interval(a1, b1, 0.95).map_err(|e| e.to_string())?;
    let breach_prob = beta_prob_exceeds(a1, b1, max_rate).map_err(|e| e.to_string())?;
    let breached = breach_prob.is_nan() || breach_prob >= confidence;

    Ok(DriftReport {
        schema_version: 1,
        verdict: if breached {
            DriftVerdict::Breached
        } else {
            DriftVerdict::Pass
        },
        breached,
        scope: DriftScope::Culprit,
        current_fails: f1,
        current_passes: s1,
        current_rate_mean: a1 / (a1 + b1),
        current_ci95: ci1,
        baseline_rate: Some(max_rate),
        baseline_fails: None,
        baseline_passes: None,
        baseline_rate_mean: None,
        baseline_ci95: None,
        max_delta: 0.0,
        gate_confidence: confidence,
        breach_probability: breach_prob,
        prior_alpha: a,
        prior_beta: b,
    })
}

/// CLI entrypoint for `bayes-bisect drift-gate`.
pub fn execute_drift_gate(args: &DriftGateArgs) -> ExitCode {
    if !args.prior_alpha.is_finite()
        || args.prior_alpha <= 0.0
        || args.prior_alpha > crate::math::prior::MAX_PRIOR_PARAM
        || !args.prior_beta.is_finite()
        || args.prior_beta <= 0.0
        || args.prior_beta > crate::math::prior::MAX_PRIOR_PARAM
    {
        eprintln!("error: --prior-alpha and --prior-beta must be finite and in (0, 1e6]");
        return ExitCode::from(1);
    }

    let (current_rep, _) = match load_report_or_journal_readonly(&args.report, false) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let (f1, s1) = match extract_counts_for_scope(&current_rep, args.scope, args.allow_unconverged)
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let a = args.prior_alpha;
    let b = args.prior_beta;
    let a1 = a + f1 as f64;
    let b1 = b + s1 as f64;
    let ci1 = match beta_credible_interval(a1, b1, 0.95) {
        Ok(ci) => ci,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let drift = if let Some(base_rate) = args.baseline_rate {
        let threshold = base_rate + args.max_delta;
        let breach_prob = if threshold >= 1.0 {
            0.0
        } else {
            match beta_prob_exceeds(a1, b1, threshold) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        };
        let breached = breach_prob.is_nan() || breach_prob >= args.gate_confidence;
        DriftReport {
            schema_version: 1,
            verdict: if breached {
                DriftVerdict::Breached
            } else {
                DriftVerdict::Pass
            },
            breached,
            scope: args.scope,
            current_fails: f1,
            current_passes: s1,
            current_rate_mean: a1 / (a1 + b1),
            current_ci95: ci1,
            baseline_rate: Some(base_rate),
            baseline_fails: None,
            baseline_passes: None,
            baseline_rate_mean: None,
            baseline_ci95: None,
            max_delta: args.max_delta,
            gate_confidence: args.gate_confidence,
            breach_probability: breach_prob,
            prior_alpha: a,
            prior_beta: b,
        }
    } else if let Some(base_path) = &args.baseline_report {
        let (base_rep, _) = match load_report_or_journal_readonly(base_path, false) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let (f0, s0) = match extract_counts_for_scope(&base_rep, args.scope, args.allow_unconverged)
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let a0 = a + f0 as f64;
        let b0 = b + s0 as f64;
        let ci0 = match beta_credible_interval(a0, b0, 0.95) {
            Ok(ci) => ci,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let breach_prob = match beta_prob_diff_exceeds(a1, b1, a0, b0, args.max_delta) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let breached = breach_prob.is_nan() || breach_prob >= args.gate_confidence;
        DriftReport {
            schema_version: 1,
            verdict: if breached {
                DriftVerdict::Breached
            } else {
                DriftVerdict::Pass
            },
            breached,
            scope: args.scope,
            current_fails: f1,
            current_passes: s1,
            current_rate_mean: a1 / (a1 + b1),
            current_ci95: ci1,
            baseline_rate: None,
            baseline_fails: Some(f0),
            baseline_passes: Some(s0),
            baseline_rate_mean: Some(a0 / (a0 + b0)),
            baseline_ci95: Some(ci0),
            max_delta: args.max_delta,
            gate_confidence: args.gate_confidence,
            breach_probability: breach_prob,
            prior_alpha: a,
            prior_beta: b,
        }
    } else {
        eprintln!("error: either --baseline-rate or --baseline-report must be provided");
        return ExitCode::from(1);
    };

    println!(
        "DRIFT GATE {}: scope={} current={}/{} (mean={:.4}, 95% CI=[{:.4}, {:.4}]) | P(breach)={:.6} (threshold {:.4}, max_delta={:.4})",
        if drift.breached { "BREACHED" } else { "PASS" },
        drift.scope,
        drift.current_fails,
        drift.current_fails + drift.current_passes,
        drift.current_rate_mean,
        drift.current_ci95.0,
        drift.current_ci95.1,
        drift.breach_probability,
        drift.gate_confidence,
        drift.max_delta
    );

    if let Some(path) = &args.json_out {
        let json = match serde_json::to_string_pretty(&drift) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to serialize drift report: {e}");
                return ExitCode::from(1);
            }
        };
        if let Err(e) = fs::write(path, json) {
            eprintln!("error: failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
    }
    if let Some(path) = &args.junit_out {
        if let Err(e) = write_junit_xml(path, &current_rep, Some(&drift)) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(path) = &args.sarif_out {
        if let Err(e) = write_sarif_json(path, &current_rep, Some(&drift)) {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    }

    if drift.breached {
        ExitCode::from(4)
    } else {
        ExitCode::SUCCESS
    }
}
