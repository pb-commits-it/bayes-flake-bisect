//! Offline CI exporters: strict XML 1.0 JUnit XML, OASIS SARIF 2.1.0 JSON, and per-commit
//! posterior curve JSON with exact 95% Beta credible intervals.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::math::{beta_credible_interval, CommitDag, FaultModel};
use crate::runner::RunOutcome;

use super::drift::DriftReport;
use super::report::{BisectReport, BisectStatus, TrialRecord};
use super::sha256::sha256_hex;

/// Returns `true` iff `ch` is permitted by the XML 1.0 Fifth Edition `Char` production:
/// `#x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] | [#x10000-#x10FFFF]`.
/// Explicitly excludes NUL, C0 controls, `U+FFFE`, and `U+FFFF`.
#[inline]
pub fn is_xml10_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

/// Strips ANSI CSI/OSC escape sequences while preserving whitespace characters (`\t`, `\n`, `\r`)
/// for downstream XML 1.0 escaping.
fn strip_ansi_sequences(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        if c == '\x07' || (prev_esc && c == '\\') {
                            break;
                        }
                        prev_esc = c == '\x1b';
                    }
                }
                _ => {}
            }
            continue;
        }
        out.push(ch);
    }
    out
}

/// Sanitizes and escapes text content for XML 1.0 elements.
pub fn escape_xml_text(raw: &str) -> String {
    let cleaned = strip_ansi_sequences(raw);
    let mut out = String::with_capacity(cleaned.len() + 16);
    for ch in cleaned.chars() {
        if !is_xml10_char(ch) {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Sanitizes and escapes XML 1.0 attribute values, additionally encoding `\t`, `\n`, and `\r`
/// as numeric character references so attribute normalization cannot alter them.
pub fn escape_xml_attr(raw: &str) -> String {
    let cleaned = strip_ansi_sequences(raw);
    let mut out = String::with_capacity(cleaned.len() + 16);
    for ch in cleaned.chars() {
        if !is_xml10_char(ch) {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders a strict XML 1.0 JUnit report for `report` and optional `drift`.
pub fn render_junit_xml(report: &BisectReport, drift: Option<&DriftReport>) -> String {
    let mut skipped_commits: BTreeSet<(usize, String)> = BTreeSet::new();
    for t in &report.trials {
        if t.outcome == RunOutcome::Skip {
            skipped_commits.insert((t.commit_idx, t.commit_oid.clone()));
        }
    }
    for oid in &report.ambiguous_skipped_oids {
        if let Some(node) = report.commits.iter().find(|c| &c.oid == oid) {
            skipped_commits.insert((node.idx, node.oid.clone()));
        }
    }

    let drift_cases = usize::from(drift.is_some());
    let drift_failures = usize::from(drift.is_some_and(|d| d.breached));
    let total_cases = 1 + drift_cases + skipped_commits.len();
    let total_failures = 1 + drift_failures; // Bisect finding or incomplete status + optional drift breach
    let total_skipped = skipped_commits.len();
    let total_ms: u64 = report.trials.iter().map(|t| t.duration_ms).sum();
    let total_secs = (total_ms as f64) / 1000.0;

    let mut xml = String::with_capacity(2048);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        xml,
        "<testsuites tests=\"{total_cases}\" failures=\"{total_failures}\" skipped=\"{total_skipped}\" time=\"{total_secs:.3}\">"
    );
    let _ = writeln!(
        xml,
        "  <testsuite name=\"bayes-bisect\" tests=\"{total_cases}\" failures=\"{total_failures}\" skipped=\"{total_skipped}\" time=\"{total_secs:.3}\">"
    );

    // Primary bisection testcase.
    let range_name = format!(
        "{}..{}",
        &report.good_oid[..report.good_oid.len().min(10)],
        &report.bad_oid[..report.bad_oid.len().min(10)]
    );
    let _ = writeln!(
        xml,
        "    <testcase classname=\"bayes-bisect.session\" name=\"{}\" time=\"{total_secs:.3}\">",
        escape_xml_attr(&range_name)
    );
    match report.status {
        BisectStatus::Converged => {
            let idx = report.culprit_idx.unwrap_or(0);
            let oid = report.culprit_oid.as_deref().unwrap_or("<unknown>");
            let subj = report
                .commits
                .get(idx)
                .map(|c| c.subject.as_str())
                .unwrap_or("");
            let msg = format!(
                "Isolated regression culprit c#{idx} {oid} ({:.2}% posterior): {subj}",
                report.culprit_probability * 100.0
            );
            let mut detail = format!(
                "good_oid={}\nbad_oid={}\nculprit_idx={idx}\nculprit_oid={oid}\nposterior={:.6}\nentropy_bits={:.6}\ntotal_runs={}\nsubject={subj}\n",
                report.good_oid,
                report.bad_oid,
                report.culprit_probability,
                report.final_entropy_bits,
                report.total_runs
            );
            if let Some(mf) = &report.multi_fault {
                let _ = writeln!(
                    detail,
                    "fault_model={} verdict={} winning={} regime={} change_points={:?}",
                    mf.requested_model,
                    mf.verdict,
                    mf.winning_model,
                    mf.map_hypothesis.regime,
                    mf.map_hypothesis.change_points
                );
            }
            let _ = writeln!(
                xml,
                "      <failure type=\"FlakyRegressionCulprit\" message=\"{}\">{}</failure>",
                escape_xml_attr(&msg),
                escape_xml_text(&detail)
            );
        }
        other => {
            let msg = format!(
                "Bisection ended with status {:?} after {} runs (MAP {:.2}%, H={:.3} bits)",
                other,
                report.total_runs,
                report.culprit_probability * 100.0,
                report.final_entropy_bits
            );
            let _ = writeln!(
                xml,
                "      <failure type=\"BisectStatusFailure\" message=\"{}\">{}</failure>",
                escape_xml_attr(&msg),
                escape_xml_text(&msg)
            );
        }
    }
    xml.push_str("    </testcase>\n");

    // Optional drift-gate testcase.
    if let Some(d) = drift {
        xml.push_str(
            "    <testcase classname=\"bayes-bisect.drift-gate\" name=\"failure-rate-drift-gate\">\n",
        );
        if d.breached {
            let msg = format!(
                "Failure-rate drift gate breached (scope={}, P(breach)={:.6} >= {:.4}, current={}/{}, mean={:.4})",
                d.scope,
                d.breach_probability,
                d.gate_confidence,
                d.current_fails,
                d.current_fails + d.current_passes,
                d.current_rate_mean
            );
            let _ = writeln!(
                xml,
                "      <failure type=\"DriftGateBreached\" message=\"{}\">{}</failure>",
                escape_xml_attr(&msg),
                escape_xml_text(&msg)
            );
        }
        xml.push_str("    </testcase>\n");
    }

    // Untestable (exit 125) commit testcases.
    for (idx, oid) in skipped_commits {
        let subj = report
            .commits
            .get(idx)
            .map(|c| c.subject.as_str())
            .unwrap_or("");
        let tc_name = format!("c#{idx} {} {subj}", &oid[..oid.len().min(10)]);
        let _ = writeln!(
            xml,
            "    <testcase classname=\"bayes-bisect.untestable\" name=\"{}\">",
            escape_xml_attr(&tc_name)
        );
        xml.push_str("      <skipped message=\"exit 125 untestable\"/>\n");
        xml.push_str("    </testcase>\n");
    }

    xml.push_str("  </testsuite>\n");
    xml.push_str("</testsuites>\n");
    xml
}

pub fn write_junit_xml(
    path: &Path,
    report: &BisectReport,
    drift: Option<&DriftReport>,
) -> Result<(), String> {
    let xml = render_junit_xml(report, drift);
    fs::write(path, xml).map_err(|e| format!("failed to write JUnit XML {}: {e}", path.display()))
}

/// Builds an OASIS SARIF 2.1.0 JSON document without invalid `versionControlProvenance` or host paths.
pub fn build_sarif_value(report: &BisectReport, drift: Option<&DriftReport>) -> Value {
    let rules = json!([
        {
            "id": "BFB001",
            "name": "FlakyRegressionCulprit",
            "shortDescription": { "text": "Isolated flaky test regression culprit commit" },
            "fullDescription": { "text": "Bayesian change-point bisection isolated the commit that introduced an intermittent test regression." },
            "defaultConfiguration": { "level": "error" }
        },
        {
            "id": "BFB002",
            "name": "MultiFaultRegression",
            "shortDescription": { "text": "Isolated multi-fault or fix-and-regress change-points" },
            "fullDescription": { "text": "Bayesian multi-fault inference identified multiple regression change-points or a non-monotone fix-and-regress history." },
            "defaultConfiguration": { "level": "error" }
        },
        {
            "id": "BFB003",
            "name": "DriftGateBreached",
            "shortDescription": { "text": "CI failure-rate drift gate breached" },
            "fullDescription": { "text": "Posterior exceedance probability for the failure-rate drift gate exceeded the configured confidence threshold." },
            "defaultConfiguration": { "level": "error" }
        },
        {
            "id": "BFB004",
            "name": "BisectIncompleteOrContradiction",
            "shortDescription": { "text": "Bisection did not converge cleanly" },
            "fullDescription": { "text": "Bisection ended before posterior convergence due to max-runs exhaustion, zero-noise contradiction, or signal interruption." },
            "defaultConfiguration": { "level": "warning" }
        },
        {
            "id": "BFB005",
            "name": "UntestableCommitsAmbiguity",
            "shortDescription": { "text": "Untestable commits created observational ambiguity" },
            "fullDescription": { "text": "One or more candidate commits exited 125 (untestable), producing an indistinguishable equivalence class or leaving no testable commits." },
            "defaultConfiguration": { "level": "warning" }
        }
    ]);

    // Compute post-culprit p1_hat and 95% CI when converged.
    let (p1_hat, p1_ci95) = compute_culprit_rate_stats(report);
    let mut results: Vec<Value> = Vec::new();

    match report.status {
        BisectStatus::Converged => {
            let is_multi_win = report.multi_fault.as_ref().is_some_and(|mf| {
                matches!(
                    mf.winning_model,
                    FaultModel::TwoFault | FaultModel::FixAndRegress
                )
            });
            let rule_id = if is_multi_win { "BFB002" } else { "BFB001" };
            let idx = report.culprit_idx.unwrap_or(0);
            let oid = report.culprit_oid.as_deref().unwrap_or("");
            let subj = report
                .commits
                .get(idx)
                .map(|c| c.subject.as_str())
                .unwrap_or("");
            let msg = format!(
                "Isolated culprit commit #{idx} {oid} ({:.2}% posterior): {subj}",
                report.culprit_probability * 100.0
            );
            let fp = sha256_hex(
                format!("{rule_id}:{}:{}:{}", report.good_oid, report.bad_oid, oid).as_bytes(),
            );
            let mut props = json!({
                "good_oid": report.good_oid,
                "bad_oid": report.bad_oid,
                "culprit_idx": idx,
                "culprit_oid": oid,
                "posterior_probability": report.culprit_probability,
                "final_entropy_bits": report.final_entropy_bits,
                "total_runs": report.total_runs,
                "p1_hat": p1_hat,
                "p1_ci95": p1_ci95
            });
            if let Some(mf) = &report.multi_fault {
                props["multi_fault"] = json!(mf);
            }
            results.push(json!({
                "ruleId": rule_id,
                "level": "error",
                "message": { "text": msg },
                "partialFingerprints": {
                    "primaryLocationLineHash": fp
                },
                "properties": props
            }));

            if !report.ambiguous_skipped_oids.is_empty() {
                let fp5 = sha256_hex(
                    format!(
                        "BFB005:{}:{}:{}",
                        report.good_oid,
                        report.bad_oid,
                        report.ambiguous_skipped_oids.join(",")
                    )
                    .as_bytes(),
                );
                results.push(json!({
                    "ruleId": "BFB005",
                    "level": "warning",
                    "message": {
                        "text": format!(
                            "Culprit c#{idx} has {} observationally indistinguishable untestable (exit 125) commits",
                            report.ambiguous_skipped_oids.len()
                        )
                    },
                    "partialFingerprints": { "primaryLocationLineHash": fp5 },
                    "properties": {
                        "good_oid": report.good_oid,
                        "bad_oid": report.bad_oid,
                        "culprit_oid": oid,
                        "ambiguous_skipped_oids": report.ambiguous_skipped_oids
                    }
                }));
            }
        }
        BisectStatus::AllUntestable => {
            let fp =
                sha256_hex(format!("BFB005:{}:{}", report.good_oid, report.bad_oid).as_bytes());
            results.push(json!({
                "ruleId": "BFB005",
                "level": "warning",
                "message": { "text": "All remaining culprit candidates returned exit 125 (untestable)." },
                "partialFingerprints": { "primaryLocationLineHash": fp },
                "properties": {
                    "good_oid": report.good_oid,
                    "bad_oid": report.bad_oid,
                    "status": report.status,
                    "total_runs": report.total_runs
                }
            }));
        }
        other => {
            let fp = sha256_hex(
                format!("BFB004:{}:{}:{:?}", report.good_oid, report.bad_oid, other).as_bytes(),
            );
            results.push(json!({
                "ruleId": "BFB004",
                "level": "warning",
                "message": {
                    "text": format!(
                        "Bisection did not converge (status={other:?}, total_runs={}, MAP={:.2}%)",
                        report.total_runs,
                        report.culprit_probability * 100.0
                    )
                },
                "partialFingerprints": { "primaryLocationLineHash": fp },
                "properties": {
                    "good_oid": report.good_oid,
                    "bad_oid": report.bad_oid,
                    "status": report.status,
                    "posterior_probability": report.culprit_probability,
                    "final_entropy_bits": report.final_entropy_bits,
                    "total_runs": report.total_runs
                }
            }));
        }
    }

    if let Some(d) = drift {
        if d.breached {
            let fp = sha256_hex(
                format!("BFB003:{}:{}:{}", report.good_oid, report.bad_oid, d.scope).as_bytes(),
            );
            results.push(json!({
                "ruleId": "BFB003",
                "level": "error",
                "message": {
                    "text": format!(
                        "Failure-rate drift gate breached (scope={}, P(breach)={:.6} >= {:.4}, current_mean={:.4})",
                        d.scope, d.breach_probability, d.gate_confidence, d.current_rate_mean
                    )
                },
                "partialFingerprints": { "primaryLocationLineHash": fp },
                "properties": {
                    "good_oid": report.good_oid,
                    "bad_oid": report.bad_oid,
                    "culprit_oid": report.culprit_oid,
                    "p1_hat": d.current_rate_mean,
                    "p1_ci95": d.current_ci95,
                    "posterior_probability": d.breach_probability,
                    "drift": d
                }
            }));
        }
    }

    let mut run_props = json!({
        "good_oid": report.good_oid,
        "bad_oid": report.bad_oid,
        "culprit_oid": report.culprit_oid,
        "status": report.status,
        "total_runs": report.total_runs,
        "posterior_probability": report.culprit_probability,
        "final_entropy_bits": report.final_entropy_bits,
        "p1_hat": p1_hat,
        "p1_ci95": p1_ci95
    });
    if let Some(d) = drift {
        run_props["drift_gate"] = json!(d);
    }

    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "bayes-bisect",
                        "version": crate::VERSION,
                        "informationUri": "https://github.com/pb-commits-it/bayes-flake-bisect",
                        "rules": rules
                    }
                },
                "results": results,
                "properties": run_props
            }
        ]
    })
}

pub fn write_sarif_json(
    path: &Path,
    report: &BisectReport,
    drift: Option<&DriftReport>,
) -> Result<(), String> {
    let val = build_sarif_value(report, drift);
    let json_str = serde_json::to_string_pretty(&val)
        .map_err(|e| format!("failed to serialize SARIF JSON: {e}"))?;
    fs::write(path, json_str)
        .map_err(|e| format!("failed to write SARIF JSON {}: {e}", path.display()))
}

fn compute_culprit_rate_stats(report: &BisectReport) -> (Option<f64>, Option<(f64, f64)>) {
    let Ok((f1, s1)) = super::drift::extract_post_culprit_counts(report) else {
        return (None, None);
    };
    let a1 = report.prior.culprit_alpha + f1 as f64;
    let b1 = report.prior.culprit_beta + s1 as f64;
    let mean = a1 / (a1 + b1);
    let ci = beta_credible_interval(a1, b1, 0.95).ok();
    (Some(mean), ci)
}

/// Per-commit posterior probability and exact 95% post-culprit Beta credible interval.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PosteriorCurvePoint {
    pub commit_idx: usize,
    pub commit_oid: String,
    pub subject: String,
    pub posterior_probability: f64,
    pub direct_fails: u64,
    pub direct_passes: u64,
    pub pooled_fails: u64,
    pub pooled_passes: u64,
    pub p1_hat: f64,
    pub p1_ci95: (f64, f64),
}

/// Per-step convergence trajectory entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrajectoryPoint {
    pub step: usize,
    pub commit_idx: usize,
    pub commit_oid: String,
    pub outcome: RunOutcome,
    pub map_culprit_idx: usize,
    pub map_probability: f64,
    pub entropy_bits: f64,
}

/// Full JSON posterior-curve export combining per-commit posteriors/CIs and step trajectory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PosteriorCurveExport {
    pub schema_version: u32,
    pub status: BisectStatus,
    pub good_oid: String,
    pub bad_oid: String,
    pub culprit_idx: Option<usize>,
    pub culprit_oid: Option<String>,
    pub culprit_probability: f64,
    pub final_entropy_bits: f64,
    pub total_runs: usize,
    pub commits: Vec<PosteriorCurvePoint>,
    pub trajectory: Vec<TrajectoryPoint>,
}

/// Builds the full per-commit posterior curve with exact 95% Beta credible intervals.
pub fn build_posterior_curve(
    report: &BisectReport,
    posterior: &[f64],
) -> Result<PosteriorCurveExport, String> {
    let oids: Vec<String> = report.commits.iter().map(|c| c.oid.clone()).collect();
    let parents: Vec<Vec<usize>> = report.commits.iter().map(|c| c.parents.clone()).collect();
    let dag = CommitDag::from_parents(oids, parents)
        .map_err(|e| format!("invalid commit graph for posterior curve: {e}"))?;
    let n = dag.len();
    let mut direct_f = vec![0u64; n];
    let mut direct_s = vec![0u64; n];
    for t in &report.trials {
        if t.commit_idx >= n {
            continue;
        }
        match t.outcome {
            RunOutcome::Fail | RunOutcome::Timeout => direct_f[t.commit_idx] += 1,
            RunOutcome::Pass => direct_s[t.commit_idx] += 1,
            RunOutcome::Skip | RunOutcome::Interrupted | RunOutcome::Cancelled => {}
        }
    }

    let mut pooled_f = vec![0u64; n];
    let mut pooled_s = vec![0u64; n];
    if dag.is_linear() {
        let (mut af, mut as_) = (0u64, 0u64);
        for c in (1..n).rev() {
            af += direct_f[c];
            as_ += direct_s[c];
            pooled_f[c] = af;
            pooled_s[c] = as_;
        }
    } else {
        for c in 1..n {
            let (mut pf, mut ps) = (0u64, 0u64);
            for j in 1..n {
                if (direct_f[j] > 0 || direct_s[j] > 0) && dag.is_ancestor(c, j) {
                    pf += direct_f[j];
                    ps += direct_s[j];
                }
            }
            pooled_f[c] = pf;
            pooled_s[c] = ps;
        }
    }

    let (a1, b1) = (report.prior.culprit_alpha, report.prior.culprit_beta);
    let mut commits = Vec::with_capacity(n.saturating_sub(1));
    for c in 1..n {
        let alpha = a1 + pooled_f[c] as f64;
        let beta = b1 + pooled_s[c] as f64;
        let ci = beta_credible_interval(alpha, beta, 0.95).map_err(|e| e.to_string())?;
        commits.push(PosteriorCurvePoint {
            commit_idx: c,
            commit_oid: report.commits[c].oid.clone(),
            subject: report.commits[c].subject.clone(),
            posterior_probability: posterior.get(c).copied().unwrap_or(0.0),
            direct_fails: direct_f[c],
            direct_passes: direct_s[c],
            pooled_fails: pooled_f[c],
            pooled_passes: pooled_s[c],
            p1_hat: alpha / (alpha + beta),
            p1_ci95: ci,
        });
    }

    let trajectory: Vec<TrajectoryPoint> = report
        .trials
        .iter()
        .map(|t: &TrialRecord| TrajectoryPoint {
            step: t.step,
            commit_idx: t.commit_idx,
            commit_oid: t.commit_oid.clone(),
            outcome: t.outcome,
            map_culprit_idx: t.map_culprit_idx,
            map_probability: t.map_probability,
            entropy_bits: t.entropy_bits,
        })
        .collect();

    Ok(PosteriorCurveExport {
        schema_version: 1,
        status: report.status,
        good_oid: report.good_oid.clone(),
        bad_oid: report.bad_oid.clone(),
        culprit_idx: report.culprit_idx,
        culprit_oid: report.culprit_oid.clone(),
        culprit_probability: report.culprit_probability,
        final_entropy_bits: report.final_entropy_bits,
        total_runs: report.total_runs,
        commits,
        trajectory,
    })
}

pub fn write_posterior_curve_json(
    path: &Path,
    report: &BisectReport,
    posterior: &[f64],
) -> Result<(), String> {
    let curve = build_posterior_curve(report, posterior)?;
    let json_str = serde_json::to_string_pretty(&curve)
        .map_err(|e| format!("failed to serialize posterior curve JSON: {e}"))?;
    fs::write(path, json_str)
        .map_err(|e| format!("failed to write posterior curve {}: {e}", path.display()))
}
