//! Terminal posterior sparkline, control-character sanitization, and concise reporting.

use crate::math::PosteriorEngine;

use super::report::{BisectReport, BisectStatus, TrialRecord};

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Safely truncates `oid` by Unicode scalar count (never panics on multi-byte UTF-8).
pub fn short_oid(oid: &str, max_chars: usize) -> String {
    sanitize_terminal(oid).chars().take(max_chars).collect()
}

/// Strips ANSI CSI/OSC escape sequences and C0/DEL/C1 control characters from terminal output.
pub fn sanitize_terminal(raw: &str) -> String {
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
        if ch == '\n' || ch == '\r' || ch == '\t' {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    out
}

/// Renders a fixed-width Unicode sparkline summarizing posterior mass across commits `1..=M`.
pub fn render_sparkline(posterior: &[f64], width: usize) -> String {
    let candidates = if posterior.len() > 1 {
        &posterior[1..]
    } else {
        return String::new();
    };
    let bins = width.clamp(1, candidates.len());
    let mut binned = vec![0.0_f64; bins];
    for (i, &p) in candidates.iter().enumerate() {
        let b = (i * bins) / candidates.len();
        binned[b] += p;
    }
    let max_v = binned.iter().copied().fold(0.0_f64, f64::max);
    let mut out = String::with_capacity(bins);
    for v in binned {
        let idx = if max_v <= 0.0 || v <= 0.0 {
            0
        } else {
            let norm = (v / max_v).clamp(0.0, 1.0);
            ((norm * 7.0).round() as usize).min(7)
        };
        out.push(SPARK_BLOCKS[idx]);
    }
    out
}

pub fn print_step_line(trial: &TrialRecord, engine: &PosteriorEngine) {
    print_step_line_dist(trial, engine.posterior_distribution());
}

pub fn print_step_line_dist(trial: &TrialRecord, posterior: &[f64]) {
    let spark = render_sparkline(posterior, 28);
    let short = short_oid(&trial.commit_oid, 10);
    let tag = match trial.outcome {
        crate::runner::RunOutcome::Pass => "PASS",
        crate::runner::RunOutcome::Fail => "FAIL",
        crate::runner::RunOutcome::Skip => "SKIP",
        crate::runner::RunOutcome::Timeout => "TIME",
        crate::runner::RunOutcome::Interrupted => "INT ",
        crate::runner::RunOutcome::Cancelled => "CANC",
    };
    println!(
        "[{:>4}] c#{:<4} {} {:4} ({:>5} ms) | MAP c#{:<4} {:>6.2}% | H={:>5.2}b | {}",
        trial.step,
        trial.commit_idx,
        short,
        tag,
        trial.duration_ms,
        trial.map_culprit_idx,
        trial.map_probability * 100.0,
        trial.entropy_bits,
        spark
    );
}

pub fn print_summary(report: &BisectReport) {
    match report.status {
        BisectStatus::Converged => {
            let oid = sanitize_terminal(report.culprit_oid.as_deref().unwrap_or("<unknown>"));
            let idx = report.culprit_idx.unwrap_or(0);
            let subj = sanitize_terminal(
                report
                    .commits
                    .get(idx)
                    .map(|c| c.subject.as_str())
                    .unwrap_or(""),
            );
            println!(
                "\nCONVERGED after {} candidate runs: commit #{} {} ({:.2}% posterior, H={:.3} bits)",
                report.total_runs,
                idx,
                oid,
                report.culprit_probability * 100.0,
                report.final_entropy_bits
            );
            if !subj.is_empty() {
                println!("  subject: {subj}");
            }
            if !report.ambiguous_skipped_oids.is_empty() {
                let clean: Vec<String> = report
                    .ambiguous_skipped_oids
                    .iter()
                    .map(|o| sanitize_terminal(o))
                    .collect();
                println!(
                    "  note: indistinguishable untestable (exit 125) commits: {}",
                    clean.join(", ")
                );
            }
        }
        BisectStatus::MaxRunsExhausted => {
            println!(
                "\nMAX RUNS EXHAUSTED ({} runs, H={:.3} bits). Top-3 credible culprit set:",
                report.total_runs, report.final_entropy_bits
            );
            for (rank, cand) in report.top_credible.iter().take(3).enumerate() {
                let short = short_oid(&cand.commit_oid, 12);
                let subj = sanitize_terminal(&cand.subject);
                println!(
                    "  {}. c#{:<4} {}  {:>6.2}%  {}",
                    rank + 1,
                    cand.commit_idx,
                    short,
                    cand.probability * 100.0,
                    subj
                );
            }
        }
        BisectStatus::GoodFailedZeroNoise => {
            eprintln!(
                "\nCONTRADICTION under p_0 = 0 model (known-good or incompatible branch failed)."
            );
            eprintln!("Retry with a background noise prior, e.g.: --noise-prior 0.5,50.0");
        }
        BisectStatus::AllUntestable => {
            eprintln!(
                "\nUNABLE TO ISOLATE: all remaining culprit candidates exited 125 (untestable)."
            );
        }
        BisectStatus::Interrupted => {
            eprintln!(
                "\nINTERRUPTED after {} candidate runs; ephemeral worktrees cleaned up.",
                report.total_runs
            );
        }
    }
    if let Some(mf) = &report.multi_fault {
        let cps: Vec<String> = mf
            .map_hypothesis
            .change_points
            .iter()
            .zip(mf.map_hypothesis.change_point_oids.iter())
            .map(|(idx, oid)| format!("c#{idx} ({})", short_oid(oid, 10)))
            .collect();
        let rates: Vec<String> = mf
            .map_hypothesis
            .regime_rates
            .iter()
            .map(|r| format!("{:.3}", r))
            .collect();
        let bf_str = match mf.max_multi_log_bf {
            Some(v) => format!("{v:.2}"),
            None if mf.single_impossible => "+inf".to_owned(),
            None => "-inf".to_owned(),
        };
        println!(
            "  model: requested={} verdict={} winning={} max_ln_bf={}",
            mf.requested_model, mf.verdict, mf.winning_model, bf_str
        );
        println!(
            "  multi-fault MAP: [{}] ({:.2}%, regime={}, rates=[{}])",
            cps.join(", "),
            mf.map_hypothesis.posterior_probability * 100.0,
            mf.map_hypothesis.regime,
            rates.join(", ")
        );
        if !mf.dropped_models.is_empty() {
            let dropped: Vec<String> = mf.dropped_models.iter().map(ToString::to_string).collect();
            println!(
                "  note: models dropped due to block complexity cap: {}",
                dropped.join(", ")
            );
        }
    }
}
