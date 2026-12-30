//! Simulated posterior-collapse trajectory capture and light/dark SVG plate orchestration.

use std::fs;
use std::path::Path;

use crate::math::{PosteriorEngine, PriorConfig};

use super::bench_sim::{BenchSuiteReport, SplitMix64};
use super::waterfall_svg::{render_plate_svg, PlatePalette};

pub(crate) struct WaterfallSnapshot {
    pub step: usize,
    pub entropy_bits: f64,
    pub map_idx: usize,
    pub map_prob: f64,
    pub bins: Vec<f64>,
}

pub(crate) struct WaterfallTrace {
    pub commits: usize,
    pub culprit: usize,
    pub total_runs: usize,
    pub total_fails: usize,
    pub culprit_prob: f64,
    pub fail_commits: Vec<usize>,
    pub snapshots: Vec<WaterfallSnapshot>,
}

const WATERFALL_BINS: usize = 125;

fn bin_posterior(posterior: &[f64], bins: usize) -> Vec<f64> {
    let m = posterior.len().saturating_sub(1).max(1);
    let mut out = vec![0.0_f64; bins];
    for (offset, &p) in posterior.iter().skip(1).enumerate() {
        let b = (offset * bins) / m;
        out[b.min(bins - 1)] += p;
    }
    out
}

/// Simulates a single synthetic `p = 1/12` run over `commits` to populate the waterfall panel.
pub(crate) fn record_waterfall_trace(
    commits: usize,
    culprit: usize,
    rate: f64,
    prior: PriorConfig,
    seed: u64,
) -> WaterfallTrace {
    let mut rng = SplitMix64::new(seed);
    let mut engine = PosteriorEngine::linear(commits, prior).expect("valid prior");

    let mut raw_history: Vec<(usize, f64, usize, f64, Vec<f64>)> = Vec::new();
    let (m0, p0) = engine.map_culprit();
    raw_history.push((
        0,
        engine.entropy_bits(),
        m0,
        p0,
        engine.posterior_distribution().to_vec(),
    ));

    let mut fail_commits = Vec::new();
    let mut runs = 0usize;
    let max_steps = (commits * 6).max(3000);
    while !engine.is_converged() && runs < max_steps {
        let Some((idx, _, _)) = engine.select_best_single() else {
            break;
        };
        runs += 1;
        let failed = idx >= culprit && rng.next_f64() < rate;
        if failed {
            fail_commits.push(idx);
        }
        let _ = engine.record_observation(idx, failed);
        let (mi, mp) = engine.map_culprit();
        raw_history.push((
            runs,
            engine.entropy_bits(),
            mi,
            mp,
            engine.posterior_distribution().to_vec(),
        ));
    }

    let last = raw_history.len().saturating_sub(1);
    let pick_indices = [
        0,
        (last / 6).max(1).min(last),
        (last * 2 / 5).max(1).min(last),
        (last * 3 / 4).max(1).min(last),
        last,
    ];

    let mut snapshots = Vec::with_capacity(5);
    for &idx in &pick_indices {
        let (step, entropy_bits, map_idx, map_prob, ref dist) = raw_history[idx];
        let bins = bin_posterior(dist, WATERFALL_BINS);
        snapshots.push(WaterfallSnapshot {
            step,
            entropy_bits,
            map_idx,
            map_prob,
            bins,
        });
    }
    let culprit_prob = engine
        .posterior_distribution()
        .get(culprit)
        .copied()
        .unwrap_or(0.0);

    WaterfallTrace {
        commits,
        culprit,
        total_runs: runs,
        total_fails: fail_commits.len(),
        culprit_prob,
        fail_commits,
        snapshots,
    }
}

/// Generates light (`posterior-waterfall.svg`) and dark (`posterior-waterfall-dark.svg`) plates.
pub fn emit_waterfall_plates(out_dir: &Path, report: &BenchSuiteReport) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let prior = PriorConfig {
        culprit_alpha: report.prior_alpha,
        culprit_beta: report.prior_beta,
        background_noise: None,
        confidence_stop: report.confidence,
    };
    let culprit = ((report.commits as f64) * 0.618).round() as usize;
    let culprit = culprit.clamp(1, report.commits);
    let trace = record_waterfall_trace(report.commits, culprit, 1.0 / 12.0, prior, report.seed);

    let light_svg = render_plate_svg(&trace, report, PlatePalette::light());
    let dark_svg = render_plate_svg(&trace, report, PlatePalette::dark());

    fs::write(out_dir.join("posterior-waterfall.svg"), light_svg)
        .map_err(|e| format!("failed to write light SVG: {e}"))?;
    fs::write(out_dir.join("posterior-waterfall-dark.svg"), dark_svg)
        .map_err(|e| format!("failed to write dark SVG: {e}"))?;
    Ok(())
}
