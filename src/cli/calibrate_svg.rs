//! Pure-Rust light (`#EDEBE6`) and dark (`#0A1834`) SVG plate renderer for fixed-budget
//! posterior calibration reliability, multi-fault model-selection accuracy, and parallel
//! adaptive-vs-modal tail overshoot diagnostics.

use std::fmt::Write;
use std::fs;
use std::path::Path;

use super::calibrate::CalibrateReport;
use super::waterfall_svg::PlatePalette;

/// Generates light (`calibration-reliability.svg`) and dark (`calibration-reliability-dark.svg`) plates.
pub fn emit_calibration_plates(out_dir: &Path, report: &CalibrateReport) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let light_svg = render_calibration_svg(report, PlatePalette::light());
    let dark_svg = render_calibration_svg(report, PlatePalette::dark());

    fs::write(out_dir.join("calibration-reliability.svg"), light_svg)
        .map_err(|e| format!("failed to write light calibration SVG: {e}"))?;
    fs::write(out_dir.join("calibration-reliability-dark.svg"), dark_svg)
        .map_err(|e| format!("failed to write dark calibration SVG: {e}"))?;
    Ok(())
}

fn render_calibration_svg(r: &CalibrateReport, p: PlatePalette) -> String {
    let mut s = String::with_capacity(18_000);
    let _ = writeln!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 560" width="1120" height="560" role="img" aria-labelledby="title desc">"##
    );
    let _ = writeln!(
        s,
        r##"<title id="title">Bayesian Flake Bisection — Calibration Reliability and Multi-Fault Diagnostics</title>"##
    );
    let _ = writeln!(
        s,
        r##"<desc id="desc">Simulated {m}-commit fixed-budget posterior reliability diagram across 10 decile bins, multi-fault model-selection accuracy, and parallel adaptive-vs-modal overshoot across n={t} Monte-Carlo trials.</desc>"##,
        m = r.commits,
        t = r.trials
    );
    let _ = writeln!(
        s,
        r##"<style>
.serif{{font-family:'Instrument Serif',Georgia,'Times New Roman',serif;}}
.sans{{font-family:'Inter Tight',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;}}
.mono{{font-family:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;}}
</style>"##
    );

    let _ = writeln!(s, r##"<rect width="1120" height="560" fill="{}"/>"##, p.bg);
    let _ = writeln!(
        s,
        r##"<rect x="18" y="16" width="1084" height="528" fill="none" stroke="{}" stroke-width="0.9"/>"##,
        p.rule
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="47" class="serif" font-size="25" fill="{}">Bayesian Flake Bisection — Posterior Calibration &amp; Multi-Fault Accuracy</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="66" class="mono" font-size="10.5" fill="{}">Simulated M = {} commits · Beta({:.1},{:.1}) · stop ≥ {:.1}% · n = {} trials · seed {}</text>"##,
        p.muted,
        r.commits,
        r.prior_alpha,
        r.prior_beta,
        r.confidence * 100.0,
        r.trials,
        r.seed
    );

    // Top-right KPI badge
    let _ = writeln!(
        s,
        r##"<rect x="810" y="25" width="274" height="44" fill="{}" stroke="{}" stroke-width="0.8"/>"##,
        p.surface, p.rule
    );
    let _ = writeln!(
        s,
        r##"<text x="820" y="41" class="mono" font-size="9.5" fill="{}">FIXED-BUDGET ECE · 3-WAY MODEL ACC</text>"##,
        p.muted
    );
    let _ = writeln!(
        s,
        r##"<text x="820" y="60" class="mono" font-size="15" font-weight="600" fill="{}">{:.4}</text>"##,
        p.cyan, r.prior_predictive_fixed_budget_ece
    );
    let _ = writeln!(
        s,
        r##"<text x="1074" y="60" text-anchor="end" class="mono" font-size="12" font-weight="600" fill="{}">{:.1}% acc · {:.2}% err</text>"##,
        p.vermilion,
        r.core_model_selection_accuracy * 100.0,
        r.prior_predictive_false_id_rate * 100.0
    );

    let _ = writeln!(
        s,
        r##"<line x1="18" y1="80" x2="1102" y2="80" stroke="{}" stroke-width="0.9"/>"##,
        p.rule
    );
    let _ = writeln!(
        s,
        r##"<line x1="556" y1="80" x2="556" y2="504" stroke="{}" stroke-width="0.8"/>"##,
        p.grid
    );

    render_reliability_panel(&mut s, r, p);
    render_multifault_and_parallel_panel(&mut s, r, p);

    let repro = format!(
        "bayes-bisect calibrate --commits {} --trials {} --seed {}",
        r.commits, r.trials, r.seed
    );
    let _ = writeln!(
        s,
        r##"<line x1="18" y1="504" x2="1102" y2="504" stroke="{}" stroke-width="0.8"/>"##,
        p.rule
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="527" class="mono" font-size="9.5" fill="{}">Reproduce: {repro}</text>"##,
        p.muted
    );
    let _ = writeln!(
        s,
        r##"<text x="1084" y="527" text-anchor="end" class="mono" font-size="9.5" fill="{}">pb-commits-it/bayes-flake-bisect · MIT · CPU-only</text>"##,
        p.muted
    );
    s.push_str("</svg>\n");
    s
}

fn render_reliability_panel(s: &mut String, r: &CalibrateReport, p: PlatePalette) {
    let pp = r.scenarios.iter().find(|sc| sc.is_prior_predictive);
    let (brier, log_loss) = pp
        .map(|sc| {
            (
                sc.fixed_budget_pooled_brier,
                sc.fixed_budget_pooled_log_loss,
            )
        })
        .unwrap_or((0.0, 0.0));

    let _ = writeln!(
        s,
        r##"<text x="36" y="102" class="sans" font-size="13" font-weight="600" fill="{}">A. Fixed-Budget Posterior Reliability (k ∈ {{5, 10, 20, 40}} probes)</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="118" class="mono" font-size="9.5" fill="{}">Simulated prior-predictive Beta({:.1},{:.1}): ECE = {:.4} · Brier = {:.3} · LogLoss = {:.3}</text>"##,
        p.muted, r.prior_alpha, r.prior_beta, r.prior_predictive_fixed_budget_ece, brier, log_loss
    );

    let (px0, py0, pw, ph) = (86.0_f64, 142.0_f64, 430.0_f64, 308.0_f64);
    let sx = |v: f64| px0 + v.clamp(0.0, 1.0) * pw;
    let sy = |v: f64| py0 + (1.0 - v.clamp(0.0, 1.0)) * ph;

    // Plot background & grid
    let _ = writeln!(
        s,
        r##"<rect x="{px0:.1}" y="{py0:.1}" width="{pw:.1}" height="{ph:.1}" fill="{}" stroke="{}" stroke-width="0.8"/>"##,
        p.surface, p.rule
    );
    for tick in 0..=5 {
        let v = (tick as f64) * 0.2;
        let gx = sx(v);
        let gy = sy(v);
        if tick > 0 && tick < 5 {
            let _ = writeln!(
                s,
                r##"<line x1="{gx:.1}" y1="{py0:.1}" x2="{gx:.1}" y2="{:.1}" stroke="{}" stroke-width="0.7" stroke-dasharray="2,3"/>"##,
                py0 + ph,
                p.grid
            );
            let _ = writeln!(
                s,
                r##"<line x1="{px0:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="{}" stroke-width="0.7" stroke-dasharray="2,3"/>"##,
                px0 + pw,
                p.grid
            );
        }
        let _ = writeln!(
            s,
            r##"<text x="{gx:.1}" y="{:.1}" text-anchor="middle" class="mono" font-size="9.5" fill="{}">{v:.1}</text>"##,
            py0 + ph + 16.0,
            p.muted
        );
        let _ = writeln!(
            s,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" class="mono" font-size="9.5" fill="{}">{v:.1}</text>"##,
            px0 - 8.0,
            gy + 3.5,
            p.muted
        );
    }

    // Ideal y = x calibration diagonal
    let _ = writeln!(
        s,
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.2" stroke-dasharray="5,3"/>"##,
        sx(0.0),
        sy(0.0),
        sx(1.0),
        sy(1.0),
        p.vermilion
    );

    // Plot decile bars, 95% Clopper-Pearson vertical whiskers, and reliability polyline
    if let Some(sc) = pp {
        let mut poly = String::new();
        for bin in &sc.fixed_budget_bins {
            let bx = sx(bin.lower);
            let bw = sx(bin.upper) - bx;
            if bin.count == 0 {
                continue;
            }
            let by = sy(bin.empirical_accuracy);
            let bh = (py0 + ph - by).max(1.0);
            let _ = writeln!(
                s,
                r##"<rect x="{:.1}" y="{by:.1}" width="{:.1}" height="{bh:.1}" fill="{}" stroke="{}" stroke-width="0.7"/>"##,
                bx + 3.0,
                (bw - 6.0).max(2.0),
                p.cyan_fill,
                p.cyan
            );

            let cx = sx(bin.mean_confidence);
            let cy = sy(bin.empirical_accuracy);
            let y_lo = sy(bin.accuracy_ci95.0);
            let y_hi = sy(bin.accuracy_ci95.1);
            let _ = writeln!(
                s,
                r##"<line x1="{cx:.1}" y1="{y_hi:.1}" x2="{cx:.1}" y2="{y_lo:.1}" stroke="{}" stroke-width="1.2"/>"##,
                p.ink
            );
            let _ = writeln!(
                s,
                r##"<line x1="{:.1}" y1="{y_hi:.1}" x2="{:.1}" y2="{y_hi:.1}" stroke="{}" stroke-width="1.2"/>"##,
                cx - 3.0,
                cx + 3.0,
                p.ink
            );
            let _ = writeln!(
                s,
                r##"<line x1="{:.1}" y1="{y_lo:.1}" x2="{:.1}" y2="{y_lo:.1}" stroke="{}" stroke-width="1.2"/>"##,
                cx - 3.0,
                cx + 3.0,
                p.ink
            );
            if poly.is_empty() {
                let _ = write!(poly, "M {cx:.1},{cy:.1}");
            } else {
                let _ = write!(poly, " L {cx:.1},{cy:.1}");
            }
        }
        if !poly.is_empty() {
            let _ = writeln!(
                s,
                r##"<path d="{poly}" fill="none" stroke="{}" stroke-width="1.8"/>"##,
                p.cyan
            );
        }
        for bin in &sc.fixed_budget_bins {
            if bin.count == 0 {
                continue;
            }
            let cx = sx(bin.mean_confidence);
            let cy = sy(bin.empirical_accuracy);
            let _ = writeln!(
                s,
                r##"<circle cx="{cx:.1}" cy="{cy:.1}" r="3.4" fill="{}" stroke="{}" stroke-width="1.0"/>"##,
                p.cyan, p.bg
            );
        }
    }

    // Axis titles & legend
    let _ = writeln!(
        s,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" class="mono" font-size="9.5" fill="{}">Predicted MAP posterior probability (10 decile bins)</text>"##,
        px0 + pw * 0.5,
        py0 + ph + 34.0,
        p.muted
    );
    let _ = writeln!(
        s,
        r##"<text x="42" y="{:.1}" text-anchor="middle" transform="rotate(-90 42 {:.1})" class="mono" font-size="9.5" fill="{}">Empirical accuracy (95% Clopper-Pearson CI)</text>"##,
        py0 + ph * 0.5,
        py0 + ph * 0.5,
        p.muted
    );
    let _ = writeln!(
        s,
        r##"<line x1="94" y1="494" x2="112" y2="494" stroke="{}" stroke-width="1.5" stroke-dasharray="5,3"/>"##,
        p.vermilion
    );
    let _ = writeln!(
        s,
        r##"<text x="118" y="497" class="mono" font-size="9" fill="{}">ideal y = x</text>"##,
        p.vermilion
    );
    let _ = writeln!(
        s,
        r##"<circle cx="218" cy="494" r="3.3" fill="{}"/>"##,
        p.cyan
    );
    let _ = writeln!(
        s,
        r##"<text x="226" y="497" class="mono" font-size="9" fill="{}">observed decile mean &amp; 95% CP CI</text>"##,
        p.ink
    );
}

fn render_multifault_and_parallel_panel(s: &mut String, r: &CalibrateReport, p: PlatePalette) {
    let _ = writeln!(
        s,
        r##"<text x="578" y="102" class="sans" font-size="13" font-weight="600" fill="{}">B. Multi-Fault Model Accuracy &amp; Parallel Overshoot</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<text x="578" y="118" class="mono" font-size="9.5" fill="{}">Simulated Jeffreys ln BF ≥ 2.3 accuracy (top) · jobs={} adaptive vs modal waste (bottom)</text>"##,
        p.muted,
        r.jobs.max(4)
    );

    // Top sub-panel: Multi-fault model-selection accuracy bars (0%..100%)
    let (bx0, bw) = (758.0_f64, 248.0_f64);
    let mut y = 148.0_f64;
    let row_step = 38.0_f64;

    for tick in [0.0_f64, 0.5, 0.85, 1.0] {
        let gx = bx0 + tick * bw;
        let is_gate = (tick - 0.85).abs() < 1e-6;
        let _ = writeln!(
            s,
            r##"<line x1="{gx:.1}" y1="138" x2="{gx:.1}" y2="296" stroke="{}" stroke-width="{}" stroke-dasharray="{}"/>"##,
            if is_gate { p.vermilion } else { p.grid },
            if is_gate { "1.2" } else { "0.7" },
            if is_gate { "3,2" } else { "2,3" }
        );
        let _ = writeln!(
            s,
            r##"<text x="{gx:.1}" y="309" text-anchor="middle" class="mono" font-size="8.5" fill="{}">{:.0}%</text>"##,
            if is_gate { p.vermilion } else { p.muted },
            tick * 100.0
        );
    }

    for row in r.confusion_matrix.iter().take(4) {
        let fill = if row.included_in_core_accuracy {
            p.cyan
        } else {
            p.baseline_stroke
        };
        let label = if row.included_in_core_accuracy {
            row.scenario_name.as_str()
        } else {
            "two-fault stress (0.08→0.45)*"
        };
        let label_clean = label.replace("->", "→");
        let _ = writeln!(
            s,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" class="mono" font-size="9.5" fill="{}">{label_clean}</text>"##,
            bx0 - 8.0,
            y + 11.0,
            p.ink
        );
        let bar_w = (row.accuracy.clamp(0.0, 1.0) * bw).max(1.0);
        let _ = writeln!(
            s,
            r##"<rect x="{bx0:.1}" y="{y:.1}" width="{bar_w:.1}" height="15.0" fill="{fill}"/>"##
        );
        let x_lo = bx0 + row.accuracy_ci95.0.clamp(0.0, 1.0) * bw;
        let x_hi = bx0 + row.accuracy_ci95.1.clamp(0.0, 1.0) * bw;
        let ym = y + 7.5;
        let _ = writeln!(
            s,
            r##"<line x1="{x_lo:.1}" y1="{ym:.1}" x2="{x_hi:.1}" y2="{ym:.1}" stroke="{}" stroke-width="1.3"/>"##,
            p.ink
        );
        let _ = writeln!(
            s,
            r##"<text x="1084" y="{:.1}" text-anchor="end" class="mono" font-size="10" font-weight="600" fill="{}">{:.1}%</text>"##,
            y + 11.5,
            p.ink,
            row.accuracy * 100.0
        );
        y += row_step;
    }

    let _ = writeln!(
        s,
        r##"<line x1="578" y1="325" x2="1084" y2="325" stroke="{}" stroke-width="0.7"/>"##,
        p.grid
    );

    // Bottom sub-panel: Parallel adaptive vs modal tail overshoot (extra probes wasted after convergence)
    let _ = writeln!(
        s,
        r##"<text x="578" y="345" class="sans" font-size="11.5" font-weight="600" fill="{}">Parallel Final-Wave Overshoot (extra probes after stop; lower is better)</text>"##,
        p.ink
    );

    let max_waste = r
        .parallel_comparison
        .iter()
        .map(|row| row.modal_tail_overshoot.max(row.adaptive_tail_overshoot))
        .fold(2.0_f64, f64::max)
        .ceil();

    let (px0, pw) = (686.0_f64, 300.0_f64);
    for tick in 0..=4 {
        let v = max_waste * (tick as f64) / 4.0;
        let gx = px0 + (v / max_waste) * pw;
        let _ = writeln!(
            s,
            r##"<line x1="{gx:.1}" y1="358" x2="{gx:.1}" y2="454" stroke="{}" stroke-width="0.7" stroke-dasharray="2,3"/>"##,
            p.grid
        );
        let _ = writeln!(
            s,
            r##"<text x="{gx:.1}" y="468" text-anchor="middle" class="mono" font-size="9" fill="{}">{v:.1}</text>"##,
            p.muted
        );
    }

    let mut py = 368.0_f64;
    for row in r.parallel_comparison.iter().take(2) {
        let _ = writeln!(
            s,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" class="mono" font-size="10" fill="{}">p={:.4} (K={})</text>"##,
            px0 - 8.0,
            py + 15.0,
            p.ink,
            row.rate,
            row.jobs
        );
        let mw = ((row.modal_tail_overshoot / max_waste).clamp(0.0, 1.0) * pw).max(1.5);
        let aw = ((row.adaptive_tail_overshoot / max_waste).clamp(0.0, 1.0) * pw).max(1.5);
        let _ = writeln!(
            s,
            r##"<rect x="{px0:.1}" y="{py:.1}" width="{mw:.1}" height="10.0" fill="{}" stroke="{}" stroke-width="0.7"/>"##,
            p.baseline_bar, p.baseline_stroke
        );
        let _ = writeln!(
            s,
            r##"<rect x="{px0:.1}" y="{:.1}" width="{aw:.1}" height="11.0" fill="{}"/>"##,
            py + 13.0,
            p.cyan
        );
        let _ = writeln!(
            s,
            r##"<text x="1084" y="{:.1}" text-anchor="end" class="mono" font-size="9.5" fill="{}">{:.2} vs {:.2}</text>"##,
            py + 15.0,
            p.cyan,
            row.adaptive_tail_overshoot,
            row.modal_tail_overshoot
        );
        py += 44.0;
    }

    // Bottom legend
    let _ = writeln!(
        s,
        r##"<rect x="578" y="486" width="10" height="8" fill="{}"/>"##,
        p.cyan
    );
    let _ = writeln!(
        s,
        r##"<text x="592" y="494" class="mono" font-size="9" fill="{}">adaptive hedged (2^s)</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<rect x="748" y="486" width="10" height="8" fill="{}" stroke="{}" stroke-width="0.7"/>"##,
        p.baseline_bar, p.baseline_stroke
    );
    let _ = writeln!(
        s,
        r##"<text x="762" y="494" class="mono" font-size="9" fill="{}">modal lookahead</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<line x1="882" y1="490" x2="898" y2="490" stroke="{}" stroke-width="1.2" stroke-dasharray="3,2"/>"##,
        p.vermilion
    );
    let _ = writeln!(
        s,
        r##"<text x="904" y="494" class="mono" font-size="9" fill="{}">85% accuracy gate</text>"##,
        p.vermilion
    );
}
