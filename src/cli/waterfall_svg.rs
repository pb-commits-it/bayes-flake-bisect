//! Light (`#EDEBE6`) and dark (`#0A1834`) SVG figure frame and Panel A (posterior waterfall).

use std::fmt::Write;

use super::bench_sim::BenchSuiteReport;
use super::waterfall::WaterfallTrace;
use super::waterfall_bench_svg::render_bench_panel;

#[derive(Clone, Copy)]
pub(crate) struct PlatePalette {
    pub bg: &'static str,
    pub surface: &'static str,
    pub ink: &'static str,
    pub muted: &'static str,
    pub rule: &'static str,
    pub grid: &'static str,
    pub cyan: &'static str,
    pub cyan_fill: &'static str,
    pub vermilion: &'static str,
    pub baseline_bar: &'static str,
    pub baseline_stroke: &'static str,
    pub oracle_tick: &'static str,
}

impl PlatePalette {
    pub fn light() -> Self {
        Self {
            bg: "#EDEBE6",
            surface: "#E6E3DC",
            ink: "#1B1B22",
            muted: "#57555F",
            rule: "#1B1B22",
            grid: "#CFCBC0",
            cyan: "#1F3FA8",
            cyan_fill: "rgba(31,63,168,0.18)",
            vermilion: "#D8432A",
            baseline_bar: "#C5C0B4",
            baseline_stroke: "#6B6860",
            oracle_tick: "#1B1B22",
        }
    }

    pub fn dark() -> Self {
        Self {
            bg: "#0A1834",
            surface: "#0F2248",
            ink: "#E9E6DD",
            muted: "#9EABCA",
            rule: "#425B8C",
            grid: "#1C3360",
            cyan: "#6A9BFF",
            cyan_fill: "rgba(106,155,255,0.22)",
            vermilion: "#EE5C40",
            baseline_bar: "#243D6B",
            baseline_stroke: "#7892C2",
            oracle_tick: "#E9E6DD",
        }
    }
}

fn format_rates_arg(bench: &BenchSuiteReport) -> String {
    bench
        .rates
        .iter()
        .map(|r| {
            let s = format!("{:.4}", r.rate);
            let trimmed = s.trim_end_matches('0');
            if trimmed.ends_with('.') {
                format!("{trimmed}0")
            } else {
                trimmed.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

pub(crate) fn render_plate_svg(
    trace: &WaterfallTrace,
    bench: &BenchSuiteReport,
    p: PlatePalette,
) -> String {
    let mut s = String::with_capacity(18_000);
    let _ = writeln!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 560" width="1120" height="560" role="img" aria-labelledby="title desc">"##
    );
    let _ = writeln!(
        s,
        r##"<title id="title">Bayesian Flake Bisection — Posterior Collapse and Monte-Carlo Speedup</title>"##
    );
    let _ = writeln!(
        s,
        r##"<desc id="desc">Simulated {m}-commit posterior waterfall at p=1/12 and n={t} trial Monte-Carlo sample-efficiency comparison against repeat-N binary search.</desc>"##,
        m = bench.commits,
        t = bench.trials_per_rate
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
        r##"<text x="36" y="47" class="serif" font-size="25" fill="{}">Bayesian Flake Bisection — Posterior Collapse &amp; Sample Efficiency</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="66" class="mono" font-size="10.5" fill="{}">M = {} commits · exact pooled Beta({:.1},{:.1}) · p0 = 0 · stop ≥ {:.1}% · n = {} trials/rate · seed {}</text>"##,
        p.muted,
        bench.commits,
        bench.prior_alpha,
        bench.prior_beta,
        bench.confidence * 100.0,
        bench.trials_per_rate,
        bench.seed
    );
    let _ = writeln!(
        s,
        r##"<rect x="838" y="25" width="246" height="44" fill="{}" stroke="{}" stroke-width="0.8"/>"##,
        p.surface, p.rule
    );
    let _ = writeln!(
        s,
        r##"<text x="848" y="41" class="mono" font-size="9.5" fill="{}">GEOMEAN SPEEDUP (UNKNOWN p)</text>"##,
        p.muted
    );
    let _ = writeln!(
        s,
        r##"<text x="848" y="60" class="mono" font-size="15.5" font-weight="600" fill="{}">{:.2}x</text>"##,
        p.cyan, bench.geomean_speedup_vs_fixed_es
    );
    let _ = writeln!(
        s,
        r##"<text x="1074" y="60" text-anchor="end" class="mono" font-size="9.5" fill="{}">err {:.2}% vs {:.2}%</text>"##,
        p.vermilion,
        bench.mean_bayes_false_id_rate * 100.0,
        bench.mean_fixed_es_false_id_rate * 100.0
    );
    let _ = writeln!(
        s,
        r##"<line x1="18" y1="80" x2="1102" y2="80" stroke="{}" stroke-width="0.9"/>"##,
        p.rule
    );
    let _ = writeln!(
        s,
        r##"<line x1="564" y1="80" x2="564" y2="504" stroke="{}" stroke-width="0.8"/>"##,
        p.grid
    );

    render_waterfall_panel(&mut s, trace, p);
    render_bench_panel(&mut s, bench, p);

    let rates_arg = format_rates_arg(bench);
    let mut repro = format!(
        "bayes-bisect bench --commits {} --rates {} --trials {} --seed {}",
        bench.commits, rates_arg, bench.trials_per_rate, bench.seed
    );
    if (bench.confidence - 0.995).abs() > 1e-9 {
        let _ = write!(repro, " --confidence {:.4}", bench.confidence);
    }
    if (bench.prior_alpha - 1.0).abs() > 1e-9 || (bench.prior_beta - 3.0).abs() > 1e-9 {
        let _ = write!(
            repro,
            " --prior-alpha {:.2} --prior-beta {:.2}",
            bench.prior_alpha, bench.prior_beta
        );
    }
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

fn render_waterfall_panel(s: &mut String, trace: &WaterfallTrace, p: PlatePalette) {
    let (x0, w) = (44.0_f64, 496.0_f64);
    let _ = writeln!(
        s,
        r##"<text x="36" y="102" class="sans" font-size="13" font-weight="600" fill="{}">A. Posterior Density Waterfall (p = 1/12, culprit c#{})</text>"##,
        p.ink, trace.culprit
    );
    let _ = writeln!(
        s,
        r##"<text x="36" y="118" class="mono" font-size="9.5" fill="{}">Simulated single trace: {} runs, {} observed fails → {:.2}% mass on c#{}</text>"##,
        p.muted,
        trace.total_runs,
        trace.total_fails,
        trace.culprit_prob * 100.0,
        trace.culprit
    );
    let m = trace.commits;
    let ticks = [0usize, m / 4, m / 2, (3 * m) / 4, m];
    for &tick in &ticks {
        let tx = x0 + (tick as f64 / m.max(1) as f64) * w;
        let _ = writeln!(
            s,
            r##"<line x1="{tx:.1}" y1="148" x2="{tx:.1}" y2="462" stroke="{}" stroke-width="0.7" stroke-dasharray="2,3"/>"##,
            p.grid
        );
        let _ = writeln!(
            s,
            r##"<text x="{tx:.1}" y="479" text-anchor="middle" class="mono" font-size="9.5" fill="{}">{tick}</text>"##,
            p.muted
        );
    }
    let _ = writeln!(
        s,
        r##"<text x="{:.1}" y="495" text-anchor="middle" class="mono" font-size="9.5" fill="{}">Topological commit index (c1 .. c{})</text>"##,
        x0 + w * 0.5,
        p.muted,
        trace.commits
    );
    let cx = x0 + ((trace.culprit as f64 - 0.5) / trace.commits as f64) * w;
    let _ = writeln!(
        s,
        r##"<line x1="{cx:.1}" y1="148" x2="{cx:.1}" y2="462" stroke="{}" stroke-width="1.0" stroke-dasharray="4,3"/>"##,
        p.vermilion
    );
    let row_baselines = [194.0_f64, 258.0, 322.0, 386.0, 450.0];
    for (row_idx, snap) in trace.snapshots.iter().enumerate() {
        let y_base = row_baselines[row_idx];
        let max_bin = snap.bins.iter().copied().fold(1e-9_f64, f64::max);
        let is_final = row_idx + 1 == trace.snapshots.len();
        let n_bins = snap.bins.len();
        let _ = writeln!(
            s,
            r##"<line x1="{x0:.1}" y1="{y_base:.1}" x2="{:.1}" y2="{y_base:.1}" stroke="{}" stroke-width="0.7"/>"##,
            x0 + w,
            p.grid
        );
        let mut path = format!("M {x0:.1},{y_base:.1}");
        for (bi, &val) in snap.bins.iter().enumerate() {
            let bx = x0 + ((bi as f64 + 0.5) / n_bins as f64) * w;
            let norm = (val / max_bin).clamp(0.0, 1.0);
            let h = if row_idx == 0 {
                norm * 8.0
            } else {
                norm.powf(0.65) * 46.0
            };
            let _ = write!(path, " L {bx:.1},{:.1}", y_base - h);
        }
        let _ = write!(path, " L {:.1},{y_base:.1} Z", x0 + w);
        let stroke = if is_final { p.vermilion } else { p.cyan };
        let _ = writeln!(
            s,
            r##"<path d="{path}" fill="{}" stroke="{stroke}" stroke-width="{}"/>"##,
            p.cyan_fill,
            if is_final { "1.6" } else { "1.25" }
        );
        let _ = writeln!(
            s,
            r##"<text x="{x0:.1}" y="{:.1}" class="mono" font-size="9.5" fill="{}">t={:<3} · H={:.2}b · MAP c#{} ({:.1}%)</text>"##,
            y_base - 49.0,
            if is_final { p.vermilion } else { p.ink },
            snap.step,
            snap.entropy_bits,
            snap.map_idx,
            snap.map_prob * 100.0
        );
    }
    for &fc in &trace.fail_commits {
        let fx = x0 + ((fc as f64 - 0.5) / trace.commits as f64) * w;
        let _ = writeln!(
            s,
            r##"<line x1="{fx:.1}" y1="454" x2="{fx:.1}" y2="464" stroke="{}" stroke-width="1.3"/>"##,
            p.vermilion
        );
    }
    let _ = writeln!(
        s,
        r##"<text x="{:.1}" y="138" text-anchor="end" class="mono" font-size="9" fill="{}">│ vermilion ticks = observed fails (prune c &gt; j)</text>"##,
        x0 + w,
        p.vermilion
    );
}
