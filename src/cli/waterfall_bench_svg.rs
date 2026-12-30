//! Light/dark SVG renderer for Panel B (Monte-Carlo sample-efficiency and error comparison).

use std::fmt::Write;

use super::bench_sim::BenchSuiteReport;
use super::waterfall_svg::PlatePalette;

pub(crate) fn render_bench_panel(s: &mut String, bench: &BenchSuiteReport, p: PlatePalette) {
    let (x0, plot_w) = (646.0_f64, 316.0_f64);
    let _ = writeln!(
        s,
        r##"<text x="586" y="102" class="sans" font-size="13" font-weight="600" fill="{}">B. Test Runs to ≥{:.1}% Confidence (M = {} commits, n = {})</text>"##,
        p.ink,
        bench.confidence * 100.0,
        bench.commits,
        bench.trials_per_rate
    );
    let _ = writeln!(
        s,
        r##"<text x="586" y="118" class="mono" font-size="9.5" fill="{}">Bars start at 0 · whiskers = Bayes p10–p90 · dashed vermilion = Fano Z-LB</text>"##,
        p.muted
    );

    let max_runs = bench
        .rates
        .iter()
        .map(|r| r.repeat_fixed_es_mean_runs.max(r.bayes_p90_runs))
        .fold(100.0_f64, f64::max);
    let axis_max = ((max_runs / 100.0).ceil() * 100.0).max(100.0);

    for step in 0..=4 {
        let val = axis_max * (step as f64) / 4.0;
        let gx = x0 + (val / axis_max) * plot_w;
        let _ = writeln!(
            s,
            r##"<line x1="{gx:.1}" y1="140" x2="{gx:.1}" y2="444" stroke="{}" stroke-width="0.7" stroke-dasharray="2,3"/>"##,
            p.grid
        );
        let _ = writeln!(
            s,
            r##"<text x="{gx:.1}" y="460" text-anchor="middle" class="mono" font-size="9.5" fill="{}">{:.0}</text>"##,
            p.muted, val
        );
    }
    let _ = writeln!(
        s,
        r##"<line x1="{x0:.1}" y1="140" x2="{x0:.1}" y2="444" stroke="{}" stroke-width="0.9"/>"##,
        p.rule
    );
    let _ = writeln!(
        s,
        r##"<text x="{:.1}" y="476" text-anchor="middle" class="mono" font-size="9.5" fill="{}">Test executions per bisection (lower is faster)</text>"##,
        x0 + plot_w * 0.5,
        p.muted
    );

    let count = bench.rates.len().max(1);
    let avail_h = 286.0_f64;
    let row_gap = (avail_h / (count as f64)).min(60.0);
    let bar_h_fix = (row_gap * 0.21).clamp(6.0, 12.0);
    let bar_h_bay = (row_gap * 0.24).clamp(7.0, 14.0);
    let y_start = 152.0 + ((avail_h - row_gap * (count as f64)) * 0.5).max(0.0);

    for (i, row) in bench.rates.iter().enumerate() {
        let y = y_start + (i as f64) * row_gap;
        let sx = |v: f64| x0 + (v / axis_max).clamp(0.0, 1.0) * plot_w;

        let _ = writeln!(
            s,
            r##"<text x="638" y="{:.1}" text-anchor="end" class="mono" font-size="10.5" font-weight="600" fill="{}">p={:.4}</text>"##,
            y + bar_h_fix,
            p.ink,
            row.rate
        );
        let _ = writeln!(
            s,
            r##"<text x="638" y="{:.1}" text-anchor="end" class="mono" font-size="8.5" fill="{}">1-in-{:.0}</text>"##,
            y + bar_h_fix + bar_h_bay,
            p.muted,
            (1.0 / row.rate).round()
        );

        let fw = (sx(row.repeat_fixed_es_mean_runs) - x0).max(1.0);
        let _ = writeln!(
            s,
            r##"<rect x="{x0:.1}" y="{y:.1}" width="{fw:.1}" height="{bar_h_fix:.1}" fill="{}" stroke="{}" stroke-width="0.8"/>"##,
            p.baseline_bar, p.baseline_stroke
        );

        let by = y + bar_h_fix + 3.0;
        let bw = (sx(row.bayes_mean_runs) - x0).max(1.0);
        let _ = writeln!(
            s,
            r##"<rect x="{x0:.1}" y="{by:.1}" width="{bw:.1}" height="{bar_h_bay:.1}" fill="{}"/>"##,
            p.cyan
        );

        let (x10, x90) = (sx(row.bayes_p10_runs), sx(row.bayes_p90_runs));
        let ym = by + bar_h_bay * 0.5;
        let _ = writeln!(
            s,
            r##"<line x1="{x10:.1}" y1="{ym:.1}" x2="{x90:.1}" y2="{ym:.1}" stroke="{}" stroke-width="1.3"/>"##,
            p.ink
        );
        let _ = writeln!(
            s,
            r##"<line x1="{x10:.1}" y1="{:.1}" x2="{x10:.1}" y2="{:.1}" stroke="{}" stroke-width="1.3"/>"##,
            ym - 3.0,
            ym + 3.0,
            p.ink
        );
        let _ = writeln!(
            s,
            r##"<line x1="{x90:.1}" y1="{:.1}" x2="{x90:.1}" y2="{:.1}" stroke="{}" stroke-width="1.3"/>"##,
            ym - 3.0,
            ym + 3.0,
            p.ink
        );

        let (xo, yo) = (sx(row.repeat_oracle_es_mean_runs), y + bar_h_fix * 0.5);
        let _ = writeln!(
            s,
            r##"<polygon points="{xo:.1},{:.1} {:.1},{yo:.1} {xo:.1},{:.1} {:.1},{yo:.1}" fill="{}" stroke="{}" stroke-width="1"/>"##,
            yo - 3.5,
            xo + 3.5,
            yo + 3.5,
            xo - 3.5,
            p.bg,
            p.oracle_tick
        );

        let xs = sx(row.shannon_lower_bound);
        let _ = writeln!(
            s,
            r##"<line x1="{xs:.1}" y1="{:.1}" x2="{xs:.1}" y2="{:.1}" stroke="{}" stroke-width="1.5" stroke-dasharray="3,2"/>"##,
            y - 2.0,
            by + bar_h_bay + 2.0,
            p.vermilion
        );

        let _ = writeln!(
            s,
            r##"<text x="1084" y="{:.1}" text-anchor="end" class="mono" font-size="10.5" font-weight="600" fill="{}">{:.2}x</text>"##,
            y + bar_h_fix,
            p.cyan,
            row.speedup_vs_fixed_es
        );
        let _ = writeln!(
            s,
            r##"<text x="1084" y="{:.1}" text-anchor="end" class="mono" font-size="8.5" fill="{}">{:.0} vs {:.0} · e {:.1}%/{:.1}%</text>"##,
            y + bar_h_fix + bar_h_bay + 1.0,
            p.muted,
            row.bayes_mean_runs,
            row.repeat_fixed_es_mean_runs,
            row.bayes_false_id_rate * 100.0,
            row.repeat_fixed_es_false_id_rate * 100.0
        );
    }

    let ly = 493.0;
    let _ = writeln!(
        s,
        r##"<rect x="586" y="{:.1}" width="10" height="8" fill="{}"/>"##,
        ly - 7.0,
        p.cyan
    );
    let _ = writeln!(
        s,
        r##"<text x="600" y="{ly:.1}" class="mono" font-size="9" fill="{}">bayes-bisect</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<rect x="686" y="{:.1}" width="10" height="8" fill="{}" stroke="{}" stroke-width="0.7"/>"##,
        ly - 7.0,
        p.baseline_bar,
        p.baseline_stroke
    );
    let _ = writeln!(
        s,
        r##"<text x="700" y="{ly:.1}" class="mono" font-size="9" fill="{}">repeat-N (fix)</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<polygon points="804,{:.1} 808,{:.1} 804,{:.1} 800,{:.1}" fill="{}" stroke="{}" stroke-width="1"/>"##,
        ly - 7.0,
        ly - 3.0,
        ly + 1.0,
        ly - 3.0,
        p.bg,
        p.oracle_tick
    );
    let _ = writeln!(
        s,
        r##"<text x="814" y="{ly:.1}" class="mono" font-size="9" fill="{}">oracle-p repeat-N</text>"##,
        p.ink
    );
    let _ = writeln!(
        s,
        r##"<line x1="940" y1="{:.1}" x2="956" y2="{:.1}" stroke="{}" stroke-width="1.5" stroke-dasharray="3,2"/>"##,
        ly - 3.0,
        ly - 3.0,
        p.vermilion
    );
    let _ = writeln!(
        s,
        r##"<text x="962" y="{ly:.1}" class="mono" font-size="9" fill="{}">Fano Z-LB</text>"##,
        p.vermilion
    );
}
