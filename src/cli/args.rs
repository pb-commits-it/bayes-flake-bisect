//! CLI argument definitions and strict validation for `bayes-bisect`.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand};

use crate::cli::drift::DriftScope;
use crate::math::{DispatchMode, FaultModel, PriorConfig, SchedulerKind};
use crate::runner::StressMode;

/// Bayesian git bisect and schedule-perturbation runner for intermittent test failures.
#[derive(Parser, Debug)]
#[command(name = "bayes-bisect", version, about)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Run Bayesian bisection over a git commit range using isolated detached worktrees.
    Run(RunArgs),
    /// Run reproducible Monte-Carlo benchmarks comparing Bayesian bisection against repeat-N.
    Bench(BenchArgs),
    /// Reconstruct and verify posterior inference offline from a saved JSON report or JSONL journal.
    ReplayLog(ReplayLogArgs),
    /// Evaluate an exact 1-sample or 2-sample Bayesian CI failure-rate drift gate (exit 0 pass, 4 breached).
    DriftGate(DriftGateArgs),
    /// Run reproducible fixed-budget Monte-Carlo calibration and multi-fault confusion diagnostics.
    Calibrate(CalibrateArgs),
}

#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Number of candidate commits in the simulated history.
    #[arg(long, default_value_t = 1000, value_parser = parse_commits)]
    pub commits: usize,
    /// Comma-separated failure probabilities in `(0, 1)`.
    #[arg(long, default_value = "0.05,0.0833,0.15,0.30,0.50", value_delimiter = ',', value_parser = parse_rate)]
    pub rates: Vec<f64>,
    /// Number of Monte-Carlo trials per failure rate.
    #[arg(long, default_value_t = 500, value_parser = parse_trials)]
    pub trials: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 20261221)]
    pub seed: u64,
    /// Posterior confidence threshold for stopping.
    #[arg(long, default_value_t = 0.995)]
    pub confidence: f64,
    /// Beta prior alpha for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 1.0)]
    pub prior_alpha: f64,
    /// Beta prior beta for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 3.0)]
    pub prior_beta: f64,
    /// Number of parallel worker slots to simulate (default 1 = sequential).
    #[arg(long, default_value_t = 1, value_parser = parse_jobs)]
    pub jobs: usize,
    /// Parallel batch scheduler to simulate (`adaptive` or `modal`).
    #[arg(long, default_value = "adaptive")]
    pub scheduler: SchedulerKind,
    /// Emit structured JSON benchmark output instead of an ASCII table.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    /// Exit non-zero if geometric mean speedup vs unknown-p repeat-N is below this threshold.
    #[arg(long)]
    pub assert_speedup: Option<f64>,
    /// Optional output directory for light/dark SVG posterior waterfall plates.
    #[arg(long)]
    pub emit_waterfall_dir: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct RunArgs {
    /// Path to the target git repository (defaults to current directory).
    #[arg(long, default_value = ".")]
    pub repo: PathBuf,
    /// Known-good ancestor revision.
    #[arg(long)]
    pub good: String,
    /// Known-bad descendant revision.
    #[arg(long)]
    pub bad: String,
    /// Posterior probability threshold for single-culprit termination.
    #[arg(long, default_value_t = 0.995)]
    pub confidence: f64,
    /// Maximum number of candidate test runs before stopping with exit code 2.
    #[arg(long, default_value_t = 400, value_parser = parse_max_runs)]
    pub max_runs: usize,
    /// Beta prior alpha for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 1.0)]
    pub prior_alpha: f64,
    /// Beta prior beta for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 3.0)]
    pub prior_beta: f64,
    /// Optional pre-culprit background noise prior `alpha0,beta0` (e.g. `0.5,50.0`).
    #[arg(long, value_parser = parse_noise_prior)]
    pub noise_prior: Option<(f64, f64)>,
    /// Fault model (`single`, `two-fault`, `fix-and-regress`, `auto`).
    #[arg(long, default_value = "single")]
    pub model: FaultModel,
    /// Number of parallel ephemeral detached git worktrees.
    #[arg(long, default_value_t = 1, value_parser = parse_jobs)]
    pub jobs: usize,
    /// Parallel batch scheduler (`adaptive` or `modal`).
    #[arg(long, default_value = "adaptive")]
    pub scheduler: SchedulerKind,
    /// Parallel worker dispatch mode (`async` or `wave`).
    #[arg(long, default_value = "async")]
    pub dispatch: DispatchMode,
    /// Optional deterministic seed for probe env `BAYES_BISECT_SEED` and trajectory lookahead.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Minimum relative EIG ratio (`eig_s / eig_0`) in `[0.0, 1.0]` to schedule additional parallel slots.
    #[arg(long, default_value_t = 0.15, value_parser = parse_unit_interval)]
    pub min_batch_efficiency: f64,
    /// Schedule-perturbation mode (`none`, `yield-jitter`, `core-pin`).
    #[arg(long, default_value = "none")]
    pub stress: StressMode,
    /// Per-run command timeout in milliseconds.
    #[arg(long, default_value_t = 30_000, value_parser = clap::value_parser!(u64).range(1..=86_400_000))]
    pub timeout_ms: u64,
    /// Optional output path for the structured JSON audit report.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
    /// Optional output path for strict XML 1.0 JUnit test report.
    #[arg(long)]
    pub junit_out: Option<PathBuf>,
    /// Optional output path for OASIS SARIF 2.1.0 report.
    #[arg(long)]
    pub sarif_out: Option<PathBuf>,
    /// Optional output path for per-commit posterior curve and 95% Beta CI JSON.
    #[arg(long)]
    pub posterior_curve_out: Option<PathBuf>,
    /// Optional inline CI failure-rate ceiling in `(0, 1)`; exits 4 if breached on convergence.
    #[arg(long, value_parser = parse_rate)]
    pub drift_max_rate: Option<f64>,
    /// Posterior exceedance confidence threshold for `--drift-max-rate` in `(0, 1)`.
    #[arg(long, default_value_t = 0.95, value_parser = parse_confidence_open)]
    pub drift_confidence: f64,
    /// Create a new crash-safe hash-chained JSONL session journal at this path.
    #[arg(long, conflicts_with = "resume")]
    pub journal: Option<PathBuf>,
    /// Resume an interrupted or exhausted session from an existing JSONL journal.
    #[arg(long, conflicts_with = "journal")]
    pub resume: Option<PathBuf>,
    /// Discard an unterminated trailing partial line when resuming a crashed journal.
    #[arg(long, default_value_t = false, requires = "resume")]
    pub recover_truncated: bool,
    /// Suppress per-step terminal progress sparklines.
    #[arg(long, default_value_t = false)]
    pub quiet: bool,
    /// Test command and arguments (after `--`).
    #[arg(last = true, required = true, num_args = 1..)]
    pub test_cmd: Vec<String>,
}

#[derive(Args, Debug)]
pub struct ReplayLogArgs {
    /// Path to a JSON audit report previously written by `bayes-bisect run --json-out`.
    pub report_path: PathBuf,
    /// Optional override for posterior confidence threshold.
    #[arg(long)]
    pub confidence: Option<f64>,
    /// Optional override for post-culprit Beta prior alpha.
    #[arg(long)]
    pub prior_alpha: Option<f64>,
    /// Optional override for post-culprit Beta prior beta.
    #[arg(long)]
    pub prior_beta: Option<f64>,
    /// Optional override for background noise prior `alpha0,beta0`.
    #[arg(long, value_parser = parse_noise_prior)]
    pub noise_prior: Option<(f64, f64)>,
    /// Optional override for fault model (`single`, `two-fault`, `fix-and-regress`, `auto`).
    #[arg(long)]
    pub model: Option<FaultModel>,
    /// Ignore an unterminated trailing partial line when replaying a JSONL journal read-only.
    #[arg(long, default_value_t = false)]
    pub recover_truncated: bool,
    /// Optional path to write the replayed JSON audit report.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
    /// Optional output path for strict XML 1.0 JUnit test report.
    #[arg(long)]
    pub junit_out: Option<PathBuf>,
    /// Optional output path for OASIS SARIF 2.1.0 report.
    #[arg(long)]
    pub sarif_out: Option<PathBuf>,
    /// Optional output path for per-commit posterior curve and 95% Beta CI JSON.
    #[arg(long)]
    pub posterior_curve_out: Option<PathBuf>,
    /// Optional inline CI failure-rate ceiling in `(0, 1)`; exits 4 if breached on convergence.
    #[arg(long, value_parser = parse_rate)]
    pub drift_max_rate: Option<f64>,
    /// Posterior exceedance confidence threshold for `--drift-max-rate` in `(0, 1)`.
    #[arg(long, default_value_t = 0.95, value_parser = parse_confidence_open)]
    pub drift_confidence: f64,
}

#[derive(Args, Debug)]
#[command(group(
    ArgGroup::new("baseline")
        .required(true)
        .args(["baseline_rate", "baseline_report"])
))]
pub struct DriftGateArgs {
    /// Path to the current JSON audit report or JSONL journal.
    #[arg(long)]
    pub report: PathBuf,
    /// Fixed baseline failure rate in `[0, 1)` for 1-sample drift gate.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_nonneg_unit)]
    pub baseline_rate: Option<f64>,
    /// Path to a baseline JSON audit report or JSONL journal for exact 2-sample drift gate.
    #[arg(long)]
    pub baseline_report: Option<PathBuf>,
    /// Maximum allowed failure-rate increase in `[0, 1)` (default `0.02`).
    #[arg(long, default_value_t = 0.02, allow_hyphen_values = true, value_parser = parse_nonneg_unit)]
    pub max_delta: f64,
    /// Posterior breach probability threshold in `(0, 1)` (default `0.95`).
    #[arg(long, default_value_t = 0.95, value_parser = parse_confidence_open)]
    pub gate_confidence: f64,
    /// Observation pooling scope (`culprit` or `all-candidates`).
    #[arg(long, default_value = "culprit")]
    pub scope: DriftScope,
    /// Permit evaluating an unconverged report when paired with `--scope all-candidates`.
    #[arg(long, default_value_t = false)]
    pub allow_unconverged: bool,
    /// Beta prior alpha for drift-gate rate posteriors (default `1.0`).
    #[arg(long, default_value_t = 1.0)]
    pub prior_alpha: f64,
    /// Beta prior beta for drift-gate rate posteriors (default `1.0`).
    #[arg(long, default_value_t = 1.0)]
    pub prior_beta: f64,
    /// Optional output path for structured JSON drift report.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
    /// Optional output path for strict XML 1.0 JUnit report including drift result.
    #[arg(long)]
    pub junit_out: Option<PathBuf>,
    /// Optional output path for OASIS SARIF 2.1.0 report including drift result.
    #[arg(long)]
    pub sarif_out: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct CalibrateArgs {
    /// Number of candidate commits in simulated linear histories.
    #[arg(long, default_value_t = 100, value_parser = parse_commits)]
    pub commits: usize,
    /// Number of Monte-Carlo trials for prior-predictive calibration.
    #[arg(long, default_value_t = 200, value_parser = parse_trials)]
    pub trials: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 20261221)]
    pub seed: u64,
    /// Posterior confidence stopping threshold.
    #[arg(long, default_value_t = 0.995)]
    pub confidence: f64,
    /// Beta prior alpha for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 1.0)]
    pub prior_alpha: f64,
    /// Beta prior beta for post-culprit failure rate p_1.
    #[arg(long, default_value_t = 3.0)]
    pub prior_beta: f64,
    /// Comma-separated scenario groups (`all`, `prior-predictive`, `fixed-rates`, `multi-fault`, `parallel`).
    #[arg(long, default_value = "all", value_delimiter = ',', value_parser = parse_calibrate_scenario)]
    pub scenarios: Vec<String>,
    /// Parallel worker slots for adaptive-vs-modal overshoot calibration.
    #[arg(long, default_value_t = 4, value_parser = parse_jobs)]
    pub jobs: usize,
    /// Primary parallel scheduler label (`adaptive` or `modal`).
    #[arg(long, default_value = "adaptive")]
    pub scheduler: SchedulerKind,
    /// Emit structured JSON calibration output instead of ASCII tables.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    /// Fail closed (exit 1) if prior-predictive fixed-budget ECE exceeds this bound (or is NaN).
    #[arg(long)]
    pub assert_max_ece: Option<f64>,
    /// Fail closed (exit 1) if prior-predictive false-ID rate exceeds this bound (or is NaN).
    #[arg(long)]
    pub assert_max_false_id: Option<f64>,
    /// Fail closed (exit 1) if core 3-scenario multi-fault accuracy falls below this bound (or is NaN).
    #[arg(long)]
    pub assert_min_model_accuracy: Option<f64>,
    /// Optional output directory for light/dark SVG calibration reliability plates.
    #[arg(long)]
    pub emit_svg_dir: Option<PathBuf>,
}

impl RunArgs {
    pub fn prior_config(&self) -> Result<PriorConfig, String> {
        let cfg = PriorConfig {
            culprit_alpha: self.prior_alpha,
            culprit_beta: self.prior_beta,
            background_noise: self.noise_prior,
            confidence_stop: self.confidence,
        };
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// Parses a comma-separated positive `(alpha0, beta0)` noise prior pair.
pub fn parse_noise_prior(raw: &str) -> Result<(f64, f64), String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(format!(
            "expected 'alpha,beta' for --noise-prior, got {raw:?}"
        ));
    }
    let a: f64 = parts[0]
        .trim()
        .parse()
        .map_err(|_| format!("invalid alpha in --noise-prior: {:?}", parts[0]))?;
    let b: f64 = parts[1]
        .trim()
        .parse()
        .map_err(|_| format!("invalid beta in --noise-prior: {:?}", parts[1]))?;
    if !a.is_finite()
        || a <= 0.0
        || a > crate::math::prior::MAX_PRIOR_PARAM
        || !b.is_finite()
        || b <= 0.0
        || b > crate::math::prior::MAX_PRIOR_PARAM
    {
        return Err("--noise-prior values must be finite and in (0, 1e6]".to_owned());
    }
    Ok((a, b))
}

fn parse_max_runs(raw: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid --max-runs value: {raw:?}"))?;
    if !(1..=100_000).contains(&val) {
        return Err(format!("--max-runs must be in 1..=100000, got {val}"));
    }
    Ok(val)
}

fn parse_jobs(raw: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid --jobs value: {raw:?}"))?;
    if !(1..=64).contains(&val) {
        return Err(format!("--jobs must be in 1..=64, got {val}"));
    }
    Ok(val)
}

fn parse_commits(raw: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid --commits value: {raw:?}"))?;
    if !(2..=50_000).contains(&val) {
        return Err(format!("--commits must be in 2..=50000, got {val}"));
    }
    Ok(val)
}

fn parse_trials(raw: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid --trials value: {raw:?}"))?;
    if !(1..=50_000).contains(&val) {
        return Err(format!("--trials must be in 1..=50000, got {val}"));
    }
    Ok(val)
}

fn parse_rate(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid rate in --rates: {trimmed:?}"))?;
    if !val.is_finite() || val <= 0.0 || val >= 1.0 {
        return Err(format!("each rate must be strictly in (0, 1), got {val}"));
    }
    Ok(val)
}

fn parse_unit_interval(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid --min-batch-efficiency value: {trimmed:?}"))?;
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(format!(
            "--min-batch-efficiency must be within [0.0, 1.0], got {val}"
        ));
    }
    Ok(val)
}

fn parse_nonneg_unit(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid probability/delta value: {trimmed:?}"))?;
    if !val.is_finite() || !(0.0..1.0).contains(&val) {
        return Err(format!(
            "value must be finite and within [0.0, 1.0), got {val}"
        ));
    }
    Ok(val)
}

fn parse_calibrate_scenario(raw: &str) -> Result<String, String> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "all" | "prior-predictive" | "fixed-rates" | "multi-fault" | "parallel" => Ok(norm),
        _ => Err(format!(
            "invalid --scenarios value {raw:?}; expected all, prior-predictive, fixed-rates, multi-fault, or parallel"
        )),
    }
}

fn parse_confidence_open(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid confidence value: {trimmed:?}"))?;
    if !val.is_finite() || val <= 0.0 || val >= 1.0 {
        return Err(format!(
            "confidence must be finite and strictly in (0.0, 1.0), got {val}"
        ));
    }
    Ok(val)
}
