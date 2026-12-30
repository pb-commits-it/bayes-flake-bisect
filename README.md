# bayes-flake-bisect

Single-binary Bayesian `git bisect` and schedule-perturbation runner (`bayes-bisect`) that isolates intermittent regressions failing as rarely as `1 in 12` (`p ≈ 0.083`) runs.

Deterministic `git bisect` breaks on flaky tests: a single false pass sends half-splitting down the wrong branch permanently. Standard `repeat-N` wrappers work around this by paying worst-case repetition counts on every commit. `bayes-bisect` replaces binary half-splitting with exact closed-form log-space Beta-Binomial change-point inference, mutual-information commit selection (`MaxInfoGain`), parallel detached `git worktree` execution, and automatic posterior-confidence termination.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/posterior-waterfall-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/posterior-waterfall.svg">
  <img alt="Simulated posterior density waterfall at p=1/12 over 1,000 commits and n=500 trial Monte-Carlo sample-efficiency comparison against repeat-N binary search" src="assets/posterior-waterfall.svg" width="1120">
</picture>

## Why it works

1. **Exact pooled Beta-Binomial change-point posterior (`src/math/posterior.rs`):**
   Given topologically ordered commits $c_0$ (known good) and $c_1, \dots, c_M$ (candidates in `good..bad`, linear or merge DAG), culprit hypothesis $C = c$ assigns a single shared latent failure rate $p_1 \sim \text{Beta}(\alpha_1, \beta_1)$ to all tested descendants $j \succeq c$ and background rate $p_0$ (`0` by default, or $\text{Beta}(\alpha_0, \beta_0)$ with `--noise-prior`) to non-descendants $j \not\succeq c$. Pooling counts $(F_{\ge c}, S_{\ge c})$ and $(F_{\not\succeq c}, S_{\not\succeq c})$ yields a closed-form log marginal likelihood in Lanczos $\ln\Gamma$:
   $$\ln P(D \mid C = c) = \bigl[\ln B(\alpha_1 + F_{\ge c}, \beta_1 + S_{\ge c}) - \ln B(\alpha_1, \beta_1)\bigr] + \bigl[\ln B(\alpha_0 + F_{\not\succeq c}, \beta_0 + S_{\not\succeq c}) - \ln B(\alpha_0, \beta_0)\bigr]$$
   Under exact $p_0 = 0$, any single observed failure at commit $j$ hard-prunes every candidate $c \not\preceq j$ ($F_{\not\succeq c} > 0$). Updates are strictly permutation-invariant and immune to `f64` underflow across `10,000+` trials. Untestable (`exit 125`) commits are masked from future probe selection while keeping their hypotheses and prior observations intact; observationally indistinguishable skipped ranges converge on their exact combined equivalence-class mass.

2. **Mutual-information commit selection & parallel lookahead (`src/math/selector.rs`):**
   Each probe maximizes exact 1-step expected information gain $I(C; Y_j \mid D) = H(C \mid D) - \mathbb{E}[H(C \mid D \cup \{(j, Y_j)\})]$ using the exact posterior-predictive failure probability $\hat{p}_{1,c}(D) = (\alpha_1 + F_{\ge c}) / (\alpha_1 + \beta_1 + F_{\ge c} + S_{\ge c})$. On linear chains, prefix/suffix sums evaluate all $M$ candidates in $O(M)$ time. When `--jobs K > 1`, subsequent slots use fantasized-observation lookahead (sharing the DAG via `Arc<CommitDag>`) so parallel workers spread across informative commits early and focus on confirmation late.

3. **Zero mutation of your working tree & clean process reaping (`src/git/`, `src/runner/`):**
   - Never runs `git checkout` in your primary repository (`git status`, index, and untracked files stay untouched).
   - Creates `K` detached worktrees sequentially under an atomic `0700` `$TMPDIR/bayes-bisect-<pid>-*` directory (avoiding `.git/config.lock` races), scrubs inherited `GIT_*` and `GIT_CONFIG_*` environment variables, pins `GIT_CEILING_DIRECTORIES` on slot operations, and removes only its own worktree metadata on `Drop` without running global `git worktree prune`.
   - Spawns each test command in its own process group (`process_group(0)`), pins exited zombies with `waitid(WNOWAIT)` before `killpg(SIGKILL)` to prevent PID-reuse races, bounds stdout/stderr pipe drain (`64 KiB` / `500 ms`), and offers `--stress yield-jitter` and Linux `sched_setaffinity` `--stress core-pin` race amplifiers (cpuset-aware; no-op on macOS).

## Case Study & Simulated Benchmarks

All results below were recorded on CPU only (AMD Ryzen 7 9700X, 8 cores / 16 threads, Linux x86_64; GPU: not measured). Section 1 reports measured runs on a real `git` repository alongside its simulated 50-commit baseline; Section 2 reports simulated Monte-Carlo benchmarks over `1,000` commits.

### 1. Measured real 50-commit `git` repository (`1-in-12` intermittent failure, `--jobs 4`)

On a 50-commit repository where commit `#31` introduces an atomic `p = 1/12` (`8.33%`) failure (harness in `tests/real_git_flake_integration.rs`, running `bayes-bisect run --jobs 4 --confidence 0.995`; parallel wave scheduling introduces minor completion-order variance across runs):

- **Reproducible 50-commit simulated baseline (`n = 500` trials, `--jobs 1`):** `bayes-bisect bench --commits 50 --rates 0.0833333333 --trials 500 --seed 20261221` gives **median `253` runs** (mean `277.5`, `p10–p90: 138–451`, false-ID `0.60%`) against a Fano Z-channel lower bound of `122.6` runs ($\delta = 0.005$).
- **Multi-seed real-`git` distribution (`15` independent seeds `20261221 + k * 1_000_003`, `k = 0..14`, `--jobs 4`, `--max-runs 800`):** **15/15** runs isolated exact culprit `#31` with **median `284` candidate runs** (mean `316.8`, **range `136–600` runs**, median wall clock `~3.6 s`). Using `--jobs 4` incurs modest parallel wave overshoot relative to the sequential median in exchange for `~4x` wall-clock concurrency.
- **Regression-test fixed seed (`20261221`, lucky/best-case draw):** Across `6` repeats on `seed 20261221`, runs converged in **`68–172` runs** (**median `140` runs**, `~2.0 s` wall clock; best-case scheduling draws reach as low as `68–72` runs / `17–18` waves, `>99.6%` posterior). This fixed seed is kept in `tests/real_git_flake_integration.rs` for fast deterministic local test execution rather than as a typical run count: its first `32` buggy probes happen to draw `8` failures (`25.0%` empirical burst vs `8.33%` nominal).
- **Offline replay:** `bayes-bisect replay-log bisect-report.json` deterministically reconstructs the identical MAP culprit and posterior trajectory from the saved JSON audit log.

### 2. Simulated `1,000`-commit Monte-Carlo benchmark (`n = 500` trials/rate, `seed = 20261221`)

Comparing a single fixed-prior `bayes-bisect` configuration (`Beta(1.0, 3.0)`, `stop ≥ 99.5%`, unknown $p$) against:
- **Fix-ES:** Unknown-$p$ `repeat-N` binary search with early stopping on failure, sized to $N = \lceil \ln(0.005 / \log_2 1000) / \ln(1 - 0.05) \rceil = 149$ to hold $\le 0.5\%$ false-ID across $[0.05, 0.50]$.
- **Orc-ES / Orc-Full:** Idealized oracle-$p$ `repeat-N` that knows the hidden $p$ ahead of time ($N(p)$ with/without early stopping).
- **FanoLB:** Exact Fano Z-channel lower bound $((1 - \delta) \log_2 M - h_2(\delta)) / C_Z(p)$ at $\delta = 0.005$.

| True flake rate $p$ | $N_{\text{fix}}$ | $N_{\text{orc}}$ | FanoLB | `bayes-bisect` mean (`p10–p90`) | Bayes Err% | Fix-ES mean | Fix-ES Err% | Orc-ES mean | Orc-ES Err% | Orc-Full mean | Speedup vs Fix-ES |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0500` (`1-in-20`) | `149` | `149` | `366.0` | **644.8** (`372–927`) | `1.60%` | `826.9` | `0.60%` | `827.3` | `0.00%` | `1486.4` | **1.28x** |
| `0.0833` (`1-in-12`) | `149` | `88` | `217.3` | **379.7** (`231–549`) | `1.20%` | `786.7` | `0.00%` | `490.8` | `0.60%` | `876.1` | **2.07x** |
| `0.1500` (`1-in-7`) | `149` | `47` | `117.9` | **213.1** (`131–314`) | `0.80%` | `773.7` | `0.00%` | `266.7` | `0.00%` | `469.0` | **3.63x** |
| `0.3000` (`1-in-3`) | `149` | `22` | `55.8` | **98.6** (`62–144`) | `0.00%` | `745.5` | `0.00%` | `124.2` | `0.40%` | `219.3` | **7.56x** |
| `0.5000` (`1-in-2`) | `149` | `11` | `30.7` | **64.5** (`42–87`) | `0.00%` | `746.2` | `0.00%` | `64.4` | `0.40%` | `109.8` | **11.57x** |
| **Aggregate** | `149` | — | — | — | **`0.72%`** | — | **`0.12%`** | **`1.21x` geo** | **`0.28%`** | **`2.13x` geo** | **`3.85x` geo (`5.22x` mean)** |

Medians closely track the reported means across all five rates (`616`, `368`, `201`, `91`, and `63` runs for `p = 0.05..0.50`), matching the near-median `357`-run simulated trace shown in Panel A at `p = 1/12`.

**Calibration & speed-vs-error tradeoff:** Under `Beta(1.0, 3.0)` (prior mean `0.25`), Bayesian error averaged over $p \sim \text{Beta}(1, 3)$ is bounded by $1 - 0.995 = 0.5\%$, while fixed point-wise $p = 0.05$ in the left tail observes `1.60%` (`8/500`) vs Fix-ES `0.60%` (`3/500`). For tighter worst-case tail error on rare flakes:
- `--confidence 0.998`: Bayes avg error drops to `0.36%` (`0.80%` at `p = 0.05`, `0.60%` at `p = 0.0833`) at **`3.88x` geomean speedup** vs Fix-ES (`N = 166`, avg error `0.12%`).
- `--prior-alpha 0.5 --prior-beta 5.0`: Bayes avg error drops to `0.24%` (`0.80%` at `p = 0.05`, `0.40%` at `p = 0.0833`, `0.00%` at `p ≥ 0.15`) at **`3.23x` geomean speedup** vs Fix-ES (`N = 149`, avg error `0.08%`).

Reproduce all three configurations verbatim:

```bash
# Default Beta(1.0, 3.0), stop >= 99.5%
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --assert-speedup 3.2

# Tighter confidence stop (99.8%)
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --confidence 0.998

# Sparse-flake prior Beta(0.5, 5.0)
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --prior-alpha 0.5 --prior-beta 5.0
```

## Usage

### Build (`rustc 1.85+`, tested locally on `1.85.0` and current stable)

```bash
cargo build --release --locked
```

### Run Bayesian bisection

```bash
bayes-bisect run \
  --good v1.4.0 \
  --bad HEAD \
  --confidence 0.995 \
  --max-runs 400 \
  --jobs 4 \
  --stress yield-jitter \
  --timeout-ms 30000 \
  --json-out bisect-report.json \
  -- cargo test --test race_suite -- --nocapture
```

Enable pre-culprit background noise tolerance if `--good` itself has occasional unrelated flakes:

```bash
bayes-bisect run --good v1.4.0 --bad HEAD --noise-prior 0.5,50.0 -- ./scripts/test.sh
```

Replay and re-analyze a saved audit log offline (including sensitivity sweeps with alternate priors):

```bash
bayes-bisect replay-log bisect-report.json --prior-alpha 0.5 --prior-beta 5.0
```

### Child command exit-code semantics

- Relative program paths containing a path separator (such as `./scripts/test.sh`) resolve explicitly against each ephemeral worktree slot directory; bare commands (such as `cargo`) resolve via `PATH`.
- Child exit `0` counts as **Pass**; exit `125` counts as **Skip** (untestable, matching `git bisect`); any other non-zero exit code, signal death, or `--timeout-ms` expiry counts as **Fail**. If a test script was added partway through history (causing `126`/`127` on older commits), wrap it in a small driver that exits `125` when the target file or build fails.

### `bayes-bisect` exit codes

| Code | Meaning |
|---:|---|
| `0` | Culprit commit (or indistinguishable skipped range) isolated at posterior `>= --confidence` (also `--help` / `--version` and passing `bench`) |
| `1` | Runtime, git, report-schema, prior-parameter validation, or `--assert-speedup` error |
| `2` | CLI argument parse/usage error (`clap`), **or** `--max-runs` exhausted before convergence (prints top-3 credible set; use `--json-out` to disambiguate `status: "max-runs-exhausted"` in automation) |
| `3` | `--good` (or incompatible history) failed under exact `p_0 = 0` model; retry with `--noise-prior` |
| `125` | All remaining culprit candidates returned `exit 125` (untestable) |
| `128+sig` | Interrupted by `SIGINT` / `SIGTERM` after cleaning up child process groups and ephemeral worktrees |

## Verification

All verification runs locally and offline (no hosted GitHub Actions workflows):

```bash
./scripts/verify.sh
```

Runs `rustfmt --check`, `clippy --workspace --all-targets --locked -- -D warnings`, unit/property/integration/hygiene test suites, the `1,000`-commit Monte-Carlo `>= 3.2x` speedup check, and a fail-closed `.github/` directory guard, plus local `gitleaks` and `cargo audit` when installed. When the `rustup` `1.85.0` toolchain is installed, `./scripts/verify.sh` also runs `clippy` and the full test suite on MSRV `1.85.0` (set `VERIFY_REQUIRE_MSRV=1` to fail closed if `1.85.0` is absent).

## License

MIT — see [LICENSE](LICENSE).
