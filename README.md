# bayes-flake-bisect

Single-binary Bayesian `git bisect` and schedule-perturbation runner (`bayes-bisect`) that isolates intermittent regressions failing as rarely as `1 in 12` (`p ≈ 0.083`) runs — including multi-fault escalations, independent merge-branch regressions, and non-monotone `regress -> fix -> re-regress` histories.

Deterministic `git bisect` breaks on flaky tests: a single false pass sends half-splitting down the wrong branch permanently. Standard `repeat-N` wrappers work around this by paying worst-case repetition counts on every commit. `bayes-bisect` replaces binary half-splitting with exact closed-form log-space Beta-Binomial change-point inference, budgeted hedged mutual-information commit selection (`MaxInfoGain`), asynchronous parallel detached `git worktree` execution with straggler cancellation, crash-safe hash-chained JSONL session journaling, offline CI exporters/drift gates, and fixed-budget Monte-Carlo calibration diagnostics.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/posterior-waterfall-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/posterior-waterfall.svg">
  <img alt="Simulated posterior density waterfall at p=1/12 over 1,000 commits and n=500 trial Monte-Carlo sample-efficiency comparison against repeat-N binary search" src="assets/posterior-waterfall.svg" width="1120">
</picture>

## Why it works

1. **Exact pooled Beta-Binomial & multi-fault change-point posterior (`src/math/posterior.rs`, `src/math/multi_fault.rs`):**
   Given topologically ordered commits $c_0$ (known good) and $c_1, \dots, c_M$ (candidates in `good..bad`, linear or merge DAG), culprit hypothesis $C = c$ assigns a single shared latent failure rate $p_1 \sim \text{Beta}(\alpha_1, \beta_1)$ to all tested descendants $j \succeq c$ and background rate $p_0$ (`0` by default, or $\text{Beta}(\alpha_0, \beta_0)$ with `--noise-prior`) to non-descendants $j \not\succeq c$. Pooling counts $(F_{\ge c}, S_{\ge c})$ and $(F_{\not\succeq c}, S_{\not\succeq c})$ yields a closed-form log marginal likelihood in Lanczos $\ln\Gamma$:
   $$\ln P(D \mid C = c) = \bigl[\ln B(\alpha_1 + F_{\ge c}, \beta_1 + S_{\ge c}) - \ln B(\alpha_1, \beta_1)\bigr] + \bigl[\ln B(\alpha_0 + F_{\not\succeq c}, \beta_0 + S_{\not\succeq c}) - \ln B(\alpha_0, \beta_0)\bigr]$$
   Under exact $p_0 = 0$, any single observed failure at commit $j$ hard-prunes every candidate $c \not\preceq j$ ($F_{\not\succeq c} > 0$). Updates are strictly permutation-invariant and immune to `f64` underflow across `50,000+` trials. Untestable (`exit 125`) commits are masked from future probe selection while keeping their hypotheses and prior observations intact; observationally indistinguishable skipped ranges converge on their exact combined equivalence-class mass.
   - **Multi-fault & non-monotone models (`--model single|two-fault|fix-and-regress|auto`):** Exact observationally-constant block compression models two-fault escalations, independent regressions on separate merge branches (without triggering false `p_0 = 0` contradictions), and linear `regress -> fix -> re-regress` triples. Under `--model auto`, non-overlapping identifiable regimes, `bad`-tip preflight, Bayesian model averaging (`P_BMA`) primary-culprit stopping, and Jeffreys log Bayes factors (`ln BF >= 2.3`) distinguish single-fault and multi-fault histories without stalling single-fault convergence; regime kinds are classified from exact posterior probabilities (`P(p_a > p_b | D) >= 0.95`) via pure-Rust regularized incomplete beta quadrature (`src/math/beta_cdf.rs`).

2. **Budgeted hedged `MaxInfoGain` scheduling & async worktree dispatch (`src/math/selector.rs`, `src/math/scheduler.rs`, `src/cli/dispatcher.rs`):**
   Each probe maximizes exact 1-step expected information gain $I(C; Y_j \mid D) = H(C \mid D) - \mathbb{E}[H(C \mid D \cup \{(j, Y_j)\})]$ using the exact posterior-predictive failure probability $\hat{p}_{1,c}(D) = (\alpha_1 + F_{\ge c}) / (\alpha_1 + \beta_1 + F_{\ge c} + S_{\ge c})$. On linear chains, prefix/suffix sums evaluate all $M$ candidates in $O(M)$ time.
   - When `--jobs K > 1`, `--scheduler adaptive` (default) uses a hard-budgeted 3-tier hedged lookahead (exact $2^s$-branch outcome tree over all commits -> representative block candidates -> deterministic chained-`SplitMix64` posterior-predictive trajectories, capped at `2,000,000` ops/decision), exact outcome-tree convergence capping (`P(converged after slot 0 | D) >= 0.5`), and `--min-batch-efficiency` pruning to prevent end-of-run parallel overshoot.
   - `--dispatch async` (default) dispatches jobs dynamically to idle worktrees and cancels in-flight stragglers immediately upon convergence, exhaustion, contradiction, or signal (cancelled probes are counted in `cancelled_runs` and never recorded in `trials` or journals). `--dispatch wave --seed <S>` executes lockstep deterministic waves, recording every completed probe in each wave before checking convergence (bit-for-bit deterministic whenever the child command depends only on the checked-out commit and injected `BAYES_BISECT_*` environment variables).

3. **Crash-safe hash-chained session journal (`src/cli/journal.rs`, `src/cli/sha256.rs`):**
   `--journal <path>` streams every record as a `0600` (`O_CLOEXEC`) `fdatasync`-durable JSONL line wrapped in a fixed-prefix SHA-256 hash chain over exact raw UTF-8 body bytes (zero float re-serialization), `fsync`ing the parent directory on creation and guarding active sessions with non-blocking exclusive `flock`.
   - `--resume <path>` acquires `flock` first, sweeps stale ephemeral `bayes-bisect-*` worktrees registered strictly in the current repository whose `<temp_root>/.lock` is unlocked, verifies immutable session parameters (`dag_fingerprint`, OIDs, command, model, prior, timeout, stress), replays persisted trials, and appends seamlessly.
   - `--recover-truncated` strictly discards only an unterminated trailing partial line (no trailing `\n`); any complete `\n`-terminated record that fails prefix/UTF-8/hash/schema validation always fails closed (`exit 1`) with or without the flag. Because an append-only hash chain cannot internally detect deletion of whole trailing records, `bayes-bisect` prints `journal_head_hash=<64-hex>` on exit and records it in JSON reports as an external anchor. `replay-log` opens journals strictly read-only.

4. **Zero mutation of your working tree & clean process reaping (`src/git/`, `src/runner/`):**
   - Never runs `git checkout` in your primary repository (`git status`, index, and untracked files stay untouched).
   - Creates `K` detached worktrees sequentially under an atomic `0700` `$TMPDIR/bayes-bisect-<pid>-*` directory locked with `<temp_root>/.lock`, scrubs inherited `GIT_*` and `GIT_CONFIG_*` environment variables, pins `GIT_CEILING_DIRECTORIES` on slot operations, and removes only its own worktree metadata on `Drop` without running global `git worktree prune`.
   - Spawns each test command in its own process group (`process_group(0)`), pins exited zombies with `waitid(WNOWAIT)` before `killpg(SIGKILL)` to prevent PID-reuse races (note: grandchildren that explicitly detach via `setsid` remain outside process-group scope), bounds stdout/stderr pipe drain (`64 KiB` / `500 ms`), and offers `--stress yield-jitter` and Linux `sched_setaffinity` `--stress core-pin` race amplifiers (cpuset-aware; no-op on macOS).

5. **Offline CI exporters, exact failure-rate drift gate & calibration diagnostics (`src/cli/export.rs`, `src/cli/drift.rs`, `src/cli/calibrate.rs`):**
   - Exports strict XML 1.0 JUnit reports (`--junit-out`, stripping invalid XML 1.0 scalars including `U+FFFE`/`U+FFFF` and C0 controls), OASIS SARIF 2.1.0 JSON (`--sarif-out`, rules `BFB001`–`BFB005`, zero host-path leaks), and per-commit posterior curves with exact 95% Beta credible intervals (`--posterior-curve-out`).
   - `drift-gate` evaluates exact 1-sample $P(p_1 > p_0 + \Delta)$ or symmetric narrower-posterior split-panel 64-point Gauss-Legendre 2-sample $P(p_1 - p_0 > \Delta)$ exceedance probabilities (`exit 0` pass, `exit 4` breached), and `run`/`replay-log` support inline `--drift-max-rate` gated strictly on converged runs.
   - `calibrate` runs fixed-probe-budget (`k in {5, 10, 20, 40}`) prior-predictive reliability calibration (ECE, Brier score, log-loss, edge-safe Clopper-Pearson 95% CIs), multi-fault model-selection confusion matrices, and parallel overshoot comparisons with sequential index-ordered reduction (bit-identical across `RAYON_NUM_THREADS`).

## Case Study & Simulated Benchmarks

All results below were recorded on CPU only (AMD Ryzen 7 9700X, 8 cores / 16 threads, Linux x86_64; GPU: not measured). Section 1 reports measured runs on a real `git` repository alongside its simulated 50-commit baseline; Section 2 reports simulated Monte-Carlo benchmarks over `1,000` commits; Section 3 reports simulated fixed-budget posterior calibration and multi-fault model-selection diagnostics.

### 1. Measured real 50-commit `git` repository (`1-in-12` intermittent failure, `--jobs 4`)

On a 50-commit repository where commit `#31` introduces an atomic `p = 1/12` (`8.33%`) failure (harness in `tests/real_git_flake_integration.rs`, running `bayes-bisect run --jobs 4 --confidence 0.995`; parallel wave scheduling introduces minor completion-order variance across runs):

- **Reproducible 50-commit simulated baseline (`n = 500` trials, `--jobs 1`):** `bayes-bisect bench --commits 50 --rates 0.0833333333 --trials 500 --seed 20261221` gives **median `253` runs** (mean `277.5`, `p10–p90: 138–451`, false-ID `0.60%`) against a Fano Z-channel lower bound of `122.6` runs ($\delta = 0.005$).
- **Multi-seed real-`git` distribution (`15` independent seeds `20261221 + k * 1_000_003`, `k = 0..14`, `--jobs 4`, `--max-runs 800`):** **15/15** runs isolated exact culprit `#31` with **median `284` candidate runs** (mean `316.8`, **range `136–600` runs**, median wall clock `~3.6 s`). Using `--jobs 4` incurs modest parallel wave overshoot relative to the sequential median in exchange for `~4x` wall-clock concurrency.
- **Regression-test fixed seed (`20261221`, lucky/best-case draw):** Across `6` repeats on `seed 20261221`, runs converged in **`68–172` runs** (**median `140` runs**, `~2.0 s` wall clock; best-case scheduling draws reach as low as `68–72` runs / `17–18` waves, `>99.6%` posterior). This fixed seed is kept in `tests/real_git_flake_integration.rs` for fast deterministic local test execution rather than as a typical run count: its first `32` buggy probes happen to draw `8` failures (`25.0%` empirical burst vs `8.33%` nominal).
- **Offline replay:** `bayes-bisect replay-log bisect-report.json` deterministically reconstructs the identical MAP culprit and posterior trajectory from the saved JSON audit log or JSONL session journal.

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

### 3. Simulated fixed-budget posterior calibration & multi-fault accuracy (`M = 100`, `n = 200`, `seed = 20261221`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/calibration-reliability-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/calibration-reliability.svg">
  <img alt="Simulated fixed-budget posterior reliability diagram across 10 decile bins, multi-fault model-selection accuracy, and parallel adaptive-vs-modal tail overshoot comparison" src="assets/calibration-reliability.svg" width="1120">
</picture>

- **Prior-predictive fixed-budget calibration (`k in {5, 10, 20, 40}` probes, `Beta(1.0, 3.0)`):** pooled 10-bin ECE `0.0297`, Brier score `0.8194`, log-loss `3.3211`; converged false-ID rate `0.52%` (`1/194` converged trials, 95% Clopper-Pearson CI `[0.01%, 2.84%]`, consistent with the `0.5%` nominal bound), with `6/200` rare-tail draws hitting the `4,000`-probe cap (`2.00%` overall MAP error across all `200` trials, 95% CI `[0.55%, 5.04%]`).
- **Multi-fault Jeffreys `ln BF >= 2.3` confusion matrix (`50` trials/scenario):** `single (p=0.30)` `100.0%`, `two-fault (0.12 -> 0.80)` `88.0%`, `fix-and-regress (0.65 / 0.65)` `96.0%` — core 3-scenario accuracy **`94.67%`** (95% CI `[89.76%, 97.67%]`), plus harder escalation stress row `two-fault-hard (0.08 -> 0.45)` **`90.0%`**.
- **Parallel scheduling (`--jobs 4`, `80` trials/rate):** `--scheduler adaptive` cuts post-convergence tail overshoot from `1.44` to `0.03` wasted probes at `p = 0.0833` (`309.9` runs / `77.8` waves vs modal `303.4` runs / `75.8` waves) and from `1.55` to `0.29` wasted probes at `p = 0.50` (`54.3` runs / `13.9` waves vs modal `52.8` runs / `13.2` waves), trading `+2–3%` more total runs and waves at `K = 4` for near-zero final-wave waste (while reducing total runs at higher concurrency such as `K = 16`).

Reproduce benchmarks and calibration verbatim:

```bash
# Default Beta(1.0, 3.0), stop >= 99.5%
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --assert-speedup 3.2

# Tighter confidence stop (99.8%)
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --confidence 0.998

# Sparse-flake prior Beta(0.5, 5.0)
cargo run --release --locked -- bench --commits 1000 --rates 0.05,0.0833,0.15,0.30,0.50 --trials 500 --seed 20261221 --prior-alpha 0.5 --prior-beta 5.0

# Fixed-budget calibration, multi-fault confusion matrix, and parallel overshoot gate
cargo run --release --locked -- calibrate --commits 100 --trials 200 --seed 20261221 --assert-max-ece 0.04 --assert-max-false-id 0.03 --assert-min-model-accuracy 0.85
```

## Usage

### Build (`rustc 1.85+`, tested locally on `1.85.0` and current stable)

```bash
cargo build --release --locked
```

### Run Bayesian bisection (with journaling, adaptive parallel dispatch, and CI exports)

```bash
bayes-bisect run \
  --good v1.4.0 \
  --bad HEAD \
  --model auto \
  --confidence 0.995 \
  --max-runs 400 \
  --jobs 4 \
  --scheduler adaptive \
  --dispatch async \
  --seed 20261230 \
  --stress yield-jitter \
  --timeout-ms 30000 \
  --journal bisect-session.jsonl \
  --json-out bisect-report.json \
  --junit-out bisect-junit.xml \
  --sarif-out bisect-results.sarif \
  --posterior-curve-out bisect-curve.json \
  -- cargo test --test race_suite -- --nocapture
```

Resume an interrupted or exhausted session (adding `--recover-truncated` only if a hard crash left an unterminated partial trailing line):

```bash
bayes-bisect run --good v1.4.0 --bad HEAD --model auto --max-runs 800 --resume bisect-session.jsonl --recover-truncated -- cargo test --test race_suite -- --nocapture
```

Enable pre-culprit background noise tolerance if `--good` itself has occasional unrelated flakes:

```bash
bayes-bisect run --good v1.4.0 --bad HEAD --noise-prior 0.5,50.0 -- ./scripts/test.sh
```

Replay and re-analyze a saved JSON report or JSONL journal offline (including prior/model overrides and CI exports):

```bash
bayes-bisect replay-log bisect-session.jsonl --prior-alpha 0.5 --prior-beta 5.0 --model auto --sarif-out replayed.sarif
```

Evaluate a CI failure-rate drift gate (1-sample against `--baseline-rate`, or exact 2-sample against `--baseline-report`):

```bash
bayes-bisect drift-gate --report current-report.json --baseline-report baseline-report.json --max-delta 0.02 --gate-confidence 0.95
```

### Child command exit-code semantics

- Relative program paths containing a path separator (such as `./scripts/test.sh`) resolve explicitly against each ephemeral worktree slot directory; bare commands (such as `cargo`) resolve via `PATH`.
- Child exit `0` counts as **Pass**; exit `125` counts as **Skip** (untestable, matching `git bisect`); any other non-zero exit code, signal death, or `--timeout-ms` expiry counts as **Fail**. If a test script was added partway through history (causing `126`/`127` on older commits), wrap it in a small driver that exits `125` when the target file or build fails.

### `bayes-bisect` exit codes

**Precedence (highest to lowest):** `1 > 128+sig > 3 > 125 > 2 > 4 > 0`.

| Code | Meaning |
|---:|---|
| `0` | Culprit commit (or indistinguishable skipped range) isolated at posterior `>= --confidence` and drift gate passed/unconfigured (also `--help` / `--version`, passing `bench` / `calibrate` / `drift-gate`) |
| `1` | Runtime, git, I/O, export-write, journal-integrity/hash-chain, report-schema, prior-parameter validation, or `bench`/`calibrate` assertion error |
| `2` | CLI argument parse/usage error (`clap`), **or** `--max-runs` exhausted before convergence (prints top-3 credible set; use `--json-out` to disambiguate `status: "max-runs-exhausted"` in automation) |
| `3` | `--good` (or incompatible history) failed under exact `p_0 = 0` model; retry with `--noise-prior` or `--model auto` |
| `4` | CI failure-rate drift gate breached (`drift-gate`, or `run`/`replay-log` when `--drift-max-rate` is set and the session converged) |
| `125` | All remaining culprit candidates returned `exit 125` (untestable) |
| `128+sig` | Interrupted by `SIGINT` / `SIGTERM` after cleaning up child process groups and ephemeral worktrees |

## Verification

All verification runs locally and offline (no hosted GitHub Actions workflows). On a fresh clone with an empty Cargo cache, populate dependencies once before running offline verification:

```bash
cargo fetch --locked
./scripts/verify.sh
```

By default `scripts/verify.sh` sets `VERIFY_OFFLINE=1` (pass `VERIFY_OFFLINE=0` to allow online resolution), and runs `rustfmt --check`, `clippy --workspace --all-targets --locked -- -D warnings`, unit/property/integration/hygiene test suites, the `1,000`-commit Monte-Carlo `>= 3.2x` speedup proof, the parallel `--jobs 4 --scheduler adaptive` benchmark smoke check, the fixed-budget `calibrate` ECE/false-ID/model-accuracy gate, and a fail-closed `.github/` directory guard, plus local `gitleaks` and `cargo audit` when installed. When the `rustup` `1.85.0` toolchain is installed, `./scripts/verify.sh` also runs `clippy` and the full test suite on MSRV `1.85.0` (set `VERIFY_REQUIRE_MSRV=1` to fail closed if `1.85.0` is absent, and `VERIFY_STRICT_TREE=1` to enforce the strict top-level tree allowlist).

## License

MIT — see [LICENSE](LICENSE).
