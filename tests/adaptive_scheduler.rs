use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use bayes_flake_bisect::cli::bench_sim::SplitMix64;
use bayes_flake_bisect::math::multi_fault::{FaultModel, MultiFaultConfig, MultiFaultEngine};
use bayes_flake_bisect::math::posterior::PosteriorEngine;
use bayes_flake_bisect::math::prior::PriorConfig;
use bayes_flake_bisect::math::scheduler::{
    derive_probe_seed, derive_trajectory_seed, derive_trial_seed, plan_batch, select_hedged_probe,
    LookaheadEngine, SchedulerKind, MAX_LOOKAHEAD_WORK,
};
use rayon::prelude::*;
use serde_json::Value;
use tempfile::TempDir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bayes-bisect")
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .output()
        .expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn make_linear_repo(num_commits: usize) -> (TempDir, Vec<String>) {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);
    let mut oids = Vec::with_capacity(num_commits + 1);
    for i in 0..=num_commits {
        fs::write(r.join("idx.txt"), format!("{i}\n")).unwrap();
        git(r, &["add", "idx.txt"]);
        git(r, &["commit", "-q", "-m", &format!("commit #{i}")]);
        oids.push(git(r, &["rev-parse", "HEAD"]));
    }
    (tmp, oids)
}

/// Brute-force explicit 2^s outcome-tree expansion returning `(best_commit_idx, best_eig)`.
fn brute_force_hedged_eig<E: LookaheadEngine>(engine: &E, in_flight: &[usize]) -> (usize, f64) {
    let s = in_flight.len();
    let n = engine.dag().len();
    let mut scores = vec![0.0_f64; n];

    for mask in 0u64..(1u64 << s) {
        let mut branch = engine.clone();
        let mut prob = 1.0_f64;
        let mut feasible = true;
        for (bit, &c_idx) in in_flight.iter().enumerate() {
            let fail = ((mask >> bit) & 1) == 1;
            let pf = branch.predictive_fail_prob(c_idx);
            let p_step = if fail { pf } else { 1.0 - pf };
            if p_step <= 0.0 {
                feasible = false;
                break;
            }
            prob *= p_step;
            if branch.record_observation(c_idx, fail).is_err() {
                feasible = false;
                break;
            }
        }
        if !feasible {
            continue;
        }
        for (j, eig) in branch.all_candidate_eigs() {
            scores[j] += prob * eig;
        }
    }

    let mut best_j = 1usize;
    let mut best_eig = -1.0_f64;
    for (j, &eig) in scores.iter().enumerate().skip(1) {
        if !engine.is_untestable(j) && eig > best_eig + 1e-15 {
            best_eig = eig;
            best_j = j;
        }
    }
    (best_j, best_eig.max(0.0))
}

#[test]
fn exact_2s_hedged_eig_matches_brute_force_for_s_1_to_4_and_hard_budget_cap() {
    let mut eng = PosteriorEngine::linear(24, PriorConfig::default()).unwrap();
    eng.record_observation(0, false).unwrap();
    eng.record_observation(20, true).unwrap();
    eng.record_observation(10, false).unwrap();
    eng.record_observation(14, false).unwrap();

    for in_flight in [
        &[17usize][..],
        &[17, 15][..],
        &[17, 15, 19][..],
        &[17, 15, 19, 12][..],
    ] {
        let (bf_j, bf_eig) = brute_force_hedged_eig(&eng, in_flight);
        let (got_j, got_eig, tier, ops) =
            select_hedged_probe(&eng, in_flight, 42, 1, MAX_LOOKAHEAD_WORK).unwrap();
        assert_eq!(tier, 1);
        assert!(ops <= MAX_LOOKAHEAD_WORK);
        assert_eq!(got_j, bf_j, "in_flight={in_flight:?}");
        assert!(
            (got_eig - bf_eig).abs() < 1e-12,
            "in_flight={in_flight:?}: got {got_eig:.15} vs brute-force {bf_eig:.15}"
        );
    }

    // Tier 3 trajectory fallback triggers cleanly for s = 6 > 4.
    let (j6, eig6, tier6, ops6) =
        select_hedged_probe(&eng, &[17, 15, 19, 12, 16, 18], 42, 3, MAX_LOOKAHEAD_WORK).unwrap();
    assert_eq!(tier6, 3);
    assert!((1..=24).contains(&j6));
    assert!(eig6 >= 0.0);
    assert!(ops6 <= MAX_LOOKAHEAD_WORK);

    // Hard work-budget cap verified on a large MultiFaultEngine (M = 1,000, K = 32 blocks under FixAndRegress).
    let mut mf = MultiFaultEngine::linear(
        1_000,
        MultiFaultConfig::new(FaultModel::FixAndRegress, PriorConfig::default()),
    )
    .unwrap();
    mf.record_observation(0, false).unwrap();
    for k in 1..=30 {
        let c = k * 32;
        let failed = (200..400).contains(&c) || c >= 700;
        mf.record_observation(c, failed).unwrap();
    }
    let plan = plan_batch(&mf, SchedulerKind::Adaptive, 4, 100, 0.15, 20261230, 1);
    assert!(!plan.recommendations.is_empty());
    assert!(
        plan.used_tier >= 2,
        "expected Tier 2/3 budgeted fallback on M=1000 FixAndRegress, got tier {}",
        plan.used_tier
    );
    assert!(
        plan.work_ops <= MAX_LOOKAHEAD_WORK,
        "lookahead work_ops {} exceeded hard cap {}",
        plan.work_ops,
        MAX_LOOKAHEAD_WORK
    );
}

#[test]
fn chained_splitmix64_seeds_have_zero_collisions_and_distinct_domains() {
    let base = 20261230u64;
    let mut probe_seeds = HashSet::with_capacity(25_000);
    for step in 1..=500u64 {
        for commit_idx in 1..=50u64 {
            let s = derive_probe_seed(base, step, commit_idx);
            assert!(
                probe_seeds.insert(s),
                "collision in derive_probe_seed at step={step}, idx={commit_idx}"
            );
        }
    }
    assert_eq!(probe_seeds.len(), 25_000);

    // Trajectory and trial seeds use distinct domain constants and never collide with probe seeds.
    for a in 1..=500u64 {
        for b in 1..=16u64 {
            let traj = derive_trajectory_seed(base, a, b);
            let trial = derive_trial_seed(base, a, b);
            assert!(!probe_seeds.contains(&traj));
            assert!(!probe_seeds.contains(&trial));
            assert_ne!(traj, trial);
        }
    }
}

#[test]
fn adaptive_scheduler_reduces_parallel_overshoot_vs_modal_across_multiple_seeds() {
    let prior = PriorConfig::default();
    let commits = 100usize;
    let seeds = [20261221u64, 20261222, 20261223, 20261224, 20261225];

    let run_coupled = |commits: usize,
                       culprit: usize,
                       rate: f64,
                       jobs: usize,
                       trial_seed: u64,
                       sched: SchedulerKind|
     -> (usize, usize, bool) {
        let mut eng = PosteriorEngine::linear(commits, prior).unwrap();
        let mut visits = vec![0u64; commits + 1];
        let max_steps = 4000usize;
        let mut runs = 0usize;
        let mut wasted = 0usize;
        let mut wave = 0u64;
        while !eng.is_converged() && runs < max_steps {
            wave += 1;
            let plan = plan_batch(&eng, sched, jobs, max_steps - runs, 0.15, trial_seed, wave);
            if plan.recommendations.is_empty() {
                break;
            }
            let mut outs = Vec::with_capacity(plan.recommendations.len());
            for rec in &plan.recommendations {
                visits[rec.commit_idx] += 1;
                let draw_seed =
                    derive_probe_seed(trial_seed, visits[rec.commit_idx], rec.commit_idx as u64);
                let u = ((draw_seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let failed = rec.commit_idx >= culprit && u < rate;
                outs.push((rec.commit_idx, failed));
            }
            let mut first_conv_slot: Option<usize> = None;
            for (slot_i, &(idx, failed)) in outs.iter().enumerate() {
                runs += 1;
                let _ = eng.record_observation(idx, failed);
                if first_conv_slot.is_none() && eng.is_converged() {
                    first_conv_slot = Some(slot_i);
                }
            }
            if let Some(conv_i) = first_conv_slot {
                wasted += outs.len() - 1 - conv_i;
            }
        }
        let (map_idx, _) = eng.map_culprit();
        (runs, wasted, map_idx != culprit)
    };

    // 1. Rare flake (p = 0.0833, jobs = 4, 5 seeds x 60 trials = 300 paired trials):
    //    Adaptive slashes final-wave overshoot vs modal by > 2*SE while holding comparable/lower error.
    let trials_rare = 60usize;
    let rare_pairs: Vec<(usize, usize, bool, usize, usize, bool)> = (0..(seeds.len()
        * trials_rare))
        .into_par_iter()
        .map(|flat| {
            let s_idx = flat / trials_rare;
            let t_idx = flat % trials_rare;
            let trial_seed = derive_trial_seed(seeds[s_idx], 0, t_idx as u64);
            let mut rng_culp = SplitMix64::new(trial_seed);
            let culprit = rng_culp.next_usize_inclusive(1, commits);
            let (ar, aw, ae) = run_coupled(
                commits,
                culprit,
                0.0833,
                4,
                trial_seed,
                SchedulerKind::Adaptive,
            );
            let (mr, mw, me) = run_coupled(
                commits,
                culprit,
                0.0833,
                4,
                trial_seed,
                SchedulerKind::Modal,
            );
            (ar, aw, ae, mr, mw, me)
        })
        .collect();

    let n_rare = rare_pairs.len() as f64;
    let mean_waste_a = rare_pairs.iter().map(|p| p.1 as f64).sum::<f64>() / n_rare;
    let mean_waste_m = rare_pairs.iter().map(|p| p.4 as f64).sum::<f64>() / n_rare;
    let waste_diffs: Vec<f64> = rare_pairs
        .iter()
        .map(|p| (p.4 as f64) - (p.1 as f64))
        .collect();
    let w_mean = waste_diffs.iter().sum::<f64>() / n_rare;
    let w_se = (waste_diffs
        .iter()
        .map(|&d| (d - w_mean).powi(2))
        .sum::<f64>()
        / (n_rare * (n_rare - 1.0)))
        .sqrt();
    let err_adapt = rare_pairs.iter().filter(|p| p.2).count() as f64 / n_rare;
    let err_modal = rare_pairs.iter().filter(|p| p.5).count() as f64 / n_rare;
    assert!(
        mean_waste_a < mean_waste_m - 2.0 * w_se,
        "expected adaptive tail overshoot ({mean_waste_a:.3}) < modal ({mean_waste_m:.3}) - 2*SE ({:.3})",
        2.0 * w_se
    );
    assert!(
        err_adapt <= err_modal + 0.03,
        "adaptive false-ID ({err_adapt:.3}) must stay comparable to modal ({err_modal:.3})"
    );

    // 2. High-concurrency regime (p = 0.50, jobs = 16, 5 seeds x 20 trials = 100 paired trials):
    //    Adaptive strictly lowers total candidate runs vs modal by > 2*SE.
    let trials_hi = 20usize;
    let hi_pairs: Vec<(usize, usize, bool, usize, usize, bool)> = (0..(seeds.len() * trials_hi))
        .into_par_iter()
        .map(|flat| {
            let s_idx = flat / trials_hi;
            let t_idx = flat % trials_hi;
            let trial_seed = derive_trial_seed(seeds[s_idx], 1, t_idx as u64);
            let mut rng_culp = SplitMix64::new(trial_seed);
            let culprit = rng_culp.next_usize_inclusive(1, commits);
            let (ar, aw, ae) = run_coupled(
                commits,
                culprit,
                0.50,
                16,
                trial_seed,
                SchedulerKind::Adaptive,
            );
            let (mr, mw, me) =
                run_coupled(commits, culprit, 0.50, 16, trial_seed, SchedulerKind::Modal);
            (ar, aw, ae, mr, mw, me)
        })
        .collect();

    let n_hi = hi_pairs.len() as f64;
    let mean_runs_a = hi_pairs.iter().map(|p| p.0 as f64).sum::<f64>() / n_hi;
    let mean_runs_m = hi_pairs.iter().map(|p| p.3 as f64).sum::<f64>() / n_hi;
    let run_diffs: Vec<f64> = hi_pairs
        .iter()
        .map(|p| (p.3 as f64) - (p.0 as f64))
        .collect();
    let r_mean = run_diffs.iter().sum::<f64>() / n_hi;
    let r_se = (run_diffs.iter().map(|&d| (d - r_mean).powi(2)).sum::<f64>()
        / (n_hi * (n_hi - 1.0)))
        .sqrt();
    assert!(
        mean_runs_a < mean_runs_m - 2.0 * r_se,
        "expected adaptive mean runs ({mean_runs_a:.2}) < modal ({mean_runs_m:.2}) - 2*SE ({:.2})",
        2.0 * r_se
    );
}

#[test]
fn async_dispatcher_cancels_60s_straggler_deterministically_and_never_records_cancelled_trial() {
    let (repo_tmp, oids) = make_linear_repo(12);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let lock_file = scratch.path().join("straggler.lock");
    let pid_file = scratch.path().join("straggler.pid");
    let report_path = scratch.path().join("straggler-report.json");

    // Atomic O_CREAT|O_EXCL straggler election; boundary commits {0, 6, 7} return immediately
    // without waiting so early batches never stack barrier waits.
    let probe = r#"
import os, sys, time

idx = int(open("idx.txt").read().strip())
lock_path = sys.argv[1]
pid_path = sys.argv[2]

if idx in (0, 6, 7):
    sys.exit(1 if idx >= 7 else 0)

try:
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    is_straggler = True
except FileExistsError:
    is_straggler = False

if is_straggler:
    tmp_path = pid_path + ".tmp"
    with open(tmp_path, "w") as f:
        f.write(f"{os.getpid()}:{os.environ.get('BAYES_BISECT_STEP', '')}\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, pid_path)
    time.sleep(60.0)
    sys.exit(1 if idx >= 7 else 0)

deadline = time.monotonic() + 2.0
while not os.path.exists(pid_path) and time.monotonic() < deadline:
    time.sleep(0.01)
sys.exit(1 if idx >= 7 else 0)
"#;

    let started = Instant::now();
    let out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--jobs",
            "4",
            "--dispatch",
            "async",
            "--scheduler",
            "adaptive",
            "--timeout-ms",
            "60000",
            "--max-runs",
            "120",
            "--quiet",
            "--json-out",
            report_path.to_str().unwrap(),
            "--",
            "python3",
            "-S",
            "-c",
            probe,
            lock_file.to_str().unwrap(),
            pid_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let elapsed = started.elapsed();

    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        pid_file.exists(),
        "straggler.pid must exist proving straggler was actively in flight"
    );
    assert!(
        elapsed.as_secs() < 20,
        "async dispatcher must cancel 60s straggler and finish in < 20s (took {:?})",
        elapsed
    );

    let pid_raw = fs::read_to_string(&pid_file).unwrap();
    let (pid_str, step_str) = pid_raw.trim().split_once(':').unwrap();
    let straggler_pid: i32 = pid_str.parse().unwrap();
    let straggler_step: u64 = step_str.parse().unwrap();

    #[cfg(unix)]
    {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let rc = unsafe { libc::kill(straggler_pid, 0) };
        assert_eq!(rc, -1, "straggler PID {straggler_pid} must be reaped");
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }

    let rep: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(rep["culprit_idx"].as_u64(), Some(7));
    assert!(rep["seed"].as_u64().is_some());
    assert_eq!(rep["scheduler"].as_str(), Some("adaptive"));
    assert_eq!(rep["dispatch"].as_str(), Some("async"));
    assert!(
        rep["cancelled_runs"].as_u64().unwrap_or(0) >= 1,
        "expected cancelled_runs >= 1, got {:?}",
        rep["cancelled_runs"]
    );
    for t in rep["trials"].as_array().unwrap() {
        assert_ne!(
            t["step"].as_u64(),
            Some(straggler_step),
            "cancelled straggler step {straggler_step} must not appear in recorded trials"
        );
        assert_ne!(
            t["outcome"].as_str(),
            Some("cancelled"),
            "cancelled outcome must never be recorded in trials"
        );
    }

    // Schema validator must reject any report manually tampered to contain outcome == "cancelled".
    let mut tampered = rep;
    tampered["trials"].as_array_mut().unwrap()[0]["outcome"] =
        Value::String("cancelled".to_owned());
    let bad_path = scratch.path().join("bad-cancelled.json");
    fs::write(&bad_path, tampered.to_string()).unwrap();
    let bad_replay = Command::new(bin_path())
        .args(["replay-log", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(bad_replay.status.code(), Some(1));
}

#[test]
fn wave_dispatch_with_fixed_seed_is_bit_for_bit_deterministic() {
    let (repo_tmp, oids) = make_linear_repo(20);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let rep1_path = scratch.path().join("wave1.json");
    let rep2_path = scratch.path().join("wave2.json");

    // Deterministic flaky probe keyed strictly on commit index and BAYES_BISECT_SEED.
    let probe = r#"
import os, sys
idx = int(open("idx.txt").read().strip())
if idx < 11:
    sys.exit(0)
seed = int(os.environ["BAYES_BISECT_SEED"])
sys.exit(1 if (seed % 4) == 0 else 0)
"#;

    let run_wave = |out_path: &Path| {
        let out = Command::new(bin_path())
            .args([
                "run",
                "--repo",
                r.to_str().unwrap(),
                "--good",
                &oids[0],
                "--bad",
                &oids[20],
                "--jobs",
                "4",
                "--dispatch",
                "wave",
                "--scheduler",
                "adaptive",
                "--seed",
                "20261230",
                "--max-runs",
                "200",
                "--quiet",
                "--json-out",
                out_path.to_str().unwrap(),
                "--",
                "python3",
                "-S",
                "-c",
                probe,
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_str::<Value>(&fs::read_to_string(out_path).unwrap()).unwrap()
    };

    let r1 = run_wave(&rep1_path);
    let r2 = run_wave(&rep2_path);
    assert_eq!(r1["culprit_idx"], r2["culprit_idx"]);
    assert_eq!(r1["culprit_idx"].as_u64(), Some(11));
    assert_eq!(r1["seed"].as_u64(), Some(20261230));
    let t1 = r1["trials"].as_array().unwrap();
    let t2 = r2["trials"].as_array().unwrap();
    assert_eq!(t1.len(), t2.len());
    for (a, b) in t1.iter().zip(t2.iter()) {
        assert_eq!(a["step"], b["step"]);
        assert_eq!(a["commit_idx"], b["commit_idx"]);
        assert_eq!(a["outcome"], b["outcome"]);
        assert_eq!(a["map_probability"], b["map_probability"]);
        assert_eq!(a["entropy_bits"], b["entropy_bits"]);
    }
}
