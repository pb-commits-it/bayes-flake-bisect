use std::fs;
use std::path::Path;
use std::process::Command;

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

fn make_linear_repo(num_commits: usize, culprit_idx: usize) -> (TempDir, Vec<String>) {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);

    let mut oids = Vec::with_capacity(num_commits + 1);
    for i in 0..=num_commits {
        let buggy = if i >= culprit_idx { "1" } else { "0" };
        fs::write(r.join("commit_state.txt"), format!("{i}:{buggy}\n")).unwrap();
        git(r, &["add", "commit_state.txt"]);
        git(r, &["commit", "-q", "-m", &format!("commit #{i}")]);
        oids.push(git(r, &["rev-parse", "HEAD"]));
    }
    (tmp, oids)
}

#[test]
fn isolates_1_in_12_flake_in_50_commit_repo_with_jobs_4_and_replays_log() {
    let (repo_tmp, oids) = make_linear_repo(50, 31);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let counter_file = scratch.path().join("atomic_counter.txt");
    let report_file = scratch.path().join("bisect-report.json");
    fs::write(&counter_file, "0\n").unwrap();

    // Dirty user worktree to prove zero mutation during full CLI bisect
    fs::write(r.join("local_notes.txt"), "untouched\n").unwrap();
    let head_before = git(r, &["rev-parse", "HEAD"]);
    let wt_before = git(r, &["worktree", "list", "--porcelain"]);

    // Atomic 1-in-12 pseudo-random failure for buggy commits (>= #31)
    let probe_script = r#"
import fcntl, sys
state = open("commit_state.txt").read().strip().split(":")
if state[1] == "0":
    sys.exit(0)
with open(sys.argv[1], "r+") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    n = int((f.read().strip() or "0")) + 1
    f.seek(0)
    f.truncate()
    f.write(f"{n}\n")
    f.flush()
    fcntl.flock(f, fcntl.LOCK_UN)
# Deterministic SplitMix64 mixing: exact 1-in-12 rate, non-periodic across parallel workers
x = (n + 20261221) & 0xFFFFFFFFFFFFFFFF
x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
sys.exit(1 if (x % 12) == 0 else 0)
"#;

    let out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[50],
            "--confidence",
            "0.995",
            "--max-runs",
            "600",
            "--jobs",
            "4",
            "--json-out",
            report_file.to_str().unwrap(),
            "--",
            "python3",
            "-S",
            "-c",
            probe_script,
            counter_file.to_str().unwrap(),
        ])
        .output()
        .expect("run bayes-bisect");

    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value =
        serde_json::from_str(&fs::read_to_string(&report_file).unwrap()).expect("valid json");
    assert_eq!(report["culprit_oid"].as_str(), Some(oids[31].as_str()));
    assert_eq!(report["culprit_idx"].as_u64(), Some(31));
    assert!(report["culprit_probability"].as_f64().unwrap() >= 0.995);
    assert!(report["total_runs"].as_u64().unwrap() <= 600);
    assert_eq!(git(r, &["rev-parse", "HEAD"]), head_before);
    assert_eq!(git(r, &["worktree", "list", "--porcelain"]), wt_before);
    assert_eq!(
        fs::read_to_string(r.join("local_notes.txt")).unwrap(),
        "untouched\n"
    );

    // Replay the saved JSON audit log offline and confirm identical MAP culprit & posterior
    let replay_out = Command::new(bin_path())
        .args(["replay-log", report_file.to_str().unwrap()])
        .output()
        .expect("run replay-log");
    assert_eq!(
        replay_out.status.code(),
        Some(0),
        "replay stderr:\n{}",
        String::from_utf8_lossy(&replay_out.stderr)
    );
    let replay_stdout = String::from_utf8_lossy(&replay_out.stdout);
    assert!(replay_stdout.contains(&oids[31][..12]));
}

#[test]
fn failing_good_exits_3_and_max_runs_exhausted_exits_2() {
    let (repo_tmp, oids) = make_linear_repo(8, 5);
    let r = repo_tmp.path();

    // Failing --good under p_0 = 0 must exit 3 and suggest --noise-prior
    let fail_good = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[8],
            "--",
            "sh",
            "-c",
            "exit 1",
        ])
        .output()
        .unwrap();
    assert_eq!(fail_good.status.code(), Some(3));
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&fail_good.stdout),
        String::from_utf8_lossy(&fail_good.stderr)
    );
    assert!(combined.contains("--noise-prior"));

    // Exhausting --max-runs before reaching 0.995 must exit 2 and print top-3 credible set
    let exhausted = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[8],
            "--max-runs",
            "2",
            "--",
            "sh",
            "-c",
            "exit 0",
        ])
        .output()
        .unwrap();
    assert_eq!(exhausted.status.code(), Some(2));
    let out_str = String::from_utf8_lossy(&exhausted.stdout);
    assert!(out_str.contains("Top-3") || out_str.contains("credible"));
}

#[test]
fn handles_untestable_exit_125_and_noise_prior() {
    let (repo_tmp, oids) = make_linear_repo(12, 7);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let report_path = scratch.path().join("skip-report.json");

    // Commit #6 exits 125 (untestable); commit >= #7 fails deterministically; commit #0 fails once (background noise)
    let script = r#"
import sys
idx, buggy = open("commit_state.txt").read().strip().split(":")
if int(idx) == 6:
    sys.exit(125)
if int(idx) == 0:
    sys.exit(1)
sys.exit(1 if buggy == "1" else 0)
"#;

    let out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--noise-prior",
            "0.5,50.0",
            "--confidence",
            "0.95",
            "--max-runs",
            "120",
            "--jobs",
            "2",
            "--json-out",
            report_path.to_str().unwrap(),
            "--",
            "python3",
            "-S",
            "-c",
            script,
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).expect("valid json");
    assert_eq!(report["culprit_idx"].as_u64(), Some(7));
    assert_eq!(report["culprit_oid"].as_str(), Some(oids[7].as_str()));
    let skipped = report["ambiguous_skipped_oids"].as_array().unwrap();
    assert!(
        skipped.iter().any(|v| v.as_str() == Some(oids[6].as_str())),
        "expected skipped ancestor #6 in ambiguous_skipped_oids: {skipped:?}"
    );
}
