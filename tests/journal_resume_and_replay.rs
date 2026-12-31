use std::fs::{self, File, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::cli::bench_sim::SplitMix64;
use bayes_flake_bisect::cli::journal::{
    dag_fingerprint, generate_session_id, JournalHeader, JournalReader, JournalWriter,
};
use bayes_flake_bisect::cli::report::{CommitNode, TrialRecord};
use bayes_flake_bisect::cli::sha256::sha256_hex;
use bayes_flake_bisect::git::worktree_pool::WorktreePool;
use bayes_flake_bisect::math::{CommitDag, FaultModel, PriorConfig};
use bayes_flake_bisect::runner::{RunOutcome, StressMode};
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

#[test]
fn sha256_matches_nist_and_padding_boundaries() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    for (len, expected) in [
        (
            55usize,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            63,
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            119,
            "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
        ),
        (
            120,
            "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c",
        ),
    ] {
        assert_eq!(sha256_hex(&vec![b'a'; len]), expected, "len={len}");
    }
}

#[test]
fn raw_byte_hash_chain_verifies_10000_adversarial_floats_without_reserialization() {
    let dir = TempDir::new().unwrap();
    let jpath = dir.path().join("floats.jsonl");

    let dag = CommitDag::linear(4).unwrap();
    let commits: Vec<CommitNode> = (0..dag.len())
        .map(|i| CommitNode {
            idx: i,
            oid: dag.oid(i).to_owned(),
            parents: dag.parents(i).to_vec(),
            subject: format!("c{i}"),
        })
        .collect();
    let fp = dag_fingerprint(&dag);
    let header = JournalHeader {
        session_id: generate_session_id(&fp),
        dag_fingerprint: fp,
        good_oid: dag.oid(0).to_owned(),
        bad_oid: dag.oid(4).to_owned(),
        test_cmd: vec!["true".to_owned()],
        fault_model: FaultModel::Single,
        prior: PriorConfig::default(),
        timeout_ms: 5_000,
        stress: StressMode::None,
        jobs: 1,
        commits,
        seed: None,
        scheduler: None,
        dispatch: None,
    };

    let mut writer = JournalWriter::create_new(&jpath, &header).unwrap();
    #[cfg(unix)]
    {
        let mode = fs::metadata(&jpath).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "journal file must be created 0600");
    }

    let mut rng = SplitMix64::new(0xdead_beef_cafe_1234);
    for i in 0..10_000usize {
        let map_p = if i == 0 {
            0.999_437_284_079_800_9_f64
        } else {
            rng.next_f64()
        };
        let ent = if i == 0 {
            0.123_456_789_012_345_67_f64
        } else {
            rng.next_f64() * 10.0
        };
        let cidx = (i % 4) + 1;
        let trial = TrialRecord {
            step: i + 1,
            commit_idx: cidx,
            commit_oid: dag.oid(cidx).to_owned(),
            outcome: if i % 7 == 0 {
                RunOutcome::Fail
            } else {
                RunOutcome::Pass
            },
            exit_code: Some(if i % 7 == 0 { 1 } else { 0 }),
            duration_ms: 1,
            map_culprit_idx: cidx,
            map_probability: map_p,
            entropy_bits: ent,
        };
        writer.append_trial(&trial).unwrap();
    }
    let expected_head = writer.head_hash().to_owned();
    drop(writer);

    let parsed = JournalReader::read_only(&jpath, false).expect("all 10,000 floats must verify");
    assert_eq!(parsed.trials.len(), 10_000);
    assert_eq!(parsed.head_hash, expected_head);
}

#[test]
fn real_git_exhaust_resume_replay_and_terminal_idempotence() {
    let (repo_tmp, oids) = make_linear_repo(20);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let journal = scratch.path().join("session.jsonl");
    let report_resumed = scratch.path().join("resumed.json");
    let report_replayed = scratch.path().join("replayed.json");

    // Deterministic culprit #13.
    let probe = r#"idx=$(cat idx.txt); if [ "$idx" -ge 13 ]; then exit 1; else exit 0; fi"#;

    // 1. Exhaust after 10 runs (exit 2).
    let out1 = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[20],
            "--max-runs",
            "10",
            "--jobs",
            "1",
            "--quiet",
            "--journal",
            journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(
        out1.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let out1_str = String::from_utf8_lossy(&out1.stdout);
    assert!(out1_str.contains("journal_head_hash="));

    // 2. Resume with --max-runs 200 to convergence (exit 0), without duplicating preflight.
    let out2 = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[20],
            "--max-runs",
            "200",
            "--jobs",
            "2",
            "--quiet",
            "--resume",
            journal.to_str().unwrap(),
            "--json-out",
            report_resumed.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(
        out2.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let rep2: Value = serde_json::from_str(&fs::read_to_string(&report_resumed).unwrap()).unwrap();
    assert_eq!(rep2["culprit_idx"].as_u64(), Some(13));
    let step0_count = rep2["trials"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| t["step"].as_u64() == Some(0))
        .count();
    assert_eq!(step0_count, 1, "preflight step 0 must not be duplicated");
    let live_head = rep2["journal_head_hash"].as_str().unwrap().to_owned();
    let live_prob = rep2["culprit_probability"].as_f64().unwrap();
    let live_runs = rep2["total_runs"].as_u64().unwrap();

    // 3. Resuming an already-converged journal exits 0 immediately without running extra probes.
    let out_again = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[20],
            "--max-runs",
            "300",
            "--quiet",
            "--resume",
            journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(out_again.status.code(), Some(0));
    let parsed_after = JournalReader::read_only(&journal, false).unwrap();
    assert_eq!(parsed_after.head_hash, live_head);
    assert_eq!(
        parsed_after.trials.iter().filter(|t| t.step > 0).count() as u64,
        live_runs
    );

    // 4. Read-only replay-log on the JSONL journal matches live MAP/posterior (< 1e-13) and head hash.
    let out_rep = Command::new(bin_path())
        .args([
            "replay-log",
            journal.to_str().unwrap(),
            "--json-out",
            report_replayed.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_rep.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&out_rep.stderr)
    );
    let rep_r: Value =
        serde_json::from_str(&fs::read_to_string(&report_replayed).unwrap()).unwrap();
    assert_eq!(rep_r["culprit_idx"].as_u64(), Some(13));
    assert!((rep_r["culprit_probability"].as_f64().unwrap() - live_prob).abs() < 1e-13);
    assert_eq!(
        rep_r["journal_head_hash"].as_str(),
        Some(live_head.as_str())
    );
}

#[test]
fn torn_tail_recovery_vs_tampered_complete_last_line_and_torn_header() {
    let (repo_tmp, oids) = make_linear_repo(12);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let base_journal = scratch.path().join("base.jsonl");
    let probe = r#"idx=$(cat idx.txt); if [ "$idx" -ge 7 ]; then exit 1; else exit 0; fi"#;

    let out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--max-runs",
            "6",
            "--quiet",
            "--journal",
            base_journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let original_bytes = fs::read(&base_journal).unwrap();

    // A. Torn non-'\n'-terminated tail with broken UTF-8 bytes.
    let torn_path = scratch.path().join("torn.jsonl");
    let mut torn_bytes = original_bytes.clone();
    torn_bytes.extend_from_slice(b"{\"v\":1,\"seq\":999,\"prev\":\"dead\",");
    torn_bytes.extend_from_slice(&[0xff, 0xfe, 0x80]); // invalid UTF-8 without '\n'
    fs::write(&torn_path, &torn_bytes).unwrap();
    let size_before = fs::metadata(&torn_path).unwrap().len();
    let mtime_before = fs::metadata(&torn_path).unwrap().modified().unwrap();

    // Without --recover-truncated -> exit 1.
    let reject_torn = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--max-runs",
            "200",
            "--quiet",
            "--resume",
            torn_path.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(reject_torn.status.code(), Some(1));

    // Read-only replay-log --recover-truncated succeeds WITHOUT mutating size or mtime!
    let ro_replay = Command::new(bin_path())
        .args([
            "replay-log",
            torn_path.to_str().unwrap(),
            "--recover-truncated",
        ])
        .output()
        .unwrap();
    assert_eq!(ro_replay.status.code(), Some(2)); // journal had 6 runs (max-runs-exhausted)
    assert!(String::from_utf8_lossy(&ro_replay.stderr).contains("unterminated trailing bytes"));
    assert_eq!(fs::metadata(&torn_path).unwrap().len(), size_before);
    assert_eq!(
        fs::metadata(&torn_path).unwrap().modified().unwrap(),
        mtime_before
    );

    // run --resume --recover-truncated truncates ONLY the torn tail and converges (exit 0).
    let resume_torn = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--max-runs",
            "200",
            "--quiet",
            "--resume",
            torn_path.to_str().unwrap(),
            "--recover-truncated",
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(resume_torn.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&resume_torn.stderr).contains("recovered truncated journal tail")
    );

    // B. Tampered COMPLETE '\n'-terminated last line MUST fail closed (exit 1)
    // BOTH without AND with --recover-truncated!
    let tampered_last = scratch.path().join("tampered-last.jsonl");
    let text = String::from_utf8(original_bytes.clone()).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    // Strip the trailing Summary line so the last '\n'-terminated line is a Trial record,
    // and flip "pass" <-> "fail" in that complete last line!
    lines.pop();
    let last_line = lines.last_mut().unwrap();
    if last_line.contains("\"outcome\":\"pass\"") {
        *last_line = last_line.replacen("\"outcome\":\"pass\"", "\"outcome\":\"fail\"", 1);
    } else {
        *last_line = last_line.replacen("\"outcome\":\"fail\"", "\"outcome\":\"pass\"", 1);
    }
    let mut rebuilt = lines.join("\n");
    rebuilt.push('\n');
    fs::write(&tampered_last, rebuilt).unwrap();

    for recover_flag in [false, true] {
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--max-runs",
            "200",
            "--quiet",
            "--resume",
            tampered_last.to_str().unwrap(),
        ]);
        if recover_flag {
            cmd.arg("--recover-truncated");
        }
        cmd.args(["--", "sh", "-c", probe]);
        let res = cmd.output().unwrap();
        assert_eq!(
            res.status.code(),
            Some(1),
            "tampered complete last line MUST exit 1 (recover_truncated={recover_flag})"
        );

        let mut rcmd = Command::new(bin_path());
        rcmd.args(["replay-log", tampered_last.to_str().unwrap()]);
        if recover_flag {
            rcmd.arg("--recover-truncated");
        }
        let rres = rcmd.output().unwrap();
        assert_eq!(
            rres.status.code(),
            Some(1),
            "replay-log on tampered complete last line MUST exit 1 (recover_truncated={recover_flag})"
        );
    }

    // C. Tampered middle line & swapped lines fail closed.
    let mid_path = scratch.path().join("tampered-mid.jsonl");
    let mut mid_lines: Vec<String> = text.lines().map(str::to_owned).collect();
    mid_lines[2] = mid_lines[2].replacen("\"step\":1", "\"step\":9", 1);
    fs::write(&mid_path, format!("{}\n", mid_lines.join("\n"))).unwrap();
    assert!(JournalReader::read_only(&mid_path, true).is_err());

    let swap_path = scratch.path().join("swapped.jsonl");
    let mut swap_lines: Vec<String> = text.lines().map(str::to_owned).collect();
    swap_lines.swap(2, 3);
    fs::write(&swap_path, format!("{}\n", swap_lines.join("\n"))).unwrap();
    assert!(JournalReader::read_only(&swap_path, true).is_err());

    // D. Torn header with ZERO complete '\n'-terminated records fails closed even with --recover-truncated
    // and leaves the file intact without zeroing it.
    let torn_hdr = scratch.path().join("torn-header.jsonl");
    let torn_hdr_bytes = b"{\"v\":1,\"seq\":1,\"prev\":\"0000";
    fs::write(&torn_hdr, torn_hdr_bytes).unwrap();
    let th_out = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[12],
            "--resume",
            torn_hdr.to_str().unwrap(),
            "--recover-truncated",
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(th_out.status.code(), Some(1));
    assert_eq!(fs::read(&torn_hdr).unwrap(), torn_hdr_bytes);
}

#[test]
fn resume_rejects_parameter_dag_mismatch_concurrent_lock_and_flag_conflicts() {
    let (repo_tmp, oids) = make_linear_repo(8);
    let r = repo_tmp.path();
    let scratch = TempDir::new().unwrap();
    let journal = scratch.path().join("params.jsonl");
    let probe = "exit 0";

    // Clap enforces mutual exclusion and requires.
    let conflict = Command::new(bin_path())
        .args([
            "run",
            "--good",
            &oids[0],
            "--bad",
            &oids[8],
            "--journal",
            journal.to_str().unwrap(),
            "--resume",
            journal.to_str().unwrap(),
            "--",
            "true",
        ])
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(2));

    let req = Command::new(bin_path())
        .args([
            "run",
            "--good",
            &oids[0],
            "--bad",
            &oids[8],
            "--recover-truncated",
            "--",
            "true",
        ])
        .output()
        .unwrap();
    assert_eq!(req.status.code(), Some(2));

    // Create initial exhausted journal.
    let init = Command::new(bin_path())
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
            "--timeout-ms",
            "5000",
            "--quiet",
            "--journal",
            journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(init.status.code(), Some(2));

    // Mismatched --timeout-ms fails closed (exit 1).
    let bad_timeout = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[8],
            "--max-runs",
            "10",
            "--timeout-ms",
            "9000",
            "--resume",
            journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(bad_timeout.status.code(), Some(1));

    // Mismatched DAG range (--bad oids[7]) fails closed (exit 1).
    let bad_dag = Command::new(bin_path())
        .args([
            "run",
            "--repo",
            r.to_str().unwrap(),
            "--good",
            &oids[0],
            "--bad",
            &oids[7],
            "--max-runs",
            "10",
            "--timeout-ms",
            "5000",
            "--resume",
            journal.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            probe,
        ])
        .output()
        .unwrap();
    assert_eq!(bad_dag.status.code(), Some(1));

    // Concurrent flock rejects second resume (exit 1).
    #[cfg(unix)]
    {
        let held = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&journal)
            .unwrap();
        let rc = unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(rc, 0);

        let locked_out = Command::new(bin_path())
            .args([
                "run",
                "--repo",
                r.to_str().unwrap(),
                "--good",
                &oids[0],
                "--bad",
                &oids[8],
                "--max-runs",
                "10",
                "--timeout-ms",
                "5000",
                "--resume",
                journal.to_str().unwrap(),
                "--",
                "sh",
                "-c",
                probe,
            ])
            .output()
            .unwrap();
        assert_eq!(locked_out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&locked_out.stderr).contains("already locked"));
        drop(held);
    }
}

#[test]
fn lock_verified_repo_scoped_worktree_sweep_preserves_live_other_repo_and_user_worktrees() {
    let (repo_a_tmp, oids_a) = make_linear_repo(4);
    let (repo_b_tmp, oids_b) = make_linear_repo(4);
    let ra = repo_a_tmp.path();
    let rb = repo_b_tmp.path();
    let tmp_base = fs::canonicalize(std::env::temp_dir()).unwrap();

    // 1. Create an unrelated user worktree in repo A (must NEVER be touched).
    let user_wt_parent = TempDir::new().unwrap();
    let user_wt_dir = user_wt_parent.path().join("external-wt");
    git(
        ra,
        &[
            "worktree",
            "add",
            "--detach",
            user_wt_dir.to_str().unwrap(),
            &oids_a[0],
        ],
    );

    // 2. Create a LIVE WorktreePool in repo A (holds .lock -> must NEVER be touched).
    let live_pool_a = WorktreePool::new(ra, 1, &oids_a[4]).unwrap();
    let live_root_a = live_pool_a.temp_root().to_path_buf();

    // 3. Simulate a CRASHED pool registered in repo A (unlocked .lock -> MUST be swept).
    let crashed_a_root =
        tmp_base.join(format!("bayes-bisect-999999-test-a-{}", std::process::id()));
    let _ = fs::remove_dir_all(&crashed_a_root);
    fs::create_dir_all(&crashed_a_root).unwrap();
    File::create(crashed_a_root.join(".lock")).unwrap(); // created & closed (unlocked)
    let crashed_a_slot = crashed_a_root.join("slot-0");
    git(
        ra,
        &[
            "worktree",
            "add",
            "--detach",
            crashed_a_slot.to_str().unwrap(),
            &oids_a[4],
        ],
    );

    // 4. Simulate a CRASHED pool registered in repo B (different repo -> must NOT be swept when sweeping repo A!).
    let crashed_b_root =
        tmp_base.join(format!("bayes-bisect-999999-test-b-{}", std::process::id()));
    let _ = fs::remove_dir_all(&crashed_b_root);
    fs::create_dir_all(&crashed_b_root).unwrap();
    File::create(crashed_b_root.join(".lock")).unwrap();
    let crashed_b_slot = crashed_b_root.join("slot-0");
    git(
        rb,
        &[
            "worktree",
            "add",
            "--detach",
            crashed_b_slot.to_str().unwrap(),
            &oids_b[4],
        ],
    );

    // 5. Simulate a dir under $TMPDIR without .lock registered in repo A (no lock proof -> must be left alone).
    let nolock_root = tmp_base.join(format!("bayes-bisect-999999-nolock-{}", std::process::id()));
    let _ = fs::remove_dir_all(&nolock_root);
    fs::create_dir_all(&nolock_root).unwrap();
    let nolock_slot = nolock_root.join("slot-0");
    git(
        ra,
        &[
            "worktree",
            "add",
            "--detach",
            nolock_slot.to_str().unwrap(),
            &oids_a[4],
        ],
    );

    // Run sweep on repo A.
    let swept = WorktreePool::sweep_dead_pid_ephemeral_worktrees(ra).unwrap();
    assert_eq!(
        swept, 1,
        "only repo A's unlocked crashed pool must be swept"
    );
    assert!(
        !crashed_a_root.exists(),
        "crashed repo A temp root must be removed"
    );
    assert!(
        live_root_a.exists(),
        "live pool holding .lock must NOT be touched"
    );
    assert!(
        crashed_b_root.exists(),
        "repo B's worktree must NOT be touched when sweeping repo A"
    );
    assert!(
        nolock_root.exists(),
        "directory without .lock proof must NOT be deleted"
    );
    assert!(
        ra.join(".git/worktrees/external-wt").exists(),
        "unrelated user worktree must NOT be touched"
    );

    // Clean up test fixtures cleanly.
    drop(live_pool_a);
    let swept_b = WorktreePool::sweep_dead_pid_ephemeral_worktrees(rb).unwrap();
    assert_eq!(swept_b, 1);
    assert!(!crashed_b_root.exists());
    let _ = fs::remove_dir_all(&nolock_root);
    let _ = OpenOptions::new()
        .write(true)
        .open(user_wt_dir.join("ok"))
        .and_then(|mut f| f.write_all(b"ok"));
}

#[test]
fn zero_noise_contradiction_is_recorded_and_replays_as_exit_3_from_journal_and_json() {
    // Build a diamond merge repository with 2 commits per branch where both parallel branches
    // fail under --model single (p0 = 0):
    //   c0 (good, pass) -> a1 -> a2 (branch A, fail)
    //                   -> b1 -> b2 (branch B, fail)
    //                   -> m (merge of a2 & b2, fail)
    // A single failure on a2 or b2 leaves 2 candidates at 50%/50% (< 99.5%), so neither
    // wave nor async converges early before the opposing branch triggers exit 3.
    let repo_tmp = TempDir::new().unwrap();
    let r = repo_tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);

    fs::write(r.join("state.txt"), "good\n").unwrap();
    git(r, &["add", "state.txt"]);
    git(r, &["commit", "-q", "-m", "c0 good"]);
    let oid_good = git(r, &["rev-parse", "HEAD"]);

    git(r, &["checkout", "-q", "-b", "branch-a"]);
    fs::write(r.join("branch_a.txt"), "fail-a1\n").unwrap();
    git(r, &["add", "branch_a.txt"]);
    git(r, &["commit", "-q", "-m", "a1 branch-a fault"]);
    fs::write(r.join("branch_a.txt"), "fail-a2\n").unwrap();
    git(r, &["add", "branch_a.txt"]);
    git(r, &["commit", "-q", "-m", "a2 branch-a follow-up"]);

    git(r, &["checkout", "-q", "main"]);
    fs::write(r.join("branch_b.txt"), "fail-b1\n").unwrap();
    git(r, &["add", "branch_b.txt"]);
    git(r, &["commit", "-q", "-m", "b1 branch-b fault"]);
    fs::write(r.join("branch_b.txt"), "fail-b2\n").unwrap();
    git(r, &["add", "branch_b.txt"]);
    git(r, &["commit", "-q", "-m", "b2 branch-b follow-up"]);

    git(r, &["merge", "-q", "--no-ff", "branch-a", "-m", "m merge"]);
    let oid_bad = git(r, &["rev-parse", "HEAD"]);

    let probe = "if [ -f branch_a.txt ] || [ -f branch_b.txt ]; then exit 1; else exit 0; fi";
    let scratch = TempDir::new().unwrap();

    for (label, dispatch, jobs) in [("wave", "wave", "4"), ("async", "async", "2")] {
        let journal = scratch.path().join(format!("contra-{label}.jsonl"));
        let report_path = scratch.path().join(format!("contra-{label}.json"));
        let replayed_j = scratch.path().join(format!("replayed-j-{label}.json"));
        let replayed_r = scratch.path().join(format!("replayed-r-{label}.json"));

        let run_out = Command::new(bin_path())
            .args([
                "run",
                "--repo",
                r.to_str().unwrap(),
                "--good",
                &oid_good,
                "--bad",
                &oid_bad,
                "--model",
                "single",
                "--jobs",
                jobs,
                "--dispatch",
                dispatch,
                "--scheduler",
                "modal",
                "--seed",
                "1",
                "--max-runs",
                "20",
                "--quiet",
                "--journal",
                journal.to_str().unwrap(),
                "--json-out",
                report_path.to_str().unwrap(),
                "--",
                "sh",
                "-c",
                probe,
            ])
            .output()
            .unwrap();
        assert_eq!(
            run_out.status.code(),
            Some(3),
            "{label}: live run must exit 3 on zero-noise contradiction; stderr:\n{}",
            String::from_utf8_lossy(&run_out.stderr)
        );

        let rep: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
        assert_eq!(rep["status"].as_str(), Some("good-failed-zero-noise"));
        let trials = rep["trials"].as_array().unwrap();
        let total_runs = rep["total_runs"].as_u64().unwrap() as usize;
        let recorded_cand_runs = trials
            .iter()
            .filter(|t| t["step"].as_u64().unwrap_or(0) > 0)
            .count();
        assert_eq!(
            recorded_cand_runs, total_runs,
            "{label}: triggering contradiction trial must be recorded in report trials"
        );
        let parsed = JournalReader::read_only(&journal, false).unwrap();
        assert_eq!(
            parsed.trials.len(),
            trials.len(),
            "{label}: journal trial count must match report trial count including contradiction run"
        );

        // Replaying the journal MUST reproduce exit 3 identically.
        let rep_j_out = Command::new(bin_path())
            .args([
                "replay-log",
                journal.to_str().unwrap(),
                "--json-out",
                replayed_j.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(
            rep_j_out.status.code(),
            Some(3),
            "{label}: replay-log on journal must reproduce exit 3; stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&rep_j_out.stdout),
            String::from_utf8_lossy(&rep_j_out.stderr)
        );

        // Replaying the JSON report MUST reproduce exit 3 identically.
        let rep_r_out = Command::new(bin_path())
            .args([
                "replay-log",
                report_path.to_str().unwrap(),
                "--json-out",
                replayed_r.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(
            rep_r_out.status.code(),
            Some(3),
            "{label}: replay-log on JSON report must reproduce exit 3; stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&rep_r_out.stdout),
            String::from_utf8_lossy(&rep_r_out.stderr)
        );

        // Re-replaying the replayed JSON report must remain idempotently exit 3.
        let rep_again = Command::new(bin_path())
            .args(["replay-log", replayed_j.to_str().unwrap()])
            .output()
            .unwrap();
        assert_eq!(
            rep_again.status.code(),
            Some(3),
            "{label}: second replay-log pass must still reproduce exit 3"
        );
    }
}
