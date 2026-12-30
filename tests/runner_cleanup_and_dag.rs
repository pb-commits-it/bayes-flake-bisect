use std::fs;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::git::dag::load_commit_dag;
use bayes_flake_bisect::git::worktree_pool::WorktreePool;
use bayes_flake_bisect::runner::exec::{run_command_in_dir, RunConfig, RunOutcome};
use bayes_flake_bisect::runner::stress::StressMode;
use tempfile::TempDir;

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

fn make_diamond_repo() -> (TempDir, [String; 6]) {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git(r, &["init", "-b", "main"]);
    git(r, &["config", "commit.gpgsign", "false"]);

    fs::write(r.join("base.txt"), "base\n").unwrap();
    git(r, &["add", "."]);
    git(r, &["commit", "-m", "good"]);
    let c_good = git(r, &["rev-parse", "HEAD"]);

    // Branch A: two commits
    git(r, &["checkout", "-b", "branch-a"]);
    fs::write(r.join("a.txt"), "a1\n").unwrap();
    git(r, &["add", "."]);
    git(r, &["commit", "-m", "a1"]);
    let c_a1 = git(r, &["rev-parse", "HEAD"]);

    fs::write(r.join("a.txt"), "a2\n").unwrap();
    git(r, &["add", "."]);
    git(r, &["commit", "-m", "a2"]);
    let c_a2 = git(r, &["rev-parse", "HEAD"]);

    // Branch B: one commit from good
    git(r, &["checkout", "-b", "branch-b", &c_good]);
    fs::write(r.join("b.txt"), "b1\n").unwrap();
    git(r, &["add", "."]);
    git(r, &["commit", "-m", "b1"]);
    let c_b1 = git(r, &["rev-parse", "HEAD"]);

    // Merge A into B
    git(r, &["merge", "--no-ff", "branch-a", "-m", "merge-a-b"]);
    let c_merge = git(r, &["rev-parse", "HEAD"]);

    // Final commit after merge
    fs::write(r.join("after.txt"), "bad\n").unwrap();
    git(r, &["add", "."]);
    git(r, &["commit", "-m", "bad"]);
    let c_bad = git(r, &["rev-parse", "HEAD"]);

    (tmp, [c_good, c_a1, c_a2, c_b1, c_merge, c_bad])
}

#[test]
fn diamond_merge_dag_reachability_is_exact() {
    let (tmp, [c_good, c_a1, c_a2, c_b1, c_merge, c_bad]) = make_diamond_repo();
    let dag = load_commit_dag(tmp.path(), &c_good, &c_bad).expect("load diamond dag");
    assert!(!dag.is_linear());
    assert_eq!(dag.len(), 6);
    assert_eq!(dag.oid(0), c_good);
    assert_eq!(dag.oid(dag.len() - 1), c_bad);

    let idx = |oid: &str| dag.oids().iter().position(|o| o == oid).unwrap();
    let (i_good, i_a1, i_a2, i_b1, i_merge, i_bad) = (
        idx(&c_good),
        idx(&c_a1),
        idx(&c_a2),
        idx(&c_b1),
        idx(&c_merge),
        idx(&c_bad),
    );
    assert!(dag.is_ancestor(i_good, i_a1));
    assert!(dag.is_ancestor(i_good, i_b1));
    assert!(dag.is_ancestor(i_a1, i_a2));
    assert!(!dag.is_ancestor(i_a1, i_b1));
    assert!(!dag.is_ancestor(i_b1, i_a2));
    assert!(dag.is_ancestor(i_a2, i_merge));
    assert!(dag.is_ancestor(i_b1, i_merge));
    assert!(dag.is_ancestor(i_merge, i_bad));
    assert!(!dag.is_ancestor(i_merge, i_a2));
}

#[test]
fn worktree_pool_leaves_main_tree_untouched_and_prunes_metadata() {
    let (tmp, [c_good, c_a1, c_a2, c_b1, _c_merge, c_bad]) = make_diamond_repo();
    let r = tmp.path();

    // Dirty the user's primary working tree (untracked + staged + modified)
    fs::write(r.join("untracked-user.txt"), "keep-me\n").unwrap();
    fs::write(r.join("base.txt"), "dirty-edit\n").unwrap();
    let head_before = git(r, &["rev-parse", "HEAD"]);
    let status_before = git(r, &["status", "--porcelain"]);
    let wt_before = git(r, &["worktree", "list", "--porcelain"]);

    let temp_root;
    {
        let pool = WorktreePool::new(r, 3, &c_bad).expect("create 3 sequential worktrees");
        temp_root = pool.temp_root().to_path_buf();
        assert!(temp_root.exists());

        let s0 = pool.checkout_slot(0, &c_good).unwrap();
        let s1 = pool.checkout_slot(1, &c_a1).unwrap();
        let s2 = pool.checkout_slot(2, &c_b1).unwrap();
        assert!(!s0.join("a.txt").exists() && !s0.join("b.txt").exists());
        assert!(s1.join("a.txt").exists() && !s1.join("b.txt").exists());
        assert!(s2.join("b.txt").exists() && !s2.join("a.txt").exists());

        // Switching commits cleans untracked artifacts inside the slot only
        fs::write(s1.join("junk.tmp"), "remove-me").unwrap();
        let s1_next = pool.checkout_slot(1, &c_a2).unwrap();
        assert!(!s1_next.join("junk.tmp").exists());
        assert_eq!(fs::read_to_string(s1_next.join("a.txt")).unwrap(), "a2\n");
    }

    assert!(!temp_root.exists(), "temp root must be removed on Drop");
    assert_eq!(git(r, &["rev-parse", "HEAD"]), head_before);
    assert_eq!(git(r, &["status", "--porcelain"]), status_before);
    assert_eq!(git(r, &["worktree", "list", "--porcelain"]), wt_before);
    assert_eq!(
        fs::read_to_string(r.join("untracked-user.txt")).unwrap(),
        "keep-me\n"
    );
}

#[test]
fn timeout_reaps_orphan_grandchild_and_exit_125_skips() {
    let tmp = TempDir::new().unwrap();
    let pid_file = tmp.path().join("grandchild.pid");
    let script = format!("sleep 60 & echo $! > '{}' ; wait", pid_file.display());
    let cfg = RunConfig {
        timeout_ms: 250,
        stress: StressMode::None,
        core_id: 0,
        max_output_bytes: 64 * 1024,
    };
    let res = run_command_in_dir(tmp.path(), "sh", &["-c".to_owned(), script], &cfg)
        .expect("run command");
    assert_eq!(res.outcome, RunOutcome::Timeout);
    assert!(res.timed_out);

    let pid_str = fs::read_to_string(&pid_file).expect("grandchild pid written");
    let grandchild_pid: i32 = pid_str.trim().parse().expect("valid pid");
    std::thread::sleep(std::time::Duration::from_millis(50));
    let alive = unsafe { libc::kill(grandchild_pid, 0) };
    assert_eq!(alive, -1, "grandchild pid {grandchild_pid} must be reaped");
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );

    // Exit 125 maps to Skip, and stress modes execute cleanly
    for stress in [
        StressMode::None,
        StressMode::YieldJitter,
        StressMode::CorePin,
    ] {
        let cfg = RunConfig {
            timeout_ms: 5_000,
            stress,
            core_id: 0,
            max_output_bytes: 64 * 1024,
        };
        let skip = run_command_in_dir(
            tmp.path(),
            "sh",
            &["-c".to_owned(), "exit 125".to_owned()],
            &cfg,
        )
        .unwrap();
        assert_eq!(skip.outcome, RunOutcome::Skip);
    }

    // Normal exit that leaks a background grandchild holding stdout must reap it and not hang
    let leak_pid = tmp.path().join("leak.pid");
    let leak_script = format!("sleep 60 & echo $! > '{}' ; exit 0", leak_pid.display());
    let leak_res = run_command_in_dir(
        tmp.path(),
        "sh",
        &["-c".to_owned(), leak_script],
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(leak_res.outcome, RunOutcome::Pass);
    assert!(leak_res.duration_ms < 2_000);
    let leaked: i32 = fs::read_to_string(&leak_pid)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(unsafe { libc::kill(leaked, 0) }, -1);
}

#[test]
fn revision_option_injection_is_rejected() {
    let (tmp, [_c_good, _, _, _, _, c_bad]) = make_diamond_repo();
    assert!(load_commit_dag(tmp.path(), "--upload-pack=evil", &c_bad).is_err());
    assert!(load_commit_dag(tmp.path(), &c_bad, "-n1").is_err());
}

#[test]
fn non_ancestor_good_revision_is_rejected() {
    let (tmp, [_c_good, _c_a1, c_a2, c_b1, _, _]) = make_diamond_repo();
    let err = load_commit_dag(tmp.path(), &c_a2, &c_b1).unwrap_err();
    assert!(matches!(
        err,
        bayes_flake_bisect::git::dag::GitError::NotAncestor { .. }
    ));
}

#[test]
fn scoped_cleanup_preserves_unrelated_user_worktree_metadata() {
    let (tmp, [c_good, _, _, _, _, c_bad]) = make_diamond_repo();
    let r = tmp.path();
    // Create an unrelated user worktree and then remove its working dir (simulating unmounted drive)
    let user_wt = TempDir::new().unwrap();
    let user_wt_path = user_wt.path().join("external-wt");
    git(
        r,
        &[
            "worktree",
            "add",
            "--detach",
            user_wt_path.to_str().unwrap(),
            &c_good,
        ],
    );
    fs::remove_dir_all(&user_wt_path).unwrap();
    let stale_meta = r.join(".git/worktrees/external-wt");
    assert!(stale_meta.exists());

    {
        let pool = WorktreePool::new(r, 2, &c_bad).unwrap();
        let _ = pool.checkout_slot(0, &c_good).unwrap();
    }

    // Pool's slots are gone, while user's unrelated stale worktree metadata stays intact
    assert!(
        stale_meta.exists(),
        "unrelated user worktree metadata must not be pruned"
    );
    let remaining: Vec<_> = fs::read_dir(r.join(".git/worktrees"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(remaining, vec!["external-wt"]);
}

#[test]
fn escaped_setsid_grandchild_does_not_hang_pipe_drain() {
    let tmp = TempDir::new().unwrap();
    let pid_file = tmp.path().join("escaped.pid");
    let py_code = format!(
        "import os, subprocess; p = subprocess.Popen(['sleep', '30'], start_new_session=True); open({:?}, 'w').write(str(p.pid)); print('done')",
        pid_file.to_str().unwrap()
    );
    let res = run_command_in_dir(
        tmp.path(),
        "python3",
        &["-c".to_owned(), py_code],
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(res.outcome, RunOutcome::Pass);
    assert!(res.duration_ms < 2_500, "bounded pipe drain must not hang");
    assert!(res.stdout.contains("done"));
    if let Ok(pid_str) = fs::read_to_string(&pid_file) {
        if let Ok(pid) = pid_str.trim().parse::<i32>() {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
}
