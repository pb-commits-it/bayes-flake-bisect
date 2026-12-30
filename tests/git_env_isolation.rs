use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::git::dag::load_commit_dag;
use bayes_flake_bisect::git::worktree_pool::WorktreePool;
use bayes_flake_bisect::runner::exec::{run_command_in_dir, RunConfig, RunOutcome};
use tempfile::TempDir;

struct EnvRestore(Vec<(&'static str, Option<OsString>)>);

impl EnvRestore {
    fn set(vars: &[(&'static str, OsString)]) -> Self {
        let mut prev = Vec::with_capacity(vars.len());
        for (k, v) in vars {
            prev.push((*k, std::env::var_os(k)));
            std::env::set_var(k, v);
        }
        Self(prev)
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        for (k, prev) in self.0.drain(..) {
            match prev {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn git_clean(dir: &Path, args: &[&str]) -> String {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(dir)
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_CONFIG_COUNT")
        .env_remove("GIT_CONFIG_KEY_0")
        .env_remove("GIT_CONFIG_VALUE_0")
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com");
    let out = cmd.output().expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// Regression: inherited `GIT_DIR`, `GIT_WORK_TREE`, and `GIT_CONFIG_*` variables must not
/// redirect slot checkout, `git clean -fdxf`, or child test commands to the main tree.
#[test]
fn inherited_git_dir_env_does_not_mutate_main_repo_or_leak_to_children() {
    let tmp = TempDir::new().unwrap();
    let r = tmp.path();
    git_clean(r, &["init", "-b", "main"]);
    git_clean(r, &["config", "commit.gpgsign", "false"]);

    fs::write(r.join("tracked.txt"), "v1\n").unwrap();
    git_clean(r, &["add", "."]);
    git_clean(r, &["commit", "-m", "good"]);
    let c_good = git_clean(r, &["rev-parse", "HEAD"]);

    fs::write(r.join("tracked.txt"), "v2\n").unwrap();
    git_clean(r, &["add", "."]);
    git_clean(r, &["commit", "-m", "bad"]);
    let c_bad = git_clean(r, &["rev-parse", "HEAD"]);

    fs::write(r.join("precious-untracked.txt"), "do-not-delete\n").unwrap();
    fs::write(r.join("tracked.txt"), "local-edit\n").unwrap();
    let branch_before = git_clean(r, &["symbolic-ref", "--short", "HEAD"]);
    let status_before = git_clean(r, &["status", "--porcelain"]);

    let _guard = EnvRestore::set(&[
        ("GIT_DIR", r.join(".git").into_os_string()),
        ("GIT_WORK_TREE", r.as_os_str().to_os_string()),
        ("GIT_CONFIG_COUNT", OsString::from("1")),
        ("GIT_CONFIG_KEY_0", OsString::from("core.hooksPath")),
        ("GIT_CONFIG_VALUE_0", OsString::from("/nonexistent")),
    ]);

    let dag = load_commit_dag(r, &c_good, &c_bad).expect("load dag with GIT_* set");
    assert_eq!(dag.len(), 2);

    {
        let pool = WorktreePool::new(r, 1, &c_bad).expect("create pool with GIT_* set");
        let slot = pool.checkout_slot(0, &c_good).expect("checkout slot 0");
        assert_eq!(
            fs::read_to_string(slot.join("tracked.txt")).unwrap(),
            "v1\n"
        );

        let res = run_command_in_dir(
            slot,
            "sh",
            &[
                "-c".to_owned(),
                "test -z \"$GIT_DIR\" && test -z \"$GIT_WORK_TREE\" && test -z \"$GIT_CONFIG_COUNT\" && test -z \"$GIT_CONFIG_KEY_0\" && git rev-parse HEAD"
                    .to_owned(),
            ],
            &RunConfig::default(),
        )
        .unwrap();
        assert_eq!(res.outcome, RunOutcome::Pass);
        assert_eq!(res.stdout.trim(), c_good);
    }

    drop(_guard);
    assert_eq!(
        git_clean(r, &["symbolic-ref", "--short", "HEAD"]),
        branch_before
    );
    assert_eq!(git_clean(r, &["status", "--porcelain"]), status_before);
    assert_eq!(
        fs::read_to_string(r.join("precious-untracked.txt")).unwrap(),
        "do-not-delete\n"
    );
    assert_eq!(
        fs::read_to_string(r.join("tracked.txt")).unwrap(),
        "local-edit\n"
    );
}
