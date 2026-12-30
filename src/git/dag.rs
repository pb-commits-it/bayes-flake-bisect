//! Git commit DAG extraction, strict revision/OID validation, and environment scrubbing.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::math::dag_model::{CommitDag, DagError, MAX_LINEAR_NODES};

/// Full `git rev-parse --local-env-vars` + config override scrub list so ephemeral worktree
/// operations and child test runs never redirect to or mutate the caller's primary repository.
pub(crate) const GIT_ENV_SCRUB: &[&str] = &[
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_SYSTEM",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_INTERNAL_SUPER_PREFIX",
    "GIT_NAMESPACE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_SUPER_PREFIX",
    "GIT_WORK_TREE",
];

/// Removes all inherited repository/config `GIT_*` variables (including `GIT_CONFIG_KEY_*`
/// and `GIT_CONFIG_VALUE_*`) from `cmd` while preserving `GIT_CEILING_DIRECTORIES`.
pub(crate) fn scrub_git_env(cmd: &mut Command) {
    for var in GIT_ENV_SCRUB {
        cmd.env_remove(var);
    }
    for (k, _) in std::env::vars_os() {
        if let Some(name) = k.to_str() {
            if name.starts_with("GIT_CONFIG_KEY_") || name.starts_with("GIT_CONFIG_VALUE_") {
                cmd.env_remove(&k);
            }
        }
    }
}

/// Errors produced by git inspection or worktree operations.
#[derive(Debug)]
pub enum GitError {
    InvalidRevision(String),
    InvalidOid(String),
    InvalidSlotCount(usize),
    SlotOutOfBounds { slot: usize, slots: usize },
    EmptyRange,
    NotAncestor { good: String, bad: String },
    Interrupted,
    CommandFailed { args: String, stderr: String },
    Io(std::io::Error),
    Dag(DagError),
}

impl fmt::Display for GitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRevision(r) => write!(f, "invalid git revision argument: {r:?}"),
            Self::InvalidOid(o) => write!(f, "invalid git commit OID: {o:?}"),
            Self::InvalidSlotCount(k) => write!(f, "worktree slot count must be >= 1, got {k}"),
            Self::SlotOutOfBounds { slot, slots } => {
                write!(
                    f,
                    "worktree slot {slot} out of bounds for pool size {slots}"
                )
            }
            Self::EmptyRange => write!(f, "no candidate commits found in good..bad range"),
            Self::NotAncestor { good, bad } => {
                write!(
                    f,
                    "good commit {good} is not an ancestor of bad commit {bad}"
                )
            }
            Self::Interrupted => write!(f, "interrupted while setting up git worktrees"),
            Self::CommandFailed { args, stderr } => {
                write!(f, "git {args} failed: {}", stderr.trim())
            }
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Dag(e) => write!(f, "commit DAG error: {e}"),
        }
    }
}

impl std::error::Error for GitError {}
impl From<std::io::Error> for GitError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
impl From<DagError> for GitError {
    fn from(err: DagError) -> Self {
        Self::Dag(err)
    }
}

/// Validates a user-supplied git revision string against option injection and control characters.
pub fn validate_rev_arg(rev: &str) -> Result<(), GitError> {
    if rev.is_empty()
        || rev.len() > 512
        || rev.starts_with('-')
        || rev.bytes().any(|b| b <= 0x20 || b == 0x7f)
    {
        return Err(GitError::InvalidRevision(rev.to_owned()));
    }
    Ok(())
}

/// Validates a resolved 40-hex (SHA-1) or 64-hex (SHA-256) git commit object ID.
pub fn validate_oid(oid: &str) -> Result<(), GitError> {
    if (oid.len() != 40 && oid.len() != 64) || !oid.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(GitError::InvalidOid(oid.to_owned()));
    }
    Ok(())
}

pub(crate) fn git_command(dir: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(dir);
    scrub_git_env(&mut cmd);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd
}

pub(crate) fn run_git_checked<I, S>(dir: &Path, args: I) -> Result<String, GitError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    run_git_with_ceiling(dir, None, args)
}

pub(crate) fn run_git_with_ceiling<I, S>(
    dir: &Path,
    ceiling: Option<&Path>,
    args: I,
) -> Result<String, GitError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let collected: Vec<OsString> = args
        .into_iter()
        .map(|s| s.as_ref().to_os_string())
        .collect();
    let mut cmd = git_command(dir);
    if let Some(c) = ceiling {
        cmd.env("GIT_CEILING_DIRECTORIES", c);
    }
    let out = cmd.args(&collected).output()?;
    if !out.status.success() {
        let joined = collected
            .iter()
            .map(|a| a.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" ");
        return Err(GitError::CommandFailed {
            args: joined,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn repo_toplevel(dir: &Path) -> Result<PathBuf, GitError> {
    let out = run_git_checked(dir, ["rev-parse", "--show-toplevel"])?;
    Ok(PathBuf::from(out.trim()))
}

pub(crate) fn repo_common_dir(dir: &Path) -> Result<PathBuf, GitError> {
    let out = run_git_checked(
        dir,
        ["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )?;
    Ok(PathBuf::from(out.trim()))
}

pub fn resolve_commit_oid(repo: &Path, rev: &str) -> Result<String, GitError> {
    validate_rev_arg(rev)?;
    let spec = format!("{rev}^{{commit}}");
    let out = run_git_checked(repo, ["rev-parse", "--verify", "--quiet", &spec])?;
    let oid = out.trim().to_owned();
    validate_oid(&oid)?;
    Ok(oid)
}

pub fn commit_subject(repo: &Path, oid: &str) -> String {
    if validate_oid(oid).is_err() {
        return String::new();
    }
    run_git_checked(repo, ["show", "-s", "--format=%s", oid])
        .map(|s| s.trim().to_owned())
        .unwrap_or_default()
}

/// Loads all commit subjects for `good_oid` and `good_oid..bad_oid` in O(1) git invocations.
pub fn load_commit_subjects(repo: &Path, good_oid: &str, bad_oid: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if validate_oid(good_oid).is_err() || validate_oid(bad_oid).is_err() {
        return map;
    }
    map.insert(good_oid.to_owned(), commit_subject(repo, good_oid));
    let range = format!("{good_oid}..{bad_oid}");
    let limit_arg = format!("--max-count={}", MAX_LINEAR_NODES + 1);
    if let Ok(raw) = run_git_checked(repo, ["log", "--format=%H%x00%s", &limit_arg, &range]) {
        for line in raw.lines() {
            if let Some((oid, subj)) = line.split_once('\0') {
                map.insert(oid.to_owned(), subj.to_owned());
            }
        }
    }
    map
}

/// Loads the topological commit DAG for `good_rev..bad_rev` from `repo`.
pub fn load_commit_dag(repo: &Path, good_rev: &str, bad_rev: &str) -> Result<CommitDag, GitError> {
    let good_oid = resolve_commit_oid(repo, good_rev)?;
    let bad_oid = resolve_commit_oid(repo, bad_rev)?;
    if good_oid == bad_oid {
        return Err(GitError::EmptyRange);
    }
    let anc_out = git_command(repo)
        .args(["merge-base", "--is-ancestor", &good_oid, &bad_oid])
        .output()?;
    if !anc_out.status.success() {
        if anc_out.status.code() == Some(1) {
            return Err(GitError::NotAncestor {
                good: good_oid,
                bad: bad_oid,
            });
        }
        return Err(GitError::CommandFailed {
            args: format!("merge-base --is-ancestor {good_oid} {bad_oid}"),
            stderr: String::from_utf8_lossy(&anc_out.stderr).into_owned(),
        });
    }
    let range = format!("{good_oid}..{bad_oid}");
    let limit_arg = format!("--max-count={}", MAX_LINEAR_NODES + 1);
    let raw = run_git_checked(
        repo,
        [
            "rev-list",
            "--topo-order",
            "--reverse",
            "--parents",
            &limit_arg,
            &range,
        ],
    )?;
    let mut parsed: Vec<(String, Vec<String>)> = Vec::new();
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let Some(oid) = parts.next() else { continue };
        validate_oid(oid)?;
        parsed.push((oid.to_owned(), parts.map(str::to_owned).collect()));
    }
    if parsed.is_empty() {
        return Err(GitError::EmptyRange);
    }
    let mut oids = Vec::with_capacity(parsed.len() + 1);
    let mut oid_to_idx: HashMap<String, usize> = HashMap::with_capacity(parsed.len() + 1);
    oids.push(good_oid.clone());
    oid_to_idx.insert(good_oid, 0);
    for (oid, _) in &parsed {
        oid_to_idx.insert(oid.clone(), oids.len());
        oids.push(oid.clone());
    }
    let mut parents = Vec::with_capacity(oids.len());
    parents.push(Vec::new());
    for (_, parent_oids) in parsed {
        let mut p_indices = Vec::new();
        for p_oid in parent_oids {
            if let Some(&p_idx) = oid_to_idx.get(&p_oid) {
                if !p_indices.contains(&p_idx) {
                    p_indices.push(p_idx);
                }
            }
        }
        if p_indices.is_empty() {
            p_indices.push(0);
        }
        parents.push(p_indices);
    }
    Ok(CommitDag::from_parents(oids, parents)?)
}
