//! Sequential ephemeral detached `git worktree` pool with scoped metadata cleanup.

use std::ffi::OsStr;
use std::fs::{self, DirBuilder};
#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::runner::signals::{install_signal_handlers, is_interrupted};

use super::dag::{
    repo_common_dir, repo_toplevel, run_git_checked, run_git_with_ceiling, validate_oid, GitError,
};

static POOL_NONCE: AtomicU64 = AtomicU64::new(0);

/// Pool of `K` isolated detached `git worktree` checkouts rooted under `$TMPDIR`.
///
/// Worktrees are created sequentially at startup to avoid `.git/config.lock` races,
/// switched per-slot via `checkout --detach --force` + `clean -fdxf`, and cleaned up
/// strictly for this pool's own paths on [`Drop`] without touching unrelated user worktrees.
#[derive(Debug)]
pub struct WorktreePool {
    repo_root: PathBuf,
    git_common_dir: PathBuf,
    temp_root: PathBuf,
    slots: Vec<PathBuf>,
    cleaned: bool,
}

impl WorktreePool {
    /// Creates `num_slots` detached worktrees sequentially at `initial_oid`.
    pub fn new(repo_path: &Path, num_slots: usize, initial_oid: &str) -> Result<Self, GitError> {
        install_signal_handlers();
        if num_slots == 0 {
            return Err(GitError::InvalidSlotCount(num_slots));
        }
        validate_oid(initial_oid)?;
        let repo_root = repo_toplevel(repo_path)?;
        let git_common_dir = repo_common_dir(&repo_root)?;
        let temp_root = create_private_temp_root()?;

        let mut pool = Self {
            repo_root,
            git_common_dir,
            temp_root,
            slots: Vec::with_capacity(num_slots),
            cleaned: false,
        };

        for k in 0..num_slots {
            if is_interrupted() {
                pool.cleanup();
                return Err(GitError::Interrupted);
            }
            let slot_dir = pool.temp_root.join(format!("slot-{k}"));
            pool.slots.push(slot_dir.clone());
            let full_args: [&OsStr; 7] = [
                OsStr::new("worktree"),
                OsStr::new("add"),
                OsStr::new("--detach"),
                OsStr::new("--quiet"),
                OsStr::new("--"),
                slot_dir.as_os_str(),
                OsStr::new(initial_oid),
            ];
            if let Err(err) = run_git_checked(&pool.repo_root, full_args) {
                pool.cleanup();
                return Err(err);
            }
        }

        Ok(pool)
    }

    /// Switches worker `slot` to `oid` with a clean detached working tree.
    pub fn checkout_slot(&self, slot: usize, oid: &str) -> Result<&Path, GitError> {
        validate_oid(oid)?;
        let Some(slot_dir) = self.slots.get(slot) else {
            return Err(GitError::SlotOutOfBounds {
                slot,
                slots: self.slots.len(),
            });
        };
        if !slot_dir.join(".git").is_file() {
            return Err(GitError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("slot {} is missing linked .git pointer", slot_dir.display()),
            )));
        }
        run_git_with_ceiling(
            slot_dir,
            Some(&self.temp_root),
            ["checkout", "--detach", "--force", "--quiet", oid, "--"],
        )?;
        run_git_with_ceiling(slot_dir, Some(&self.temp_root), ["clean", "-fdxf", "-q"])?;
        Ok(slot_dir.as_path())
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }
    pub fn slot_path(&self, slot: usize) -> Option<&Path> {
        self.slots.get(slot).map(PathBuf::as_path)
    }
    pub fn temp_root(&self) -> &Path {
        &self.temp_root
    }
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Removes only this pool's ephemeral worktrees and any matching metadata entries.
    pub fn cleanup(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;
        for slot_dir in &self.slots {
            let args: [&OsStr; 6] = [
                OsStr::new("worktree"),
                OsStr::new("remove"),
                OsStr::new("-f"),
                OsStr::new("-f"),
                OsStr::new("--"),
                slot_dir.as_os_str(),
            ];
            let _ = run_git_checked(&self.repo_root, args);
        }
        let _ = fs::remove_dir_all(&self.temp_root);
        self.remove_scoped_worktree_metadata();
    }

    fn remove_scoped_worktree_metadata(&self) {
        let wt_meta_dir = self.git_common_dir.join("worktrees");
        let Ok(entries) = fs::read_dir(&wt_meta_dir) else {
            return;
        };
        for entry in entries.flatten() {
            let meta_path = entry.path();
            if !meta_path.is_dir() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(meta_path.join("gitdir")) else {
                continue;
            };
            if PathBuf::from(raw.trim()).starts_with(&self.temp_root) {
                let _ = fs::remove_dir_all(&meta_path);
            }
        }
    }
}

impl Drop for WorktreePool {
    fn drop(&mut self) {
        self.cleanup();
    }
}

fn create_private_temp_root() -> Result<PathBuf, GitError> {
    let base = fs::canonicalize(std::env::temp_dir())?;
    if !base.is_absolute() {
        return Err(GitError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "temporary directory must resolve to an absolute path",
        )));
    }
    let pid = std::process::id();
    for attempt in 0..64u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seq = POOL_NONCE.fetch_add(1, Ordering::Relaxed);
        let candidate = base.join(format!("bayes-bisect-{pid}-{seq}-{:x}", nanos ^ attempt));
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(GitError::Io(e)),
        }
    }
    Err(GitError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "unable to allocate unique private worktree directory",
    )))
}
