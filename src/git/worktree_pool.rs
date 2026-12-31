//! Sequential ephemeral detached `git worktree` pool with scoped metadata cleanup
//! and lock-verified repository-scoped stale worktree sweeping.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, DirBuilder, File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::runner::signals::{install_signal_handlers, is_interrupted};

use super::dag::{
    repo_common_dir, repo_toplevel, run_git_checked, run_git_with_ceiling, validate_oid, GitError,
};

static POOL_NONCE: AtomicU64 = AtomicU64::new(0);
const POOL_LOCK_FILENAME: &str = ".lock";

/// Pool of `K` isolated detached `git worktree` checkouts rooted under `$TMPDIR`.
///
/// Worktrees are created sequentially at startup to avoid `.git/config.lock` races,
/// switched per-slot via `checkout --detach --force` + `clean -fdxf`, guarded by an
/// exclusive `flock` on `<temp_root>/.lock` for the pool's entire lifetime, and cleaned up
/// strictly for this pool's own paths on [`Drop`] without touching unrelated user worktrees.
#[derive(Debug)]
pub struct WorktreePool {
    repo_root: PathBuf,
    git_common_dir: PathBuf,
    temp_root: PathBuf,
    lock_file: Option<File>,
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
        let lock_file = match create_and_lock_pool(&temp_root) {
            Ok(f) => f,
            Err(err) => {
                let _ = fs::remove_dir_all(&temp_root);
                return Err(err);
            }
        };

        let mut pool = Self {
            repo_root,
            git_common_dir,
            temp_root,
            lock_file: Some(lock_file),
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

    /// Sweeps stale ephemeral `bayes-bisect-*` worktrees registered strictly in THIS repository's
    /// `.git/worktrees/*` metadata whose `<temp_root>/.lock` is no longer held by a live pool.
    ///
    /// Never scans `$TMPDIR` globally, never deletes another repository's worktrees, never
    /// touches unrelated user worktrees, uses symlink-safe `fs::remove_dir_all`, and treats
    /// permission errors (`EACCES`/`EPERM`) as leave-alone rather than aborting resume.
    pub fn sweep_dead_pid_ephemeral_worktrees(repo_path: &Path) -> Result<usize, GitError> {
        let repo_root = repo_toplevel(repo_path)?;
        let git_common_dir = repo_common_dir(&repo_root)?;
        let wt_meta_dir = git_common_dir.join("worktrees");
        let entries = match fs::read_dir(&wt_meta_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Ok(0),
            Err(e) => return Err(GitError::Io(e)),
        };

        let tmp_base = match fs::canonicalize(std::env::temp_dir()) {
            Ok(p) => p,
            Err(_) => return Ok(0),
        };

        // Group registered `.git/worktrees/*` entries strictly by their ephemeral temp_root.
        let mut by_root: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
        for entry in entries.flatten() {
            let meta_path = entry.path();
            let Ok(meta_md) = fs::symlink_metadata(&meta_path) else {
                continue;
            };
            if !meta_md.file_type().is_dir() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(meta_path.join("gitdir")) else {
                continue;
            };
            let gitdir = PathBuf::from(raw.trim());
            let Some(temp_root) = parse_ephemeral_temp_root(&gitdir, &tmp_base) else {
                continue;
            };
            by_root.entry(temp_root).or_default().push(meta_path);
        }

        let mut swept = 0usize;
        for (temp_root, meta_paths) in by_root {
            match fs::symlink_metadata(&temp_root) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Temp directory is already gone; remove dangling metadata registered in this repo.
                    for meta_path in &meta_paths {
                        let _ = remove_dir_ignoring_perm(meta_path);
                    }
                    swept += 1;
                }
                Err(_) => {
                    // PermissionDenied or transient error: leave it alone.
                    continue;
                }
                Ok(md) => {
                    if !md.file_type().is_dir() {
                        // Never follow symlinks or delete non-directory paths.
                        continue;
                    }
                    let Some(_lock_guard) = try_acquire_existing_pool_lock(&temp_root) else {
                        // Lock missing, held by a live pool (including across PID namespaces), or EACCES/EPERM.
                        continue;
                    };
                    for meta_path in &meta_paths {
                        let _ = remove_dir_ignoring_perm(meta_path);
                    }
                    let _ = remove_dir_ignoring_perm(&temp_root);
                    swept += 1;
                }
            }
        }
        Ok(swept)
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
        // Release the exclusive pool lock only after directory and metadata removal finish.
        self.lock_file.take();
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

/// Validates that `gitdir` has exact shape `<tmp_base>/bayes-bisect-*/slot-<digits>/.git`.
fn parse_ephemeral_temp_root(gitdir: &Path, tmp_base: &Path) -> Option<PathBuf> {
    if gitdir.file_name() != Some(OsStr::new(".git")) {
        return None;
    }
    let slot_dir = gitdir.parent()?;
    let slot_name = slot_dir.file_name()?.to_str()?;
    let slot_suffix = slot_name.strip_prefix("slot-")?;
    if slot_suffix.is_empty() || !slot_suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let temp_root = slot_dir.parent()?;
    let root_name = temp_root.file_name()?.to_str()?;
    if !root_name.starts_with("bayes-bisect-") {
        return None;
    }
    let parent = temp_root.parent()?;
    if parent == tmp_base || fs::canonicalize(parent).ok().as_deref() == Some(tmp_base) {
        Some(temp_root.to_path_buf())
    } else {
        None
    }
}

fn create_and_lock_pool(temp_root: &Path) -> Result<File, GitError> {
    let lock_path = temp_root.join(POOL_LOCK_FILENAME);
    let mut opts = OpenOptions::new();
    opts.create_new(true).read(true).write(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let file = opts.open(&lock_path)?;
    #[cfg(unix)]
    {
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor owned by `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(GitError::Io(std::io::Error::last_os_error()));
        }
    }
    Ok(file)
}

fn try_acquire_existing_pool_lock(temp_root: &Path) -> Option<File> {
    let lock_path = temp_root.join(POOL_LOCK_FILENAME);
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW);
    let file = opts.open(&lock_path).ok()?;
    #[cfg(unix)]
    {
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor owned by `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return None;
        }
    }
    Some(file)
}

fn remove_dir_ignoring_perm(path: &Path) -> std::io::Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e)
            if e.kind() == std::io::ErrorKind::PermissionDenied
                || e.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(())
        }
        Err(e) => Err(e),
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
