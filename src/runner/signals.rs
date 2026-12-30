//! Async-signal-safe `SIGINT`/`SIGTERM` flags and zombie-pinned process-group helpers.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Once;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
static LAST_SIGNAL: AtomicI32 = AtomicI32::new(0);
static INSTALL_ONCE: Once = Once::new();

#[cfg(unix)]
extern "C" fn handle_termination_signal(sig: libc::c_int) {
    // Only async-signal-safe atomic stores run here (no syscalls, no errno clobber,
    // and no PID-reuse window). Active child supervisors observe `INTERRUPTED` within
    // 5 ms and call `killpg(pgid, SIGKILL)` while still owning the un-reaped child.
    LAST_SIGNAL.store(sig, Ordering::SeqCst);
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// Installs process-wide `SIGINT` and `SIGTERM` handlers once.
///
/// Uses `SA_RESETHAND` so the first signal triggers graceful child-tree reaping and worktree
/// cleanup while a second signal immediately restores default OS termination.
pub fn install_signal_handlers() {
    INSTALL_ONCE.call_once(|| {
        #[cfg(unix)]
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handle_termination_signal as *const () as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = libc::SA_RESETHAND;
            libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
        }
    });
}

/// Returns `true` if `SIGINT` or `SIGTERM` has been received.
#[inline]
pub fn is_interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

/// Returns the last received termination signal number (`0` if none).
#[inline]
pub fn last_signal() -> i32 {
    LAST_SIGNAL.load(Ordering::SeqCst)
}

/// Sends `SIGKILL` to the entire process group `pgid`.
pub(crate) fn kill_process_group(pgid: i32) {
    if pgid <= 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        // SAFETY: `pgid` is a positive process-group ID owned by our un-reaped child.
        libc::killpg(pgid, libc::SIGKILL);
    }
}

/// Non-blocking check for whether `pid` has exited WITHOUT reaping its zombie (`WNOWAIT`).
///
/// Keeping the zombie un-reaped guarantees the kernel cannot recycle `pid`/`pgid` before
/// the owning supervisor thread calls `killpg(pgid, SIGKILL)`.
#[cfg(unix)]
pub(crate) fn child_exited_without_reap(pid: u32) -> std::io::Result<bool> {
    loop {
        // SAFETY: zero-initializing `siginfo_t` before `waitid` is POSIX-required so that
        // `si_pid == 0` reliably indicates no state change when `WNOHANG` returns 0.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
            )
        };
        if rc == 0 {
            let si_pid = unsafe { info.si_pid() };
            return Ok(si_pid == pid as libc::pid_t);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}
