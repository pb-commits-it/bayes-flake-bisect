//! Process-group (`process_group(0)`) command runner with timeout reaping and bounded output capture.

use std::fmt;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::git::dag::scrub_git_env;

use super::signals::{
    child_exited_without_reap, install_signal_handlers, is_interrupted, kill_process_group,
};
use super::stress::{pin_current_process_to_core, resolve_pin_core, StressMode, YieldJitterGuard};

/// Default per-run output capture cap (`64 KiB` per stream).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, Debug)]
pub struct RunConfig {
    pub timeout_ms: u64,
    pub stress: StressMode,
    pub core_id: usize,
    pub max_output_bytes: usize,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            timeout_ms: 30_000,
            stress: StressMode::None,
            core_id: 0,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RunOutcome {
    Pass,
    Fail,
    /// Mirrors `git bisect` untestable commit convention (`exit 125`).
    Skip,
    Timeout,
    Interrupted,
}

#[derive(Clone, Debug)]
pub struct RunResult {
    pub outcome: RunOutcome,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
}

#[derive(Debug)]
pub enum RunError {
    EmptyCommand,
    Io(std::io::Error),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCommand => write!(f, "test command must not be empty"),
            Self::Io(e) => write!(f, "failed to execute test command: {e}"),
        }
    }
}

impl std::error::Error for RunError {}
impl From<std::io::Error> for RunError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Bounded pipe reader; detaches after `PIPE_DRAIN_TIMEOUT` if an escaped `setsid` grandchild holds the pipe.
struct CappedPipe {
    buf: Arc<Mutex<Vec<u8>>>,
    done_rx: mpsc::Receiver<()>,
}

impl CappedPipe {
    fn spawn<R: Read + Send + 'static>(mut reader: R, cap: usize) -> Self {
        let buf = Arc::new(Mutex::new(Vec::with_capacity(cap.min(4096))));
        let buf_bg = Arc::clone(&buf);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Ok(mut guard) = buf_bg.lock() {
                            if guard.len() < cap {
                                let take = (cap - guard.len()).min(n);
                                guard.extend_from_slice(&chunk[..take]);
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            let _ = done_tx.send(());
        });
        Self { buf, done_rx }
    }

    fn collect_bounded(self, deadline: Duration) -> String {
        let _ = self.done_rx.recv_timeout(deadline);
        self.buf
            .lock()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    }
}

/// Resolves relative program paths containing a separator (e.g. `./scripts/test.sh`) against `work_dir`
/// for consistent behavior across Linux and macOS; bare executable names resolve via `PATH`.
fn resolve_program(work_dir: &Path, program: &str) -> PathBuf {
    let p = Path::new(program);
    if p.is_relative() && p.components().count() > 1 {
        work_dir.join(p)
    } else {
        p.to_path_buf()
    }
}

/// Executes `program` with `args` inside `work_dir` in its own process group.
pub fn run_command_in_dir(
    work_dir: &Path,
    program: &str,
    args: &[String],
    config: &RunConfig,
) -> Result<RunResult, RunError> {
    if program.is_empty() {
        return Err(RunError::EmptyCommand);
    }
    install_signal_handlers();
    if is_interrupted() {
        return Ok(RunResult {
            outcome: RunOutcome::Interrupted,
            exit_code: None,
            timed_out: false,
            duration_ms: 0,
            stdout: String::new(),
            stderr: String::new(),
        });
    }

    let started = Instant::now();
    let resolved_program = resolve_program(work_dir, program);
    let mut cmd = Command::new(&resolved_program);
    cmd.args(args)
        .current_dir(work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    scrub_git_env(&mut cmd);
    #[cfg(unix)]
    {
        cmd.process_group(0);
        if config.stress == StressMode::CorePin {
            let pin_core = resolve_pin_core(config.core_id);
            // SAFETY: `pin_current_process_to_core` invokes only async-signal-safe primitives.
            unsafe {
                cmd.pre_exec(move || pin_current_process_to_core(pin_core));
            }
        }
    }

    let _jitter = YieldJitterGuard::start(config.stress, config.core_id as u64 + 1);
    let mut child = cmd.spawn()?;
    let pgid = child.id() as i32;
    let out_pipe = child
        .stdout
        .take()
        .map(|s| CappedPipe::spawn(s, config.max_output_bytes));
    let err_pipe = child
        .stderr
        .take()
        .map(|s| CappedPipe::spawn(s, config.max_output_bytes));

    let timeout = Duration::from_millis(config.timeout_ms.max(1));
    let (mut timed_out, mut interrupted) = (false, false);
    let status = loop {
        if is_interrupted() {
            interrupted = true;
            kill_process_group(pgid);
            break child.wait()?;
        }
        #[cfg(unix)]
        match child_exited_without_reap(child.id()) {
            Ok(true) => {
                kill_process_group(pgid);
                break child.wait()?;
            }
            Ok(false) => {}
            Err(_) => {
                // E.g. parent set SIGCHLD=SIG_IGN (ECHILD): reap safely without `killpg` to avoid PID reuse.
                if let Some(st) = child.try_wait()? {
                    break st;
                }
            }
        }
        #[cfg(not(unix))]
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if started.elapsed() >= timeout {
            timed_out = true;
            kill_process_group(pgid);
            break child.wait()?;
        }
        thread::sleep(Duration::from_millis(5));
    };

    let stdout = out_pipe
        .map(|p| p.collect_bounded(PIPE_DRAIN_TIMEOUT))
        .unwrap_or_default();
    let stderr = err_pipe
        .map(|p| p.collect_bounded(PIPE_DRAIN_TIMEOUT))
        .unwrap_or_default();
    let exit_code = status.code();
    let outcome = if interrupted {
        RunOutcome::Interrupted
    } else if timed_out {
        RunOutcome::Timeout
    } else {
        match exit_code {
            Some(0) => RunOutcome::Pass,
            Some(125) => RunOutcome::Skip,
            _ => RunOutcome::Fail,
        }
    };
    Ok(RunResult {
        outcome,
        exit_code,
        timed_out,
        duration_ms: started.elapsed().as_millis() as u64,
        stdout,
        stderr,
    })
}
