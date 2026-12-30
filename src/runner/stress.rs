//! Schedule-perturbation modes to amplify race windows during flaky test runs.

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

/// Schedule-perturbation mode applied while executing a candidate commit's test command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StressMode {
    #[default]
    None,
    /// Spawns background yield/jitter contention threads to perturb thread interleavings.
    YieldJitter,
    /// Pins the child process (and its threads) to a single allowed CPU core on Linux.
    CorePin,
}

impl fmt::Display for StressMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::YieldJitter => write!(f, "yield-jitter"),
            Self::CorePin => write!(f, "core-pin"),
        }
    }
}

impl FromStr for StressMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "yield-jitter" => Ok(Self::YieldJitter),
            "core-pin" => Ok(Self::CorePin),
            other => Err(format!(
                "invalid stress mode {other:?}; expected none, yield-jitter, or core-pin"
            )),
        }
    }
}

/// RAII guard for background `yield-jitter` contention threads.
pub(crate) struct YieldJitterGuard {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl YieldJitterGuard {
    pub(crate) fn start(mode: StressMode, seed: u64) -> Option<Self> {
        if mode != StressMode::YieldJitter {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(2);
        for worker in 0..2u64 {
            let flag = Arc::clone(&stop);
            let mut state =
                seed.wrapping_add(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(worker + 1)) | 1;
            if let Ok(handle) = thread::Builder::new()
                .name(format!("bayes-jitter-{worker}"))
                .spawn(move || {
                    while !flag.load(Ordering::Relaxed) {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let spins = (state & 0x3f) + 1;
                        for _ in 0..spins {
                            std::hint::spin_loop();
                        }
                        thread::yield_now();
                    }
                })
            {
                handles.push(handle);
            }
        }
        Some(Self { stop, handles })
    }
}

impl Drop for YieldJitterGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Resolves an allowed logical CPU index before `fork()` respecting cpuset / `taskset` masks.
#[cfg(target_os = "linux")]
pub(crate) fn resolve_pin_core(requested_core: usize) -> usize {
    // SAFETY: `sched_getaffinity` reads the current thread's allowed CPU mask into stack memory.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            let mut allowed = Vec::new();
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &set) {
                    allowed.push(cpu);
                }
            }
            if !allowed.is_empty() {
                return allowed[requested_core % allowed.len()];
            }
        }
    }
    let cpus = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    requested_core % cpus.max(1)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn resolve_pin_core(requested_core: usize) -> usize {
    requested_core
}

/// Pins the calling process (PID `0`) to a single CPU core on Linux.
#[cfg(target_os = "linux")]
pub(crate) fn pin_current_process_to_core(core_idx: usize) -> std::io::Result<()> {
    // SAFETY: `cpu_set_t`, `CPU_ZERO`, `CPU_SET`, and `sched_setaffinity` are async-signal-safe.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_idx % libc::CPU_SETSIZE as usize, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_current_process_to_core(_core_idx: usize) -> std::io::Result<()> {
    Ok(())
}
