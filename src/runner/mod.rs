//! Process-group test execution, child reaping, and schedule-perturbation stress modes.

pub mod exec;
pub mod signals;
pub mod stress;

pub use exec::{run_command_in_dir, RunConfig, RunError, RunOutcome, RunResult};
pub use signals::{install_signal_handlers, is_interrupted, last_signal};
pub use stress::StressMode;
