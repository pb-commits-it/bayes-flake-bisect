//! Bayesian git bisect engine for intermittent test regressions.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod cli;
pub mod git;
pub mod math;
pub mod runner;

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
