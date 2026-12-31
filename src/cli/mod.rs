//! Command-line interface, Monte-Carlo benchmarks, calibration diagnostics, SVG posterior
//! waterfall plates, session journaling, parallel dispatch, CI exporters, drift gate, and replay.

pub mod args;
pub mod bench;
pub mod bench_sim;
pub mod calibrate;
pub mod dispatcher;
pub mod display;
pub mod drift;
pub mod export;
pub mod journal;
pub mod replay;
pub mod report;
pub mod run;
pub mod sha256;
pub mod waterfall;
mod waterfall_bench_svg;
mod waterfall_svg;
