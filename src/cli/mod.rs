//! Command-line interface, Monte-Carlo benchmarks, SVG posterior waterfall plates, session
//! journaling, and audit replay.

pub mod args;
pub mod bench;
pub mod bench_sim;
pub mod display;
pub mod journal;
pub mod replay;
pub mod report;
pub mod run;
pub mod sha256;
pub mod waterfall;
mod waterfall_bench_svg;
mod waterfall_svg;
