use std::process::ExitCode;

use clap::Parser;

use bayes_flake_bisect::cli::args::{Cli, Commands};
use bayes_flake_bisect::cli::bench::execute_bench;
use bayes_flake_bisect::cli::calibrate::execute_calibrate;
use bayes_flake_bisect::cli::drift::execute_drift_gate;
use bayes_flake_bisect::cli::replay::execute_replay;
use bayes_flake_bisect::cli::run::execute_run;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run(args) => execute_run(&args),
        Commands::Bench(args) => execute_bench(&args),
        Commands::ReplayLog(args) => execute_replay(&args),
        Commands::DriftGate(args) => execute_drift_gate(&args),
        Commands::Calibrate(args) => execute_calibrate(&args),
    }
}
