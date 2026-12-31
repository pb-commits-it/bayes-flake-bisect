//! Exact log-space Beta-Binomial posterior engine, multi-fault inference, Beta CDF/quantile
//! quadrature primitives, information-gain selector, and budgeted adaptive batch scheduler.

pub mod beta_cdf;
pub mod dag_model;
pub mod lgamma;
pub mod multi_fault;
pub mod posterior;
mod posterior_ops;
pub mod prior;
pub mod scheduler;
pub mod selector;

pub use beta_cdf::{
    beta_cdf, beta_credible_interval, beta_prob_diff_exceeds, beta_prob_exceeds, beta_prob_gt,
    beta_quantile, BetaError,
};
pub use dag_model::{CommitDag, DagError};
pub use lgamma::{ln_beta, ln_gamma};
pub use multi_fault::{
    FaultModel, ModelEvidence, ModelVerdict, MultiFaultConfig, MultiFaultEngine,
    MultiFaultHypothesis, MultiFaultSummary, RegimeKind,
};
pub use posterior::PosteriorEngine;
pub use prior::{PosteriorError, PriorConfig};
pub use scheduler::{
    derive_probe_seed, derive_trajectory_seed, derive_trial_seed, BatchPlan, DispatchMode,
    SchedulerKind, DEFAULT_RUN_SEED, MAX_LOOKAHEAD_WORK,
};
pub use selector::StepRecommendation;
