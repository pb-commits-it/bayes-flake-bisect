//! Exact log-space Beta-Binomial posterior engine and information-gain selector.

pub mod dag_model;
pub mod lgamma;
pub mod posterior;
mod posterior_ops;
pub mod prior;
pub mod selector;

pub use dag_model::{CommitDag, DagError};
pub use lgamma::{ln_beta, ln_gamma};
pub use posterior::PosteriorEngine;
pub use prior::{PosteriorError, PriorConfig};
pub use selector::StepRecommendation;
