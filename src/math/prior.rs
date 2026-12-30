//! Prior configuration and error types for [`super::PosteriorEngine`].

use std::fmt;

use serde::{Deserialize, Serialize};

/// Upper bound on Beta prior shape parameters to prevent `ln_gamma` float overflow.
pub const MAX_PRIOR_PARAM: f64 = 1.0e6;

/// Prior and stopping configuration for [`super::PosteriorEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorConfig {
    /// Beta prior $\alpha_1$ for post-culprit failure probability $p_1$ (default `1.0`).
    pub culprit_alpha: f64,
    /// Beta prior $\beta_1$ for post-culprit failure probability $p_1$ (default `3.0`).
    pub culprit_beta: f64,
    /// Optional Beta prior $(\alpha_0, \beta_0)$ for pre-culprit background noise $p_0$.
    /// `None` enforces exact $p_0 = 0$ (a single failure at $j$ hard-prunes all $c \not\preceq j$).
    pub background_noise: Option<(f64, f64)>,
    /// Posterior probability threshold to stop and declare a single culprit (default `0.995`).
    pub confidence_stop: f64,
}

impl Default for PriorConfig {
    fn default() -> Self {
        Self {
            culprit_alpha: 1.0,
            culprit_beta: 3.0,
            background_noise: None,
            confidence_stop: 0.995,
        }
    }
}

impl PriorConfig {
    pub fn validate(&self) -> Result<(), PosteriorError> {
        if !self.culprit_alpha.is_finite()
            || self.culprit_alpha <= 0.0
            || self.culprit_alpha > MAX_PRIOR_PARAM
        {
            return Err(PosteriorError::InvalidPrior(
                "culprit_alpha must be in (0, 1e6]",
            ));
        }
        if !self.culprit_beta.is_finite()
            || self.culprit_beta <= 0.0
            || self.culprit_beta > MAX_PRIOR_PARAM
        {
            return Err(PosteriorError::InvalidPrior(
                "culprit_beta must be in (0, 1e6]",
            ));
        }
        if let Some((a0, b0)) = self.background_noise {
            if !a0.is_finite()
                || a0 <= 0.0
                || a0 > MAX_PRIOR_PARAM
                || !b0.is_finite()
                || b0 <= 0.0
                || b0 > MAX_PRIOR_PARAM
            {
                return Err(PosteriorError::InvalidPrior(
                    "background_noise alpha and beta must be in (0, 1e6]",
                ));
            }
        }
        if !self.confidence_stop.is_finite()
            || self.confidence_stop <= 0.5
            || self.confidence_stop >= 1.0
        {
            return Err(PosteriorError::InvalidPrior(
                "confidence_stop must be in (0.5, 1.0)",
            ));
        }
        Ok(())
    }
}

/// Errors returned by [`super::PosteriorEngine`] and [`super::MultiFaultEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PosteriorError {
    InvalidPrior(&'static str),
    CommitIndexOutOfBounds { idx: usize, len: usize },
    ZeroNoiseContradiction { commit_idx: usize },
    AllCandidatesUntestable,
    UnsupportedGraphForModel(&'static str),
    ModelComplexityExceeded { blocks: usize, max_blocks: usize },
}

impl fmt::Display for PosteriorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPrior(msg) => write!(f, "invalid prior configuration: {msg}"),
            Self::CommitIndexOutOfBounds { idx, len } => {
                write!(f, "commit index {idx} out of bounds for DAG of length {len}")
            }
            Self::ZeroNoiseContradiction { commit_idx } => write!(
                f,
                "failure at commit index {commit_idx} contradicts p_0 = 0 model; retry with --noise-prior"
            ),
            Self::AllCandidatesUntestable => {
                write!(f, "all remaining culprit candidates are marked untestable")
            }
            Self::UnsupportedGraphForModel(msg) => {
                write!(f, "commit graph is unsupported for requested fault model: {msg}")
            }
            Self::ModelComplexityExceeded { blocks, max_blocks } => write!(
                f,
                "compressed block count {blocks} exceeds model limit {max_blocks}"
            ),
        }
    }
}

impl std::error::Error for PosteriorError {}
