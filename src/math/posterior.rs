//! Exact log-space pooled Beta-Binomial change-point posterior engine.

use std::sync::Arc;

use super::dag_model::CommitDag;
use super::lgamma::ln_beta;
pub use super::prior::{PosteriorError, PriorConfig};

/// Exact log-space Beta-Binomial change-point inference over a [`CommitDag`].
#[derive(Clone, Debug)]
pub struct PosteriorEngine {
    pub(crate) dag: Arc<CommitDag>,
    pub(crate) prior: PriorConfig,
    pub(crate) fails: Vec<u64>,
    pub(crate) passes: Vec<u64>,
    pub(crate) tested_commits: Vec<usize>,
    pub(crate) is_tested: Vec<bool>,
    pub(crate) untestable: Vec<bool>,
    pub(crate) untestable_count: usize,
    pub(crate) pooled_f_ge: Vec<u64>,
    pub(crate) pooled_s_ge: Vec<u64>,
    pub(crate) total_fails: u64,
    pub(crate) total_passes: u64,
    pub(crate) posterior: Vec<f64>,
    pub(crate) entropy_bits: f64,
    pub(crate) map_idx: usize,
    pub(crate) map_class_prob: f64,
    pub(crate) last_recompute_ops: usize,
}

impl PosteriorEngine {
    pub fn new(dag: CommitDag, prior: PriorConfig) -> Result<Self, PosteriorError> {
        prior.validate()?;
        let n = dag.len();
        let mut engine = Self {
            dag: Arc::new(dag),
            prior,
            fails: vec![0; n],
            passes: vec![0; n],
            tested_commits: Vec::new(),
            is_tested: vec![false; n],
            untestable: vec![false; n],
            untestable_count: 0,
            pooled_f_ge: vec![0; n],
            pooled_s_ge: vec![0; n],
            total_fails: 0,
            total_passes: 0,
            posterior: vec![0.0; n],
            entropy_bits: 0.0,
            map_idx: 1,
            map_class_prob: 0.0,
            last_recompute_ops: 0,
        };
        engine.recompute(0)?;
        Ok(engine)
    }

    pub fn linear(num_candidates: usize, prior: PriorConfig) -> Result<Self, PosteriorError> {
        let dag = CommitDag::linear(num_candidates)
            .map_err(|_| PosteriorError::InvalidPrior("num_candidates must be >= 1"))?;
        Self::new(dag, prior)
    }

    /// Records a pass (`failed = false`) or fail (`failed = true`) using pooled descendant counts.
    pub fn record_observation(
        &mut self,
        commit_idx: usize,
        failed: bool,
    ) -> Result<(), PosteriorError> {
        if commit_idx >= self.dag.len() {
            return Err(PosteriorError::CommitIndexOutOfBounds {
                idx: commit_idx,
                len: self.dag.len(),
            });
        }
        let was_tested = self.is_tested[commit_idx];
        if !was_tested {
            self.is_tested[commit_idx] = true;
            self.tested_commits.push(commit_idx);
        }
        if failed {
            self.fails[commit_idx] += 1;
            self.total_fails += 1;
        } else {
            self.passes[commit_idx] += 1;
            self.total_passes += 1;
        }
        if let Err(err) = self.recompute(commit_idx) {
            if failed {
                self.fails[commit_idx] -= 1;
                self.total_fails -= 1;
            } else {
                self.passes[commit_idx] -= 1;
                self.total_passes -= 1;
            }
            if !was_tested {
                self.is_tested[commit_idx] = false;
                self.tested_commits.pop();
            }
            let _ = self.recompute(0);
            return Err(err);
        }
        Ok(())
    }

    fn update_pooled_counts(&mut self) {
        let n = self.dag.len();
        if self.dag.is_linear() {
            let (mut acc_f, mut acc_s) = (0u64, 0u64);
            for c in (1..n).rev() {
                acc_f += self.fails[c];
                acc_s += self.passes[c];
                self.pooled_f_ge[c] = acc_f;
                self.pooled_s_ge[c] = acc_s;
            }
        } else {
            for c in 1..n {
                let (mut f_ge, mut s_ge) = (0u64, 0u64);
                for &j in &self.tested_commits {
                    if self.dag.is_ancestor(c, j) {
                        f_ge += self.fails[j];
                        s_ge += self.passes[j];
                    }
                }
                self.pooled_f_ge[c] = f_ge;
                self.pooled_s_ge[c] = s_ge;
            }
        }
    }

    pub(crate) fn recompute(&mut self, trigger_idx: usize) -> Result<(), PosteriorError> {
        self.update_pooled_counts();
        let n = self.dag.len();
        let m = n.saturating_sub(1);
        self.last_recompute_ops = if self.dag.is_linear() {
            m
        } else {
            m.saturating_mul(self.tested_commits.len().saturating_add(1))
        };
        let (a1, b1) = (self.prior.culprit_alpha, self.prior.culprit_beta);
        let base_lb1 = ln_beta(a1, b1);
        let base_lb0 = self.prior.background_noise.map(|(a0, b0)| ln_beta(a0, b0));

        // Compute exact log marginal likelihood for EVERY candidate hypothesis `c in 1..n`.
        // Untestable commits are excluded from probe selection, never removed as hypotheses.
        let mut log_w = vec![f64::NEG_INFINITY; n];
        let mut max_lw = f64::NEG_INFINITY;
        for (c, lw_slot) in log_w.iter_mut().enumerate().skip(1) {
            let (f_ge, s_ge) = (self.pooled_f_ge[c], self.pooled_s_ge[c]);
            let (f_no, s_no) = (self.total_fails - f_ge, self.total_passes - s_ge);
            let noise_term = match (self.prior.background_noise, base_lb0) {
                (None, _) if f_no > 0 => continue,
                (None, _) => 0.0,
                (Some((a0, b0)), Some(lb0)) => ln_beta(a0 + f_no as f64, b0 + s_no as f64) - lb0,
                _ => unreachable!(),
            };
            let ll = (ln_beta(a1 + f_ge as f64, b1 + s_ge as f64) - base_lb1) + noise_term;
            *lw_slot = ll;
            if ll > max_lw {
                max_lw = ll;
            }
        }
        if !max_lw.is_finite() {
            return Err(PosteriorError::ZeroNoiseContradiction {
                commit_idx: trigger_idx,
            });
        }
        let mut z = 0.0;
        self.posterior[0] = 0.0;
        for (c, &lw) in log_w.iter().enumerate().skip(1) {
            let w = if lw.is_finite() {
                (lw - max_lw).exp()
            } else {
                0.0
            };
            self.posterior[c] = w;
            z += w;
        }
        let (mut entropy, mut map_idx, mut map_p) = (0.0, 1, -1.0);
        for (c, post_slot) in self.posterior.iter_mut().enumerate().skip(1) {
            let p = *post_slot / z;
            *post_slot = p;
            if p > 0.0 {
                entropy -= p * p.log2();
            }
            if p > map_p {
                map_p = p;
                map_idx = c;
            }
        }
        self.entropy_bits = entropy.max(0.0);
        if self.untestable_count == 0 {
            self.map_idx = map_idx;
            self.map_class_prob = map_p;
        } else {
            self.refresh_map_equivalence_class();
        }
        Ok(())
    }

    pub fn posterior_distribution(&self) -> &[f64] {
        &self.posterior
    }
    pub fn dag(&self) -> &CommitDag {
        &self.dag
    }
    pub fn prior(&self) -> PriorConfig {
        self.prior
    }
    pub fn entropy_bits(&self) -> f64 {
        self.entropy_bits
    }
    pub(crate) fn last_recompute_ops(&self) -> usize {
        self.last_recompute_ops
    }
    pub(crate) fn estimated_recompute_ops(&self) -> usize {
        let m = self.dag.num_candidates().max(1);
        if self.dag.is_linear() {
            m
        } else {
            m.saturating_mul(self.tested_commits.len().saturating_add(2))
        }
    }
    /// Returns `(representative_idx, probability)` of the highest-probability culprit equivalence class.
    ///
    /// When no commits are untestable, each commit is its own singleton class and this equals
    /// the standard per-commit MAP `(c, P(C = c | D))`.
    pub fn map_culprit(&self) -> (usize, f64) {
        (self.map_idx, self.map_class_prob)
    }
    pub fn is_converged(&self) -> bool {
        let candidate_obs =
            (self.total_fails + self.total_passes).saturating_sub(self.fails[0] + self.passes[0]);
        if self.untestable_count > 0 && candidate_obs == 0 {
            return false;
        }
        self.map_class_prob >= self.prior.confidence_stop
    }
    pub fn is_untestable(&self, idx: usize) -> bool {
        self.untestable.get(idx).copied().unwrap_or(false)
    }
}
