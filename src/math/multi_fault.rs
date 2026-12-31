//! Identifiable block-compressed multi-fault (`TwoFault`), non-monotone (`FixAndRegress`),
//! and Bayesian model-averaged (`Auto`) change-point inference over commit DAGs.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::beta_cdf::beta_prob_gt;
use super::dag_model::CommitDag;
use super::lgamma::ln_beta;
use super::prior::{PosteriorError, PriorConfig};
use super::selector::StepRecommendation;

/// Default maximum compressed observation blocks for `TwoFault` ($O(K^2)$ pairs).
pub const MAX_TWO_FAULT_BLOCKS: usize = 256;
/// Default maximum compressed observation blocks for `FixAndRegress` ($O(K^3)$ triples).
pub const MAX_FIX_REGRESS_BLOCKS: usize = 128;
/// Jeffreys strong-evidence log Bayes factor threshold ($\ln 10 \approx 2.3$).
pub const JEFFREYS_STRONG_LN_BF: f64 = 2.3;
/// Posterior probability threshold used for `RegimeKind` classification.
pub const REGIME_PROB_THRESHOLD: f64 = 0.95;
/// Hard per-decision operation budget for EIG candidate scoring.
pub(crate) const BASE_EIG_WORK_BUDGET: usize = 2_000_000;

/// Fault model selected for Bayesian bisection or offline replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FaultModel {
    /// Single monotone regression change-point (v0.1 default).
    #[default]
    Single,
    /// Two change-points (ordered escalation/fix or incomparable merge-branch regressions).
    TwoFault,
    /// Non-monotone linear `regress -> fix -> re-regress` triple.
    FixAndRegress,
    /// Bayesian model averaging across applicable models with Jeffreys BF diagnostics.
    Auto,
}

impl fmt::Display for FaultModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single => write!(f, "single"),
            Self::TwoFault => write!(f, "two-fault"),
            Self::FixAndRegress => write!(f, "fix-and-regress"),
            Self::Auto => write!(f, "auto"),
        }
    }
}

impl FromStr for FaultModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "single" => Ok(Self::Single),
            "two-fault" => Ok(Self::TwoFault),
            "fix-and-regress" => Ok(Self::FixAndRegress),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid fault model {other:?}; expected single, two-fault, fix-and-regress, or auto"
            )),
        }
    }
}

/// Configuration for [`MultiFaultEngine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiFaultConfig {
    pub model: FaultModel,
    pub prior: PriorConfig,
    pub max_two_fault_blocks: usize,
    pub max_fix_regress_blocks: usize,
    /// Prior model probabilities for `[Single, TwoFault, FixAndRegress]` before restriction.
    pub model_priors: [f64; 3],
    /// Log Bayes factor threshold for strong multi-fault evidence (default `2.3`, i.e., `BF >= 10`).
    pub bf_threshold: f64,
}

impl MultiFaultConfig {
    pub fn new(model: FaultModel, prior: PriorConfig) -> Self {
        Self {
            model,
            prior,
            max_two_fault_blocks: MAX_TWO_FAULT_BLOCKS,
            max_fix_regress_blocks: MAX_FIX_REGRESS_BLOCKS,
            model_priors: [0.70, 0.20, 0.10],
            bf_threshold: JEFFREYS_STRONG_LN_BF,
        }
    }
}

impl Default for MultiFaultConfig {
    fn default() -> Self {
        Self::new(FaultModel::Auto, PriorConfig::default())
    }
}

/// Posterior-probability classified regime structure of a MAP hypothesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegimeKind {
    SingleFault,
    TwoFaultEscalation,
    RegressionThenFix,
    FixThenRegression,
    MonotoneFix,
    IndependentBranchFaults,
    RegressFixRegress,
    Indeterminate,
}

impl fmt::Display for RegimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingleFault => write!(f, "single-fault"),
            Self::TwoFaultEscalation => write!(f, "two-fault-escalation"),
            Self::RegressionThenFix => write!(f, "regression-then-fix"),
            Self::FixThenRegression => write!(f, "fix-then-regression"),
            Self::MonotoneFix => write!(f, "monotone-fix"),
            Self::IndependentBranchFaults => write!(f, "independent-branch-faults"),
            Self::RegressFixRegress => write!(f, "regress-fix-regress"),
            Self::Indeterminate => write!(f, "indeterminate"),
        }
    }
}

/// Jeffreys-scale diagnostic verdict across competing fault models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelVerdict {
    Single,
    TwoFault,
    FixAndRegress,
    Undetermined,
}

impl fmt::Display for ModelVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single => write!(f, "single"),
            Self::TwoFault => write!(f, "two-fault"),
            Self::FixAndRegress => write!(f, "fix-and-regress"),
            Self::Undetermined => write!(f, "undetermined"),
        }
    }
}

/// MAP hypothesis summary for a single-fault, two-fault, or fix-and-regress model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiFaultHypothesis {
    pub model: FaultModel,
    pub change_points: Vec<usize>,
    pub change_point_oids: Vec<String>,
    pub posterior_probability: f64,
    pub regime: RegimeKind,
    pub regime_rates: Vec<f64>,
    pub regime_counts: Vec<(u64, u64)>,
    pub incomparable_pair: bool,
}

/// Marginal evidence and posterior weight of one candidate fault model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelEvidence {
    pub model: FaultModel,
    /// `None` when the model has zero identifiable/consistent hypotheses (evidence $-\infty$).
    pub log_marginal_likelihood: Option<f64>,
    pub posterior_probability: f64,
    /// Finite $\ln \text{BF}(\mathcal{M} : \mathcal{M}_1)$; `None` if undefined or $\pm\infty$.
    pub log_bayes_factor_vs_single: Option<f64>,
}

/// Full multi-fault posterior summary persisted inside `BisectReport` and rendered to stdout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiFaultSummary {
    pub requested_model: FaultModel,
    pub verdict: ModelVerdict,
    pub winning_model: FaultModel,
    pub map_hypothesis: MultiFaultHypothesis,
    pub model_evidences: Vec<ModelEvidence>,
    /// Finite maximum multi-fault $\ln \text{BF}(\mathcal{M} : \mathcal{M}_1)$; `None` if $\pm\infty$.
    pub max_multi_log_bf: Option<f64>,
    /// True when `Single` has $-\infty$ evidence while a multi-fault model remains consistent.
    pub single_impossible: bool,
    pub bma_primary_culprit_idx: usize,
    pub bma_primary_culprit_oid: String,
    pub bma_primary_culprit_prob: f64,
    pub dropped_models: Vec<FaultModel>,
}

#[derive(Clone, Debug)]
pub(crate) struct ObsBlock {
    pub(crate) members: Vec<usize>,
    /// Bitset over commit indices `0..n` for members of this block (general DAGs only).
    pub(crate) member_bits: Vec<u64>,
    /// Tested-descendant bitmask over sorted `tested_commits` (general DAGs).
    pub(crate) mask: Vec<u64>,
    /// Direct observations at block's right endpoint (linear) or pooled descendant totals.
    pub(crate) direct_fails: u64,
    pub(crate) direct_passes: u64,
    /// Total failures/passes at all tested commits reachable from every member in this block.
    pub(crate) desc_fails: u64,
    pub(crate) desc_passes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwoFaultPairKind {
    /// `u` precedes `v` (`c1 < c2`, `c1` ancestor of `c2`).
    Ordered,
    /// Neither commit is an ancestor of the other (`{a, b}`).
    Incomparable,
}

#[derive(Clone, Debug)]
pub(crate) struct SingleBlockEntry {
    pub(crate) u: usize,
    pub(crate) mult: u64,
    pub(crate) prob: f64,
    pub(crate) p1: f64,
    pub(crate) p0: f64,
    pub(crate) f0: u64,
    pub(crate) s0: u64,
    pub(crate) f1: u64,
    pub(crate) s1: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct TwoFaultBlockEntry {
    pub(crate) u: usize,
    pub(crate) v: usize,
    pub(crate) kind: TwoFaultPairKind,
    pub(crate) mult: u64,
    /// Number of ordered pairs `(a in u, b in v)` with `a ≺ b`.
    pub(crate) ord_uv_mult: u64,
    /// Number of ordered pairs `(a in u, b in v)` with `b ≺ a`.
    pub(crate) ord_vu_mult: u64,
    pub(crate) prob: f64,
    /// Predictive rates:
    /// - Ordered: `[p0, p1, p2, 0.0]`
    /// - Incomparable: `[p00, p10, p01, p11]`
    pub(crate) rates: [f64; 4],
    /// Counts `(fails, passes)` in the same layout as `rates`.
    pub(crate) counts: [(u64, u64); 4],
}

#[derive(Clone, Debug)]
pub(crate) struct FixRegressBlockEntry {
    pub(crate) u: usize,
    pub(crate) v: usize,
    pub(crate) x: usize,
    pub(crate) mult: u64,
    pub(crate) prob: f64,
    pub(crate) p0: f64,
    pub(crate) p1: f64,
    pub(crate) p2: f64,
    pub(crate) f_clean: u64,
    pub(crate) s_clean: u64,
    pub(crate) f1: u64,
    pub(crate) s1: u64,
    pub(crate) f2: u64,
    pub(crate) s2: u64,
}

/// Exact observationally-constant block-compressed multi-fault inference engine.
#[derive(Clone, Debug)]
pub struct MultiFaultEngine {
    pub(crate) dag: Arc<CommitDag>,
    pub(crate) config: MultiFaultConfig,
    pub(crate) fails: Vec<u64>,
    pub(crate) passes: Vec<u64>,
    pub(crate) tested_commits: Vec<usize>,
    pub(crate) is_tested: Vec<bool>,
    pub(crate) untestable: Vec<bool>,
    pub(crate) untestable_count: usize,
    pub(crate) total_fails: u64,
    pub(crate) total_passes: u64,
    pub(crate) blocks: Vec<ObsBlock>,
    pub(crate) block_of: Vec<usize>,
    pub(crate) single_applicable: bool,
    pub(crate) two_fault_applicable: bool,
    pub(crate) fix_regress_applicable: bool,
    pub(crate) dropped_models: Vec<FaultModel>,
    pub(crate) single_entries: Vec<SingleBlockEntry>,
    pub(crate) two_fault_entries: Vec<TwoFaultBlockEntry>,
    pub(crate) fix_regress_entries: Vec<FixRegressBlockEntry>,
    pub(crate) log_ev: [f64; 3],
    pub(crate) model_post: [f64; 3],
    pub(crate) primary_posterior: Vec<f64>,
    pub(crate) bma_map_idx: usize,
    pub(crate) bma_map_class_prob: f64,
    pub(crate) stopping_map_idx: usize,
    pub(crate) stopping_prob: f64,
    pub(crate) entropy_bits: f64,
    pub(crate) verdict: ModelVerdict,
    pub(crate) winning_model: FaultModel,
    pub(crate) map_hypothesis: MultiFaultHypothesis,
    pub(crate) last_recompute_ops: usize,
}

#[inline]
fn x_log2_x(x: f64) -> f64 {
    if x > 0.0 {
        x * x.log2()
    } else {
        0.0
    }
}

#[inline]
fn branch_entropy(total_w: f64, sum_w_log2_w: f64) -> f64 {
    if total_w > 0.0 {
        (total_w.log2() - sum_w_log2_w / total_w).max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn binary_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        0.0
    } else {
        -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
    }
}

#[inline]
fn seq_ll(a: f64, b: f64, base_lb: f64, f: u64, s: u64) -> f64 {
    if f == 0 && s == 0 {
        0.0
    } else {
        ln_beta(a + f as f64, b + s as f64) - base_lb
    }
}

#[inline]
fn noise_ll(prior: PriorConfig, base_lb0: Option<f64>, f0: u64, s0: u64) -> Option<f64> {
    match (prior.background_noise, base_lb0) {
        (None, _) if f0 > 0 => None,
        (None, _) => Some(0.0),
        (Some((a0, b0)), Some(lb0)) => Some(seq_ll(a0, b0, lb0, f0, s0)),
        _ => unreachable!(),
    }
}

#[inline]
fn pred_p(a: f64, b: f64, f: u64, s: u64) -> f64 {
    (a + f as f64) / (a + b + f as f64 + s as f64)
}

#[inline]
fn pred_p0(prior: PriorConfig, f0: u64, s0: u64) -> f64 {
    match prior.background_noise {
        None => 0.0,
        Some((a0, b0)) => pred_p(a0, b0, f0, s0),
    }
}

/// Exact full-space ordered-pair multiplicity across block sizes `(w_u, w_v)` for `u <= v`.
#[inline]
pub fn block_pair_multiplicity(u: usize, v: usize, w_u: u64, w_v: u64) -> u64 {
    if u == v {
        w_u.saturating_mul(w_u.saturating_sub(1)) / 2
    } else {
        w_u.saturating_mul(w_v)
    }
}

/// Exact full-space ordered-triple multiplicity across block sizes for `u <= v <= x`.
#[inline]
pub fn block_triple_multiplicity(
    u: usize,
    v: usize,
    x: usize,
    w_u: u64,
    w_v: u64,
    w_x: u64,
) -> u64 {
    if u == v && v == x {
        w_u.saturating_mul(w_u.saturating_sub(1))
            .saturating_mul(w_u.saturating_sub(2))
            / 6
    } else if u == v {
        (w_u.saturating_mul(w_u.saturating_sub(1)) / 2).saturating_mul(w_x)
    } else if v == x {
        w_u.saturating_mul(w_v.saturating_mul(w_v.saturating_sub(1)) / 2)
    } else {
        w_u.saturating_mul(w_v).saturating_mul(w_x)
    }
}

impl MultiFaultEngine {
    pub fn new(dag: CommitDag, config: MultiFaultConfig) -> Result<Self, PosteriorError> {
        config.prior.validate()?;
        for &w in &config.model_priors {
            if !w.is_finite() || w < 0.0 {
                return Err(PosteriorError::InvalidPrior(
                    "model_priors must be finite and non-negative",
                ));
            }
        }
        if !config.bf_threshold.is_finite() || config.bf_threshold < 0.0 {
            return Err(PosteriorError::InvalidPrior(
                "bf_threshold must be finite and non-negative",
            ));
        }
        let m = dag.num_candidates();
        if m == 0 {
            return Err(PosteriorError::InvalidPrior("num_candidates must be >= 1"));
        }

        let two_fault_ok = m >= 2;
        let fix_regress_ok = dag.is_linear() && m >= 3;
        match config.model {
            FaultModel::TwoFault if !two_fault_ok => {
                return Err(PosteriorError::UnsupportedGraphForModel(
                    "two-fault model requires at least 2 candidate commits",
                ));
            }
            FaultModel::FixAndRegress if !dag.is_linear() => {
                return Err(PosteriorError::UnsupportedGraphForModel(
                    "fix-and-regress model requires a linear commit history",
                ));
            }
            FaultModel::FixAndRegress if m < 3 => {
                return Err(PosteriorError::UnsupportedGraphForModel(
                    "fix-and-regress model requires at least 3 candidate commits",
                ));
            }
            _ => {}
        }

        let n = dag.len();
        let placeholder_oid = dag.oid(1).to_owned();
        let mut engine = Self {
            dag: Arc::new(dag),
            config,
            fails: vec![0; n],
            passes: vec![0; n],
            tested_commits: Vec::new(),
            is_tested: vec![false; n],
            untestable: vec![false; n],
            untestable_count: 0,
            total_fails: 0,
            total_passes: 0,
            blocks: Vec::new(),
            block_of: vec![0; n],
            single_applicable: true,
            two_fault_applicable: two_fault_ok,
            fix_regress_applicable: fix_regress_ok,
            dropped_models: Vec::new(),
            single_entries: Vec::new(),
            two_fault_entries: Vec::new(),
            fix_regress_entries: Vec::new(),
            log_ev: [f64::NEG_INFINITY; 3],
            model_post: [0.0; 3],
            primary_posterior: vec![0.0; n],
            bma_map_idx: 1,
            bma_map_class_prob: 0.0,
            stopping_map_idx: 1,
            stopping_prob: 0.0,
            entropy_bits: 0.0,
            verdict: ModelVerdict::Single,
            winning_model: FaultModel::Single,
            map_hypothesis: MultiFaultHypothesis {
                model: FaultModel::Single,
                change_points: vec![1],
                change_point_oids: vec![placeholder_oid],
                posterior_probability: 0.0,
                regime: RegimeKind::SingleFault,
                regime_rates: Vec::new(),
                regime_counts: Vec::new(),
                incomparable_pair: false,
            },
            last_recompute_ops: 0,
        };
        engine.recompute(0)?;
        Ok(engine)
    }

    pub fn linear(num_candidates: usize, config: MultiFaultConfig) -> Result<Self, PosteriorError> {
        let dag = CommitDag::linear(num_candidates)
            .map_err(|_| PosteriorError::InvalidPrior("num_candidates must be >= 1"))?;
        Self::new(dag, config)
    }

    /// Records a pass (`failed = false`) or fail (`failed = true`) observation.
    /// Rolls back cleanly if the observation causes a contradiction or exceeds explicit model caps.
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
        let prev_dropped = self.dropped_models.clone();
        let prev_tf_app = self.two_fault_applicable;
        let prev_fr_app = self.fix_regress_applicable;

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
            self.dropped_models = prev_dropped;
            self.two_fault_applicable = prev_tf_app;
            self.fix_regress_applicable = prev_fr_app;
            let _ = self.recompute(0);
            return Err(err);
        }
        Ok(())
    }

    /// Marks `commit_idx` untestable (`exit 125`) while retaining its hypotheses and prior counts.
    pub fn mark_untestable(&mut self, commit_idx: usize) -> Result<(), PosteriorError> {
        if commit_idx >= self.dag.len() {
            return Err(PosteriorError::CommitIndexOutOfBounds {
                idx: commit_idx,
                len: self.dag.len(),
            });
        }
        if commit_idx == 0 || self.untestable[commit_idx] {
            return Ok(());
        }
        self.untestable[commit_idx] = true;
        self.untestable_count += 1;
        if self.untestable_count >= self.dag.num_candidates() {
            return Err(PosteriorError::AllCandidatesUntestable);
        }
        self.refresh_map_and_stopping();
        Ok(())
    }

    pub fn dag(&self) -> &CommitDag {
        &self.dag
    }
    pub fn prior(&self) -> PriorConfig {
        self.config.prior
    }
    pub fn config(&self) -> &MultiFaultConfig {
        &self.config
    }
    pub fn is_untestable(&self, idx: usize) -> bool {
        self.untestable.get(idx).copied().unwrap_or(false)
    }
    pub fn fails(&self) -> &[u64] {
        &self.fails
    }
    pub fn passes(&self) -> &[u64] {
        &self.passes
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn dropped_models(&self) -> &[FaultModel] {
        &self.dropped_models
    }
    pub fn posterior_distribution(&self) -> &[f64] {
        &self.primary_posterior
    }
    pub fn entropy_bits(&self) -> f64 {
        self.entropy_bits
    }
    pub fn map_culprit(&self) -> (usize, f64) {
        (self.stopping_map_idx, self.stopping_prob)
    }
    pub fn bma_primary_culprit(&self) -> (usize, f64) {
        (self.bma_map_idx, self.bma_map_class_prob)
    }
    pub fn is_converged(&self) -> bool {
        let candidate_obs =
            (self.total_fails + self.total_passes).saturating_sub(self.fails[0] + self.passes[0]);
        if self.untestable_count > 0 && candidate_obs == 0 {
            return false;
        }
        self.stopping_prob >= self.config.prior.confidence_stop
    }
    pub fn verdict(&self) -> ModelVerdict {
        self.verdict
    }
    pub fn winning_model(&self) -> FaultModel {
        self.winning_model
    }
    pub fn map_hypothesis(&self) -> &MultiFaultHypothesis {
        &self.map_hypothesis
    }

    pub fn log_evidence(&self, model: FaultModel) -> f64 {
        match model {
            FaultModel::Single => self.log_ev[0],
            FaultModel::TwoFault => self.log_ev[1],
            FaultModel::FixAndRegress => self.log_ev[2],
            FaultModel::Auto => self.log_ev[0].max(self.log_ev[1]).max(self.log_ev[2]),
        }
    }

    pub fn model_posterior(&self, model: FaultModel) -> f64 {
        match model {
            FaultModel::Single => self.model_post[0],
            FaultModel::TwoFault => self.model_post[1],
            FaultModel::FixAndRegress => self.model_post[2],
            FaultModel::Auto => 1.0,
        }
    }

    /// Exact $\ln \text{BF}(\mathcal{M} : \mathcal{M}_1)$ for `TwoFault` or `FixAndRegress`.
    pub fn log_bf_vs_single(&self, model: FaultModel) -> f64 {
        let lm = self.log_evidence(model);
        let l1 = self.log_ev[0];
        if !lm.is_finite() {
            f64::NEG_INFINITY
        } else if !l1.is_finite() {
            f64::INFINITY
        } else {
            lm - l1
        }
    }

    /// Exact $\max(\ln \text{BF}(\mathcal{M}_2 : \mathcal{M}_1), \ln \text{BF}(\mathcal{M}_{\text{fr}} : \mathcal{M}_1))$.
    pub fn max_multi_log_bf(&self) -> f64 {
        let bf2 = if self.two_fault_applicable {
            self.log_bf_vs_single(FaultModel::TwoFault)
        } else {
            f64::NEG_INFINITY
        };
        let bf3 = if self.fix_regress_applicable {
            self.log_bf_vs_single(FaultModel::FixAndRegress)
        } else {
            f64::NEG_INFINITY
        };
        bf2.max(bf3)
    }

    pub fn summary(&self) -> MultiFaultSummary {
        let mut evidences = Vec::with_capacity(3);
        let active_flags = [
            self.single_applicable,
            self.two_fault_applicable,
            self.fix_regress_applicable,
        ];
        let models = [
            FaultModel::Single,
            FaultModel::TwoFault,
            FaultModel::FixAndRegress,
        ];
        for i in 0..3 {
            let include = match self.config.model {
                FaultModel::Auto => active_flags[i],
                m => m == models[i],
            };
            if !include {
                continue;
            }
            let le = self.log_ev[i];
            let lbf = if i == 0 {
                if le.is_finite() {
                    Some(0.0)
                } else {
                    None
                }
            } else {
                let v = self.log_bf_vs_single(models[i]);
                v.is_finite().then_some(v)
            };
            evidences.push(ModelEvidence {
                model: models[i],
                log_marginal_likelihood: le.is_finite().then_some(le),
                posterior_probability: self.model_post[i],
                log_bayes_factor_vs_single: lbf,
            });
        }

        let max_bf = self.max_multi_log_bf();
        MultiFaultSummary {
            requested_model: self.config.model,
            verdict: self.verdict,
            winning_model: self.winning_model,
            map_hypothesis: self.map_hypothesis.clone(),
            model_evidences: evidences,
            max_multi_log_bf: max_bf.is_finite().then_some(max_bf),
            single_impossible: !self.log_ev[0].is_finite()
                && (self.log_ev[1].is_finite() || self.log_ev[2].is_finite()),
            bma_primary_culprit_idx: self.bma_map_idx,
            bma_primary_culprit_oid: self.dag.oid(self.bma_map_idx).to_owned(),
            bma_primary_culprit_prob: self.bma_map_class_prob,
            dropped_models: self.dropped_models.clone(),
        }
    }

    /// Top `k` culprit candidates ranked descending by primary-culprit posterior probability.
    pub fn top_k_credible(&self, k: usize) -> Vec<(usize, f64)> {
        let mut ranked: Vec<(usize, f64)> = (1..self.dag.len())
            .filter(|&c| self.primary_posterior[c] > 0.0)
            .map(|c| (c, self.primary_posterior[c]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }

    #[inline]
    fn is_distinguishable_probe(&self, j: usize) -> bool {
        !self.untestable[j] || self.fails[j] > 0 || self.passes[j] > 0
    }

    fn same_probe_descendants(&self, a: usize, b: usize, probes: &[usize]) -> bool {
        probes
            .iter()
            .all(|&j| self.dag.is_ancestor(a, j) == self.dag.is_ancestor(b, j))
    }

    /// Returns all commits observationally indistinguishable from `commit_idx` under the
    /// current `untestable` mask and recorded observations.
    pub fn equivalence_class(&self, commit_idx: usize) -> Vec<usize> {
        let n = self.dag.len();
        if commit_idx == 0 || commit_idx >= n {
            return Vec::new();
        }
        if self.untestable_count == 0 {
            return vec![commit_idx];
        }
        if self.dag.is_linear() {
            let hi = (commit_idx..n)
                .find(|&j| self.is_distinguishable_probe(j))
                .unwrap_or(n - 1);
            let lo = (1..hi)
                .rev()
                .find(|&j| self.is_distinguishable_probe(j))
                .map_or(1, |j| j + 1);
            return (lo..=hi).collect();
        }
        let probes: Vec<usize> = (1..n)
            .filter(|&j| self.is_distinguishable_probe(j))
            .collect();
        (1..n)
            .filter(|&other| {
                other == commit_idx || self.same_probe_descendants(commit_idx, other, &probes)
            })
            .collect()
    }

    /// Returns untestable, unobserved commits observationally indistinguishable from `culprit_idx`.
    pub fn ambiguous_skipped_ancestors(&self, culprit_idx: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .equivalence_class(culprit_idx)
            .into_iter()
            .filter(|&u| u != culprit_idx && self.untestable[u])
            .collect();
        out.sort_unstable();
        out
    }

    /// Partition `1..=M` into per-commit untestable equivalence classes.
    /// Returns `(class_id_per_node, class_rep_per_id, class_members_per_id)`.
    fn build_commit_eq_classes(&self) -> (Vec<usize>, Vec<usize>, Vec<Vec<usize>>) {
        let n = self.dag.len();
        if self.untestable_count == 0 {
            let mut cid = vec![0usize; n];
            let mut reps = Vec::with_capacity(n - 1);
            let mut mems = Vec::with_capacity(n - 1);
            for (c, slot) in cid.iter_mut().enumerate().take(n).skip(1) {
                *slot = c - 1;
                reps.push(c);
                mems.push(vec![c]);
            }
            return (cid, reps, mems);
        }
        if self.dag.is_linear() {
            let mut cid = vec![0usize; n];
            let mut reps = Vec::new();
            let mut mems = Vec::new();
            let mut cur = Vec::new();
            for c in 1..n {
                cur.push(c);
                if self.is_distinguishable_probe(c) || c + 1 == n {
                    let id = reps.len();
                    for &m in &cur {
                        cid[m] = id;
                    }
                    reps.push(c);
                    mems.push(std::mem::take(&mut cur));
                }
            }
            return (cid, reps, mems);
        }
        let probes: Vec<usize> = (1..n)
            .filter(|&j| self.is_distinguishable_probe(j))
            .collect();
        let words = probes.len().div_ceil(64);
        let mut map: BTreeMap<Vec<u64>, Vec<usize>> = BTreeMap::new();
        for c in 1..n {
            let mut mask = vec![0u64; words];
            for (k, &j) in probes.iter().enumerate() {
                if self.dag.is_ancestor(c, j) {
                    mask[k / 64] |= 1u64 << (k % 64);
                }
            }
            map.entry(mask).or_default().push(c);
        }
        let mut groups: Vec<Vec<usize>> = map.into_values().collect();
        groups.sort_by_key(|g| g[0]);
        let mut cid = vec![0usize; n];
        let mut reps = Vec::with_capacity(groups.len());
        for (id, g) in groups.iter().enumerate() {
            for &c in g {
                cid[c] = id;
            }
            let rep = g
                .iter()
                .copied()
                .find(|&c| self.is_distinguishable_probe(c))
                .unwrap_or(g[0]);
            reps.push(rep);
        }
        (cid, reps, groups)
    }

    fn rebuild_blocks(&mut self) -> Vec<usize> {
        let n = self.dag.len();
        let m = self.dag.num_candidates();
        self.blocks.clear();
        self.block_of.fill(0);

        let mut sorted_tested: Vec<usize> = self
            .tested_commits
            .iter()
            .copied()
            .filter(|&j| j >= 1)
            .collect();
        sorted_tested.sort_unstable();

        if self.dag.is_linear() {
            let mut prev = 0usize;
            for &t in &sorted_tested {
                let b_idx = self.blocks.len();
                let members: Vec<usize> = ((prev + 1)..=t).collect();
                for &c in &members {
                    self.block_of[c] = b_idx;
                }
                self.blocks.push(ObsBlock {
                    members,
                    member_bits: Vec::new(),
                    mask: Vec::new(),
                    direct_fails: self.fails[t],
                    direct_passes: self.passes[t],
                    desc_fails: 0,
                    desc_passes: 0,
                });
                prev = t;
            }
            if prev < m {
                let b_idx = self.blocks.len();
                let members: Vec<usize> = ((prev + 1)..=m).collect();
                for &c in &members {
                    self.block_of[c] = b_idx;
                }
                self.blocks.push(ObsBlock {
                    members,
                    member_bits: Vec::new(),
                    mask: Vec::new(),
                    direct_fails: 0,
                    direct_passes: 0,
                    desc_fails: 0,
                    desc_passes: 0,
                });
            }
            let mut acc_f = 0u64;
            let mut acc_s = 0u64;
            for blk in self.blocks.iter_mut().rev() {
                acc_f += blk.direct_fails;
                acc_s += blk.direct_passes;
                blk.desc_fails = acc_f;
                blk.desc_passes = acc_s;
            }
            return sorted_tested;
        }

        let words = sorted_tested.len().div_ceil(64);
        let mut by_mask: BTreeMap<Vec<u64>, Vec<usize>> = BTreeMap::new();
        for c in 1..n {
            let mut mask = vec![0u64; words];
            for (k, &j) in sorted_tested.iter().enumerate() {
                if self.dag.is_ancestor(c, j) {
                    mask[k / 64] |= 1u64 << (k % 64);
                }
            }
            by_mask.entry(mask).or_default().push(c);
        }
        let mut raw_blocks: Vec<(Vec<u64>, Vec<usize>)> = by_mask.into_iter().collect();
        raw_blocks.sort_by_key(|(_, mems)| mems[0]);

        let wpn = self.dag.words_per_node();
        for (b_idx, (mask, members)) in raw_blocks.into_iter().enumerate() {
            let mut df = 0u64;
            let mut ds = 0u64;
            for (k, &j) in sorted_tested.iter().enumerate() {
                if (mask[k / 64] & (1u64 << (k % 64))) != 0 {
                    df += self.fails[j];
                    ds += self.passes[j];
                }
            }
            let mut member_bits = vec![0u64; wpn];
            for &c in &members {
                self.block_of[c] = b_idx;
                member_bits[c / 64] |= 1u64 << (c % 64);
            }
            self.blocks.push(ObsBlock {
                members,
                member_bits,
                mask,
                direct_fails: 0,
                direct_passes: 0,
                desc_fails: df,
                desc_passes: ds,
            });
        }
        sorted_tested
    }

    fn recompute(&mut self, trigger_idx: usize) -> Result<(), PosteriorError> {
        let sorted_tested = self.rebuild_blocks();
        let k = self.blocks.len();

        // Enforce complexity caps (explicit model -> Err; auto -> drop & record).
        match self.config.model {
            FaultModel::TwoFault if k > self.config.max_two_fault_blocks => {
                return Err(PosteriorError::ModelComplexityExceeded {
                    blocks: k,
                    max_blocks: self.config.max_two_fault_blocks,
                });
            }
            FaultModel::FixAndRegress if k > self.config.max_fix_regress_blocks => {
                return Err(PosteriorError::ModelComplexityExceeded {
                    blocks: k,
                    max_blocks: self.config.max_fix_regress_blocks,
                });
            }
            FaultModel::Auto => {
                if self.fix_regress_applicable && k > self.config.max_fix_regress_blocks {
                    self.fix_regress_applicable = false;
                    if !self.dropped_models.contains(&FaultModel::FixAndRegress) {
                        self.dropped_models.push(FaultModel::FixAndRegress);
                    }
                }
                if self.two_fault_applicable && k > self.config.max_two_fault_blocks {
                    self.two_fault_applicable = false;
                    if !self.dropped_models.contains(&FaultModel::TwoFault) {
                        self.dropped_models.push(FaultModel::TwoFault);
                    }
                }
            }
            _ => {}
        }

        let prior = self.config.prior;
        let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);
        let base_lb1 = ln_beta(a1, b1);
        let base_lb0 = prior.background_noise.map(|(a0, b0)| ln_beta(a0, b0));

        let n = self.dag.len();
        let wpn = self.dag.words_per_node();
        let mut recomp_ops = if self.dag.is_linear() {
            n
        } else {
            n.saturating_mul(sorted_tested.len().max(1))
        };

        // 1. Evaluate Single (always evaluated as baseline for Bayes factors & fallback exploration).
        self.recompute_single(a1, b1, base_lb1, base_lb0);
        recomp_ops = recomp_ops.saturating_add(k);

        // 2. Evaluate TwoFault if applicable & requested.
        let eval_tf = self.two_fault_applicable
            && matches!(self.config.model, FaultModel::TwoFault | FaultModel::Auto);
        if eval_tf {
            self.recompute_two_fault(&sorted_tested, a1, b1, base_lb1, base_lb0);
            let pair_loops = k.saturating_mul(k.saturating_sub(1)) / 2;
            if self.dag.is_linear() {
                recomp_ops = recomp_ops.saturating_add(pair_loops);
            } else {
                recomp_ops = recomp_ops.saturating_add(
                    n.saturating_sub(1)
                        .saturating_mul(k.saturating_sub(1))
                        .saturating_mul(wpn),
                );
                recomp_ops = recomp_ops
                    .saturating_add(pair_loops.saturating_mul(sorted_tested.len().max(1)));
            }
        } else {
            self.two_fault_entries.clear();
            self.log_ev[1] = f64::NEG_INFINITY;
        }

        // 3. Evaluate FixAndRegress if applicable & requested.
        let eval_fr = self.fix_regress_applicable
            && matches!(
                self.config.model,
                FaultModel::FixAndRegress | FaultModel::Auto
            );
        if eval_fr {
            self.recompute_fix_regress(a1, b1, base_lb1, base_lb0);
            let triple_loops = k
                .saturating_mul(k.saturating_sub(1))
                .saturating_mul(k.saturating_sub(2))
                / 6;
            recomp_ops = recomp_ops.saturating_add(triple_loops);
        } else {
            self.fix_regress_entries.clear();
            self.log_ev[2] = f64::NEG_INFINITY;
        }

        self.last_recompute_ops = recomp_ops
            .saturating_add(k)
            .saturating_add(self.single_entries.len())
            .saturating_add(self.two_fault_entries.len())
            .saturating_add(self.fix_regress_entries.len())
            .max(1);

        // Zero-noise contradiction check across all active models (including when Single +
        // all active multi-fault models have -inf evidence, e.g., 3 independent branch faults
        // or a failure at commit 0 under p_0 = 0).
        let any_consistent = match self.config.model {
            FaultModel::Single => self.log_ev[0].is_finite(),
            FaultModel::TwoFault => self.log_ev[1].is_finite() || self.log_ev[0].is_finite(),
            FaultModel::FixAndRegress => self.log_ev[2].is_finite() || self.log_ev[0].is_finite(),
            FaultModel::Auto => {
                self.log_ev[0].is_finite()
                    || (self.two_fault_applicable && self.log_ev[1].is_finite())
                    || (self.fix_regress_applicable && self.log_ev[2].is_finite())
            }
        };
        if !any_consistent {
            return Err(PosteriorError::ZeroNoiseContradiction {
                commit_idx: trigger_idx,
            });
        }

        // 4. Compute exact renormalized model posteriors.
        self.recompute_model_posteriors();

        // 5. Refresh MAP hypotheses, equivalence-class masses, BMA primary culprit, and verdict.
        self.refresh_map_and_stopping();
        Ok(())
    }

    fn recompute_single(&mut self, a1: f64, b1: f64, base_lb1: f64, base_lb0: Option<f64>) {
        let prior = self.config.prior;
        let m = self.dag.num_candidates() as f64;
        let mut raw: Vec<(SingleBlockEntry, f64)> = Vec::with_capacity(self.blocks.len());
        let mut max_lw = f64::NEG_INFINITY;

        for (u, blk) in self.blocks.iter().enumerate() {
            let f1 = blk.desc_fails;
            let s1 = blk.desc_passes;
            let f0 = self.total_fails - f1;
            let s0 = self.total_passes - s1;
            let Some(ll0) = noise_ll(prior, base_lb0, f0, s0) else {
                continue;
            };
            let ll = ll0 + seq_ll(a1, b1, base_lb1, f1, s1);
            let mult = blk.members.len() as u64;
            let lw = ll + (mult as f64).ln();
            if lw > max_lw {
                max_lw = lw;
            }
            raw.push((
                SingleBlockEntry {
                    u,
                    mult,
                    prob: 0.0,
                    p1: pred_p(a1, b1, f1, s1),
                    p0: pred_p0(prior, f0, s0),
                    f0,
                    s0,
                    f1,
                    s1,
                },
                lw,
            ));
        }

        self.single_entries.clear();
        if !max_lw.is_finite() {
            self.log_ev[0] = f64::NEG_INFINITY;
            return;
        }
        let mut sum_w = 0.0_f64;
        for (_, lw) in &raw {
            sum_w += (*lw - max_lw).exp();
        }
        self.log_ev[0] = max_lw + sum_w.ln() - m.ln();
        for (mut entry, lw) in raw {
            entry.prob = (lw - max_lw).exp() / sum_w;
            self.single_entries.push(entry);
        }
    }

    fn recompute_two_fault(
        &mut self,
        sorted_tested: &[usize],
        a1: f64,
        b1: f64,
        base_lb1: f64,
        base_lb0: Option<f64>,
    ) {
        let prior = self.config.prior;
        let m = self.dag.num_candidates() as f64;
        let total_pairs = m * (m - 1.0) * 0.5;
        let k = self.blocks.len();
        let has_noise = prior.background_noise.is_some();

        let mut raw: Vec<(TwoFaultBlockEntry, f64)> = Vec::new();
        let mut max_lw = f64::NEG_INFINITY;

        if self.dag.is_linear() {
            // Prefix counts strictly before block u (including commit 0).
            let mut bf = vec![0u64; k + 1];
            let mut bs = vec![0u64; k + 1];
            bf[0] = self.fails[0];
            bs[0] = self.passes[0];
            for u in 0..k {
                bf[u + 1] = bf[u] + self.blocks[u].direct_fails;
                bs[u + 1] = bs[u] + self.blocks[u].direct_passes;
            }
            for u in 0..k {
                let f0 = bf[u];
                let s0 = bs[u];
                let Some(ll0) = noise_ll(prior, base_lb0, f0, s0) else {
                    continue;
                };
                let wu = self.blocks[u].members.len() as u64;
                for v in (u + 1)..k {
                    let f1 = bf[v] - bf[u];
                    let s1 = bs[v] - bs[u];
                    let f2 = self.total_fails - bf[v];
                    let s2 = self.total_passes - bs[v];
                    let n0 = f0 + s0;
                    let n1 = f1 + s1;
                    let n2 = f2 + s2;
                    let identifiable =
                        n1 >= 1 && n2 >= 1 && (if has_noise { n0 >= 1 } else { f1 >= 1 });
                    if !identifiable {
                        continue;
                    }
                    let ll =
                        ll0 + seq_ll(a1, b1, base_lb1, f1, s1) + seq_ll(a1, b1, base_lb1, f2, s2);
                    let wv = self.blocks[v].members.len() as u64;
                    let mult = block_pair_multiplicity(u, v, wu, wv);
                    let lw = ll + (mult as f64).ln();
                    if lw > max_lw {
                        max_lw = lw;
                    }
                    raw.push((
                        TwoFaultBlockEntry {
                            u,
                            v,
                            kind: TwoFaultPairKind::Ordered,
                            mult,
                            ord_uv_mult: mult,
                            ord_vu_mult: 0,
                            prob: 0.0,
                            rates: [
                                pred_p0(prior, f0, s0),
                                pred_p(a1, b1, f1, s1),
                                pred_p(a1, b1, f2, s2),
                                0.0,
                            ],
                            counts: [(f0, s0), (f1, s1), (f2, s2), (0, 0)],
                        },
                        lw,
                    ));
                }
            }
        } else {
            // General merge DAG: count exact (u ≺ v, v ≺ u, incomparable) multiplicities per block pair
            // via packed bitset intersection (`O(N * K * N/64)` instead of `O(N^2)`).
            let n = self.dag.len();
            let mut mult_ord_uv = vec![0u64; k * k];
            for b in 1..n {
                let bv = self.block_of[b];
                let anc_b = self.dag.ancestors_words(b);
                for (u, blk_u) in self.blocks.iter().enumerate() {
                    if u == bv {
                        // Same observation block => identical tested-descendant masks => unidentifiable.
                        continue;
                    }
                    let mb = &blk_u.member_bits;
                    let mut cnt = 0u64;
                    for (&a, &m) in anc_b.iter().zip(mb.iter()) {
                        cnt += (a & m).count_ones() as u64;
                    }
                    mult_ord_uv[u * k + bv] += cnt;
                }
            }

            for u in 0..k {
                let wu = self.blocks[u].members.len() as u64;
                for v in (u + 1)..k {
                    let wv = self.blocks[v].members.len() as u64;
                    let m_uv = mult_ord_uv[u * k + v];
                    let m_vu = mult_ord_uv[v * k + u];
                    let m_inc = (wu * wv).saturating_sub(m_uv + m_vu);
                    if m_uv == 0 && m_vu == 0 && m_inc == 0 {
                        continue;
                    }
                    // Compute exact 4-way counts (R_00, R_10, R_01, R_11) between masks of u and v.
                    let (mut f10, mut s10, mut f01, mut s01, mut f11, mut s11) =
                        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
                    let mu = &self.blocks[u].mask;
                    let mv = &self.blocks[v].mask;
                    for (bit_idx, &j) in sorted_tested.iter().enumerate() {
                        let w = bit_idx / 64;
                        let bit = 1u64 << (bit_idx % 64);
                        let in_u = (mu[w] & bit) != 0;
                        let in_v = (mv[w] & bit) != 0;
                        match (in_u, in_v) {
                            (true, true) => {
                                f11 += self.fails[j];
                                s11 += self.passes[j];
                            }
                            (true, false) => {
                                f10 += self.fails[j];
                                s10 += self.passes[j];
                            }
                            (false, true) => {
                                f01 += self.fails[j];
                                s01 += self.passes[j];
                            }
                            (false, false) => {}
                        }
                    }
                    let f00 = self.total_fails - f11 - f10 - f01;
                    let s00 = self.total_passes - s11 - s10 - s01;
                    let Some(ll0) = noise_ll(prior, base_lb0, f00, s00) else {
                        continue;
                    };
                    let n00 = f00 + s00;

                    if m_uv > 0 {
                        // u ≺ v implies mask(v) ⊆ mask(u), so f01 == s01 == 0.
                        let (f1, s1, f2, s2) = (f10, s10, f11, s11);
                        let n1 = f1 + s1;
                        let n2 = f2 + s2;
                        if n1 >= 1 && n2 >= 1 && (if has_noise { n00 >= 1 } else { f1 >= 1 }) {
                            let ll = ll0
                                + seq_ll(a1, b1, base_lb1, f1, s1)
                                + seq_ll(a1, b1, base_lb1, f2, s2);
                            let lw = ll + (m_uv as f64).ln();
                            if lw > max_lw {
                                max_lw = lw;
                            }
                            raw.push((
                                TwoFaultBlockEntry {
                                    u,
                                    v,
                                    kind: TwoFaultPairKind::Ordered,
                                    mult: m_uv,
                                    ord_uv_mult: m_uv,
                                    ord_vu_mult: 0,
                                    prob: 0.0,
                                    rates: [
                                        pred_p0(prior, f00, s00),
                                        pred_p(a1, b1, f1, s1),
                                        pred_p(a1, b1, f2, s2),
                                        0.0,
                                    ],
                                    counts: [(f00, s00), (f1, s1), (f2, s2), (0, 0)],
                                },
                                lw,
                            ));
                        }
                    }
                    if m_vu > 0 {
                        // v ≺ u implies mask(u) ⊆ mask(v), so f10 == s10 == 0.
                        let (f1, s1, f2, s2) = (f01, s01, f11, s11);
                        let n1 = f1 + s1;
                        let n2 = f2 + s2;
                        if n1 >= 1 && n2 >= 1 && (if has_noise { n00 >= 1 } else { f1 >= 1 }) {
                            let ll = ll0
                                + seq_ll(a1, b1, base_lb1, f1, s1)
                                + seq_ll(a1, b1, base_lb1, f2, s2);
                            let lw = ll + (m_vu as f64).ln();
                            if lw > max_lw {
                                max_lw = lw;
                            }
                            raw.push((
                                TwoFaultBlockEntry {
                                    u: v,
                                    v: u,
                                    kind: TwoFaultPairKind::Ordered,
                                    mult: m_vu,
                                    ord_uv_mult: m_vu,
                                    ord_vu_mult: 0,
                                    prob: 0.0,
                                    rates: [
                                        pred_p0(prior, f00, s00),
                                        pred_p(a1, b1, f1, s1),
                                        pred_p(a1, b1, f2, s2),
                                        0.0,
                                    ],
                                    counts: [(f00, s00), (f1, s1), (f2, s2), (0, 0)],
                                },
                                lw,
                            ));
                        }
                    }
                    if m_inc > 0 {
                        let n10 = f10 + s10;
                        let n01 = f01 + s01;
                        let identifiable =
                            n10 >= 1 && n01 >= 1 && (has_noise || (f10 >= 1 && f01 >= 1));
                        if identifiable {
                            let ll = ll0
                                + seq_ll(a1, b1, base_lb1, f10, s10)
                                + seq_ll(a1, b1, base_lb1, f01, s01)
                                + seq_ll(a1, b1, base_lb1, f11, s11);
                            let lw = ll + (m_inc as f64).ln();
                            if lw > max_lw {
                                max_lw = lw;
                            }
                            raw.push((
                                TwoFaultBlockEntry {
                                    u,
                                    v,
                                    kind: TwoFaultPairKind::Incomparable,
                                    mult: m_inc,
                                    ord_uv_mult: m_uv,
                                    ord_vu_mult: m_vu,
                                    prob: 0.0,
                                    rates: [
                                        pred_p0(prior, f00, s00),
                                        pred_p(a1, b1, f10, s10),
                                        pred_p(a1, b1, f01, s01),
                                        pred_p(a1, b1, f11, s11),
                                    ],
                                    counts: [(f00, s00), (f10, s10), (f01, s01), (f11, s11)],
                                },
                                lw,
                            ));
                        }
                    }
                }
            }
        }

        self.two_fault_entries.clear();
        if !max_lw.is_finite() {
            self.log_ev[1] = f64::NEG_INFINITY;
            return;
        }
        let mut sum_w = 0.0_f64;
        for (_, lw) in &raw {
            sum_w += (*lw - max_lw).exp();
        }
        self.log_ev[1] = max_lw + sum_w.ln() - total_pairs.ln();
        for (mut entry, lw) in raw {
            entry.prob = (lw - max_lw).exp() / sum_w;
            self.two_fault_entries.push(entry);
        }
    }

    fn recompute_fix_regress(&mut self, a1: f64, b1: f64, base_lb1: f64, base_lb0: Option<f64>) {
        let prior = self.config.prior;
        let m = self.dag.num_candidates() as f64;
        let total_triples = m * (m - 1.0) * (m - 2.0) / 6.0;
        let k = self.blocks.len();

        let mut bf = vec![0u64; k + 1];
        let mut bs = vec![0u64; k + 1];
        bf[0] = self.fails[0];
        bs[0] = self.passes[0];
        for u in 0..k {
            bf[u + 1] = bf[u] + self.blocks[u].direct_fails;
            bs[u + 1] = bs[u] + self.blocks[u].direct_passes;
        }

        let mut raw: Vec<(FixRegressBlockEntry, f64)> = Vec::new();
        let mut max_lw = f64::NEG_INFINITY;

        for u in 0..k {
            if prior.background_noise.is_none() && bf[u] > 0 {
                continue;
            }
            let wu = self.blocks[u].members.len() as u64;
            for v in (u + 1)..k {
                let f1 = bf[v] - bf[u];
                let s1 = bs[v] - bs[u];
                if f1 < 1 {
                    continue;
                }
                let wv = self.blocks[v].members.len() as u64;
                let ll_f1 = seq_ll(a1, b1, base_lb1, f1, s1);
                let p1 = pred_p(a1, b1, f1, s1);
                for x in (v + 1)..k {
                    let f_gap = bf[x] - bf[v];
                    let s_gap = bs[x] - bs[v];
                    if s_gap < 1 {
                        continue;
                    }
                    let f_clean = bf[u] + f_gap;
                    let s_clean = bs[u] + s_gap;
                    let Some(ll0) = noise_ll(prior, base_lb0, f_clean, s_clean) else {
                        continue;
                    };
                    let f2 = self.total_fails - bf[x];
                    let s2 = self.total_passes - bs[x];
                    if f2 < 1 {
                        continue;
                    }
                    let wx = self.blocks[x].members.len() as u64;
                    let mult = block_triple_multiplicity(u, v, x, wu, wv, wx);
                    let ll = ll0 + ll_f1 + seq_ll(a1, b1, base_lb1, f2, s2);
                    let lw = ll + (mult as f64).ln();
                    if lw > max_lw {
                        max_lw = lw;
                    }
                    raw.push((
                        FixRegressBlockEntry {
                            u,
                            v,
                            x,
                            mult,
                            prob: 0.0,
                            p0: pred_p0(prior, f_clean, s_clean),
                            p1,
                            p2: pred_p(a1, b1, f2, s2),
                            f_clean,
                            s_clean,
                            f1,
                            s1,
                            f2,
                            s2,
                        },
                        lw,
                    ));
                }
            }
        }

        self.fix_regress_entries.clear();
        if !max_lw.is_finite() {
            self.log_ev[2] = f64::NEG_INFINITY;
            return;
        }
        let mut sum_w = 0.0_f64;
        for (_, lw) in &raw {
            sum_w += (*lw - max_lw).exp();
        }
        self.log_ev[2] = max_lw + sum_w.ln() - total_triples.ln();
        for (mut entry, lw) in raw {
            entry.prob = (lw - max_lw).exp() / sum_w;
            self.fix_regress_entries.push(entry);
        }
    }

    fn recompute_model_posteriors(&mut self) {
        match self.config.model {
            FaultModel::Single => {
                self.model_post = [1.0, 0.0, 0.0];
            }
            FaultModel::TwoFault => {
                if self.log_ev[1].is_finite() {
                    self.model_post = [0.0, 1.0, 0.0];
                } else {
                    self.model_post = [1.0, 0.0, 0.0];
                }
            }
            FaultModel::FixAndRegress => {
                if self.log_ev[2].is_finite() {
                    self.model_post = [0.0, 0.0, 1.0];
                } else {
                    self.model_post = [1.0, 0.0, 0.0];
                }
            }
            FaultModel::Auto => {
                let flags = [
                    self.single_applicable,
                    self.two_fault_applicable,
                    self.fix_regress_applicable,
                ];
                let mut prior_sum = 0.0_f64;
                for (i, &active) in flags.iter().enumerate() {
                    if active {
                        prior_sum += self.config.model_priors[i];
                    }
                }
                let mut log_j = [f64::NEG_INFINITY; 3];
                let mut max_lj = f64::NEG_INFINITY;
                for (i, &active) in flags.iter().enumerate() {
                    if active && self.log_ev[i].is_finite() {
                        let p_m = if prior_sum > 0.0 {
                            self.config.model_priors[i] / prior_sum
                        } else {
                            1.0
                        };
                        if p_m > 0.0 {
                            let lj = p_m.ln() + self.log_ev[i];
                            log_j[i] = lj;
                            if lj > max_lj {
                                max_lj = lj;
                            }
                        }
                    }
                }
                let mut z = 0.0_f64;
                let mut w = [0.0_f64; 3];
                for (slot, &lj) in w.iter_mut().zip(log_j.iter()) {
                    if lj.is_finite() {
                        *slot = (lj - max_lj).exp();
                        z += *slot;
                    }
                }
                if z > 0.0 {
                    for (mp_slot, &wi) in self.model_post.iter_mut().zip(w.iter()) {
                        *mp_slot = wi / z;
                    }
                } else {
                    self.model_post = [1.0, 0.0, 0.0];
                }
            }
        }
    }

    fn refresh_map_and_stopping(&mut self) {
        let n = self.dag.len();
        let (eq_cid, eq_reps, eq_groups) = self.build_commit_eq_classes();

        // Build per-commit BMA primary-culprit posterior P_BMA(c | D).
        let mut p_bma = vec![0.0_f64; n];
        if self.model_post[0] > 0.0 {
            for e in &self.single_entries {
                let per_c = (self.model_post[0] * e.prob) / (e.mult as f64);
                for &c in &self.blocks[e.u].members {
                    p_bma[c] += per_c;
                }
            }
        }
        if self.model_post[1] > 0.0 {
            for e in &self.two_fault_entries {
                if e.kind == TwoFaultPairKind::Ordered {
                    let per_pair = (self.model_post[1] * e.prob) / (e.mult as f64);
                    if self.dag.is_linear()
                        || e.mult
                            == (self.blocks[e.u].members.len() as u64)
                                * (self.blocks[e.v].members.len() as u64)
                    {
                        let add = per_pair * (self.blocks[e.v].members.len() as f64);
                        for &c1 in &self.blocks[e.u].members {
                            p_bma[c1] += add;
                        }
                    } else {
                        for &a in &self.blocks[e.u].members {
                            let mut cnt = 0u64;
                            for &b in &self.blocks[e.v].members {
                                if self.dag.is_ancestor(a, b) {
                                    cnt += 1;
                                }
                            }
                            p_bma[a] += per_pair * (cnt as f64);
                        }
                    }
                }
            }
        }
        if self.model_post[2] > 0.0 {
            for e in &self.fix_regress_entries {
                let add = (self.model_post[2] * e.prob) / (self.blocks[e.u].members.len() as f64);
                for &c1 in &self.blocks[e.u].members {
                    p_bma[c1] += add;
                }
            }
        }

        // Aggregate BMA primary-culprit mass over per-commit untestable equivalence classes.
        let mut bma_best_rep = 1usize;
        let mut bma_best_prob = -1.0_f64;
        for (id, members) in eq_groups.iter().enumerate() {
            let mass: f64 = members.iter().map(|&c| p_bma[c]).sum();
            if mass > bma_best_prob {
                bma_best_prob = mass;
                bma_best_rep = eq_reps[id];
            }
        }
        self.bma_map_idx = bma_best_rep;
        self.bma_map_class_prob = bma_best_prob.max(0.0);

        // Determine diagnostic verdict and winning model.
        let bf2 = if self.two_fault_applicable {
            self.log_bf_vs_single(FaultModel::TwoFault)
        } else {
            f64::NEG_INFINITY
        };
        let bf3 = if self.fix_regress_applicable {
            self.log_bf_vs_single(FaultModel::FixAndRegress)
        } else {
            f64::NEG_INFINITY
        };
        let max_bf = bf2.max(bf3);

        match self.config.model {
            FaultModel::Single => {
                self.verdict = ModelVerdict::Single;
                self.winning_model = FaultModel::Single;
            }
            FaultModel::TwoFault => {
                if self.two_fault_entries.is_empty() {
                    self.verdict = ModelVerdict::Undetermined;
                    self.winning_model = FaultModel::TwoFault;
                } else {
                    self.verdict = ModelVerdict::TwoFault;
                    self.winning_model = FaultModel::TwoFault;
                }
            }
            FaultModel::FixAndRegress => {
                if self.fix_regress_entries.is_empty() {
                    self.verdict = ModelVerdict::Undetermined;
                    self.winning_model = FaultModel::FixAndRegress;
                } else {
                    self.verdict = ModelVerdict::FixAndRegress;
                    self.winning_model = FaultModel::FixAndRegress;
                }
            }
            FaultModel::Auto => {
                if max_bf >= self.config.bf_threshold {
                    if bf2 >= bf3 {
                        self.verdict = ModelVerdict::TwoFault;
                        self.winning_model = FaultModel::TwoFault;
                    } else {
                        self.verdict = ModelVerdict::FixAndRegress;
                        self.winning_model = FaultModel::FixAndRegress;
                    }
                } else if max_bf <= 0.0 {
                    self.verdict = ModelVerdict::Single;
                    self.winning_model = FaultModel::Single;
                } else {
                    self.verdict = ModelVerdict::Undetermined;
                    self.winning_model = FaultModel::Single;
                }
            }
        }

        // Build winning model's MAP hypothesis & stopping probability/entropy.
        let use_multi_stop = match self.config.model {
            FaultModel::Single => false,
            FaultModel::TwoFault | FaultModel::FixAndRegress => true,
            FaultModel::Auto => max_bf >= self.config.bf_threshold,
        };

        if !use_multi_stop {
            let hyp = self.best_single_hypothesis(&eq_cid, &eq_reps, &eq_groups);
            self.map_hypothesis = hyp;
            if self.config.model == FaultModel::Auto {
                self.primary_posterior = p_bma;
                self.stopping_map_idx = self.bma_map_idx;
                self.stopping_prob = self.bma_map_class_prob;
                self.entropy_bits = dist_entropy(&self.primary_posterior);
            } else {
                self.primary_posterior = self.single_commit_posterior();
                self.stopping_map_idx = self.map_hypothesis.change_points[0];
                self.stopping_prob = self.map_hypothesis.posterior_probability;
                self.entropy_bits = dist_entropy(&self.primary_posterior);
            }
        } else {
            match self.winning_model {
                FaultModel::TwoFault => {
                    if self.two_fault_entries.is_empty() {
                        // Explicit TwoFault before any identifiable pair exists: cannot converge yet.
                        self.map_hypothesis =
                            self.best_single_hypothesis(&eq_cid, &eq_reps, &eq_groups);
                        self.primary_posterior = self.single_commit_posterior();
                        self.stopping_map_idx = self.map_hypothesis.change_points[0];
                        self.stopping_prob = 0.0;
                        self.entropy_bits = dist_entropy(&self.primary_posterior);
                    } else {
                        let hyp = self.best_two_fault_hypothesis(&eq_cid, &eq_reps);
                        self.stopping_map_idx = hyp.change_points[0];
                        self.stopping_prob = hyp.posterior_probability;
                        self.map_hypothesis = hyp;
                        self.primary_posterior = self.two_fault_marginal_posterior();
                        self.entropy_bits = self.two_fault_entropy();
                    }
                }
                FaultModel::FixAndRegress => {
                    if self.fix_regress_entries.is_empty() {
                        self.map_hypothesis =
                            self.best_single_hypothesis(&eq_cid, &eq_reps, &eq_groups);
                        self.primary_posterior = self.single_commit_posterior();
                        self.stopping_map_idx = self.map_hypothesis.change_points[0];
                        self.stopping_prob = 0.0;
                        self.entropy_bits = dist_entropy(&self.primary_posterior);
                    } else {
                        let hyp = self.best_fix_regress_hypothesis(&eq_cid, &eq_reps);
                        self.stopping_map_idx = hyp.change_points[0];
                        self.stopping_prob = hyp.posterior_probability;
                        self.map_hypothesis = hyp;
                        self.primary_posterior = self.fix_regress_marginal_posterior();
                        self.entropy_bits = self.fix_regress_entropy();
                    }
                }
                _ => {
                    let hyp = self.best_single_hypothesis(&eq_cid, &eq_reps, &eq_groups);
                    self.primary_posterior = self.single_commit_posterior();
                    self.stopping_map_idx = hyp.change_points[0];
                    self.stopping_prob = hyp.posterior_probability;
                    self.map_hypothesis = hyp;
                    self.entropy_bits = dist_entropy(&self.primary_posterior);
                }
            }
        }
    }

    fn single_commit_posterior(&self) -> Vec<f64> {
        let mut p = vec![0.0_f64; self.dag.len()];
        for e in &self.single_entries {
            let per_c = e.prob / (e.mult as f64);
            for &c in &self.blocks[e.u].members {
                p[c] = per_c;
            }
        }
        p
    }

    fn two_fault_marginal_posterior(&self) -> Vec<f64> {
        let mut p = vec![0.0_f64; self.dag.len()];
        for e in &self.two_fault_entries {
            let per_pair = e.prob / (e.mult as f64);
            if e.kind == TwoFaultPairKind::Ordered {
                if self.dag.is_linear()
                    || e.mult
                        == (self.blocks[e.u].members.len() as u64)
                            * (self.blocks[e.v].members.len() as u64)
                {
                    let add_u = per_pair * (self.blocks[e.v].members.len() as f64);
                    for &c1 in &self.blocks[e.u].members {
                        p[c1] += add_u;
                    }
                } else {
                    for &a in &self.blocks[e.u].members {
                        let mut cnt = 0u64;
                        for &b in &self.blocks[e.v].members {
                            if self.dag.is_ancestor(a, b) {
                                cnt += 1;
                            }
                        }
                        p[a] += per_pair * (cnt as f64);
                    }
                }
            } else {
                // Incomparable pair: split 0.5 / 0.5 across the two branch commits for sparkline display.
                let wu = self.blocks[e.u].members.len() as f64;
                let wv = self.blocks[e.v].members.len() as f64;
                for &a in &self.blocks[e.u].members {
                    p[a] += 0.5 * e.prob / wu;
                }
                for &b in &self.blocks[e.v].members {
                    p[b] += 0.5 * e.prob / wv;
                }
            }
        }
        p
    }

    fn fix_regress_marginal_posterior(&self) -> Vec<f64> {
        let mut p = vec![0.0_f64; self.dag.len()];
        for e in &self.fix_regress_entries {
            let add_u = e.prob / (self.blocks[e.u].members.len() as f64);
            for &c1 in &self.blocks[e.u].members {
                p[c1] += add_u;
            }
        }
        p
    }

    fn two_fault_entropy(&self) -> f64 {
        let mut h = 0.0_f64;
        for e in &self.two_fault_entries {
            if e.prob > 0.0 && e.mult > 0 {
                let pc = e.prob / (e.mult as f64);
                h -= e.prob * pc.log2();
            }
        }
        h.max(0.0)
    }

    fn fix_regress_entropy(&self) -> f64 {
        let mut h = 0.0_f64;
        for e in &self.fix_regress_entries {
            if e.prob > 0.0 && e.mult > 0 {
                let pc = e.prob / (e.mult as f64);
                h -= e.prob * pc.log2();
            }
        }
        h.max(0.0)
    }

    fn best_single_hypothesis(
        &self,
        _eq_cid: &[usize],
        eq_reps: &[usize],
        eq_groups: &[Vec<usize>],
    ) -> MultiFaultHypothesis {
        let dist = self.single_commit_posterior();
        let mut best_rep = 1usize;
        let mut best_mass = -1.0_f64;
        for (id, members) in eq_groups.iter().enumerate() {
            let mass: f64 = members.iter().map(|&c| dist[c]).sum();
            if mass > best_mass {
                best_mass = mass;
                best_rep = eq_reps[id];
            }
        }
        let b = self.block_of[best_rep];
        let entry = self.single_entries.iter().find(|e| e.u == b);
        let (rates, counts) = match entry {
            Some(e) => (vec![e.p0, e.p1], vec![(e.f0, e.s0), (e.f1, e.s1)]),
            None => (vec![0.0, 0.0], vec![(0, 0), (0, 0)]),
        };
        MultiFaultHypothesis {
            model: FaultModel::Single,
            change_points: vec![best_rep],
            change_point_oids: vec![self.dag.oid(best_rep).to_owned()],
            posterior_probability: best_mass.max(0.0),
            regime: RegimeKind::SingleFault,
            regime_rates: rates,
            regime_counts: counts,
            incomparable_pair: false,
        }
    }

    fn best_two_fault_hypothesis(
        &self,
        eq_cid: &[usize],
        eq_reps: &[usize],
    ) -> MultiFaultHypothesis {
        let k = self.blocks.len();
        // Partition each block's members by per-commit equivalence class when untestable commits exist.
        let block_eq: Vec<Vec<(usize, Vec<usize>)>> = if self.untestable_count == 0 {
            Vec::new()
        } else {
            (0..k)
                .map(|b| {
                    let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                    for &c in &self.blocks[b].members {
                        map.entry(eq_cid[c]).or_default().push(c);
                    }
                    map.into_iter().map(|(id, ms)| (eq_reps[id], ms)).collect()
                })
                .collect()
        };

        let mut best_entry: Option<&TwoFaultBlockEntry> = None;
        let mut best_pair = (1usize, 2usize.min(self.dag.num_candidates()));
        let mut best_prob = -1.0_f64;

        for e in &self.two_fault_entries {
            let p_single = e.prob / (e.mult as f64);
            if self.untestable_count == 0 {
                if p_single > best_prob {
                    best_prob = p_single;
                    best_entry = Some(e);
                    best_pair = self.first_valid_pair(e);
                }
            } else {
                for (rep_u, ms_u) in &block_eq[e.u] {
                    for (rep_v, ms_v) in &block_eq[e.v] {
                        let cnt = self.count_valid_pairs_in(e.kind, ms_u, ms_v);
                        if cnt == 0 {
                            continue;
                        }
                        let mass = (cnt as f64) * p_single;
                        if mass > best_prob {
                            best_prob = mass;
                            best_entry = Some(e);
                            let pair = if self.pair_matches(e.kind, *rep_u, *rep_v) {
                                (*rep_u, *rep_v)
                            } else {
                                self.first_valid_pair_in(e.kind, ms_u, ms_v)
                                    .unwrap_or((*rep_u, *rep_v))
                            };
                            best_pair = pair;
                        }
                    }
                }
            }
        }

        let Some(e) = best_entry else {
            return MultiFaultHypothesis {
                model: FaultModel::TwoFault,
                change_points: vec![best_pair.0, best_pair.1],
                change_point_oids: vec![
                    self.dag.oid(best_pair.0).to_owned(),
                    self.dag.oid(best_pair.1).to_owned(),
                ],
                posterior_probability: 0.0,
                regime: RegimeKind::Indeterminate,
                regime_rates: Vec::new(),
                regime_counts: Vec::new(),
                incomparable_pair: false,
            };
        };

        let mut cps = vec![best_pair.0, best_pair.1];
        if e.kind == TwoFaultPairKind::Incomparable && cps[0] > cps[1] {
            cps.swap(0, 1);
        }
        let regime = self.classify_two_fault_regime(e);
        let (rates, counts, incomp) = match e.kind {
            TwoFaultPairKind::Ordered => (
                vec![e.rates[0], e.rates[1], e.rates[2]],
                vec![e.counts[0], e.counts[1], e.counts[2]],
                false,
            ),
            TwoFaultPairKind::Incomparable => (e.rates.to_vec(), e.counts.to_vec(), true),
        };
        MultiFaultHypothesis {
            model: FaultModel::TwoFault,
            change_point_oids: cps.iter().map(|&c| self.dag.oid(c).to_owned()).collect(),
            change_points: cps,
            posterior_probability: best_prob.max(0.0),
            regime,
            regime_rates: rates,
            regime_counts: counts,
            incomparable_pair: incomp,
        }
    }

    fn best_fix_regress_hypothesis(
        &self,
        eq_cid: &[usize],
        eq_reps: &[usize],
    ) -> MultiFaultHypothesis {
        let k = self.blocks.len();
        let mut max_eq_size = vec![1u64; k];
        let mut max_eq_rep = vec![1usize; k];
        for b in 0..k {
            if self.untestable_count == 0 {
                max_eq_size[b] = 1;
                max_eq_rep[b] = self.blocks[b].members[0];
            } else {
                let mut counts: BTreeMap<usize, u64> = BTreeMap::new();
                for &c in &self.blocks[b].members {
                    *counts.entry(eq_cid[c]).or_insert(0) += 1;
                }
                let (mut best_sz, mut best_r) = (0u64, self.blocks[b].members[0]);
                for (id, sz) in counts {
                    if sz > best_sz {
                        best_sz = sz;
                        best_r = eq_reps[id];
                    }
                }
                max_eq_size[b] = best_sz;
                max_eq_rep[b] = best_r;
            }
        }

        let mut best_entry: Option<&FixRegressBlockEntry> = None;
        let mut best_prob = -1.0_f64;
        for e in &self.fix_regress_entries {
            let class_mult = max_eq_size[e.u] * max_eq_size[e.v] * max_eq_size[e.x];
            let mass = (class_mult as f64) * (e.prob / (e.mult as f64));
            if mass > best_prob {
                best_prob = mass;
                best_entry = Some(e);
            }
        }

        let Some(e) = best_entry else {
            return MultiFaultHypothesis {
                model: FaultModel::FixAndRegress,
                change_points: vec![1, 2, 3],
                change_point_oids: vec![
                    self.dag.oid(1).to_owned(),
                    self.dag.oid(2).to_owned(),
                    self.dag.oid(3).to_owned(),
                ],
                posterior_probability: 0.0,
                regime: RegimeKind::Indeterminate,
                regime_rates: Vec::new(),
                regime_counts: Vec::new(),
                incomparable_pair: false,
            };
        };

        let cps = vec![max_eq_rep[e.u], max_eq_rep[e.v], max_eq_rep[e.x]];
        MultiFaultHypothesis {
            model: FaultModel::FixAndRegress,
            change_point_oids: cps.iter().map(|&c| self.dag.oid(c).to_owned()).collect(),
            change_points: cps,
            posterior_probability: best_prob.max(0.0),
            regime: RegimeKind::RegressFixRegress,
            regime_rates: vec![e.p0, e.p1, e.p2],
            regime_counts: vec![(e.f_clean, e.s_clean), (e.f1, e.s1), (e.f2, e.s2)],
            incomparable_pair: false,
        }
    }

    fn classify_two_fault_regime(&self, e: &TwoFaultBlockEntry) -> RegimeKind {
        if e.kind == TwoFaultPairKind::Incomparable {
            return RegimeKind::IndependentBranchFaults;
        }
        let prior = self.config.prior;
        let (a1, b1) = (prior.culprit_alpha, prior.culprit_beta);
        let (f0, s0) = e.counts[0];
        let (f1, s1) = e.counts[1];
        let (f2, s2) = e.counts[2];

        let alpha1 = a1 + f1 as f64;
        let beta1 = b1 + s1 as f64;
        let alpha2 = a1 + f2 as f64;
        let beta2 = b1 + s2 as f64;

        let p2_gt_p1 = beta_prob_gt(alpha2, beta2, alpha1, beta1).unwrap_or(0.0);
        let p1_gt_p2 = beta_prob_gt(alpha1, beta1, alpha2, beta2).unwrap_or(0.0);

        match prior.background_noise {
            None => {
                if p2_gt_p1 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::TwoFaultEscalation
                } else if p1_gt_p2 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::RegressionThenFix
                } else {
                    RegimeKind::Indeterminate
                }
            }
            Some((a0, b0)) => {
                let alpha0 = a0 + f0 as f64;
                let beta0 = b0 + s0 as f64;
                let p1_gt_p0 = beta_prob_gt(alpha1, beta1, alpha0, beta0).unwrap_or(0.0);
                let p0_gt_p1 = beta_prob_gt(alpha0, beta0, alpha1, beta1).unwrap_or(0.0);

                if p2_gt_p1 >= REGIME_PROB_THRESHOLD && p1_gt_p0 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::TwoFaultEscalation
                } else if p1_gt_p2 >= REGIME_PROB_THRESHOLD && p1_gt_p0 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::RegressionThenFix
                } else if p0_gt_p1 >= REGIME_PROB_THRESHOLD && p2_gt_p1 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::FixThenRegression
                } else if p0_gt_p1 >= REGIME_PROB_THRESHOLD && p1_gt_p2 >= REGIME_PROB_THRESHOLD {
                    RegimeKind::MonotoneFix
                } else {
                    RegimeKind::Indeterminate
                }
            }
        }
    }

    fn pair_matches(&self, kind: TwoFaultPairKind, a: usize, b: usize) -> bool {
        match kind {
            TwoFaultPairKind::Ordered => a != b && self.dag.is_ancestor(a, b),
            TwoFaultPairKind::Incomparable => {
                a != b && !self.dag.is_ancestor(a, b) && !self.dag.is_ancestor(b, a)
            }
        }
    }

    fn first_valid_pair(&self, e: &TwoFaultBlockEntry) -> (usize, usize) {
        if self.dag.is_linear() {
            return (self.blocks[e.u].members[0], self.blocks[e.v].members[0]);
        }
        self.first_valid_pair_in(e.kind, &self.blocks[e.u].members, &self.blocks[e.v].members)
            .unwrap_or((self.blocks[e.u].members[0], self.blocks[e.v].members[0]))
    }

    fn first_valid_pair_in(
        &self,
        kind: TwoFaultPairKind,
        ms_u: &[usize],
        ms_v: &[usize],
    ) -> Option<(usize, usize)> {
        for &a in ms_u {
            for &b in ms_v {
                if self.pair_matches(kind, a, b) {
                    return Some((a, b));
                }
            }
        }
        None
    }

    fn count_valid_pairs_in(&self, kind: TwoFaultPairKind, ms_u: &[usize], ms_v: &[usize]) -> u64 {
        if self.dag.is_linear() && kind == TwoFaultPairKind::Ordered {
            return (ms_u.len() as u64) * (ms_v.len() as u64);
        }
        let mut cnt = 0u64;
        for &a in ms_u {
            for &b in ms_v {
                if self.pair_matches(kind, a, b) {
                    cnt += 1;
                }
            }
        }
        cnt
    }

    /// Returns candidate probe commits restricted to per-block endpoints + midpoint + tested commits
    /// (`<= 3K + |T|`) for bounded-work lookahead when scoring all `M` commits would exceed budget.
    pub(crate) fn representative_candidates(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let n = self.dag.len();
        let mut seen = vec![false; n];
        for blk in &self.blocks {
            if blk.members.is_empty() {
                continue;
            }
            let len = blk.members.len();
            let picks = [blk.members[0], blk.members[len / 2], blk.members[len - 1]];
            for c in picks {
                if !self.untestable[c] && !seen[c] {
                    seen[c] = true;
                    out.push(c);
                }
            }
        }
        for &j in &self.tested_commits {
            if j >= 1 && !self.untestable[j] && !seen[j] {
                seen[j] = true;
                out.push(j);
            }
        }
        out.sort_unstable();
        if out.is_empty() {
            for (c, &untest) in self.untestable.iter().enumerate().take(n).skip(1) {
                if !untest {
                    out.push(c);
                }
            }
        }
        out
    }

    /// Returns the total active compressed hypothesis count across active models.
    pub(crate) fn active_hypothesis_count(&self) -> usize {
        self.single_entries.len() + self.two_fault_entries.len() + self.fix_regress_entries.len()
    }

    pub(crate) fn last_recompute_ops(&self) -> usize {
        self.last_recompute_ops.max(1)
    }

    /// Conservative upper bound on operations required by a single next `record_observation` recompute.
    pub(crate) fn estimated_recompute_ops(&self) -> usize {
        let n = self.dag.len();
        let m = self.dag.num_candidates();
        let k = self.blocks.len().max(1);
        let t_next = self.tested_commits.len().saturating_add(1);
        let est = if self.dag.is_linear() {
            let k_next = k.saturating_add(1).min(m);
            let mut ops = n.saturating_add(k_next);
            if self.two_fault_applicable
                && matches!(self.config.model, FaultModel::TwoFault | FaultModel::Auto)
                && k_next <= self.config.max_two_fault_blocks
            {
                ops = ops.saturating_add(k_next.saturating_mul(k_next.saturating_sub(1)) / 2);
            }
            if self.fix_regress_applicable
                && matches!(
                    self.config.model,
                    FaultModel::FixAndRegress | FaultModel::Auto
                )
                && k_next <= self.config.max_fix_regress_blocks
            {
                ops = ops.saturating_add(
                    k_next
                        .saturating_mul(k_next.saturating_sub(1))
                        .saturating_mul(k_next.saturating_sub(2))
                        / 6,
                );
            }
            ops.saturating_add(k_next)
                .saturating_add(self.active_hypothesis_count())
        } else {
            let wpn = self.dag.words_per_node().max(1);
            let k_next = k.saturating_mul(2).min(m);
            let mut ops = n.saturating_mul(t_next).saturating_add(k_next);
            if self.two_fault_applicable
                && matches!(self.config.model, FaultModel::TwoFault | FaultModel::Auto)
                && k_next <= self.config.max_two_fault_blocks
            {
                ops = ops.saturating_add(
                    m.saturating_mul(k_next.saturating_sub(1))
                        .saturating_mul(wpn),
                );
                let pairs = k_next.saturating_mul(k_next.saturating_sub(1)) / 2;
                ops = ops.saturating_add(pairs.saturating_mul(t_next));
            }
            ops.saturating_add(k_next)
                .saturating_add(self.active_hypothesis_count())
        };
        est.max(self.last_recompute_ops).max(1)
    }

    /// Upper bound on exact inner-loop operations required to score one candidate commit `j`
    /// across all active models (including general-DAG bitset scans and mixed block-pair walks).
    pub(crate) fn estimated_ops_per_candidate(&self) -> usize {
        let k = self.blocks.len().max(1);
        let is_lin = self.dag.is_linear();
        let wpn = if is_lin {
            0
        } else {
            self.dag.words_per_node().max(1)
        };
        let mut ops = if is_lin { 1 } else { k.saturating_mul(wpn) };
        if self.model_post[0] > 0.0 {
            ops = ops.saturating_add(self.single_entries.len());
        }
        if self.model_post[1] > 0.0 {
            if is_lin {
                ops = ops.saturating_add(self.two_fault_entries.len());
            } else {
                for e in &self.two_fault_entries {
                    ops = ops.saturating_add(1);
                    let wu = self.blocks[e.u].members.len();
                    let wv = self.blocks[e.v].members.len();
                    if e.mult != (wu as u64).saturating_mul(wv as u64) {
                        match e.kind {
                            TwoFaultPairKind::Ordered => {
                                ops = ops.saturating_add(wv.saturating_add(1).saturating_mul(wpn));
                            }
                            TwoFaultPairKind::Incomparable => {
                                if e.ord_uv_mult > 0 {
                                    ops = ops
                                        .saturating_add(wv.saturating_add(1).saturating_mul(wpn));
                                }
                                if e.ord_vu_mult > 0 {
                                    ops = ops
                                        .saturating_add(wu.saturating_add(1).saturating_mul(wpn));
                                }
                            }
                        }
                    }
                }
            }
        }
        if self.model_post[2] > 0.0 {
            ops = ops.saturating_add(self.fix_regress_entries.len());
        }
        ops.max(1)
    }

    /// Computes exact 1-step probe selection (`(commit_idx, score_bits, predictive_p_fail)`)
    /// respecting a hard `work_budget` cap on inner-loop operations.
    pub fn select_best_probe(&self) -> Option<(usize, f64, f64)> {
        self.select_best_probe_budgeted_with_ops(BASE_EIG_WORK_BUDGET)
            .map(|(j, s, p, _)| (j, s, p))
    }

    pub(crate) fn select_best_probe_budgeted_with_ops(
        &self,
        work_budget: usize,
    ) -> Option<(usize, f64, f64, usize)> {
        let budget = work_budget.max(1);
        let n = self.dag.len();
        let m = self.dag.num_candidates();

        // Stateless coarse screening and gap confirmation for FixAndRegress on linear chains:
        //   (a) before any fail->pass->fail pattern is seen, check interior anchors left of
        //       first_fail and between first_fail..last_fail (up to 2 probes each),
        //   (b) once a candidate clean gap (fails == 0, passes >= 1) exists between first_fail
        //       and last_fail, confirm the strongest candidate gap commit up to 8 total gap
        //       passes so FixAndRegress either decisively clears the Occam penalty or gets
        //       falsified by an observed failure inside the gap.
        let fr_active = self.fix_regress_applicable
            && matches!(
                self.config.model,
                FaultModel::Auto | FaultModel::FixAndRegress
            )
            && self.dag.is_linear()
            && self.log_bf_vs_single(FaultModel::FixAndRegress) < self.config.bf_threshold
            && m.saturating_mul(2) < budget;

        if fr_active {
            let first_fail = (1..=m).find(|&c| self.fails[c] > 0);
            let last_fail = (1..=m).rev().find(|&c| self.fails[c] > 0);
            let tot_cand_obs: u64 = (1..=m).map(|c| self.fails[c] + self.passes[c]).sum();
            let scan_ops = m;
            let rem_budget = budget.saturating_sub(scan_ops).max(1);
            let min_obs_before_screen = if self.config.model == FaultModel::FixAndRegress {
                2
            } else {
                4
            };
            if let (Some(ff), Some(lf)) = (first_fail, last_fail) {
                if !self.fix_regress_entries.is_empty() && lf >= ff + 2 {
                    let mut total_gap_passes = 0u64;
                    let mut best_gap: Option<(usize, u64)> = None;
                    for g in (ff + 1)..lf {
                        if !self.untestable[g] && self.fails[g] == 0 && self.passes[g] > 0 {
                            total_gap_passes += self.passes[g];
                            if best_gap.is_none_or(|(_, bp)| self.passes[g] > bp) {
                                best_gap = Some((g, self.passes[g]));
                            }
                        }
                    }
                    if total_gap_passes < 8 {
                        if let Some((g, _)) = best_gap {
                            let (p_fail, p_ops) =
                                self.predictive_fail_prob_at_budgeted(g, rem_budget);
                            return Some((g, 0.25, p_fail, scan_ops.saturating_add(p_ops)));
                        }
                    }
                } else if self.fix_regress_entries.is_empty()
                    && self.max_multi_log_bf() < self.config.bf_threshold
                    && tot_cand_obs >= min_obs_before_screen
                {
                    let mut anchors = Vec::with_capacity(7);
                    if ff >= 4 {
                        let span_hi = ff - 2;
                        for k in [1usize, 2, 3, 4] {
                            let a = ((k * (span_hi + 1)) / 5).clamp(1, span_hi);
                            if !self.untestable[a] && !anchors.contains(&a) {
                                anchors.push(a);
                            }
                        }
                    }
                    if lf >= ff + 3 {
                        let gap_lo = ff + 1;
                        let gap_hi = lf - 1;
                        let gap_len = gap_hi - gap_lo + 1;
                        for k in [1usize, 2, 3] {
                            let a = (gap_lo + (k * gap_len) / 4).clamp(gap_lo, gap_hi);
                            if !self.untestable[a] && !anchors.contains(&a) {
                                anchors.push(a);
                            }
                        }
                    }
                    let mut best_a: Option<(usize, u64)> = None;
                    for a in anchors {
                        let n_a = self.fails[a] + self.passes[a];
                        if n_a < 2 && best_a.is_none_or(|(_, bn)| n_a < bn) {
                            best_a = Some((a, n_a));
                        }
                    }
                    if let Some((a, _)) = best_a {
                        let (p_fail, p_ops) = self.predictive_fail_prob_at_budgeted(a, rem_budget);
                        return Some((a, 0.25, p_fail, scan_ops.saturating_add(p_ops)));
                    }
                }
            }
        }

        let all_testable: Vec<usize> = (1..n).filter(|&c| !self.untestable[c]).collect();
        if all_testable.is_empty() {
            return None;
        }

        let per_cand_est = self.estimated_ops_per_candidate();
        let cands = if all_testable.len().saturating_mul(per_cand_est) <= budget {
            all_testable
        } else {
            self.representative_candidates()
        };
        let (scored, ops) = self.score_candidates_budgeted(cands, budget);
        let mut best: Option<(usize, f64, f64)> = None;
        for (j, score, pf) in scored {
            let better = match best {
                None => true,
                Some((_, best_score, _)) => score > best_score + 1e-15,
            };
            if better {
                best = Some((j, score, pf));
            }
        }
        best.map(|(j, score, pf)| (j, score, pf, ops))
    }

    fn subsample_candidates_vec(&self, cands: &[usize], max_cands: usize) -> Vec<usize> {
        if cands.len() <= max_cands {
            return cands.to_vec();
        }
        let target = max_cands.max(1);
        let mut picked = Vec::with_capacity(target);
        if !self.untestable[self.bma_map_idx] && cands.binary_search(&self.bma_map_idx).is_ok() {
            picked.push(self.bma_map_idx);
        }
        let step = (cands.len() / target).max(1);
        for &c in cands.iter().step_by(step) {
            if picked.len() >= target {
                break;
            }
            if !picked.contains(&c) {
                picked.push(c);
            }
        }
        for &c in cands {
            if picked.len() >= target {
                break;
            }
            if !picked.contains(&c) {
                picked.push(c);
            }
        }
        picked.truncate(target);
        picked.sort_unstable();
        picked
    }

    fn compute_u_anc_j(&self, j: usize, u_anc_j: &mut [u64], ops: &mut usize) -> (u64, u64) {
        let b_j = self.block_of[j];
        if self.dag.is_linear() {
            *ops = ops.saturating_add(1);
            let lo_b = self.blocks[b_j].members[0];
            let hi_b = *self.blocks[b_j].members.last().unwrap();
            ((j - lo_b + 1) as u64, (hi_b - j) as u64)
        } else {
            let anc_j = self.dag.ancestors_words(j);
            let wpn = self.dag.words_per_node();
            for (u, blk) in self.blocks.iter().enumerate() {
                let mut cnt = 0u64;
                for (&a, &m) in anc_j.iter().zip(blk.member_bits.iter()) {
                    cnt += (a & m).count_ones() as u64;
                }
                u_anc_j[u] = cnt;
            }
            *ops = ops.saturating_add(self.blocks.len().saturating_mul(wpn).max(1));
            (0, 0)
        }
    }

    /// Scores `cands` within a hard inner-loop operation cap (`ops <= work_budget`), returning
    /// `(Vec<(commit_idx, eig_bits, p_fail)>, exact_ops)` with zero output clamping.
    pub(crate) fn score_candidates_budgeted(
        &self,
        mut cands: Vec<usize>,
        work_budget: usize,
    ) -> (Vec<(usize, f64, f64)>, usize) {
        let budget = work_budget.max(1);
        if cands.is_empty() {
            return (Vec::new(), 0);
        }
        let k = self.blocks.len();
        let is_lin = self.dag.is_linear();
        let wpn = if is_lin {
            0
        } else {
            self.dag.words_per_node().max(1)
        };
        let setup_per_cand = if is_lin {
            1
        } else {
            k.saturating_mul(wpn).max(1)
        };

        if setup_per_cand.saturating_add(1) > budget {
            // Budget is too small to perform even a single block-ancestry scan; return first candidate.
            return (vec![(cands[0], 0.0, 0.5)], 1);
        }

        let max_cands = (budget / setup_per_cand.saturating_add(1)).max(1);
        if cands.len() > max_cands {
            cands = self.subsample_candidates_vec(&cands, max_cands);
        }

        let per_cand_total = (budget / cands.len().max(1)).max(setup_per_cand.saturating_add(1));
        let per_cand_hyp = per_cand_total.saturating_sub(setup_per_cand);

        let ns = if self.model_post[0] > 0.0 {
            self.single_entries.len()
        } else {
            0
        };
        let ntf = if self.model_post[1] > 0.0 {
            self.two_fault_entries.len()
        } else {
            0
        };
        let nfr = if self.model_post[2] > 0.0 {
            self.fix_regress_entries.len()
        } else {
            0
        };
        let (s_cap, tf_cap, fr_cap) = allocate_model_caps(per_cand_hyp, ns, ntf, nfr);

        let s_idx = top_mass_indices(&self.single_entries, |e| e.prob, s_cap);
        let tf_idx = top_mass_indices(&self.two_fault_entries, |e| e.prob, tf_cap);
        let fr_idx = top_mass_indices(&self.fix_regress_entries, |e| e.prob, fr_cap);

        let eval_s = self.model_post[0] > 0.0 && !s_idx.is_empty();
        let eval_tf = self.model_post[1] > 0.0 && !tf_idx.is_empty();
        let eval_fr = self.model_post[2] > 0.0 && !fr_idx.is_empty();

        // Precompute active within-model baseline entropies over the (possibly truncated) sets.
        let (h1_0, s_scale) = if eval_s {
            subset_entropy_and_scale(&self.single_entries, &s_idx, |e| (e.prob, e.mult))
        } else {
            (0.0, 1.0)
        };
        let (h2_0, tf_scale) = if eval_tf {
            subset_entropy_and_scale(&self.two_fault_entries, &tf_idx, |e| (e.prob, e.mult))
        } else {
            (0.0, 1.0)
        };
        let (h3_0, fr_scale) = if eval_fr {
            subset_entropy_and_scale(&self.fix_regress_entries, &fr_idx, |e| (e.prob, e.mult))
        } else {
            (0.0, 1.0)
        };

        let min_cand_ops = setup_per_cand
            .saturating_add(if eval_s { s_idx.len() } else { 0 })
            .saturating_add(if eval_tf { tf_idx.len() } else { 0 })
            .saturating_add(if eval_fr { fr_idx.len() } else { 0 });

        let mut u_anc_j = vec![0u64; k];
        let mut out = Vec::with_capacity(cands.len());
        let mut ops = 0usize;

        for (ci, &j) in cands.iter().enumerate() {
            if !out.is_empty() && ops.saturating_add(min_cand_ops) > budget {
                break;
            }
            let rem_cands = cands.len() - ci;
            let cand_share = (budget.saturating_sub(ops) / rem_cands.max(1)).max(min_cand_ops);
            let cand_limit = ops.saturating_add(cand_share).min(budget);

            let b_j = self.block_of[j];
            let (in_j, out_j) = self.compute_u_anc_j(j, &mut u_anc_j, &mut ops);

            let (wf1, eig1) = if eval_s {
                ops = ops.saturating_add(s_idx.len());
                self.eval_single_eig_at(j, b_j, in_j, out_j, &u_anc_j, &s_idx, s_scale, h1_0)
            } else {
                (0.0, 0.0)
            };
            let fr_reserve = if eval_fr { fr_idx.len() } else { 0 };
            let (wf2, eig2) = if eval_tf {
                self.eval_two_fault_eig_at(
                    j,
                    b_j,
                    in_j,
                    out_j,
                    &u_anc_j,
                    &tf_idx,
                    tf_scale,
                    h2_0,
                    &mut ops,
                    cand_limit.saturating_sub(fr_reserve),
                )
            } else {
                (0.0, 0.0)
            };
            let (wf3, eig3) = if eval_fr {
                ops = ops.saturating_add(fr_idx.len());
                self.eval_fix_regress_eig_at(b_j, in_j, out_j, &fr_idx, fr_scale, h3_0)
            } else {
                (0.0, 0.0)
            };

            let p_fail =
                self.model_post[0] * wf1 + self.model_post[1] * wf2 + self.model_post[2] * wf3;
            let cond_h = self.model_post[0] * binary_entropy(wf1)
                + self.model_post[1] * binary_entropy(wf2)
                + self.model_post[2] * binary_entropy(wf3);
            let i_model = (binary_entropy(p_fail) - cond_h).max(0.0);
            let score = i_model
                + self.model_post[0] * eig1
                + self.model_post[1] * eig2
                + self.model_post[2] * eig3;

            out.push((j, score, p_fail.clamp(0.0, 1.0)));
        }
        (out, ops)
    }

    /// Evaluates exact `(marginal_p_fail, eig_bits)` of probing commit `j` under the active model mixture.
    #[allow(dead_code)]
    pub(crate) fn score_probe_exact(&self, j: usize) -> (f64, f64) {
        let (scored, _) = self.score_candidates_budgeted(vec![j], usize::MAX);
        scored
            .into_iter()
            .next()
            .map(|(_, eig, pf)| (pf, eig))
            .unwrap_or((0.5, 0.0))
    }

    pub(crate) fn predictive_fail_prob_at(&self, j: usize) -> f64 {
        self.predictive_fail_prob_at_budgeted(j, BASE_EIG_WORK_BUDGET)
            .0
    }

    pub(crate) fn predictive_fail_prob_at_budgeted(
        &self,
        j: usize,
        work_budget: usize,
    ) -> (f64, usize) {
        let budget = work_budget.max(1);
        let k = self.blocks.len();
        let is_lin = self.dag.is_linear();
        let wpn = if is_lin {
            0
        } else {
            self.dag.words_per_node().max(1)
        };
        let setup_ops = if is_lin {
            1
        } else {
            k.saturating_mul(wpn).max(1)
        };
        if setup_ops.saturating_add(1) > budget {
            return (0.5, 1);
        }

        let hyp_budget = budget.saturating_sub(setup_ops);
        let ns = if self.model_post[0] > 0.0 {
            self.single_entries.len()
        } else {
            0
        };
        let ntf = if self.model_post[1] > 0.0 {
            self.two_fault_entries.len()
        } else {
            0
        };
        let nfr = if self.model_post[2] > 0.0 {
            self.fix_regress_entries.len()
        } else {
            0
        };
        let (s_cap, tf_cap, fr_cap) = allocate_model_caps(hyp_budget, ns, ntf, nfr);
        let s_idx = top_mass_indices(&self.single_entries, |e| e.prob, s_cap);
        let tf_idx = top_mass_indices(&self.two_fault_entries, |e| e.prob, tf_cap);
        let fr_idx = top_mass_indices(&self.fix_regress_entries, |e| e.prob, fr_cap);

        let mut u_anc_j = vec![0u64; k];
        let mut ops = 0usize;
        let b_j = self.block_of[j];
        let (in_j, out_j) = self.compute_u_anc_j(j, &mut u_anc_j, &mut ops);

        let wf1 = if self.model_post[0] > 0.0 && !s_idx.is_empty() {
            let total: f64 = s_idx.iter().map(|&i| self.single_entries[i].prob).sum();
            let scale = if total > 0.0 { 1.0 / total } else { 1.0 };
            ops = ops.saturating_add(s_idx.len());
            self.eval_single_eig_at(j, b_j, in_j, out_j, &u_anc_j, &s_idx, scale, 0.0)
                .0
        } else {
            0.0
        };
        let fr_reserve = if self.model_post[2] > 0.0 {
            fr_idx.len()
        } else {
            0
        };
        let wf2 = if self.model_post[1] > 0.0 && !tf_idx.is_empty() {
            let total: f64 = tf_idx.iter().map(|&i| self.two_fault_entries[i].prob).sum();
            let scale = if total > 0.0 { 1.0 / total } else { 1.0 };
            self.eval_two_fault_eig_at(
                j,
                b_j,
                in_j,
                out_j,
                &u_anc_j,
                &tf_idx,
                scale,
                0.0,
                &mut ops,
                budget.saturating_sub(fr_reserve),
            )
            .0
        } else {
            0.0
        };
        let wf3 = if self.model_post[2] > 0.0 && !fr_idx.is_empty() {
            let total: f64 = fr_idx
                .iter()
                .map(|&i| self.fix_regress_entries[i].prob)
                .sum();
            let scale = if total > 0.0 { 1.0 / total } else { 1.0 };
            ops = ops.saturating_add(fr_idx.len());
            self.eval_fix_regress_eig_at(b_j, in_j, out_j, &fr_idx, scale, 0.0)
                .0
        } else {
            0.0
        };

        let p_fail = self.model_post[0] * wf1 + self.model_post[1] * wf2 + self.model_post[2] * wf3;
        (p_fail.clamp(0.0, 1.0), ops.max(1))
    }

    /// Exact bitset split of ordered pairs `{(a in u, b in v) : a ≺ b}` with respect to `j`:
    /// returns `(n0, n1, n2)` counting `(a ⋠ j ∧ b ⋠ j, a ⪯ j ∧ b ⋠ j, b ⪯ j)` while
    /// charging every bitset word operation to `ops` and never exceeding `op_limit`.
    #[allow(clippy::too_many_arguments)]
    fn count_ordered_split(
        &self,
        u: usize,
        v: usize,
        ord_mult: u64,
        j: usize,
        ua: u64,
        va: u64,
        ops: &mut usize,
        op_limit: usize,
    ) -> (u64, u64, u64) {
        if ord_mult == 0 {
            return (0, 0, 0);
        }
        let wu = self.blocks[u].members.len() as u64;
        let wv = self.blocks[v].members.len() as u64;
        if ord_mult == wu * wv {
            let n2 = wu * va;
            let n1 = ua * (wv - va);
            let n0 = (wu - ua) * (wv - va);
            return (n0, n1, n2);
        }
        if ua == 0 {
            return (ord_mult, 0, 0);
        }
        if va == wv {
            return (0, 0, ord_mult);
        }
        if va == 0 && ua == wu {
            return (0, ord_mult, 0);
        }

        let wpn = self.dag.words_per_node();
        let u_bits = &self.blocks[u].member_bits;

        if ua == wu {
            let count_in = va <= (wv - va);
            let scan_members = if count_in { va } else { wv - va } as usize;
            let needed = scan_members.saturating_mul(wpn);
            if ops.saturating_add(needed) > op_limit {
                let n2 = ((ord_mult as u128 * va as u128) / (wv as u128).max(1)) as u64;
                return (0, ord_mult - n2, n2);
            }
            let mut acc = 0u64;
            for &b in &self.blocks[v].members {
                if self.dag.is_ancestor(b, j) == count_in {
                    let anc_b = self.dag.ancestors_words(b);
                    for (&a, &m) in anc_b.iter().zip(u_bits.iter()) {
                        acc += (a & m).count_ones() as u64;
                    }
                    *ops = ops.saturating_add(wpn);
                }
            }
            let n2 = if count_in { acc } else { ord_mult - acc };
            return (0, ord_mult.saturating_sub(n2), n2);
        }

        let needed = self.blocks[v]
            .members
            .len()
            .saturating_add(1)
            .saturating_mul(wpn);
        if ops.saturating_add(needed) > op_limit {
            let n2 = ((ord_mult as u128 * va as u128) / (wv as u128).max(1)) as u64;
            let rem = ord_mult - n2;
            let n1 = ((rem as u128 * ua as u128) / (wu as u128).max(1)) as u64;
            return (rem - n1, n1, n2);
        }
        let anc_j = self.dag.ancestors_words(j);
        let u_in_bits: Vec<u64> = anc_j
            .iter()
            .zip(u_bits.iter())
            .map(|(&a, &m)| a & m)
            .collect();
        *ops = ops.saturating_add(wpn);
        let mut n2 = 0u64;
        let mut n1 = 0u64;
        for &b in &self.blocks[v].members {
            let anc_b = self.dag.ancestors_words(b);
            if va > 0 && self.dag.is_ancestor(b, j) {
                for (&a, &m) in anc_b.iter().zip(u_bits.iter()) {
                    n2 += (a & m).count_ones() as u64;
                }
            } else {
                for (&a, &m) in anc_b.iter().zip(u_in_bits.iter()) {
                    n1 += (a & m).count_ones() as u64;
                }
            }
            *ops = ops.saturating_add(wpn);
        }
        let n0 = ord_mult.saturating_sub(n1 + n2);
        (n0, n1, n2)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_eig_at(
        &self,
        _j: usize,
        b_j: usize,
        in_j: u64,
        out_j: u64,
        u_anc_j: &[u64],
        indices: &[usize],
        scale: f64,
        h0: f64,
    ) -> (f64, f64) {
        let mut wf = 0.0_f64;
        let mut lwf = 0.0_f64;
        let mut wp = 0.0_f64;
        let mut lwp = 0.0_f64;

        for &idx in indices {
            let e = &self.single_entries[idx];
            let pc = (e.prob * scale) / (e.mult as f64);
            let (n1, n0) = if self.dag.is_linear() {
                match e.u.cmp(&b_j) {
                    std::cmp::Ordering::Less => (e.mult, 0),
                    std::cmp::Ordering::Greater => (0, e.mult),
                    std::cmp::Ordering::Equal => (in_j, out_j),
                }
            } else {
                let c_in = u_anc_j[e.u];
                (c_in, e.mult - c_in)
            };
            if n1 > 0 {
                let n1f = n1 as f64;
                let a = pc * e.p1;
                let b = pc * (1.0 - e.p1);
                wf += n1f * a;
                lwf += n1f * x_log2_x(a);
                wp += n1f * b;
                lwp += n1f * x_log2_x(b);
            }
            if n0 > 0 {
                let n0f = n0 as f64;
                let a = pc * e.p0;
                let b = pc * (1.0 - e.p0);
                wf += n0f * a;
                lwf += n0f * x_log2_x(a);
                wp += n0f * b;
                lwp += n0f * x_log2_x(b);
            }
        }
        let hf = branch_entropy(wf, lwf);
        let hp = branch_entropy(wp, lwp);
        (wf, (h0 - (wf * hf + wp * hp)).max(0.0))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_two_fault_eig_at(
        &self,
        j: usize,
        b_j: usize,
        in_j: u64,
        out_j: u64,
        u_anc_j: &[u64],
        indices: &[usize],
        scale: f64,
        h0: f64,
        ops: &mut usize,
        op_limit: usize,
    ) -> (f64, f64) {
        let mut wf = 0.0_f64;
        let mut lwf = 0.0_f64;
        let mut wp = 0.0_f64;
        let mut lwp = 0.0_f64;

        for (pos, &idx) in indices.iter().enumerate() {
            *ops = ops.saturating_add(1);
            let rem_entries = indices.len() - 1 - pos;
            let split_limit = op_limit.saturating_sub(rem_entries);
            let e = &self.two_fault_entries[idx];
            let pc = (e.prob * scale) / (e.mult as f64);
            let wu = self.blocks[e.u].members.len() as u64;
            let wv = self.blocks[e.v].members.len() as u64;

            let counts_q: [(u64, f64); 4] = match e.kind {
                TwoFaultPairKind::Ordered => {
                    let (n0, n1, n2) = if self.dag.is_linear() {
                        if e.v < b_j {
                            (0, 0, e.mult)
                        } else if e.v == b_j {
                            (0, wu * out_j, wu * in_j)
                        } else if e.u < b_j {
                            (0, e.mult, 0)
                        } else if e.u == b_j {
                            (out_j * wv, in_j * wv, 0)
                        } else {
                            (e.mult, 0, 0)
                        }
                    } else {
                        self.count_ordered_split(
                            e.u,
                            e.v,
                            e.mult,
                            j,
                            u_anc_j[e.u],
                            u_anc_j[e.v],
                            ops,
                            split_limit,
                        )
                    };
                    [
                        (n0, e.rates[0]),
                        (n1, e.rates[1]),
                        (n2, e.rates[2]),
                        (0, 0.0),
                    ]
                }
                TwoFaultPairKind::Incomparable => {
                    let ua = u_anc_j[e.u];
                    let va = u_anc_j[e.v];
                    let (n00, n10, n01, n11) = if e.mult == wu * wv {
                        (
                            (wu - ua) * (wv - va),
                            ua * (wv - va),
                            (wu - ua) * va,
                            ua * va,
                        )
                    } else if ua == 0 && va == 0 {
                        (e.mult, 0, 0, 0)
                    } else {
                        let (_, o_uv_n1, o_uv_n2) = self.count_ordered_split(
                            e.u,
                            e.v,
                            e.ord_uv_mult,
                            j,
                            ua,
                            va,
                            ops,
                            split_limit,
                        );
                        let (_, o_vu_n1, o_vu_n2) = self.count_ordered_split(
                            e.v,
                            e.u,
                            e.ord_vu_mult,
                            j,
                            va,
                            ua,
                            ops,
                            split_limit,
                        );
                        let n11 = (ua * va).saturating_sub(o_uv_n2 + o_vu_n2).min(e.mult);
                        let n10 = (ua * (wv - va)).saturating_sub(o_uv_n1).min(e.mult - n11);
                        let n01 = ((wu - ua) * va)
                            .saturating_sub(o_vu_n1)
                            .min(e.mult - n11 - n10);
                        let n00 = e.mult - n11 - n10 - n01;
                        (n00, n10, n01, n11)
                    };
                    [
                        (n00, e.rates[0]),
                        (n10, e.rates[1]),
                        (n01, e.rates[2]),
                        (n11, e.rates[3]),
                    ]
                }
            };

            for (cnt, q) in counts_q {
                if cnt == 0 {
                    continue;
                }
                let cf = cnt as f64;
                let a = pc * q;
                let b = pc * (1.0 - q);
                wf += cf * a;
                lwf += cf * x_log2_x(a);
                wp += cf * b;
                lwp += cf * x_log2_x(b);
            }
        }
        let hf = branch_entropy(wf, lwf);
        let hp = branch_entropy(wp, lwp);
        (wf, (h0 - (wf * hf + wp * hp)).max(0.0))
    }

    fn eval_fix_regress_eig_at(
        &self,
        b_j: usize,
        in_j: u64,
        out_j: u64,
        indices: &[usize],
        scale: f64,
        h0: f64,
    ) -> (f64, f64) {
        let mut wf = 0.0_f64;
        let mut lwf = 0.0_f64;
        let mut wp = 0.0_f64;
        let mut lwp = 0.0_f64;

        for &idx in indices {
            let e = &self.fix_regress_entries[idx];
            let pc = (e.prob * scale) / (e.mult as f64);
            let wu = self.blocks[e.u].members.len() as u64;
            let wv = self.blocks[e.v].members.len() as u64;
            let wx = self.blocks[e.x].members.len() as u64;

            let (n0, n1, n2) = if e.x < b_j {
                (0, 0, e.mult)
            } else if e.x == b_j {
                (wu * wv * out_j, 0, wu * wv * in_j)
            } else if e.v < b_j {
                (e.mult, 0, 0)
            } else if e.v == b_j {
                (wu * in_j * wx, wu * out_j * wx, 0)
            } else if e.u < b_j {
                (0, e.mult, 0)
            } else if e.u == b_j {
                (out_j * wv * wx, in_j * wv * wx, 0)
            } else {
                (e.mult, 0, 0)
            };

            for (cnt, q) in [(n0, e.p0), (n1, e.p1), (n2, e.p2)] {
                if cnt == 0 {
                    continue;
                }
                let cf = cnt as f64;
                let a = pc * q;
                let b = pc * (1.0 - q);
                wf += cf * a;
                lwf += cf * x_log2_x(a);
                wp += cf * b;
                lwp += cf * x_log2_x(b);
            }
        }
        let hf = branch_entropy(wf, lwf);
        let hp = branch_entropy(wp, lwp);
        (wf, (h0 - (wf * hf + wp * hp)).max(0.0))
    }

    /// Recommends up to `parallel_slots` probes using modal fantasized lookahead.
    pub fn recommend_next_batch(&self, parallel_slots: usize) -> Vec<StepRecommendation> {
        if parallel_slots == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(parallel_slots);
        let mut fantasy = self.clone();

        for slot in 0..parallel_slots {
            let Some((idx, eig, p_fail)) = fantasy.select_best_probe() else {
                break;
            };
            let (map_idx, map_prob) = self.map_culprit();
            out.push(StepRecommendation {
                commit_idx: idx,
                commit_oid: self.dag.oid(idx).to_owned(),
                expected_info_gain_bits: eig,
                map_culprit_idx: map_idx,
                map_probability: map_prob,
                entropy_bits: self.entropy_bits,
            });
            if slot + 1 < parallel_slots {
                let modal_fail = p_fail >= 0.5;
                if fantasy.record_observation(idx, modal_fail).is_err() {
                    let _ = fantasy.record_observation(idx, !modal_fail);
                }
            }
        }
        out
    }
}

fn allocate_model_caps(budget: usize, ns: usize, ntf: usize, nfr: usize) -> (usize, usize, usize) {
    let total = ns.saturating_add(ntf).saturating_add(nfr);
    if total <= budget {
        return (ns, ntf, nfr);
    }
    if budget == 0 {
        return (0, 0, 0);
    }
    let counts = [ns, ntf, nfr];
    let mut caps = [0usize; 3];
    let mut rem = budget;
    for i in 0..3 {
        if counts[i] > 0 && rem > 0 {
            caps[i] = 1;
            rem -= 1;
        }
    }
    if rem > 0 {
        let rest_tot: usize = (0..3).map(|i| counts[i] - caps[i]).sum();
        if rest_tot > 0 {
            let base_rem = rem;
            for i in 0..3 {
                let avail = counts[i] - caps[i];
                let add = ((avail as u128 * base_rem as u128) / (rest_tot as u128)) as usize;
                let add = add.min(avail).min(rem);
                caps[i] += add;
                rem -= add;
            }
            for i in 0..3 {
                if rem == 0 {
                    break;
                }
                let avail = counts[i] - caps[i];
                let add = avail.min(rem);
                caps[i] += add;
                rem -= add;
            }
        }
    }
    (caps[0], caps[1], caps[2])
}

fn dist_entropy(dist: &[f64]) -> f64 {
    let mut h = 0.0_f64;
    for &p in dist.iter().skip(1) {
        if p > 0.0 {
            h -= p * p.log2();
        }
    }
    h.max(0.0)
}

fn top_mass_indices<T, F>(items: &[T], prob_fn: F, cap: usize) -> Vec<usize>
where
    F: Fn(&T) -> f64,
{
    if items.len() <= cap {
        return (0..items.len()).collect();
    }
    let mut idx: Vec<usize> = (0..items.len()).collect();
    idx.sort_by(|&a, &b| {
        prob_fn(&items[b])
            .total_cmp(&prob_fn(&items[a]))
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(cap);
    idx
}

fn subset_entropy_and_scale<T, F>(items: &[T], indices: &[usize], info_fn: F) -> (f64, f64)
where
    F: Fn(&T) -> (f64, u64),
{
    let total: f64 = indices.iter().map(|&i| info_fn(&items[i]).0).sum();
    if total <= 0.0 {
        return (0.0, 1.0);
    }
    let scale = 1.0 / total;
    let mut h = 0.0_f64;
    for &i in indices {
        let (prob, mult) = info_fn(&items[i]);
        let p = prob * scale;
        if p > 0.0 && mult > 0 {
            let pc = p / (mult as f64);
            h -= p * pc.log2();
        }
    }
    (h.max(0.0), scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_ordered_and_incomparable_splits_match_naive_member_pair_walk_exactly() {
        // Periodic merge DAG with 3 cycles (76 nodes) where mixed block pairs contain both
        // ordered and incomparable commit pairs (`e.mult < wu * wv`).
        let mut oids = vec![format!("{:040x}", 0usize)];
        let mut parents = vec![Vec::new()];
        let mut main_tip = 0usize;
        for _ in 0..3 {
            let fork = main_tip;
            let mut branch_tip = fork;
            for _ in 0..9 {
                let idx = oids.len();
                oids.push(format!("{idx:040x}"));
                parents.push(vec![branch_tip]);
                branch_tip = idx;
            }
            let mut lane_tip = fork;
            for _ in 0..15 {
                let idx = oids.len();
                oids.push(format!("{idx:040x}"));
                parents.push(vec![lane_tip]);
                lane_tip = idx;
            }
            let merge_idx = oids.len();
            oids.push(format!("{merge_idx:040x}"));
            parents.push(vec![lane_tip, branch_tip]);
            main_tip = merge_idx;
        }
        let dag = CommitDag::from_parents(oids, parents).unwrap();
        let mut eng = MultiFaultEngine::new(
            dag.clone(),
            MultiFaultConfig::new(FaultModel::Auto, PriorConfig::default()),
        )
        .unwrap();
        eng.record_observation(0, false).unwrap();
        eng.record_observation(35, true).unwrap();
        eng.record_observation(75, true).unwrap();

        let mut verified_mixed = false;
        let mut u_anc_j = vec![0u64; eng.blocks.len()];
        for j in 1..dag.len() {
            let mut ops = 0usize;
            let _ = eng.compute_u_anc_j(j, &mut u_anc_j, &mut ops);
            for e in &eng.two_fault_entries {
                let wu = eng.blocks[e.u].members.len() as u64;
                let wv = eng.blocks[e.v].members.len() as u64;
                if e.mult != wu * wv {
                    verified_mixed = true;
                }
                match e.kind {
                    TwoFaultPairKind::Ordered => {
                        let mut o = 0usize;
                        let got = eng.count_ordered_split(
                            e.u,
                            e.v,
                            e.mult,
                            j,
                            u_anc_j[e.u],
                            u_anc_j[e.v],
                            &mut o,
                            usize::MAX,
                        );
                        let (mut n0, mut n1, mut n2) = (0u64, 0u64, 0u64);
                        for &a in &eng.blocks[e.u].members {
                            let a_in = dag.is_ancestor(a, j);
                            for &b in &eng.blocks[e.v].members {
                                if !dag.is_ancestor(a, b) {
                                    continue;
                                }
                                if dag.is_ancestor(b, j) {
                                    n2 += 1;
                                } else if a_in {
                                    n1 += 1;
                                } else {
                                    n0 += 1;
                                }
                            }
                        }
                        assert_eq!(got, (n0, n1, n2), "ordered mismatch at j={j}");
                    }
                    TwoFaultPairKind::Incomparable => {
                        let ua = u_anc_j[e.u];
                        let va = u_anc_j[e.v];
                        let mut o = 0usize;
                        let (_, o_uv_n1, o_uv_n2) = eng.count_ordered_split(
                            e.u,
                            e.v,
                            e.ord_uv_mult,
                            j,
                            ua,
                            va,
                            &mut o,
                            usize::MAX,
                        );
                        let (_, o_vu_n1, o_vu_n2) = eng.count_ordered_split(
                            e.v,
                            e.u,
                            e.ord_vu_mult,
                            j,
                            va,
                            ua,
                            &mut o,
                            usize::MAX,
                        );
                        let got_n11 = (ua * va) - o_uv_n2 - o_vu_n2;
                        let got_n10 = (ua * (wv - va)) - o_uv_n1;
                        let got_n01 = ((wu - ua) * va) - o_vu_n1;
                        let got_n00 = e.mult - got_n11 - got_n10 - got_n01;

                        let (mut n00, mut n10, mut n01, mut n11) = (0u64, 0u64, 0u64, 0u64);
                        for &a in &eng.blocks[e.u].members {
                            let a_in = dag.is_ancestor(a, j);
                            for &b in &eng.blocks[e.v].members {
                                if dag.is_ancestor(a, b) || dag.is_ancestor(b, a) {
                                    continue;
                                }
                                match (a_in, dag.is_ancestor(b, j)) {
                                    (false, false) => n00 += 1,
                                    (true, false) => n10 += 1,
                                    (false, true) => n01 += 1,
                                    (true, true) => n11 += 1,
                                }
                            }
                        }
                        assert_eq!(
                            (got_n00, got_n10, got_n01, got_n11),
                            (n00, n10, n01, n11),
                            "incomparable mismatch at j={j}"
                        );
                    }
                }
            }
        }
        assert!(verified_mixed, "DAG must exercise mixed block pairs");
    }
}
