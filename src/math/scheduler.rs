//! Hard-budgeted 3-tier adaptive hedged `MaxInfoGain` batch scheduler and domain-separated
//! chained-`SplitMix64` probe/trajectory/trial seed derivation.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::dag_model::CommitDag;
use super::multi_fault::MultiFaultEngine;
use super::posterior::PosteriorEngine;
use super::prior::PosteriorError;
use super::selector::StepRecommendation;

/// Default run seed recorded in reports and journals when `--seed` is omitted.
pub const DEFAULT_RUN_SEED: u64 = 0x517c_c1b7_2722_0a95;
/// Hard per-decision operation cap (`hypothesis * candidate` evaluations) across all lookahead tiers.
pub const MAX_LOOKAHEAD_WORK: usize = 2_000_000;
/// Maximum in-flight depth for exact $2^s$-branch outcome-tree expansion.
pub const MAX_EXACT_TREE_DEPTH: usize = 4;

const PROBE_SEED_DOMAIN: u64 = 0x243f_6a88_85a3_08d3;
const TRAJECTORY_SEED_DOMAIN: u64 = 0x1319_8a2e_0370_7344;
const TRIAL_SEED_DOMAIN: u64 = 0xa409_3822_299f_31d0;

/// Parallel batch-scheduling strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SchedulerKind {
    /// Work-budgeted exact $2^s$-branch hedged lookahead with adaptive concurrency sizing.
    #[default]
    Adaptive,
    /// Modal-outcome fantasized lookahead (fixed wave width up to `jobs`).
    Modal,
}

impl fmt::Display for SchedulerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adaptive => write!(f, "adaptive"),
            Self::Modal => write!(f, "modal"),
        }
    }
}

impl FromStr for SchedulerKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "adaptive" => Ok(Self::Adaptive),
            "modal" => Ok(Self::Modal),
            other => Err(format!(
                "invalid scheduler {other:?}; expected adaptive or modal"
            )),
        }
    }
}

/// Parallel worktree dispatch mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DispatchMode {
    /// Channel-driven asynchronous coordinator with early-stop straggler cancellation.
    #[default]
    Async,
    /// Lockstep deterministic wave execution joined in canonical slot order.
    Wave,
}

impl fmt::Display for DispatchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Async => write!(f, "async"),
            Self::Wave => write!(f, "wave"),
        }
    }
}

impl FromStr for DispatchMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "async" => Ok(Self::Async),
            "wave" => Ok(Self::Wave),
            other => Err(format!(
                "invalid dispatch mode {other:?}; expected async or wave"
            )),
        }
    }
}

/// Planned batch of parallel probes together with convergence-cap and budget diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchPlan {
    pub recommendations: Vec<StepRecommendation>,
    pub slot0_converge_prob: f64,
    pub capped_by_convergence: bool,
    /// Highest lookahead tier invoked (`1` = exact all-candidates, `2` = exact representatives,
    /// `3` = seeded trajectory fallback).
    pub used_tier: u8,
    /// Total hypothesis-candidate operations expended by this planning decision (`<= MAX_LOOKAHEAD_WORK`).
    pub work_ops: usize,
}

/// Single SplitMix64 bijective finalizer mix step.
#[inline]
pub fn splitmix64_mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Collision-free chained-`SplitMix64` probe seed derivation for `BAYES_BISECT_SEED` and jitter.
#[inline]
pub fn derive_probe_seed(base_seed: u64, step: u64, commit_idx: u64) -> u64 {
    let s0 = splitmix64_mix(base_seed ^ PROBE_SEED_DOMAIN);
    let s1 = splitmix64_mix(s0 ^ step);
    splitmix64_mix(s1 ^ commit_idx)
}

/// Domain-separated chained-`SplitMix64` trajectory seed derivation for Tier-3 lookahead.
#[inline]
pub fn derive_trajectory_seed(base_seed: u64, wave_step: u64, trajectory_idx: u64) -> u64 {
    let s0 = splitmix64_mix(base_seed ^ TRAJECTORY_SEED_DOMAIN);
    let s1 = splitmix64_mix(s0 ^ wave_step);
    splitmix64_mix(s1 ^ trajectory_idx)
}

/// Domain-separated chained-`SplitMix64` per-trial seed derivation for synthetic calibration.
#[inline]
pub fn derive_trial_seed(base_seed: u64, scenario_idx: u64, trial_idx: u64) -> u64 {
    let s0 = splitmix64_mix(base_seed ^ TRIAL_SEED_DOMAIN);
    let s1 = splitmix64_mix(s0 ^ scenario_idx);
    splitmix64_mix(s1 ^ trial_idx)
}

#[derive(Clone)]
struct LocalRng(u64);

impl LocalRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = splitmix64_mix(self.0);
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Abstraction over single-fault and multi-fault engines for uniform budgeted hedged lookahead.
pub trait LookaheadEngine: Clone {
    fn dag(&self) -> &CommitDag;
    fn is_converged(&self) -> bool;
    fn is_untestable(&self, idx: usize) -> bool;
    fn map_culprit(&self) -> (usize, f64);
    fn entropy_bits(&self) -> f64;
    fn record_observation(&mut self, commit_idx: usize, failed: bool)
        -> Result<(), PosteriorError>;
    fn last_recompute_ops(&self) -> usize;
    fn estimated_recompute_ops(&self) -> usize;
    fn estimated_pred_prob_ops(&self) -> usize;
    fn predictive_fail_prob(&self, commit_idx: usize) -> f64;
    fn predictive_fail_prob_budgeted(&self, commit_idx: usize, work_budget: usize) -> (f64, usize);
    fn best_unconditional_probe(&self, work_budget: usize) -> Option<(usize, f64, f64)>;
    fn best_unconditional_probe_with_ops(
        &self,
        work_budget: usize,
    ) -> Option<(usize, f64, f64, usize)>;
    fn all_candidate_eigs(&self) -> Vec<(usize, f64)>;
    fn all_candidate_eigs_budgeted(&self, work_budget: usize) -> (Vec<(usize, f64)>, usize);
    fn reduced_candidate_eigs(&self, leaf_budget: usize) -> (Vec<(usize, f64)>, usize);
    fn leaf_work_all(&self) -> usize;
    fn leaf_work_reduced(&self) -> usize;
    fn recommend_modal_batch(&self, slots: usize) -> Vec<StepRecommendation>;
}

impl LookaheadEngine for PosteriorEngine {
    fn dag(&self) -> &CommitDag {
        PosteriorEngine::dag(self)
    }
    fn is_converged(&self) -> bool {
        PosteriorEngine::is_converged(self)
    }
    fn is_untestable(&self, idx: usize) -> bool {
        PosteriorEngine::is_untestable(self, idx)
    }
    fn map_culprit(&self) -> (usize, f64) {
        PosteriorEngine::map_culprit(self)
    }
    fn entropy_bits(&self) -> f64 {
        PosteriorEngine::entropy_bits(self)
    }
    fn record_observation(
        &mut self,
        commit_idx: usize,
        failed: bool,
    ) -> Result<(), PosteriorError> {
        PosteriorEngine::record_observation(self, commit_idx, failed)
    }
    fn last_recompute_ops(&self) -> usize {
        PosteriorEngine::last_recompute_ops(self)
    }
    fn estimated_recompute_ops(&self) -> usize {
        PosteriorEngine::estimated_recompute_ops(self)
    }
    fn estimated_pred_prob_ops(&self) -> usize {
        self.dag().num_candidates().max(1)
    }
    fn predictive_fail_prob(&self, commit_idx: usize) -> f64 {
        self.marginal_fail_prob(commit_idx)
    }
    fn predictive_fail_prob_budgeted(&self, commit_idx: usize, work_budget: usize) -> (f64, usize) {
        self.marginal_fail_prob_budgeted(commit_idx, work_budget)
    }
    fn best_unconditional_probe(&self, work_budget: usize) -> Option<(usize, f64, f64)> {
        self.select_best_single_budgeted(work_budget)
            .map(|(j, e, p, _)| (j, e, p))
    }
    fn best_unconditional_probe_with_ops(
        &self,
        work_budget: usize,
    ) -> Option<(usize, f64, f64, usize)> {
        self.select_best_single_budgeted(work_budget)
    }
    fn all_candidate_eigs(&self) -> Vec<(usize, f64)> {
        self.eig_all_candidates()
            .into_iter()
            .map(|(j, eig, _)| (j, eig))
            .collect()
    }
    fn all_candidate_eigs_budgeted(&self, work_budget: usize) -> (Vec<(usize, f64)>, usize) {
        let (v, ops) = self.eig_candidates_budgeted(None, work_budget);
        (v.into_iter().map(|(j, eig, _)| (j, eig)).collect(), ops)
    }
    fn reduced_candidate_eigs(&self, leaf_budget: usize) -> (Vec<(usize, f64)>, usize) {
        let hint = if self.dag().is_linear() {
            None
        } else {
            Some(128)
        };
        let (v, ops) = self.eig_candidates_budgeted(hint, leaf_budget);
        (v.into_iter().map(|(j, eig, _)| (j, eig)).collect(), ops)
    }
    fn leaf_work_all(&self) -> usize {
        let m = self.dag().num_candidates();
        if self.dag().is_linear() {
            m
        } else {
            m.saturating_mul(self.active_hypothesis_count().max(1))
        }
    }
    fn leaf_work_reduced(&self) -> usize {
        let m = self.dag().num_candidates();
        if self.dag().is_linear() {
            m
        } else {
            let h = self.active_hypothesis_count().max(1);
            m.min(128).saturating_mul(h)
        }
    }
    fn recommend_modal_batch(&self, slots: usize) -> Vec<StepRecommendation> {
        PosteriorEngine::recommend_next_batch(self, slots)
    }
}

impl LookaheadEngine for MultiFaultEngine {
    fn dag(&self) -> &CommitDag {
        MultiFaultEngine::dag(self)
    }
    fn is_converged(&self) -> bool {
        MultiFaultEngine::is_converged(self)
    }
    fn is_untestable(&self, idx: usize) -> bool {
        MultiFaultEngine::is_untestable(self, idx)
    }
    fn map_culprit(&self) -> (usize, f64) {
        MultiFaultEngine::map_culprit(self)
    }
    fn entropy_bits(&self) -> f64 {
        MultiFaultEngine::entropy_bits(self)
    }
    fn record_observation(
        &mut self,
        commit_idx: usize,
        failed: bool,
    ) -> Result<(), PosteriorError> {
        MultiFaultEngine::record_observation(self, commit_idx, failed)
    }
    fn last_recompute_ops(&self) -> usize {
        MultiFaultEngine::last_recompute_ops(self)
    }
    fn estimated_recompute_ops(&self) -> usize {
        MultiFaultEngine::estimated_recompute_ops(self)
    }
    fn estimated_pred_prob_ops(&self) -> usize {
        self.estimated_ops_per_candidate()
    }
    fn predictive_fail_prob(&self, commit_idx: usize) -> f64 {
        self.predictive_fail_prob_at(commit_idx)
    }
    fn predictive_fail_prob_budgeted(&self, commit_idx: usize, work_budget: usize) -> (f64, usize) {
        self.predictive_fail_prob_at_budgeted(commit_idx, work_budget)
    }
    fn best_unconditional_probe(&self, work_budget: usize) -> Option<(usize, f64, f64)> {
        self.select_best_probe_budgeted_with_ops(work_budget)
            .map(|(j, e, p, _)| (j, e, p))
    }
    fn best_unconditional_probe_with_ops(
        &self,
        work_budget: usize,
    ) -> Option<(usize, f64, f64, usize)> {
        self.select_best_probe_budgeted_with_ops(work_budget)
    }
    fn all_candidate_eigs(&self) -> Vec<(usize, f64)> {
        let n = self.dag().len();
        let cands: Vec<usize> = (1..n).filter(|&j| !self.is_untestable(j)).collect();
        let (scored, _) = self.score_candidates_budgeted(cands, usize::MAX);
        scored.into_iter().map(|(j, eig, _)| (j, eig)).collect()
    }
    fn all_candidate_eigs_budgeted(&self, work_budget: usize) -> (Vec<(usize, f64)>, usize) {
        let n = self.dag().len();
        let cands: Vec<usize> = (1..n).filter(|&j| !self.is_untestable(j)).collect();
        let (scored, ops) = self.score_candidates_budgeted(cands, work_budget);
        (
            scored.into_iter().map(|(j, eig, _)| (j, eig)).collect(),
            ops,
        )
    }
    fn reduced_candidate_eigs(&self, leaf_budget: usize) -> (Vec<(usize, f64)>, usize) {
        let reps = self.representative_candidates();
        let (scored, ops) = self.score_candidates_budgeted(reps, leaf_budget);
        (
            scored.into_iter().map(|(j, eig, _)| (j, eig)).collect(),
            ops,
        )
    }
    fn leaf_work_all(&self) -> usize {
        self.dag()
            .num_candidates()
            .saturating_mul(self.estimated_ops_per_candidate())
    }
    fn leaf_work_reduced(&self) -> usize {
        self.representative_candidates()
            .len()
            .saturating_mul(self.estimated_ops_per_candidate())
    }
    fn recommend_modal_batch(&self, slots: usize) -> Vec<StepRecommendation> {
        MultiFaultEngine::recommend_next_batch(self, slots)
    }
}

/// Computes exact outcome-tree probability $P(\text{converged after probing } j_0 \mid D)$.
pub fn exact_slot0_convergence_prob<E: LookaheadEngine>(engine: &E, j0: usize) -> f64 {
    let p_fail = engine.predictive_fail_prob(j0);
    let mut conv_prob = 0.0_f64;

    if p_fail > 0.0 {
        let mut branch_fail = engine.clone();
        if branch_fail.record_observation(j0, true).is_ok() && branch_fail.is_converged() {
            conv_prob += p_fail;
        }
    }
    if p_fail < 1.0 {
        let mut branch_pass = engine.clone();
        if branch_pass.record_observation(j0, false).is_ok() && branch_pass.is_converged() {
            conv_prob += 1.0 - p_fail;
        }
    }
    conv_prob.clamp(0.0, 1.0)
}

/// Evaluates budgeted 3-tier hedged EIG conditioned on `in_flight` commit indices and returns
/// `Some((best_commit_idx, best_hedged_eig, tier_used, work_ops))`.
///
/// Hard invariant: `work_ops <= work_budget` across ALL tiers and graph/model sizes.
pub fn select_hedged_probe<E: LookaheadEngine>(
    engine: &E,
    in_flight: &[usize],
    base_seed: u64,
    wave_step: u64,
    work_budget: usize,
) -> Option<(usize, f64, u8, usize)> {
    select_hedged_probe_inner(engine, in_flight, base_seed, wave_step, work_budget, false)
}

fn select_hedged_probe_inner<E: LookaheadEngine>(
    engine: &E,
    in_flight: &[usize],
    base_seed: u64,
    wave_step: u64,
    work_budget: usize,
    zero_converged_branches: bool,
) -> Option<(usize, f64, u8, usize)> {
    let budget = work_budget.max(1);
    let n = engine.dag().len();
    let s = in_flight.len();

    if s == 0 {
        let w_all = engine.leaf_work_all();
        let (idx, eig, _, ops) = engine.best_unconditional_probe_with_ops(budget)?;
        let tier = if w_all <= budget { 1 } else { 2 };
        return Some((idx, eig, tier, ops));
    }

    let w_all = engine.leaf_work_all().max(1);
    let w_red = engine.leaf_work_reduced().max(1);
    let p_cost = engine.estimated_pred_prob_ops().max(1);
    let step_recomp = engine.estimated_recompute_ops().max(1);

    // Tier 1 & Tier 2: Exact 2^s outcome tree when tree expansion + leaf scoring fit in `budget`.
    if s <= MAX_EXACT_TREE_DEPTH {
        let leaves = 1usize << s;
        let internal_nodes = leaves - 1;
        let internal_edges = leaves.saturating_mul(2).saturating_sub(2);
        let tree_overhead = internal_nodes
            .saturating_mul(p_cost)
            .saturating_add(internal_edges.saturating_mul(step_recomp));

        if tree_overhead.saturating_add(leaves.saturating_mul(w_all)) <= budget {
            let mut scores = vec![0.0_f64; n];
            let mut total_ops = 0usize;
            let mut leaves_left = leaves;
            eval_exact_tree(
                engine,
                in_flight,
                1.0,
                false,
                zero_converged_branches,
                budget,
                &mut leaves_left,
                &mut scores,
                &mut total_ops,
            );
            return pick_best_from_scores(engine, &scores).map(|(j, eig)| (j, eig, 1, total_ops));
        }

        if tree_overhead.saturating_add(leaves.saturating_mul(w_red)) <= budget {
            let mut scores = vec![0.0_f64; n];
            let mut total_ops = 0usize;
            let mut leaves_left = leaves;
            eval_exact_tree(
                engine,
                in_flight,
                1.0,
                true,
                zero_converged_branches,
                budget,
                &mut leaves_left,
                &mut scores,
                &mut total_ops,
            );
            return pick_best_from_scores(engine, &scores).map(|(j, eig)| (j, eig, 2, total_ops));
        }
    }

    // Tier 3: Deterministic chained-SplitMix64 posterior-predictive trajectory fallback.
    // Accounts faithfully for predictive lookups, clone+recomputes, and leaf EIG scoring,
    // reducing trajectories (including below 4) and conditioned steps whenever required to
    // stay strictly within `budget` without clamping reported `work_ops`.
    let step_cost = p_cost.saturating_add(step_recomp);
    let one_traj_full_sim = s.saturating_mul(step_cost);
    let min_leaf_budget = w_red.min((budget / 4).max(1)).max(1);

    let num_traj = if one_traj_full_sim.saturating_add(w_red) <= budget {
        (budget / one_traj_full_sim.saturating_add(w_red)).clamp(1, 16)
    } else if one_traj_full_sim.saturating_add(min_leaf_budget) <= budget {
        (budget / one_traj_full_sim.saturating_add(min_leaf_budget)).clamp(1, 16)
    } else if step_cost.saturating_add(min_leaf_budget) <= budget {
        (budget / step_cost.saturating_add(min_leaf_budget)).clamp(1, 4)
    } else {
        let (idx, eig, _, ops) = engine.best_unconditional_probe_with_ops(budget)?;
        return Some((idx, eig, 3, ops));
    };

    let mut scores = vec![0.0_f64; n];
    let mut total_ops = 0usize;
    let mut valid_trajs = 0usize;

    for r in 0..num_traj {
        let remaining_total = budget.saturating_sub(total_ops);
        if remaining_total == 0 {
            break;
        }
        let rem_trajs = num_traj - r;
        let traj_budget = (remaining_total / rem_trajs).max(1);
        let traj_leaf_reserve = w_red.min((traj_budget / 2).max(1)).max(1);
        let mut traj_used = 0usize;

        let traj_seed = derive_trajectory_seed(base_seed, wave_step, r as u64);
        let mut rng = LocalRng::new(traj_seed);
        let mut sim = engine.clone();
        let mut ok = true;

        for &c_idx in in_flight {
            if zero_converged_branches && sim.is_converged() {
                break;
            }
            let est_next_recomp = sim.estimated_recompute_ops();
            let est_next_p = sim.estimated_pred_prob_ops().min(traj_budget);
            let need_for_step = est_next_p
                .saturating_add(est_next_recomp)
                .saturating_add(traj_leaf_reserve);
            if traj_used.saturating_add(need_for_step) > traj_budget
                || total_ops.saturating_add(need_for_step) > budget
            {
                break;
            }
            let p_budget = budget
                .saturating_sub(total_ops)
                .saturating_sub(est_next_recomp)
                .saturating_sub(traj_leaf_reserve)
                .max(1);
            let (pf, p_ops) = sim.predictive_fail_prob_budgeted(c_idx, p_budget);
            total_ops = total_ops.saturating_add(p_ops);
            traj_used = traj_used.saturating_add(p_ops);

            let fail_draw = rng.next_f64() < pf;
            if sim.record_observation(c_idx, fail_draw).is_ok() {
                let rops = sim.last_recompute_ops();
                total_ops = total_ops.saturating_add(rops);
                traj_used = traj_used.saturating_add(rops);
            } else {
                let rops1 = sim.last_recompute_ops();
                total_ops = total_ops.saturating_add(rops1);
                traj_used = traj_used.saturating_add(rops1);
                let est2 = sim.estimated_recompute_ops();
                if total_ops.saturating_add(est2).saturating_add(1) > budget {
                    ok = false;
                    break;
                }
                if sim.record_observation(c_idx, !fail_draw).is_ok() {
                    let rops2 = sim.last_recompute_ops();
                    total_ops = total_ops.saturating_add(rops2);
                    traj_used = traj_used.saturating_add(rops2);
                } else {
                    let rops2 = sim.last_recompute_ops();
                    total_ops = total_ops.saturating_add(rops2);
                    traj_used = traj_used.saturating_add(rops2);
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        valid_trajs += 1;
        if zero_converged_branches && sim.is_converged() {
            continue;
        }
        let leaf_avail = budget
            .saturating_sub(total_ops)
            .min(traj_budget.saturating_sub(traj_used));
        if leaf_avail == 0 {
            continue;
        }
        let (eigs, ops) = sim.reduced_candidate_eigs(leaf_avail);
        total_ops = total_ops.saturating_add(ops);
        for (j, eig) in eigs {
            scores[j] += eig;
        }
    }

    if valid_trajs == 0 {
        let rem = budget.saturating_sub(total_ops);
        if rem > 0 {
            let (idx, eig, _, ops) = engine.best_unconditional_probe_with_ops(rem)?;
            return Some((idx, eig, 3, total_ops.saturating_add(ops)));
        }
        return pick_best_from_scores(engine, &scores).map(|(j, eig)| (j, eig, 3, total_ops));
    }
    let inv = 1.0 / (valid_trajs as f64);
    for v in &mut scores {
        *v *= inv;
    }
    pick_best_from_scores(engine, &scores).map(|(j, eig)| (j, eig, 3, total_ops))
}

#[allow(clippy::too_many_arguments)]
fn eval_exact_tree<E: LookaheadEngine>(
    engine: &E,
    remaining_in_flight: &[usize],
    branch_prob: f64,
    reduced: bool,
    zero_converged_branches: bool,
    total_budget: usize,
    leaves_left: &mut usize,
    scores: &mut [f64],
    total_ops: &mut usize,
) {
    let sub_leaves = 1usize << remaining_in_flight.len();
    if branch_prob <= 0.0 || (zero_converged_branches && engine.is_converged()) {
        *leaves_left = leaves_left.saturating_sub(sub_leaves);
        return;
    }
    let Some((&first, rest)) = remaining_in_flight.split_first() else {
        let rem = total_budget.saturating_sub(*total_ops);
        let share = if *leaves_left <= 1 {
            rem
        } else {
            (rem / *leaves_left).max(1).min(rem)
        };
        *leaves_left = leaves_left.saturating_sub(1);
        if rem == 0 {
            return;
        }
        let (eigs, ops) = if reduced {
            engine.reduced_candidate_eigs(share)
        } else {
            engine.all_candidate_eigs_budgeted(share)
        };
        *total_ops = total_ops.saturating_add(ops);
        for (j, eig) in eigs {
            scores[j] += branch_prob * eig;
        }
        return;
    };

    let rem = total_budget.saturating_sub(*total_ops);
    if rem == 0 {
        *leaves_left = leaves_left.saturating_sub(sub_leaves);
        return;
    }
    let est_recomp = engine.estimated_recompute_ops();
    let p_budget = rem.saturating_sub(est_recomp).max(1).min(rem);
    let (p_fail, p_ops) = engine.predictive_fail_prob_budgeted(first, p_budget);
    *total_ops = total_ops.saturating_add(p_ops);
    let p_pass = (1.0 - p_fail).max(0.0);
    let child_leaves = 1usize << rest.len();

    if p_fail > 0.0 {
        let need_recomp = engine.estimated_recompute_ops();
        if total_ops.saturating_add(need_recomp) <= total_budget {
            let mut fail_eng = engine.clone();
            let res = fail_eng.record_observation(first, true);
            *total_ops = total_ops.saturating_add(fail_eng.last_recompute_ops());
            if res.is_ok() {
                eval_exact_tree(
                    &fail_eng,
                    rest,
                    branch_prob * p_fail,
                    reduced,
                    zero_converged_branches,
                    total_budget,
                    leaves_left,
                    scores,
                    total_ops,
                );
            } else {
                *leaves_left = leaves_left.saturating_sub(child_leaves);
            }
        } else {
            *leaves_left = leaves_left.saturating_sub(child_leaves);
        }
    } else {
        *leaves_left = leaves_left.saturating_sub(child_leaves);
    }

    if p_pass > 0.0 {
        let need_recomp = engine.estimated_recompute_ops();
        if total_ops.saturating_add(need_recomp) <= total_budget {
            let mut pass_eng = engine.clone();
            let res = pass_eng.record_observation(first, false);
            *total_ops = total_ops.saturating_add(pass_eng.last_recompute_ops());
            if res.is_ok() {
                eval_exact_tree(
                    &pass_eng,
                    rest,
                    branch_prob * p_pass,
                    reduced,
                    zero_converged_branches,
                    total_budget,
                    leaves_left,
                    scores,
                    total_ops,
                );
            } else {
                *leaves_left = leaves_left.saturating_sub(child_leaves);
            }
        } else {
            *leaves_left = leaves_left.saturating_sub(child_leaves);
        }
    } else {
        *leaves_left = leaves_left.saturating_sub(child_leaves);
    }
}

fn pick_best_from_scores<E: LookaheadEngine>(engine: &E, scores: &[f64]) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (j, &eig) in scores.iter().enumerate().skip(1) {
        if engine.is_untestable(j) {
            continue;
        }
        let better = match best {
            None => true,
            Some((_, best_eig)) => eig > best_eig + 1e-15,
        };
        if better {
            best = Some((j, eig.max(0.0)));
        }
    }
    best
}

/// Plans a parallel batch under `SchedulerKind::Adaptive` or `SchedulerKind::Modal`,
/// enforcing remaining run budget, efficiency floor, and exact `P(converged after slot 0 | D) >= 0.5` cap.
#[allow(clippy::too_many_arguments)]
pub fn plan_batch<E: LookaheadEngine>(
    engine: &E,
    scheduler: SchedulerKind,
    max_slots: usize,
    remaining_budget: usize,
    min_batch_efficiency: f64,
    base_seed: u64,
    wave_step: u64,
) -> BatchPlan {
    let hard_cap = max_slots.min(remaining_budget);
    if hard_cap == 0 || engine.is_converged() {
        return BatchPlan {
            recommendations: Vec::new(),
            slot0_converge_prob: 0.0,
            capped_by_convergence: false,
            used_tier: 1,
            work_ops: 0,
        };
    }

    if scheduler == SchedulerKind::Modal {
        return BatchPlan {
            recommendations: engine.recommend_modal_batch(hard_cap),
            slot0_converge_prob: 0.0,
            capped_by_convergence: false,
            used_tier: 1,
            work_ops: 0,
        };
    }

    // Slot 0: unconditional best 1-step probe within work budget.
    let Some((j0, eig0, tier0, ops0)) =
        select_hedged_probe(engine, &[], base_seed, wave_step, MAX_LOOKAHEAD_WORK)
    else {
        return BatchPlan {
            recommendations: Vec::new(),
            slot0_converge_prob: 0.0,
            capped_by_convergence: false,
            used_tier: 1,
            work_ops: 0,
        };
    };

    let (map_idx, map_prob) = engine.map_culprit();
    let ent = engine.entropy_bits();
    let mut recs = Vec::with_capacity(hard_cap);
    recs.push(StepRecommendation {
        commit_idx: j0,
        commit_oid: engine.dag().oid(j0).to_owned(),
        expected_info_gain_bits: eig0,
        map_culprit_idx: map_idx,
        map_probability: map_prob,
        entropy_bits: ent,
    });

    if hard_cap == 1 {
        return BatchPlan {
            recommendations: recs,
            slot0_converge_prob: exact_slot0_convergence_prob(engine, j0),
            capped_by_convergence: false,
            used_tier: tier0,
            work_ops: ops0,
        };
    }

    // Exact outcome-tree convergence cap: if P(converged after slot 0 | D) >= 0.5, cap to min(2, K).
    let p_conv0 = exact_slot0_convergence_prob(engine, j0);
    let capped = p_conv0 >= 0.5 && hard_cap > 2;
    let effective_cap = if p_conv0 >= 0.5 {
        hard_cap.min(2)
    } else {
        hard_cap
    };

    let mut active = vec![j0];
    let mut highest_tier = tier0;
    let mut max_decision_ops = ops0;

    for slot in 1..effective_cap {
        let Some((js, eigs, tier_s, ops_s)) = select_hedged_probe_inner(
            engine,
            &active,
            base_seed,
            wave_step.wrapping_mul(64).wrapping_add(slot as u64),
            MAX_LOOKAHEAD_WORK,
            true,
        ) else {
            break;
        };
        highest_tier = highest_tier.max(tier_s);
        max_decision_ops = max_decision_ops.max(ops_s);

        if min_batch_efficiency > 0.0 && eigs < min_batch_efficiency * eig0 {
            break;
        }
        active.push(js);
        recs.push(StepRecommendation {
            commit_idx: js,
            commit_oid: engine.dag().oid(js).to_owned(),
            expected_info_gain_bits: eigs,
            map_culprit_idx: map_idx,
            map_probability: map_prob,
            entropy_bits: ent,
        });
    }

    BatchPlan {
        recommendations: recs,
        slot0_converge_prob: p_conv0,
        capped_by_convergence: capped,
        used_tier: highest_tier,
        work_ops: max_decision_ops,
    }
}

/// Plans the next single asynchronous probe given `in_flight` commits currently executing on workers.
#[allow(clippy::too_many_arguments)]
pub fn plan_next_async_probe<E: LookaheadEngine>(
    engine: &E,
    scheduler: SchedulerKind,
    in_flight: &[usize],
    max_concurrency: usize,
    remaining_budget: usize,
    min_batch_efficiency: f64,
    base_seed: u64,
    dispatch_step: u64,
) -> Option<StepRecommendation> {
    if engine.is_converged() || remaining_budget == 0 || in_flight.len() >= max_concurrency {
        return None;
    }

    let (map_idx, map_prob) = engine.map_culprit();
    let ent = engine.entropy_bits();

    if scheduler == SchedulerKind::Modal {
        let mut fantasy = engine.clone();
        for &c_idx in in_flight {
            let pf = fantasy.predictive_fail_prob(c_idx);
            let modal_fail = pf >= 0.5;
            if fantasy.record_observation(c_idx, modal_fail).is_err() {
                let _ = fantasy.record_observation(c_idx, !modal_fail);
            }
        }
        let (idx, eig, _) = fantasy.best_unconditional_probe(MAX_LOOKAHEAD_WORK)?;
        return Some(StepRecommendation {
            commit_idx: idx,
            commit_oid: engine.dag().oid(idx).to_owned(),
            expected_info_gain_bits: eig,
            map_culprit_idx: map_idx,
            map_probability: map_prob,
            entropy_bits: ent,
        });
    }

    // Slot 0 baseline EIG and exact convergence probability check.
    let (j0, eig0, _, _) =
        select_hedged_probe(engine, &[], base_seed, dispatch_step, MAX_LOOKAHEAD_WORK)?;
    if in_flight.is_empty() {
        return Some(StepRecommendation {
            commit_idx: j0,
            commit_oid: engine.dag().oid(j0).to_owned(),
            expected_info_gain_bits: eig0,
            map_culprit_idx: map_idx,
            map_probability: map_prob,
            entropy_bits: ent,
        });
    }

    // Exact convergence cap: if P(converged after slot 0 | D) >= 0.5, cap active concurrency to min(2, K).
    let anchor = in_flight[0];
    let p_conv0 =
        exact_slot0_convergence_prob(engine, anchor).max(exact_slot0_convergence_prob(engine, j0));
    if p_conv0 >= 0.5 && in_flight.len() >= 2 {
        return None;
    }

    let (js, eigs, _, _) = select_hedged_probe_inner(
        engine,
        in_flight,
        base_seed,
        dispatch_step,
        MAX_LOOKAHEAD_WORK,
        true,
    )?;
    if min_batch_efficiency > 0.0 && eigs < min_batch_efficiency * eig0 {
        return None;
    }

    Some(StepRecommendation {
        commit_idx: js,
        commit_oid: engine.dag().oid(js).to_owned(),
        expected_info_gain_bits: eigs,
        map_culprit_idx: map_idx,
        map_probability: map_prob,
        entropy_bits: ent,
    })
}
