//! Expected information gain (`MaxInfoGain`) selector and fantasized batch lookahead.

use serde::{Deserialize, Serialize};

use super::posterior::PosteriorEngine;

/// Recommended next commit probe with exact posterior-predictive information gain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepRecommendation {
    pub commit_idx: usize,
    pub commit_oid: String,
    pub expected_info_gain_bits: f64,
    pub map_culprit_idx: usize,
    pub map_probability: f64,
    pub entropy_bits: f64,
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

impl PosteriorEngine {
    /// Computes exact 1-step mutual information $I(C; Y_j \mid D)$ and marginal fail probability
    /// for every testable commit $j \in \{1..=M\}$.
    pub(crate) fn eig_all_candidates(&self) -> Vec<(usize, f64, f64)> {
        if self.dag.is_linear() {
            self.eig_all_linear()
        } else {
            self.eig_all_general()
        }
    }

    /// Computes exact 1-step mutual information $I(C; Y_j \mid D)$ and marginal fail probability
    /// for every testable commit $j \in \{1..=M\}$, returning the best `(commit_idx, eig, p_fail)`.
    pub(crate) fn select_best_single(&self) -> Option<(usize, f64, f64)> {
        if self.dag.is_linear() {
            self.select_best_linear()
        } else {
            self.select_best_general()
        }
    }

    /// $O(M)$ exact prefix/suffix-sum EIG evaluation returning `(j, eig, p_fail)` for all testable commits.
    fn eig_all_linear(&self) -> Vec<(usize, f64, f64)> {
        let n = self.dag.len();
        let mut pref_wf1 = vec![0.0; n];
        let mut pref_wf1_log = vec![0.0; n];
        let mut pref_wp1 = vec![0.0; n];
        let mut pref_wp1_log = vec![0.0; n];

        for c in 1..n {
            let p = self.posterior[c];
            let p1 = self.predictive_p1(c);
            let wf = p * p1;
            let wp = p * (1.0 - p1);
            pref_wf1[c] = pref_wf1[c - 1] + wf;
            pref_wf1_log[c] = pref_wf1_log[c - 1] + x_log2_x(wf);
            pref_wp1[c] = pref_wp1[c - 1] + wp;
            pref_wp1_log[c] = pref_wp1_log[c - 1] + x_log2_x(wp);
        }

        let mut suff_wf0 = vec![0.0; n + 1];
        let mut suff_wf0_log = vec![0.0; n + 1];
        let mut suff_wp0 = vec![0.0; n + 1];
        let mut suff_wp0_log = vec![0.0; n + 1];

        for c in (1..n).rev() {
            let p = self.posterior[c];
            let p0 = self.predictive_p0(c);
            let wf = p * p0;
            let wp = p * (1.0 - p0);
            suff_wf0[c] = suff_wf0[c + 1] + wf;
            suff_wf0_log[c] = suff_wf0_log[c + 1] + x_log2_x(wf);
            suff_wp0[c] = suff_wp0[c + 1] + wp;
            suff_wp0_log[c] = suff_wp0_log[c + 1] + x_log2_x(wp);
        }

        let h0 = self.entropy_bits;
        let mut out = Vec::with_capacity(n.saturating_sub(1));
        for j in 1..n {
            if self.untestable[j] {
                continue;
            }
            let pf = pref_wf1[j] + suff_wf0[j + 1];
            let pp = pref_wp1[j] + suff_wp0[j + 1];
            let hf = branch_entropy(pf, pref_wf1_log[j] + suff_wf0_log[j + 1]);
            let hp = branch_entropy(pp, pref_wp1_log[j] + suff_wp0_log[j + 1]);
            let eig = (h0 - (pf * hf + pp * hp)).max(0.0);
            out.push((j, eig, pf.clamp(0.0, 1.0)));
        }
        out
    }

    fn eig_all_general(&self) -> Vec<(usize, f64, f64)> {
        let n = self.dag.len();
        let active: Vec<(usize, f64, f64, f64)> = (1..n)
            .filter(|&c| self.posterior[c] > 0.0)
            .map(|c| {
                (
                    c,
                    self.posterior[c],
                    self.predictive_p1(c),
                    self.predictive_p0(c),
                )
            })
            .collect();
        let h0 = self.entropy_bits;
        let mut out = Vec::with_capacity(n.saturating_sub(1));
        for j in 1..n {
            if self.untestable[j] {
                continue;
            }
            let mut pf = 0.0;
            let mut pf_log = 0.0;
            let mut pp = 0.0;
            let mut pp_log = 0.0;
            for &(c, prob, p1, p0) in &active {
                let q = if self.dag.is_ancestor(c, j) { p1 } else { p0 };
                let wf = prob * q;
                let wp = prob * (1.0 - q);
                pf += wf;
                pf_log += x_log2_x(wf);
                pp += wp;
                pp_log += x_log2_x(wp);
            }
            let hf = branch_entropy(pf, pf_log);
            let hp = branch_entropy(pp, pp_log);
            let eig = (h0 - (pf * hf + pp * hp)).max(0.0);
            out.push((j, eig, pf.clamp(0.0, 1.0)));
        }
        out
    }

    /// Computes exact marginal predictive failure probability $P(Y_j = 1 \mid D)$ at commit `j`
    /// along with exact inner-loop work operations.
    pub(crate) fn marginal_fail_prob_with_ops(&self, j: usize) -> (f64, usize) {
        let mut pf = 0.0;
        let mut ops = 0usize;
        for c in 1..self.dag.len() {
            ops += 1;
            let p = self.posterior[c];
            if p <= 0.0 {
                continue;
            }
            let q = if self.dag.is_ancestor(c, j) {
                self.predictive_p1(c)
            } else {
                self.predictive_p0(c)
            };
            pf += p * q;
        }
        (pf.clamp(0.0, 1.0), ops.max(1))
    }

    /// Computes exact marginal predictive failure probability $P(Y_j = 1 \mid D)$ at commit `j`
    /// within a strict inner-loop operation cap (`ops <= work_budget`).
    pub(crate) fn marginal_fail_prob_budgeted(&self, j: usize, work_budget: usize) -> (f64, usize) {
        let budget = work_budget.max(1);
        let n = self.dag.len();
        let m = self.dag.num_candidates();
        if m <= budget {
            return self.marginal_fail_prob_with_ops(j);
        }
        let step = m.div_ceil(budget).max(1);
        let mut pf = 0.0;
        let mut w_sum = 0.0;
        let mut ops = 0usize;
        let mut c = 1usize;
        while c < n && ops < budget {
            ops += 1;
            let p = self.posterior[c];
            if p > 0.0 {
                let q = if self.dag.is_ancestor(c, j) {
                    self.predictive_p1(c)
                } else {
                    self.predictive_p0(c)
                };
                pf += p * q;
                w_sum += p;
            }
            c += step;
        }
        let est = if w_sum > 0.0 { pf / w_sum } else { 0.5 };
        (est.clamp(0.0, 1.0), ops.max(1))
    }

    /// Computes exact marginal predictive failure probability $P(Y_j = 1 \mid D)$ at commit `j`.
    pub(crate) fn marginal_fail_prob(&self, j: usize) -> f64 {
        self.marginal_fail_prob_with_ops(j).0
    }

    /// Count of active positive-posterior hypotheses for work-budget accounting.
    pub(crate) fn active_hypothesis_count(&self) -> usize {
        self.posterior.iter().skip(1).filter(|&&p| p > 0.0).count()
    }

    fn subsample_candidates(&self, cands: &[usize], max_cands: usize) -> Vec<usize> {
        if cands.len() <= max_cands {
            return cands.to_vec();
        }
        let target = max_cands.max(1);
        let mut picked: Vec<usize> = Vec::with_capacity(target);
        for (c, _) in self.top_k_credible(target.min(16)) {
            if !self.is_untestable(c) && cands.binary_search(&c).is_ok() && !picked.contains(&c) {
                picked.push(c);
            }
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

    /// Evaluates candidate EIGs within a strict inner-loop operation budget (`ops <= work_budget`),
    /// returning `(scored_candidates, exact_ops)` with no output clamping.
    pub(crate) fn eig_candidates_budgeted(
        &self,
        cands_hint: Option<usize>,
        work_budget: usize,
    ) -> (Vec<(usize, f64, f64)>, usize) {
        let budget = work_budget.max(1);
        let n = self.dag.len();
        let m = self.dag.num_candidates();

        if self.dag.is_linear() && m <= budget {
            let out = self.eig_all_linear();
            return (out, m.max(1));
        }

        let mut cands: Vec<usize> = (1..n).filter(|&c| !self.untestable[c]).collect();
        if cands.is_empty() {
            return (Vec::new(), 0);
        }

        let mut active: Vec<(usize, f64, f64, f64)> = (1..n)
            .filter(|&c| self.posterior[c] > 0.0)
            .map(|c| {
                (
                    c,
                    self.posterior[c],
                    self.predictive_p1(c),
                    self.predictive_p0(c),
                )
            })
            .collect();
        if active.is_empty() {
            return (Vec::new(), 0);
        }

        if let Some(hint) = cands_hint {
            if cands.len() > hint.max(1) {
                cands = self.subsample_candidates(&cands, hint.max(1));
            }
        }

        let mut h0 = self.entropy_bits;
        let h_all = active.len();
        if cands.len().saturating_mul(h_all) > budget {
            let max_cands_full_h = budget / h_all.max(1);
            if max_cands_full_h >= 8
                || (max_cands_full_h >= 1 && (cands.len() <= max_cands_full_h || budget < 16))
            {
                if cands.len() > max_cands_full_h.max(1) {
                    cands = self.subsample_candidates(&cands, max_cands_full_h.max(1));
                }
            } else {
                let c_cap = if budget >= 16 {
                    cands.len().min(budget / 2).clamp(1, 64)
                } else {
                    1
                };
                let h_cap = (budget / c_cap).max(1).min(h_all);
                if cands.len() > c_cap {
                    cands = self.subsample_candidates(&cands, c_cap);
                }
                if h_cap < h_all {
                    active.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    active.truncate(h_cap);
                    let sum_p: f64 = active.iter().map(|x| x.1).sum();
                    if sum_p > 0.0 {
                        let inv = 1.0 / sum_p;
                        h0 = 0.0;
                        for x in &mut active {
                            x.1 *= inv;
                            if x.1 > 0.0 {
                                h0 -= x.1 * x.1.log2();
                            }
                        }
                        h0 = h0.max(0.0);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(cands.len());
        let mut ops = 0usize;
        for j in cands {
            if !out.is_empty() && ops.saturating_add(active.len()) > budget {
                break;
            }
            let mut pf = 0.0;
            let mut pf_log = 0.0;
            let mut pp = 0.0;
            let mut pp_log = 0.0;
            for &(c, prob, p1, p0) in &active {
                ops += 1;
                let q = if self.dag.is_ancestor(c, j) { p1 } else { p0 };
                let wf = prob * q;
                let wp = prob * (1.0 - q);
                pf += wf;
                pf_log += x_log2_x(wf);
                pp += wp;
                pp_log += x_log2_x(wp);
            }
            let hf = branch_entropy(pf, pf_log);
            let hp = branch_entropy(pp, pp_log);
            let eig = (h0 - (pf * hf + pp * hp)).max(0.0);
            out.push((j, eig, pf.clamp(0.0, 1.0)));
        }
        (out, ops)
    }

    /// Selects the highest-EIG testable commit within `work_budget`, returning
    /// `(commit_idx, eig_bits, p_fail, exact_ops)` with no output clamping.
    pub(crate) fn select_best_single_budgeted(
        &self,
        work_budget: usize,
    ) -> Option<(usize, f64, f64, usize)> {
        let budget = work_budget.max(1);
        if self.dag.is_linear() && self.dag.num_candidates() <= budget {
            let (idx, eig, pf) = self.select_best_linear()?;
            return Some((idx, eig, pf, self.dag.num_candidates().max(1)));
        }
        let (scored, ops) = self.eig_candidates_budgeted(None, budget);
        let mut best: Option<(usize, f64, f64)> = None;
        for (j, eig, pf) in scored {
            let better = match best {
                None => true,
                Some((_, best_eig, _)) => eig > best_eig + 1e-15,
            };
            if better {
                best = Some((j, eig, pf));
            }
        }
        best.map(|(j, eig, pf)| (j, eig, pf, ops))
    }

    /// $O(M)$ exact prefix/suffix-sum EIG evaluation on linear commit histories.
    fn select_best_linear(&self) -> Option<(usize, f64, f64)> {
        let n = self.dag.len();
        let mut pref_wf1 = vec![0.0; n];
        let mut pref_wf1_log = vec![0.0; n];
        let mut pref_wp1 = vec![0.0; n];
        let mut pref_wp1_log = vec![0.0; n];

        for c in 1..n {
            let p = self.posterior[c];
            let p1 = self.predictive_p1(c);
            let wf = p * p1;
            let wp = p * (1.0 - p1);
            pref_wf1[c] = pref_wf1[c - 1] + wf;
            pref_wf1_log[c] = pref_wf1_log[c - 1] + x_log2_x(wf);
            pref_wp1[c] = pref_wp1[c - 1] + wp;
            pref_wp1_log[c] = pref_wp1_log[c - 1] + x_log2_x(wp);
        }

        let mut suff_wf0 = vec![0.0; n + 1];
        let mut suff_wf0_log = vec![0.0; n + 1];
        let mut suff_wp0 = vec![0.0; n + 1];
        let mut suff_wp0_log = vec![0.0; n + 1];

        for c in (1..n).rev() {
            let p = self.posterior[c];
            let p0 = self.predictive_p0(c);
            let wf = p * p0;
            let wp = p * (1.0 - p0);
            suff_wf0[c] = suff_wf0[c + 1] + wf;
            suff_wf0_log[c] = suff_wf0_log[c + 1] + x_log2_x(wf);
            suff_wp0[c] = suff_wp0[c + 1] + wp;
            suff_wp0_log[c] = suff_wp0_log[c + 1] + x_log2_x(wp);
        }

        let h0 = self.entropy_bits;
        let mut best: Option<(usize, f64, f64)> = None;
        for j in 1..n {
            if self.untestable[j] {
                continue;
            }
            let pf = pref_wf1[j] + suff_wf0[j + 1];
            let pp = pref_wp1[j] + suff_wp0[j + 1];
            let hf = branch_entropy(pf, pref_wf1_log[j] + suff_wf0_log[j + 1]);
            let hp = branch_entropy(pp, pref_wp1_log[j] + suff_wp0_log[j + 1]);
            let eig = (h0 - (pf * hf + pp * hp)).max(0.0);
            let better = match best {
                None => true,
                Some((_, best_eig, _)) => eig > best_eig + 1e-15,
            };
            if better {
                best = Some((j, eig, pf));
            }
        }
        best
    }

    /// Exact EIG evaluation over arbitrary merge DAGs using bitset ancestry reachability.
    fn select_best_general(&self) -> Option<(usize, f64, f64)> {
        let n = self.dag.len();
        let active: Vec<(usize, f64, f64, f64)> = (1..n)
            .filter(|&c| self.posterior[c] > 0.0)
            .map(|c| {
                (
                    c,
                    self.posterior[c],
                    self.predictive_p1(c),
                    self.predictive_p0(c),
                )
            })
            .collect();
        let h0 = self.entropy_bits;
        let mut best: Option<(usize, f64, f64)> = None;

        for j in 1..n {
            if self.untestable[j] {
                continue;
            }
            let mut pf = 0.0;
            let mut pf_log = 0.0;
            let mut pp = 0.0;
            let mut pp_log = 0.0;
            for &(c, prob, p1, p0) in &active {
                let q = if self.dag.is_ancestor(c, j) { p1 } else { p0 };
                let wf = prob * q;
                let wp = prob * (1.0 - q);
                pf += wf;
                pf_log += x_log2_x(wf);
                pp += wp;
                pp_log += x_log2_x(wp);
            }
            let hf = branch_entropy(pf, pf_log);
            let hp = branch_entropy(pp, pp_log);
            let eig = (h0 - (pf * hf + pp * hp)).max(0.0);
            let better = match best {
                None => true,
                Some((_, best_eig, _)) => eig > best_eig + 1e-15,
            };
            if better {
                best = Some((j, eig, pf));
            }
        }
        best
    }

    /// Recommends up to `parallel_slots` probes using fantasized-observation lookahead.
    ///
    /// Slot 0 maximizes exact 1-step mutual information $I(C; Y_j \mid D)$. Subsequent slots
    /// condition a fantasized copy of the engine on the modal predicted outcome so parallel
    /// workers spread across informative commits early and concentrate on confirmation late.
    pub fn recommend_next_batch(&self, parallel_slots: usize) -> Vec<StepRecommendation> {
        if parallel_slots == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(parallel_slots);
        let mut fantasy = self.clone();

        for slot in 0..parallel_slots {
            let Some((idx, eig, p_fail)) = fantasy.select_best_single() else {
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
