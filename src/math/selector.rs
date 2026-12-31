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

    /// Computes exact marginal predictive failure probability $P(Y_j = 1 \mid D)$ at commit `j`.
    pub(crate) fn marginal_fail_prob(&self, j: usize) -> f64 {
        let mut pf = 0.0;
        for c in 1..self.dag.len() {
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
        pf.clamp(0.0, 1.0)
    }

    /// Count of active positive-posterior hypotheses for work-budget accounting.
    pub(crate) fn active_hypothesis_count(&self) -> usize {
        self.posterior.iter().skip(1).filter(|&&p| p > 0.0).count()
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
