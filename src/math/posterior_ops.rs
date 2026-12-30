//! Untestable-commit selection masking, equivalence-class convergence, and predictive queries.

use super::posterior::PosteriorEngine;
use super::prior::PosteriorError;

impl PosteriorEngine {
    /// Marks `commit_idx` untestable (`exit 125`) so future probes skip it while keeping its
    /// hypothesis and any prior observations intact in the posterior.
    ///
    /// Returns `Err(PosteriorError::AllCandidatesUntestable)` once every candidate in `1..=M`
    /// has been marked untestable.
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
        self.refresh_map_equivalence_class();
        Ok(())
    }

    /// Returns `true` if commit `j` can distinguish ancestors from non-ancestors
    /// (either still testable or already directly observed).
    #[inline]
    pub(crate) fn is_distinguishable_probe(&self, j: usize) -> bool {
        !self.untestable[j] || self.fails[j] > 0 || self.passes[j] > 0
    }

    fn same_probe_descendants(&self, a: usize, b: usize, probes: &[usize]) -> bool {
        probes
            .iter()
            .all(|&j| self.dag.is_ancestor(a, j) == self.dag.is_ancestor(b, j))
    }

    /// Recomputes the MAP representative and combined equivalence-class posterior mass.
    pub(crate) fn refresh_map_equivalence_class(&mut self) {
        let n = self.dag.len();
        if self.untestable_count == 0 {
            let (mut best_c, mut best_p) = (1, -1.0);
            for (c, &p) in self.posterior.iter().enumerate().skip(1) {
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
            }
            self.map_idx = best_c;
            self.map_class_prob = best_p;
            return;
        }

        if self.dag.is_linear() {
            let (mut best_rep, mut best_mass) = (1, -1.0);
            let mut acc = 0.0;
            for c in 1..n {
                acc += self.posterior[c];
                if self.is_distinguishable_probe(c) || c + 1 == n {
                    if acc > best_mass {
                        best_mass = acc;
                        best_rep = c;
                    }
                    acc = 0.0;
                }
            }
            self.map_idx = best_rep;
            self.map_class_prob = best_mass;
            return;
        }

        let probes: Vec<usize> = (1..n)
            .filter(|&j| self.is_distinguishable_probe(j))
            .collect();
        let mut class_mass = self.posterior.clone();
        for u in 1..n {
            if self.is_distinguishable_probe(u) || self.posterior[u] <= 0.0 {
                continue;
            }
            let mut merged_into = None;
            for v in 1..n {
                if self.is_distinguishable_probe(v)
                    && self.pooled_f_ge[v] == self.pooled_f_ge[u]
                    && self.pooled_s_ge[v] == self.pooled_s_ge[u]
                    && (self.posterior[v] - self.posterior[u]).abs() <= 1e-12
                    && self.same_probe_descendants(u, v, &probes)
                {
                    merged_into = Some(v);
                    break;
                }
            }
            if merged_into.is_none() {
                for (w, &mass) in class_mass.iter().enumerate().take(u).skip(1) {
                    if !self.is_distinguishable_probe(w)
                        && mass > 0.0
                        && self.pooled_f_ge[w] == self.pooled_f_ge[u]
                        && self.pooled_s_ge[w] == self.pooled_s_ge[u]
                        && (self.posterior[w] - self.posterior[u]).abs() <= 1e-12
                        && self.same_probe_descendants(u, w, &probes)
                    {
                        merged_into = Some(w);
                        break;
                    }
                }
            }
            if let Some(rep) = merged_into {
                class_mass[rep] += self.posterior[u];
                class_mass[u] = 0.0;
            }
        }
        let (mut best_rep, mut best_mass) = (1, -1.0);
        for (c, &m) in class_mass.iter().enumerate().skip(1) {
            if m > best_mass {
                best_mass = m;
                best_rep = c;
            }
        }
        self.map_idx = best_rep;
        self.map_class_prob = best_mass;
    }

    /// Returns all commits observationally indistinguishable from `commit_idx` under the
    /// current `untestable` mask and recorded observations (including `commit_idx`).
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

    /// Posterior-predictive failure probability $\hat{p}_{1,c}(D)$ for descendants of `c`.
    #[inline]
    pub fn predictive_p1(&self, c: usize) -> f64 {
        let (f_ge, s_ge) = (self.pooled_f_ge[c] as f64, self.pooled_s_ge[c] as f64);
        (self.prior.culprit_alpha + f_ge)
            / (self.prior.culprit_alpha + self.prior.culprit_beta + f_ge + s_ge)
    }

    /// Posterior-predictive failure probability $\hat{p}_{0,c}(D)$ for non-descendants of `c`.
    #[inline]
    pub fn predictive_p0(&self, c: usize) -> f64 {
        match self.prior.background_noise {
            None => 0.0,
            Some((a0, b0)) => {
                let f_no = (self.total_fails - self.pooled_f_ge[c]) as f64;
                let s_no = (self.total_passes - self.pooled_s_ge[c]) as f64;
                (a0 + f_no) / (a0 + b0 + f_no + s_no)
            }
        }
    }

    /// Returns the top `k` culprit candidates sorted descending by posterior probability.
    pub fn top_k_credible(&self, k: usize) -> Vec<(usize, f64)> {
        let mut ranked: Vec<(usize, f64)> = (1..self.dag.len())
            .filter(|&c| self.posterior[c] > 0.0)
            .map(|c| (c, self.posterior[c]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }
}
