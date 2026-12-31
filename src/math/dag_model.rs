//! Topological commit DAG and bitset reachability matrix.

use std::fmt;

/// Maximum commit count supported for general bitset DAGs (~50 MiB reachability table).
pub const MAX_GENERAL_DAG_NODES: usize = 20_000;
/// Maximum commit count supported for linear chains.
pub const MAX_LINEAR_NODES: usize = 250_000;

/// Errors returned when constructing or validating a [`CommitDag`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagError {
    EmptyRange,
    LengthMismatch { oids: usize, parents: usize },
    NonTopologicalEdge { child: usize, parent: usize },
    GraphTooLarge { nodes: usize, max_nodes: usize },
}

impl fmt::Display for DagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRange => write!(f, "commit range must contain at least one candidate"),
            Self::LengthMismatch { oids, parents } => {
                write!(f, "oids length ({oids}) != parents length ({parents})")
            }
            Self::NonTopologicalEdge { child, parent } => {
                write!(
                    f,
                    "parent {parent} must precede child {child} topologically"
                )
            }
            Self::GraphTooLarge { nodes, max_nodes } => {
                write!(
                    f,
                    "commit DAG has {nodes} nodes, exceeding limit {max_nodes}"
                )
            }
        }
    }
}

impl std::error::Error for DagError {}

/// Topologically ordered commit graph: index `0` is known-good, `1..=M` are culprit candidates.
#[derive(Clone, Debug)]
pub struct CommitDag {
    oids: Vec<String>,
    parents: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
    is_linear: bool,
    words_per_node: usize,
    ancestors: Vec<u64>,
}

impl CommitDag {
    pub fn linear(num_candidates: usize) -> Result<Self, DagError> {
        if num_candidates == 0 {
            return Err(DagError::EmptyRange);
        }
        let nodes = num_candidates + 1;
        if nodes > MAX_LINEAR_NODES {
            return Err(DagError::GraphTooLarge {
                nodes,
                max_nodes: MAX_LINEAR_NODES,
            });
        }
        let oids = (0..nodes).map(|i| format!("{i:040x}")).collect();
        let parents = (0..nodes)
            .map(|i| if i == 0 { vec![] } else { vec![i - 1] })
            .collect();
        let children = (0..nodes)
            .map(|i| if i + 1 < nodes { vec![i + 1] } else { vec![] })
            .collect();
        Ok(Self {
            oids,
            parents,
            children,
            is_linear: true,
            words_per_node: 0,
            ancestors: Vec::new(),
        })
    }

    pub fn from_parents(oids: Vec<String>, parents: Vec<Vec<usize>>) -> Result<Self, DagError> {
        Self::build(oids, parents, false)
    }

    pub fn from_parents_force_general(
        oids: Vec<String>,
        parents: Vec<Vec<usize>>,
    ) -> Result<Self, DagError> {
        Self::build(oids, parents, true)
    }

    fn build(
        oids: Vec<String>,
        parents: Vec<Vec<usize>>,
        force_general: bool,
    ) -> Result<Self, DagError> {
        if oids.len() != parents.len() {
            return Err(DagError::LengthMismatch {
                oids: oids.len(),
                parents: parents.len(),
            });
        }
        let nodes = oids.len();
        if nodes < 2 {
            return Err(DagError::EmptyRange);
        }
        let mut children = vec![Vec::new(); nodes];
        let mut is_linear = !force_general;
        for (child, plist) in parents.iter().enumerate() {
            if child == 0 {
                if !plist.is_empty() {
                    return Err(DagError::NonTopologicalEdge {
                        child,
                        parent: plist[0],
                    });
                }
            } else if plist.len() != 1 || plist[0] != child - 1 {
                is_linear = false;
            }
            for &p in plist {
                if p >= child {
                    return Err(DagError::NonTopologicalEdge { child, parent: p });
                }
                children[p].push(child);
            }
        }
        if is_linear {
            if nodes > MAX_LINEAR_NODES {
                return Err(DagError::GraphTooLarge {
                    nodes,
                    max_nodes: MAX_LINEAR_NODES,
                });
            }
            return Ok(Self {
                oids,
                parents,
                children,
                is_linear: true,
                words_per_node: 0,
                ancestors: Vec::new(),
            });
        }
        if nodes > MAX_GENERAL_DAG_NODES {
            return Err(DagError::GraphTooLarge {
                nodes,
                max_nodes: MAX_GENERAL_DAG_NODES,
            });
        }
        let words_per_node = nodes.div_ceil(64);
        let mut ancestors = vec![0u64; nodes * words_per_node];
        for node in 0..nodes {
            let base = node * words_per_node;
            ancestors[base + (node / 64)] |= 1u64 << (node % 64);
            for &p in &parents[node] {
                let p_base = p * words_per_node;
                for w in 0..words_per_node {
                    ancestors[base + w] |= ancestors[p_base + w];
                }
            }
        }
        Ok(Self {
            oids,
            parents,
            children,
            is_linear: false,
            words_per_node,
            ancestors,
        })
    }

    pub fn len(&self) -> usize {
        self.oids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.oids.is_empty()
    }
    pub fn num_candidates(&self) -> usize {
        self.oids.len().saturating_sub(1)
    }
    pub fn is_linear(&self) -> bool {
        self.is_linear
    }
    pub fn oid(&self, idx: usize) -> &str {
        &self.oids[idx]
    }
    pub fn oids(&self) -> &[String] {
        &self.oids
    }
    pub fn parents(&self, idx: usize) -> &[usize] {
        &self.parents[idx]
    }
    pub fn children(&self, idx: usize) -> &[usize] {
        &self.children[idx]
    }

    /// Returns `true` iff `ancestor` is an ancestor of `descendant` (reflexive).
    #[inline]
    pub fn is_ancestor(&self, ancestor: usize, descendant: usize) -> bool {
        if ancestor == descendant {
            return true;
        }
        if ancestor > descendant {
            return false;
        }
        if self.is_linear {
            return true;
        }
        let word = self.ancestors[descendant * self.words_per_node + (ancestor / 64)];
        (word & (1u64 << (ancestor % 64))) != 0
    }

    #[inline]
    pub(crate) fn words_per_node(&self) -> usize {
        self.words_per_node
    }

    #[inline]
    pub(crate) fn ancestors_words(&self, node: usize) -> &[u64] {
        let base = node * self.words_per_node;
        &self.ancestors[base..base + self.words_per_node]
    }
}
