//! Git repository DAG extraction and isolated ephemeral worktree pool.

pub mod dag;
pub mod worktree_pool;

pub use dag::{load_commit_dag, validate_oid, validate_rev_arg, GitError};
pub use worktree_pool::WorktreePool;
