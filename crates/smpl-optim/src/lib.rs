//! Outer hyperedge optimization, Closed-Loop Anti-Collapse Diversity & Modern PBT Controller,
//! asynchronous staleness compensation, Byzantine-resilient aggregation, and exact fixed-point SMPC.

pub mod diversity;
pub mod outer;
pub mod security;
pub mod staleness;

pub use diversity::{
    CliqueDiversityMetrics, DiversityController, PbtDecision, compute_boltzmann_weights,
    compute_diversity_metrics,
};
pub use outer::FragmentOuterOptimizer;
pub use security::{AdditiveSecretSharing, FilterReport, aggregate_byzantine_safe};
pub use staleness::{StalenessCompensator, StalenessResult};
