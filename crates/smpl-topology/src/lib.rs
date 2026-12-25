//! Scalable O(u) (u, r, v)-Simple Hypergraph Topology Engine + Monte Carlo Mixing & Collapse Simulator.

pub mod hypergraph;
pub mod simulator;

pub use hypergraph::{ActiveHyperedge, HypergraphTopology, PeerInfo};
pub use simulator::{CollapseSimReport, SelectionPolicySim, SimulationReport, simulate_collapse, simulate_hypergraph};
