//! Unified BitTorrent-Style HG-SGD Swarm Engine supporting `Trainer`, `Seeder` (no GPU),
//! and `Verifier` roles with seamless dynamic join/leave/churn over libp2p QUIC + Kademlia DHT.

pub mod node;

pub use node::{SmplNode, SwarmNodeHandle};
