//! BitTorrent-style content-addressed computation & dataset piece engine.
//!
//! Enables anyone to join, seed (even without a GPU), or leave training swarms seamlessly:
//! - `PieceStore`: BLAKE3-verified content-addressed disk/memory store for checkpoint fragments & TB data shards
//! - `Bitfield`: Compact piece availability bitset exchanged among swarm peers
//! - `RarestFirstScheduler`: Parallel piece download scheduler prioritizing rarest pieces across seeders
//! - `TitForTatChoker`: Compute- and bandwidth-aware unchoking (rewards both seeding bytes AND gradient work!)

pub mod bitfield;
pub mod scheduler;
pub mod store;
pub mod tit_for_tat;

pub use bitfield::Bitfield;
pub use scheduler::{PieceAssignment, RarestFirstScheduler};
pub use store::{PieceRecord, PieceStore};
pub use tit_for_tat::{PeerLedger, TitForTatChoker};
