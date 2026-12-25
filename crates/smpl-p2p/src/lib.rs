//! libp2p QUIC + TCP/Noise/Yamux + Kademlia DHT + GossipSub + mDNS + binary streaming RPC transport.

pub mod codec;
pub mod messages;
pub mod node;

pub use messages::{GossipMessage, SmplRequest, SmplResponse, UpdateKind};
pub use node::{IncomingRpc, P2pEvent, P2pHandle, P2pNode};
