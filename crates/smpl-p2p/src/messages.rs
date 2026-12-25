//! Typed wire messages for BitTorrent swarming, Kademlia discovery, GossipSub, and HG-SGD hyperedges.

use serde::{Deserialize, Serialize};
use smpl_core::{CheckpointManifest, PeerRole, SwarmManifest};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpdateKind {
    Weights,
    PseudoGrad,
    SmpcShare,
}

/// Control-plane messages broadcast over GossipSub on topic `smpl/v2/<swarm_id>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GossipMessage {
    /// Periodic peer heartbeat & capability/health advertisement.
    Presence {
        peer_id: String,
        alias: String,
        role: PeerRole,
        region: String,
        datacenter: String,
        eval_loss: Option<f64>,
        tokens_processed: u64,
        fragment_versions: HashMap<usize, u64>,
        listen_addrs: Vec<String>,
    },
    /// BitTorrent-style announcement of a newly seeded BLAKE3-verified fragment checkpoint head.
    HeadAnnounce {
        peer_id: String,
        manifest: CheckpointManifest,
    },
    /// Witness/Verifier signed validation quality attestation.
    EvalAttestation {
        verifier_peer_id: String,
        fragment_root_hash: String,
        val_loss: f64,
        step: u64,
    },
}

/// Binary request-response RPCs over multiplexed QUIC / Yamux streams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SmplRequest {
    GetManifest,
    GetHeads,
    GetPiece {
        piece_hash: String,
    },
    GetFragmentSnapshot {
        fragment_id: usize,
    },
    ProposeHyperedge {
        session_id: String,
        origin_id: String,
        member_ids: Vec<String>,
        fragment_id: usize,
        round_id: u64,
        origin_version: u64,
        origin_eval_loss: Option<f64>,
    },
    SubmitUpdate {
        session_id: String,
        origin_id: String,
        member_ids: Vec<String>,
        fragment_id: usize,
        round_id: u64,
        update_kind: UpdateKind,
        tokens: u64,
        version: u64,
        eval_loss: Option<f64>,
        /// Lineage identifier for anti-collapse effective-population tracking.
        lineage_id: String,
        payload: Vec<u8>,
        sparta_payload: Vec<u8>,
    },
    SpartaGossip {
        fragment_id: usize,
        round_id: u64,
        tokens: u64,
        payload: Vec<u8>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SmplResponse {
    Manifest(Option<SwarmManifest>),
    Heads(HashMap<usize, CheckpointManifest>),
    Piece {
        piece_hash: String,
        data: Option<Vec<u8>>,
    },
    FragmentSnapshot {
        fragment_id: usize,
        version: u64,
        payload: Option<Vec<u8>>,
    },
    ProposalReply {
        accepted: bool,
        reason: Option<String>,
        fragment_version: u64,
        eval_loss: Option<f64>,
    },
    Ack {
        ok: bool,
    },
    Error(String),
}
