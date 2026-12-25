//! Compute- and bandwidth-aware BitTorrent Tit-for-Tat unchoker with optimistic unchoking.
//!
//! Prevents free-riding in permissionless swarms by scoring peers on BOTH:
//! - Verified bytes seeded to us (BitTorrent upload reciprocity)
//! - Verified tokens / gradient updates contributed in shared hyperedges

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PeerLedger {
    pub bytes_received_from: u64,
    pub bytes_sent_to: u64,
    pub verified_tokens_contributed: u64,
    pub rejected_updates: u64,
}

impl PeerLedger {
    pub fn reciprocity_score(&self) -> f64 {
        let mb_in = (self.bytes_received_from as f64) / 1e6;
        let ktok = (self.verified_tokens_contributed as f64) / 1e3;
        let penalty = 1.0 / (1.0 + (self.rejected_updates as f64) * 3.0);
        (mb_in + 0.5 * ktok) * penalty
    }
}

pub struct TitForTatChoker {
    unchoke_slots: usize,
    ledgers: HashMap<String, PeerLedger>,
    optimistic_peer: Option<String>,
}

impl TitForTatChoker {
    pub fn new(unchoke_slots: usize) -> Self {
        Self {
            unchoke_slots: unchoke_slots.max(2),
            ledgers: HashMap::new(),
            optimistic_peer: None,
        }
    }

    pub fn record_download(&mut self, peer_id: &str, bytes: u64) {
        self.ledgers.entry(peer_id.to_string()).or_default().bytes_received_from += bytes;
    }

    pub fn record_upload(&mut self, peer_id: &str, bytes: u64) {
        self.ledgers.entry(peer_id.to_string()).or_default().bytes_sent_to += bytes;
    }

    pub fn record_verified_gradient(&mut self, peer_id: &str, tokens: u64) {
        self.ledgers
            .entry(peer_id.to_string())
            .or_default()
            .verified_tokens_contributed += tokens;
    }

    pub fn record_byzantine_reject(&mut self, peer_id: &str) {
        self.ledgers.entry(peer_id.to_string()).or_default().rejected_updates += 1;
    }

    pub fn score(&self, peer_id: &str) -> f64 {
        self.ledgers.get(peer_id).map(|l| l.reciprocity_score()).unwrap_or(0.0)
    }

    /// Select top `(unchoke_slots - 1)` reciprocal contributors + 1 optimistic unchoke for newcomers.
    pub fn compute_unchoked(&mut self, interested_peers: &[String], round_tick: usize) -> HashSet<String> {
        if interested_peers.len() <= self.unchoke_slots {
            return interested_peers.iter().cloned().collect();
        }
        let mut ranked: Vec<(f64, &String)> = interested_peers
            .iter()
            .map(|pid| (self.score(pid), pid))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

        let regular_slots = self.unchoke_slots - 1;
        let mut unchoked: HashSet<String> = ranked
            .iter()
            .take(regular_slots)
            .map(|(_, pid)| (*pid).clone())
            .collect();

        // Optimistic unchoking gives brand-new leechers bandwidth so they can bootstrap and start seeding!
        let remaining: Vec<&String> = ranked.iter().skip(regular_slots).map(|(_, pid)| *pid).collect();
        if !remaining.is_empty() {
            let opt = remaining[round_tick % remaining.len()].clone();
            self.optimistic_peer = Some(opt.clone());
            unchoked.insert(opt);
        }
        unchoked
    }
}
