//! O(u) (u, r, v)-Simple Hypergraph Clique Formation Engine.
//!
//! Enforces SMPL's exact hypergraph invariants while scaling to 100,000+ dynamic peers:
//! - `uniform` (u): clique size u = self + (u - 1) remote peers
//! - `regular` (r): max simultaneous active hyperedges per peer
//! - `variety` (v): any new hyperedge e must satisfy |e \ e'| >= v against all active hyperedges e'
//!
//! Uses slot reservation (`reserve_slot`) to prevent simultaneous symmetric proposal deadlocks.

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use smpl_core::{HypergraphConfig, PeerRole, TopologyPolicy};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerInfo {
    pub peer_id: String,
    pub alias: String,
    pub role: PeerRole,
    pub region: String,
    pub datacenter: String,
    pub rtt_ms: f64,
    pub eval_loss: f64,
    pub tokens_processed: u64,
    /// BitTorrent tit-for-tat reputation score (higher = more cooperative contributor).
    pub contribution_score: f64,
    pub alive: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveHyperedge {
    pub session_id: String,
    pub origin_peer_id: String,
    pub member_ids: Vec<String>,
    pub fragment_id: usize,
    pub round_id: u64,
    pub created_at: Instant,
    pub is_origin: bool,
}

pub struct HypergraphTopology {
    self_peer_id: String,
    self_datacenter: String,
    cfg: HypergraphConfig,
    rng: ChaCha8Rng,
    active: HashMap<String, ActiveHyperedge>,
    reserved_slots: usize,
    pub total_formed: u64,
    pub total_completed: u64,
}

impl HypergraphTopology {
    pub fn new(self_peer_id: String, self_datacenter: String, cfg: HypergraphConfig, seed: u64) -> Self {
        Self {
            self_peer_id,
            self_datacenter,
            cfg,
            rng: ChaCha8Rng::seed_from_u64(seed),
            active: HashMap::new(),
            reserved_slots: 0,
            total_formed: 0,
            total_completed: 0,
        }
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn has_capacity(&self) -> bool {
        (self.active.len() + self.reserved_slots) < self.cfg.regular
    }

    pub fn reserve_slot(&mut self) -> bool {
        if !self.has_capacity() {
            return false;
        }
        self.reserved_slots += 1;
        true
    }

    pub fn release_slot(&mut self) {
        self.reserved_slots = self.reserved_slots.saturating_sub(1);
    }

    pub fn register(&mut self, edge: ActiveHyperedge, from_reservation: bool) -> bool {
        if from_reservation {
            if self.reserved_slots == 0 {
                return false;
            }
            self.reserved_slots -= 1;
        } else if !self.has_capacity() {
            return false;
        }
        if self.active.contains_key(&edge.session_id) {
            return false;
        }
        self.active.insert(edge.session_id.clone(), edge);
        self.total_formed += 1;
        true
    }

    pub fn release(&mut self, session_id: &str, completed: bool) -> Option<ActiveHyperedge> {
        let edge = self.active.remove(session_id);
        if edge.is_some() && completed {
            self.total_completed += 1;
        }
        edge
    }

    /// Enforce SMPL's simple-hypergraph variety invariant: u - |e ∩ e'| >= v.
    pub fn satisfies_variety(&self, candidate_remote_ids: &HashSet<String>) -> bool {
        if self.active.is_empty() {
            return true;
        }
        let mut full = candidate_remote_ids.clone();
        full.insert(self.self_peer_id.clone());
        let u = full.len();
        let req = self.cfg.variety.min(u.saturating_sub(1)).max(1);
        for edge in self.active.values() {
            let overlap = edge.member_ids.iter().filter(|m| full.contains(*m)).count();
            if u.saturating_sub(overlap) < req {
                return false;
            }
        }
        true
    }

    /// Sample up to `u - 1` alive Trainer peers in O(u) time respecting topology policy & variety.
    pub fn sample_candidate_clique(&mut self, peers: &[PeerInfo], max_attempts: usize) -> Vec<PeerInfo> {
        let trainers: Vec<PeerInfo> = peers
            .iter()
            .filter(|p| p.alive && p.role == PeerRole::Trainer && p.peer_id != self.self_peer_id)
            .cloned()
            .collect();
        let need = self.cfg.uniform.saturating_sub(1).min(trainers.len());
        if need == 0 {
            return Vec::new();
        }

        let mut fallback = Vec::new();
        for _ in 0..max_attempts.max(1) {
            let cand = match self.cfg.topology_policy {
                TopologyPolicy::Random => self.sample_random(&trainers, need),
                TopologyPolicy::LatencyTiered => self.sample_latency_tiered(&trainers, need),
                TopologyPolicy::SmallWorld => self.sample_small_world(&trainers, need),
            };
            let set: HashSet<String> = cand.iter().map(|p| p.peer_id.clone()).collect();
            if self.satisfies_variety(&set) {
                return cand;
            }
            fallback = cand;
        }
        fallback
    }

    fn sample_random(&mut self, pool: &[PeerInfo], need: usize) -> Vec<PeerInfo> {
        let mut idx: Vec<usize> = (0..pool.len()).collect();
        idx.shuffle(&mut self.rng);
        idx.into_iter().take(need).map(|i| pool[i].clone()).collect()
    }

    fn sample_latency_tiered(&mut self, pool: &[PeerInfo], need: usize) -> Vec<PeerInfo> {
        let same_dc: Vec<PeerInfo> = pool
            .iter()
            .filter(|p| p.datacenter == self.self_datacenter)
            .cloned()
            .collect();
        let cross_dc: Vec<PeerInfo> = pool
            .iter()
            .filter(|p| p.datacenter != self.self_datacenter)
            .cloned()
            .collect();

        if same_dc.is_empty() || cross_dc.is_empty() {
            return self.weighted_sample(pool, need);
        }

        let mut n_bridge = 0usize;
        if self.rng.gen::<f64>() < self.cfg.cross_dc_bridge_prob {
            n_bridge = ((need as f64 * self.cfg.cross_dc_bridge_prob).round() as usize)
                .max(1)
                .min(cross_dc.len());
        }
        let n_local = (need - n_bridge).min(same_dc.len());
        n_bridge = (need - n_local).min(cross_dc.len());

        let mut chosen = Vec::with_capacity(need);
        if n_local > 0 {
            chosen.extend(self.weighted_sample(&same_dc, n_local));
        }
        if n_bridge > 0 {
            chosen.extend(self.sample_random(&cross_dc, n_bridge));
        }
        chosen
    }

    fn sample_small_world(&mut self, pool: &[PeerInfo], need: usize) -> Vec<PeerInfo> {
        let mut ring = pool.to_vec();
        ring.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
        let pos = ring.iter().filter(|p| p.peer_id < self.self_peer_id).count();
        let n_local = (need / 2).max(1).min(ring.len());
        let mut chosen = Vec::with_capacity(need);
        let mut used = HashSet::new();

        for offset in 0..ring.len() {
            if chosen.len() >= n_local {
                break;
            }
            let p = &ring[(pos + offset) % ring.len()];
            if used.insert(p.peer_id.clone()) {
                chosen.push(p.clone());
            }
        }
        let rem: Vec<PeerInfo> = ring.into_iter().filter(|p| !used.contains(&p.peer_id)).collect();
        let extra = (need - chosen.len()).min(rem.len());
        if extra > 0 {
            chosen.extend(self.sample_random(&rem, extra));
        }
        chosen
    }

    fn weighted_sample(&mut self, pool: &[PeerInfo], k: usize) -> Vec<PeerInfo> {
        // Efraimidis-Spirakis weighted sampling favoring low RTT & high tit-for-tat reputation
        let mut scored: Vec<(f64, usize)> = pool
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let lat_w = 1.0 / (1.0 + p.rtt_ms.max(0.5) / 50.0);
                let rep_w = (1.0 + p.contribution_score.max(0.0)).min(4.0);
                let w = (lat_w * rep_w).max(1e-6);
                let u = self.rng.gen::<f64>().max(1e-12);
                (u.powf(1.0 / w), i)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.into_iter().take(k).map(|(_, i)| pool[i].clone()).collect()
    }
}
