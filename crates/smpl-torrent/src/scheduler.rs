//! BitTorrent Rarest-First parallel piece scheduler for rapid swarm bootstrap.

use crate::bitfield::Bitfield;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PieceAssignment {
    pub piece_idx: usize,
    pub piece_hash: String,
    pub target_peer_id: String,
}

pub struct RarestFirstScheduler {
    piece_hashes: Vec<String>,
    local: Bitfield,
    in_flight: HashSet<usize>,
    peer_bitfields: HashMap<String, Bitfield>,
}

impl RarestFirstScheduler {
    pub fn new(piece_hashes: Vec<String>, local: Bitfield) -> Self {
        Self {
            piece_hashes,
            local,
            in_flight: HashSet::new(),
            peer_bitfields: HashMap::new(),
        }
    }

    pub fn update_peer_bitfield(&mut self, peer_id: String, bf: Bitfield) {
        self.peer_bitfields.insert(peer_id, bf);
    }

    pub fn mark_downloaded(&mut self, piece_idx: usize) {
        self.in_flight.remove(&piece_idx);
        self.local.set(piece_idx);
    }

    pub fn mark_failed(&mut self, piece_idx: usize) {
        self.in_flight.remove(&piece_idx);
    }

    pub fn is_complete(&self) -> bool {
        self.local.is_complete()
    }

    /// Schedule up to `max_assignments` parallel piece fetches using BitTorrent rarest-first order,
    /// load-balancing across distinct seeders so newcomers saturate aggregate swarm upload bandwidth.
    pub fn next_assignments(&mut self, max_assignments: usize) -> Vec<PieceAssignment> {
        let mut availability: Vec<(usize, Vec<String>)> = Vec::new();
        for idx in 0..self.piece_hashes.len() {
            if self.local.has(idx) || self.in_flight.contains(&idx) {
                continue;
            }
            let mut holders: Vec<String> = self
                .peer_bitfields
                .iter()
                .filter_map(|(pid, bf)| if bf.has(idx) { Some(pid.clone()) } else { None })
                .collect();
            if !holders.is_empty() {
                holders.sort();
                availability.push((idx, holders));
            }
        }
        // Rarest pieces first (smallest holder count)
        availability.sort_by_key(|(idx, h)| (h.len(), *idx));

        let mut peer_load: HashMap<String, usize> = HashMap::new();
        let mut out = Vec::new();
        for (idx, holders) in availability {
            if out.len() >= max_assignments {
                break;
            }
            // Pick the least-loaded seeder holding this rare piece
            let chosen = holders
                .into_iter()
                .min_by_key(|pid| (*peer_load.get(pid).unwrap_or(&0), pid.clone()))
                .unwrap();
            *peer_load.entry(chosen.clone()).or_insert(0) += 1;
            self.in_flight.insert(idx);
            out.push(PieceAssignment {
                piece_idx: idx,
                piece_hash: self.piece_hashes[idx].clone(),
                target_peer_id: chosen,
            });
        }
        out
    }
}
