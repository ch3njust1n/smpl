//! Compact BitTorrent-style piece availability bitfield.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bitfield {
    num_pieces: usize,
    bytes: Vec<u8>,
}

impl Bitfield {
    pub fn empty(num_pieces: usize) -> Self {
        let len = (num_pieces + 7) / 8;
        Self {
            num_pieces,
            bytes: vec![0u8; len],
        }
    }

    pub fn full(num_pieces: usize) -> Self {
        let mut bf = Self::empty(num_pieces);
        for i in 0..num_pieces {
            bf.set(i);
        }
        bf
    }

    pub fn len(&self) -> usize {
        self.num_pieces
    }

    pub fn is_empty(&self) -> bool {
        self.num_pieces == 0
    }

    pub fn has(&self, idx: usize) -> bool {
        if idx >= self.num_pieces {
            return false;
        }
        (self.bytes[idx / 8] & (1 << (idx % 8))) != 0
    }

    pub fn set(&mut self, idx: usize) {
        if idx < self.num_pieces {
            self.bytes[idx / 8] |= 1 << (idx % 8);
        }
    }

    pub fn count_have(&self) -> usize {
        self.bytes.iter().map(|b| b.count_ones() as usize).sum::<usize>().min(self.num_pieces)
    }

    pub fn is_complete(&self) -> bool {
        self.count_have() == self.num_pieces
    }

    pub fn missing_indices(&self) -> Vec<usize> {
        (0..self.num_pieces).filter(|&i| !self.has(i)).collect()
    }
}
