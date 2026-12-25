//! Index-free SPARTA (Sparse Parameter Averaging) codec using O(k) deterministic coprime-stride masks.
//!
//! Zero coordinate indices are transmitted over the WAN — peers derive the identical rotating
//! coordinate subset from `BLAKE3(seed, fragment_id, round_id)` and transmit ONLY BF16 values!

use anyhow::{bail, Result};
use half::bf16;

pub struct SpartaCodec {
    pub ratio: f32,
    pub seed: u64,
}

impl SpartaCodec {
    pub fn new(ratio: f32, seed: u64) -> Self {
        Self {
            ratio: ratio.clamp(1e-5, 0.5),
            seed,
        }
    }

    pub fn indices_for(&self, numel: usize, fragment_id: usize, round_id: u64) -> Vec<usize> {
        if numel == 0 {
            return Vec::new();
        }
        let k = ((numel as f32 * self.ratio).ceil() as usize).clamp(1, numel);
        if k >= numel {
            return (0..numel).collect();
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.seed.to_le_bytes());
        hasher.update(&(fragment_id as u64).to_le_bytes());
        hasher.update(&round_id.to_le_bytes());
        let h = hasher.finalize();
        let bytes = h.as_bytes();
        let start = (u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize) % numel;
        let mut step = ((u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize) % (numel - 1).max(1)) + 1;
        while gcd(step, numel) != 1 {
            step = (step + 1) % numel;
            if step == 0 {
                step = 1;
            }
        }
        (0..k).map(|i| (start + i.wrapping_mul(step)) % numel).collect()
    }

    /// Pack `[8B numel][4B frag_id][8B round_id][k * 2B bf16 values]` — zero index overhead!
    pub fn extract_bytes(&self, flat_weights: &[f32], fragment_id: usize, round_id: u64) -> Vec<u8> {
        let idx = self.indices_for(flat_weights.len(), fragment_id, round_id);
        let mut out = Vec::with_capacity(20 + idx.len() * 2);
        out.extend_from_slice(&(flat_weights.len() as u64).to_le_bytes());
        out.extend_from_slice(&(fragment_id as u32).to_le_bytes());
        out.extend_from_slice(&round_id.to_le_bytes());
        for i in idx {
            let bits = bf16::from_f32(flat_weights[i]).to_bits();
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    pub fn decode_bytes(&self, raw: &[u8]) -> Result<(usize, u64, Vec<usize>, Vec<f32>)> {
        if raw.len() < 20 {
            bail!("truncated SPARTA payload");
        }
        let numel = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let fid = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let rid = u64::from_le_bytes(raw[12..20].try_into().unwrap());
        let idx = self.indices_for(numel, fid, rid);
        let expected_bytes = 20 + idx.len() * 2;
        if raw.len() != expected_bytes {
            bail!("SPARTA length mismatch: expected {expected_bytes}, got {}", raw.len());
        }
        let vals: Vec<f32> = raw[20..]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        Ok((fid, rid, idx, vals))
    }

    /// Blend one or more peer SPARTA slices into `local_weights` in-place to prevent LMC basin drift.
    pub fn blend_inplace(
        &self,
        local_weights: &mut [f32],
        peer_payloads: &[(&[u8], f32)],
        local_weight: f32,
        mix_gamma: f32,
    ) -> Result<usize> {
        if peer_payloads.is_empty() {
            return Ok(0);
        }
        let mut blended = 0usize;
        for &(raw, pw) in peer_payloads {
            let (_, _, idx, vals) = self.decode_bytes(raw)?;
            let denom = (local_weight + pw).max(1e-9);
            for (pos, v) in idx.into_iter().zip(vals.into_iter()) {
                if pos < local_weights.len() {
                    let cur = local_weights[pos];
                    let avg = (cur * local_weight + v * pw) / denom;
                    local_weights[pos] = (1.0 - mix_gamma) * cur + mix_gamma * avg;
                }
            }
            blended += 1;
        }
        Ok(blended)
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}
