//! Byzantine-resilient gradient aggregation (TrimmedMean, Median, CosineKrum) and
//! exact fixed-point int64 modular Additive Secret Sharing (SMPC pairwise mask cancellation).

use anyhow::{bail, Result};
use hmac::{Hmac, Mac};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use smpl_core::{ByzantineFilter, SecurityConfig};
use std::collections::HashMap;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FilterReport {
    pub accepted_peer_ids: Vec<String>,
    pub rejected_peer_ids: Vec<String>,
    pub reasons: HashMap<String, String>,
}

pub fn aggregate_byzantine_safe(
    updates: &HashMap<String, Vec<f32>>,
    weights: &HashMap<String, f32>,
    cfg: &SecurityConfig,
    reference_peer_id: Option<&str>,
) -> Result<(Vec<f32>, FilterReport)> {
    if updates.is_empty() {
        bail!("cannot aggregate empty update set");
    }

    let mut report = FilterReport::default();
    let mut valid: Vec<String> = Vec::new();
    for (pid, vec) in updates {
        if vec.iter().all(|x| x.is_finite()) {
            valid.push(pid.clone());
        } else {
            report.rejected_peer_ids.push(pid.clone());
            report.reasons.insert(pid.clone(), "non_finite".into());
        }
    }
    valid.sort();
    if valid.is_empty() {
        bail!("all updates contained NaN or Inf");
    }

    let d = updates[&valid[0]].len();

    if cfg.byzantine_filter == ByzantineFilter::CosineKrum && valid.len() >= 2 {
        let mut norms: Vec<(String, f64)> = valid
            .iter()
            .map(|pid| {
                let n = updates[pid]
                    .par_iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                (pid.clone(), n)
            })
            .collect();
        let mut norm_vals: Vec<f64> = norms.iter().map(|(_, n)| *n).collect();
        norm_vals.sort_by(|a, b| a.total_cmp(b));
        let med_norm = norm_vals[norm_vals.len() / 2];

        let ref_vec: Vec<f32> = match reference_peer_id.and_then(|r| updates.get(r)) {
            Some(v) if v.iter().all(|x| x.is_finite()) => v.clone(),
            _ => coordinate_median(&valid.iter().map(|k| updates[k].as_slice()).collect::<Vec<_>>(), d),
        };
        let ref_norm = ref_vec
            .par_iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();

        let mut accepted = Vec::new();
        for (pid, n_val) in norms.drain(..) {
            if reference_peer_id == Some(pid.as_str()) {
                accepted.push(pid);
                continue;
            }
            if med_norm > 1e-12 && n_val > (cfg.max_norm_ratio as f64) * med_norm {
                report.rejected_peer_ids.push(pid.clone());
                report.reasons.insert(pid, format!("norm_ratio={:.2}", n_val / med_norm));
                continue;
            }
            if ref_norm > 1e-12 && n_val > 1e-12 {
                let dot: f64 = updates[&pid]
                    .par_iter()
                    .zip(ref_vec.par_iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let cos = dot / (n_val * ref_norm);
                if cos < (cfg.min_cosine_sim as f64) {
                    report.rejected_peer_ids.push(pid.clone());
                    report.reasons.insert(pid, format!("cosine_sim={cos:.3}"));
                    continue;
                }
            }
            accepted.push(pid);
        }
        if !accepted.is_empty() {
            valid = accepted;
        } else {
            valid = vec![reference_peer_id
                .filter(|r| updates.contains_key(*r))
                .unwrap_or(&valid[0])
                .to_string()];
        }
    }

    report.accepted_peer_ids = valid.clone();
    if valid.len() == 1 {
        return Ok((updates[&valid[0]].clone(), report));
    }

    let slices: Vec<&[f32]> = valid.iter().map(|k| updates[k].as_slice()).collect();
    let agg = match cfg.byzantine_filter {
        ByzantineFilter::Median => coordinate_median(&slices, d),
        ByzantineFilter::TrimmedMean => {
            let n = slices.len();
            let trim = ((n as f32) * cfg.trim_ratio) as usize;
            (0..d)
                .into_par_iter()
                .map(|j| {
                    let mut col: Vec<f32> = slices.iter().map(|s| s[j]).collect();
                    col.sort_by(|a, b| a.total_cmp(b));
                    let slice = if trim > 0 && n > 2 * trim {
                        &col[trim..(n - trim)]
                    } else {
                        &col[..]
                    };
                    slice.iter().sum::<f32>() / (slice.len() as f32)
                })
                .collect()
        }
        ByzantineFilter::None | ByzantineFilter::CosineKrum => {
            let ws: Vec<f64> = valid
                .iter()
                .map(|k| weights.get(k).copied().unwrap_or(1.0).max(1e-9) as f64)
                .collect();
            let w_sum: f64 = ws.iter().sum();
            let norm_w: Vec<f32> = ws.into_iter().map(|w| (w / w_sum) as f32).collect();
            (0..d)
                .into_par_iter()
                .map(|j| {
                    slices
                        .iter()
                        .zip(norm_w.iter())
                        .map(|(s, &w)| s[j] * w)
                        .sum::<f32>()
                })
                .collect()
        }
    };

    Ok((agg, report))
}

fn coordinate_median(slices: &[&[f32]], d: usize) -> Vec<f32> {
    (0..d)
        .into_par_iter()
        .map(|j| {
            let mut col: Vec<f32> = slices.iter().map(|s| s[j]).collect();
            col.sort_by(|a, b| a.total_cmp(b));
            let mid = col.len() / 2;
            if col.len() % 2 == 1 {
                col[mid]
            } else {
                0.5 * (col[mid - 1] + col[mid])
            }
        })
        .collect()
}

/// Exact fixed-point int64 modular Additive Secret Sharing (mod 2^62).
/// Cancels pairwise masks across all u clique members with ZERO floating-point error!
pub struct AdditiveSecretSharing {
    key: Vec<u8>,
}

impl AdditiveSecretSharing {
    pub const MODULUS: i64 = 1i64 << 62;
    pub const FIXED_SCALE: f64 = (1u64 << 24) as f64;

    pub fn new(shared_secret: impl Into<String>) -> Self {
        Self {
            key: shared_secret.into().into_bytes(),
        }
    }

    fn pairwise_mask(&self, session_id: &str, a: &str, b: &str, numel: usize) -> Vec<i64> {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let mut mac = HmacSha256::new_from_slice(&self.key).expect("hmac key");
        mac.update(format!("{session_id}:{lo}:{hi}").as_bytes());
        let bytes = mac.finalize().into_bytes();
        let seed = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..numel).map(|_| rng.gen_range(0..Self::MODULUS)).collect()
    }

    pub fn mask_tensor(
        &self,
        tensor: &[f32],
        session_id: &str,
        self_peer_id: &str,
        clique_member_ids: &[String],
    ) -> Vec<i64> {
        let m = Self::MODULUS;
        let mut fixed: Vec<i64> = tensor
            .iter()
            .map(|&x| ((x as f64 * Self::FIXED_SCALE).round() as i64).rem_euclid(m))
            .collect();

        let mut peers: Vec<&String> = clique_member_ids.iter().collect();
        peers.sort();
        peers.dedup();
        for other in peers {
            if other.as_str() == self_peer_id {
                continue;
            }
            let mask = self.pairwise_mask(session_id, self_peer_id, other, fixed.len());
            if self_peer_id < other.as_str() {
                for (f, mk) in fixed.iter_mut().zip(mask.iter()) {
                    *f = (*f + *mk).rem_euclid(m);
                }
            } else {
                for (f, mk) in fixed.iter_mut().zip(mask.iter()) {
                    *f = (*f - *mk).rem_euclid(m);
                }
            }
        }
        fixed
    }

    pub fn unmask_sum(&self, shares: &[Vec<i64>]) -> Result<Vec<f32>> {
        if shares.is_empty() {
            bail!("empty SMPC shares");
        }
        let n = shares[0].len();
        let m = Self::MODULUS;
        let half = m / 2;
        let mut acc = vec![0i64; n];
        for sh in shares {
            for (a, &s) in acc.iter_mut().zip(sh.iter()) {
                *a = (*a + s).rem_euclid(m);
            }
        }
        Ok(acc
            .into_iter()
            .map(|v| {
                let signed = if v >= half { v - m } else { v };
                ((signed as f64) / Self::FIXED_SCALE) as f32
            })
            .collect())
    }
}
