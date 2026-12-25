//! Asynchronous staleness & delay compensation (polynomial, exponential, momentum look-ahead, HeLoCo trust-region).

use rayon::prelude::*;
use smpl_core::{OuterOptimConfig, StalenessMode};

#[derive(Debug, Clone)]
pub struct StalenessResult {
    pub tensor: Vec<f32>,
    pub weight_multiplier: f32,
    pub staleness: u64,
    pub accepted: bool,
    pub clipped: bool,
}

pub struct StalenessCompensator {
    cfg: OuterOptimConfig,
}

impl StalenessCompensator {
    pub fn new(cfg: OuterOptimConfig) -> Self {
        Self { cfg }
    }

    pub fn compensate(
        &self,
        incoming: &[f32],
        local_version: u64,
        peer_version: u64,
        local_reference: Option<&[f32]>,
        outer_momentum: Option<&[f32]>,
    ) -> StalenessResult {
        let tau = local_version.saturating_sub(peer_version);
        if tau > self.cfg.max_staleness && self.cfg.staleness_mode != StalenessMode::None {
            return StalenessResult {
                tensor: Vec::new(),
                weight_multiplier: 0.0,
                staleness: tau,
                accepted: false,
                clipped: false,
            };
        }

        let mut vec = incoming.to_vec();
        let mult = match self.cfg.staleness_mode {
            StalenessMode::None => 1.0,
            StalenessMode::Polynomial => 1.0 / ((1.0 + tau as f32).powf(self.cfg.staleness_alpha)),
            StalenessMode::Exponential => (-self.cfg.staleness_alpha * tau as f32).exp(),
            StalenessMode::Lookahead => {
                if tau > 0 {
                    if let Some(m) = outer_momentum {
                        if m.len() == vec.len() {
                            let m_sq: f64 = m.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
                            if m_sq > 1e-12 {
                                let dot: f64 = vec
                                    .par_iter()
                                    .zip(m.par_iter())
                                    .map(|(&a, &b)| (a as f64) * (b as f64))
                                    .sum();
                                let proj = dot / m_sq;
                                if proj > 0.0 {
                                    let scale = (0.1 * tau as f64).min(0.5) * proj;
                                    vec.par_iter_mut()
                                        .zip(m.par_iter())
                                        .for_each(|(v, &mi)| *v -= (scale * mi as f64) as f32);
                                }
                            }
                        }
                    }
                }
                1.0 / ((1.0 + tau as f32).powf(self.cfg.staleness_alpha))
            }
        };

        let mut clipped = false;
        if self.cfg.trust_region_clip > 0.0 {
            if let Some(ref_v) = local_reference {
                let ref_norm = ref_v.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let inc_norm = vec.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let max_allowed = (self.cfg.trust_region_clip as f64) * ref_norm.max(1e-8);
                if inc_norm > max_allowed && inc_norm > 1e-12 {
                    let s = (max_allowed / inc_norm) as f32;
                    vec.par_iter_mut().for_each(|v| *v *= s);
                    clipped = true;
                }
            }
        }

        StalenessResult {
            tensor: vec,
            weight_multiplier: mult,
            staleness: tau,
            accepted: true,
            clipped,
        }
    }
}
