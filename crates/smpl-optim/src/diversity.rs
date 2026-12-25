//! Anti-Collapse Diversity Controller, Boltzmann Model Soup, and Modern Multi-Frequency / Pareto PBT.
//!
//! Solves the parameter-space collapse problem of greedy selection while simultaneously preventing
//! unconstrained basin drift (loss of Linear Mode Connectivity):
//! 1. Measures live geometric diversity in every hyperedge:
//!    - Relative parameter dispersion D_theta(e)
//!    - Mean pairwise pseudo-gradient cosine alignment c_g(e)
//!    - Effective population size N_eff = exp(H(lineages))
//! 2. Closed-loop control on [D_min, D_max]:
//!    - D_theta < D_min (collapse risk) -> reduce consensus pull alpha, raise Boltzmann temperature tau,
//!      enforce MF-PBT migration cooldowns.
//!    - D_theta > D_max (LMC basin-drift risk) -> tighten consensus pull alpha and raise SPARTA ratio.
//! 3. Modern PBT (`evaluate_pbt_decision`): bottom-p% truncation exploit selecting from top-q% Pareto
//!    (fitness + parameter novelty) mentors with soft interpolation (beta < 1) and inner LR perturbation.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use smpl_core::DiversityConfig;
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CliqueDiversityMetrics {
    pub dispersion: f32,
    pub mean_grad_cosine: f32,
    pub effective_lineages: f32,
    pub consensus_alpha: f32,
    pub boltzmann_temp: f32,
    pub recommended_sparta_ratio: f32,
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct PbtDecision {
    pub should_exploit: bool,
    pub mentor_peer_id: Option<String>,
    /// Soft interpolation factor beta in (0, 1] toward mentor weights.
    pub blend_beta: f32,
    /// Multiplicative inner learning-rate perturbation factor (e.g. 0.8 or 1.2).
    pub lr_multiplier: f64,
}

/// Compute relative parameter dispersion D_theta, pairwise pseudo-gradient cosine, and lineage N_eff.
pub fn compute_diversity_metrics(
    vectors: &HashMap<String, Vec<f32>>,
    pseudo_grads: Option<&HashMap<String, Vec<f32>>>,
    lineages: &HashMap<String, String>,
) -> (f32, f32, f32) {
    let n = vectors.len();
    if n == 0 {
        return (0.0, 1.0, 1.0);
    }
    let vals: Vec<&Vec<f32>> = vectors.values().collect();
    let d = vals[0].len();

    // Centroid vector
    let mut centroid = vec![0.0f32; d];
    let inv_n = 1.0 / (n as f32);
    for v in &vals {
        for (c, &x) in centroid.iter_mut().zip(v.iter()) {
            *c += x * inv_n;
        }
    }
    let c_norm = centroid.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(1e-8);
    let mean_dist: f64 = vals
        .iter()
        .map(|v| {
            v.par_iter()
                .zip(centroid.par_iter())
                .map(|(&a, &b)| {
                    let diff = (a - b) as f64;
                    diff * diff
                })
                .sum::<f64>()
                .sqrt()
        })
        .sum::<f64>()
        / (n as f64);
    let dispersion = (mean_dist / c_norm) as f32;

    // Mean pairwise pseudo-gradient cosine similarity (tracks LMC alignment)
    let mean_cos = if let Some(pgs) = pseudo_grads {
        let g_list: Vec<&Vec<f32>> = pgs.values().collect();
        if g_list.len() < 2 {
            1.0
        } else {
            let norms: Vec<f64> = g_list
                .iter()
                .map(|g| g.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt())
                .collect();
            let mut sum_cos = 0.0f64;
            let mut pairs = 0usize;
            for i in 0..g_list.len() {
                for j in (i + 1)..g_list.len() {
                    let denom = norms[i] * norms[j];
                    if denom > 1e-12 {
                        let dot: f64 = g_list[i]
                            .par_iter()
                            .zip(g_list[j].par_iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        sum_cos += (dot / denom).clamp(-1.0, 1.0);
                        pairs += 1;
                    }
                }
            }
            if pairs > 0 { (sum_cos / pairs as f64) as f32 } else { 1.0 }
        }
    } else {
        1.0
    };

    // Effective population size N_eff = exp(Shannon entropy of lineages)
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for lin in lineages.values() {
        *counts.entry(lin.as_str()).or_insert(0) += 1;
    }
    let total_l = lineages.len().max(1) as f64;
    let ent: f64 = counts
        .values()
        .map(|&c| {
            let p = (c as f64) / total_l;
            if p > 0.0 { -p * p.ln() } else { 0.0 }
        })
        .sum();
    let n_eff = ent.exp() as f32;

    (dispersion, mean_cos, n_eff)
}

/// Boltzmann (temperature-scaled softmax-loss) token-weighted model soup coefficients.
pub fn compute_boltzmann_weights(
    peer_losses: &HashMap<String, f64>,
    peer_tokens: &HashMap<String, f32>,
    temperature: f32,
) -> HashMap<String, f32> {
    let temp = temperature.max(1e-4) as f64;
    let min_loss = peer_losses
        .values()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);

    let mut weights = HashMap::with_capacity(peer_losses.len());
    for (pid, &loss) in peer_losses {
        let tok_w = peer_tokens.get(pid).copied().unwrap_or(1.0).max(1.0);
        let bolt = if loss.is_finite() && min_loss.is_finite() {
            (-((loss - min_loss) / temp).clamp(0.0, 50.0)).exp() as f32
        } else {
            1.0
        };
        weights.insert(pid.clone(), (tok_w * bolt).max(1e-6));
    }
    weights
}

pub struct DiversityController {
    cfg: DiversityConfig,
    pub consensus_alpha: f32,
    pub boltzmann_temp: f32,
    pub sparta_ratio: f32,
    pub cooldown_remaining: usize,
    rng: ChaCha8Rng,
}

impl DiversityController {
    pub fn new(cfg: DiversityConfig, base_sparta_ratio: f32, seed: u64) -> Self {
        Self {
            consensus_alpha: cfg.base_consensus_alpha,
            boltzmann_temp: cfg.boltzmann_temp,
            sparta_ratio: base_sparta_ratio,
            cooldown_remaining: 0,
            cfg,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Observe clique dispersion & cosine alignment and adjust mixing/temperature/SPARTA closed-loop.
    pub fn observe_and_regulate(
        &mut self,
        dispersion: f32,
        mean_grad_cosine: f32,
        effective_lineages: f32,
    ) -> CliqueDiversityMetrics {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }
        let status = if !self.cfg.enabled {
            "disabled".to_string()
        } else if dispersion < self.cfg.target_dispersion_min {
            // Parameter-space collapse warning -> loosen pull & increase exploration temperature!
            self.consensus_alpha = (self.consensus_alpha * 0.85).max(self.cfg.min_consensus_alpha);
            self.boltzmann_temp = (self.boltzmann_temp * 1.25).min(self.cfg.max_boltzmann_temp);
            self.sparta_ratio = (self.sparta_ratio * 0.85).max(1e-4);
            "collapse_mitigating".to_string()
        } else if dispersion > self.cfg.target_dispersion_max || mean_grad_cosine < 0.05 {
            // Basin drift / LMC barrier warning -> tighten consensus pull & SPARTA tether!
            self.consensus_alpha = (self.consensus_alpha * 1.15).min(self.cfg.max_consensus_alpha);
            self.boltzmann_temp = (self.boltzmann_temp * 0.90).max(self.cfg.min_boltzmann_temp);
            self.sparta_ratio = (self.sparta_ratio * 1.25).min(0.05);
            "drift_tethering".to_string()
        } else {
            // Inside Linear Mode Connectivity sweet spot -> gentle return toward nominal
            self.consensus_alpha = 0.9 * self.consensus_alpha + 0.1 * self.cfg.base_consensus_alpha;
            "lmc_healthy".to_string()
        };

        CliqueDiversityMetrics {
            dispersion,
            mean_grad_cosine,
            effective_lineages,
            consensus_alpha: self.consensus_alpha,
            boltzmann_temp: self.boltzmann_temp,
            recommended_sparta_ratio: self.sparta_ratio,
            status,
        }
    }

    /// Modern Multi-Frequency / Pareto PBT selection replacing greedy & epsilon-greedy selection:
    /// - Only triggers if `self_peer_id` is in the bottom `pbt_bottom_frac` of the clique AND not in cooldown.
    /// - Selects a mentor from the top `pbt_top_frac` scored by Pareto `(fitness + novelty_weight * distance)`.
    /// - Soft-interpolates weights (`anchor_blend_beta < 1.0`) and perturbs inner LR (`1 +/- pbt_lr_perturb`).
    pub fn evaluate_pbt_decision(
        &mut self,
        self_peer_id: &str,
        peer_losses: &HashMap<String, f64>,
        peer_distances_from_centroid: &HashMap<String, f32>,
    ) -> PbtDecision {
        let u = peer_losses.len();
        if u < 2 || self.cooldown_remaining > 0 {
            return PbtDecision {
                should_exploit: false,
                mentor_peer_id: None,
                blend_beta: 0.0,
                lr_multiplier: 1.0,
            };
        }

        let mut ranked: Vec<(&String, f64)> = peer_losses
            .iter()
            .filter(|(_, &l)| l.is_finite())
            .map(|(k, &l)| (k, l))
            .collect();
        if ranked.len() < 2 {
            return PbtDecision {
                should_exploit: false,
                mentor_peer_id: None,
                blend_beta: 0.0,
                lr_multiplier: 1.0,
            };
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));

        let n_bot = ((ranked.len() as f32 * self.cfg.pbt_bottom_frac).ceil() as usize).max(1);
        let n_top = ((ranked.len() as f32 * self.cfg.pbt_top_frac).ceil() as usize).max(1);

        let self_rank = ranked.iter().position(|(id, _)| id.as_str() == self_peer_id);
        let in_bottom = self_rank
            .map(|idx| idx >= ranked.len().saturating_sub(n_bot))
            .unwrap_or(false);
        if !in_bottom {
            return PbtDecision {
                should_exploit: false,
                mentor_peer_id: None,
                blend_beta: 0.0,
                lr_multiplier: 1.0,
            };
        }

        // Pareto novelty + fitness scoring across the top-q% mentor pool
        let top_pool = &ranked[..n_top];
        let min_l = top_pool[0].1;
        let max_l = top_pool.last().unwrap().1;
        let l_span = (max_l - min_l).max(1e-6);
        let max_d = top_pool
            .iter()
            .map(|(id, _)| peer_distances_from_centroid.get(*id).copied().unwrap_or(0.0))
            .fold(1e-6f32, f32::max);

        let mut scored: Vec<(f64, &String)> = top_pool
            .iter()
            .filter(|(id, _)| id.as_str() != self_peer_id)
            .map(|(id, loss)| {
                let norm_fitness = 1.0 - (loss - min_l) / l_span;
                let norm_novelty = (peer_distances_from_centroid.get(*id).copied().unwrap_or(0.0) / max_d) as f64;
                let nw = self.cfg.novelty_weight as f64;
                let pareto_score = (1.0 - nw) * norm_fitness + nw * norm_novelty;
                (pareto_score, *id)
            })
            .collect();

        if scored.is_empty() {
            return PbtDecision {
                should_exploit: false,
                mentor_peer_id: None,
                blend_beta: 0.0,
                lr_multiplier: 1.0,
            };
        }

        // Softmax sample among top mentors so we never deterministically clone a single peer
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let chosen = if scored.len() == 1 {
            scored[0].1.clone()
        } else {
            let pick = self.rng.gen_range(0..scored.len());
            scored[pick].1.clone()
        };

        let lr_mult = if self.rng.gen_bool(0.5) {
            1.0 + self.cfg.pbt_lr_perturb
        } else {
            (1.0 - self.cfg.pbt_lr_perturb).max(0.2)
        };
        self.cooldown_remaining = self.cfg.migration_cooldown_rounds;

        PbtDecision {
            should_exploit: true,
            mentor_peer_id: Some(chosen),
            blend_beta: self.cfg.anchor_blend_beta,
            lr_multiplier: lr_mult,
        }
    }
}
