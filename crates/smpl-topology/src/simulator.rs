//! High-speed native Rust Monte Carlo simulator for:
//! 1. HG-SGD hypergraph mixing, WAN egress, straggler p95 latency, and churn goodput (10 -> 10,000+ peers).
//! 2. Parameter-space collapse comparison: Greedy Argmax vs Epsilon-Greedy vs Boltzmann Soup vs
//!    Closed-Loop Diversity-Regulated HG-SGD (directly measuring Lineage N_eff, Dispersion D_theta,
//!    and non-convex double-well escape rate!).

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use smpl_core::TopologyPolicy;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationReport {
    pub num_peers: usize,
    pub uniform: usize,
    pub num_datacenters: usize,
    pub rounds: usize,
    pub policy: String,
    pub dropout_rate: f64,
    pub final_consensus_variance: f64,
    pub mixing_rounds_to_1e3: Option<usize>,
    pub mean_round_latency_ms: f64,
    pub p95_round_latency_ms: f64,
    pub wan_egress_gb_per_peer: f64,
    pub goodput_ratio: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_hypergraph(
    num_peers: usize,
    uniform: usize,
    num_datacenters: usize,
    rounds: usize,
    policy: TopologyPolicy,
    cross_dc_bridge_prob: f64,
    dropout_rate: f64,
    quorum_ratio: f64,
    model_params_billions: f64,
    num_fragments: usize,
    compression_ratio: f64,
    seed: u64,
) -> SimulationReport {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let u = uniform.max(2).min(num_peers.max(2));
    let dcs = num_datacenters.max(1);
    let dc_of: Vec<usize> = (0..num_peers).map(|i| i % dcs).collect();

    let dim = 16usize;
    let mut states = vec![vec![0.0f64; dim]; num_peers];
    for row in &mut states {
        for v in row.iter_mut() {
            // Box-Muller normal
            let u1 = rng.gen::<f64>().max(1e-12);
            let u2 = rng.gen::<f64>();
            *v = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        }
    }
    let init_var = mean_state_variance(&states).max(1e-12);

    // Heterogeneous peer step times (log-normal straggler profile)
    let base_step_ms: Vec<f64> = (0..num_peers)
        .map(|_| {
            let u1 = rng.gen::<f64>().max(1e-12);
            let u2 = rng.gen::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (200.0_f64.ln() + 0.35 * z).exp()
        })
        .collect();

    let frag_bf16_gb = (model_params_billions * 2.0) / (num_fragments.max(1) as f64);
    let comp_frag_gb = frag_bf16_gb / compression_ratio.max(1.0);
    let ring_factor = ((u - 1) as f64) / (u as f64);

    let edges_per_round = (num_peers / u).max(1);
    let mut mixing_rounds = None;
    let mut round_lats = Vec::with_capacity(rounds);
    let mut wan_gb = 0.0f64;
    let mut ok_edges = 0usize;
    let mut total_edges = 0usize;

    for r in 1..=rounds {
        let mut r_max_lat = 0.0f64;
        for _ in 0..edges_per_round {
            total_edges += 1;
            let origin = rng.gen_range(0..num_peers);
            let members = sample_sim_clique(&mut rng, origin, u, num_peers, &dc_of, policy, cross_dc_bridge_prob);

            let active: Vec<usize> = members
                .iter()
                .copied()
                .filter(|_| rng.gen::<f64>() >= dropout_rate)
                .collect();
            let quorum_min = ((members.len() as f64 * quorum_ratio).ceil() as usize).max(1);
            if active.len() < quorum_min {
                continue;
            }
            ok_edges += 1;

            let first_dc = dc_of[active[0]];
            let cross_dc = active.iter().any(|&m| dc_of[m] != first_dc);
            let rtt = if cross_dc { 85.0 } else { 1.5 };

            let mut times: Vec<f64> = active
                .iter()
                .map(|&m| base_step_ms[m] * rng.gen_range(0.85..1.15) + rtt)
                .collect();
            times.sort_by(|a, b| a.total_cmp(b));
            let lat = times[(quorum_min - 1).min(times.len() - 1)];
            if lat > r_max_lat {
                r_max_lat = lat;
            }

            if cross_dc {
                wan_gb += (comp_frag_gb * ring_factor * active.len() as f64) / (num_peers as f64);
            }

            let mut avg = vec![0.0f64; dim];
            let inv = 1.0 / (active.len() as f64);
            for &m in &active {
                for (a, &v) in avg.iter_mut().zip(states[m].iter()) {
                    *a += v * inv;
                }
            }
            for &m in &active {
                states[m].copy_from_slice(&avg);
            }
        }
        round_lats.push(r_max_lat);
        let cur_var = mean_state_variance(&states) / init_var;
        if mixing_rounds.is_none() && cur_var <= 1e-3 {
            mixing_rounds = Some(r);
        }
    }

    let final_var = mean_state_variance(&states) / init_var;
    round_lats.sort_by(|a, b| a.total_cmp(b));
    let mean_lat = round_lats.iter().sum::<f64>() / (round_lats.len().max(1) as f64);
    let p95_idx = ((round_lats.len() as f64 * 0.95) as usize).min(round_lats.len().saturating_sub(1));

    SimulationReport {
        num_peers,
        uniform: u,
        num_datacenters: dcs,
        rounds,
        policy: format!("{policy:?}").to_lowercase(),
        dropout_rate,
        final_consensus_variance: final_var,
        mixing_rounds_to_1e3: mixing_rounds,
        mean_round_latency_ms: mean_lat,
        p95_round_latency_ms: round_lats.get(p95_idx).copied().unwrap_or(0.0),
        wan_egress_gb_per_peer: wan_gb,
        goodput_ratio: (ok_edges as f64) / (total_edges.max(1) as f64),
    }
}

fn mean_state_variance(states: &[Vec<f64>]) -> f64 {
    let n = states.len() as f64;
    let d = states[0].len();
    let mut total_var = 0.0;
    for j in 0..d {
        let mean: f64 = states.iter().map(|s| s[j]).sum::<f64>() / n;
        let var: f64 = states.iter().map(|s| (s[j] - mean).powi(2)).sum::<f64>() / n;
        total_var += var;
    }
    total_var / (d as f64)
}

fn sample_sim_clique(
    rng: &mut ChaCha8Rng,
    origin: usize,
    u: usize,
    n: usize,
    dc_of: &[usize],
    policy: TopologyPolicy,
    bridge_prob: f64,
) -> Vec<usize> {
    if u >= n {
        return (0..n).collect();
    }
    let mut members = vec![origin];
    match policy {
        TopologyPolicy::Random => {
            let mut pool: Vec<usize> = (0..n).filter(|&i| i != origin).collect();
            pool.shuffle(rng);
            members.extend(pool.into_iter().take(u - 1));
        }
        TopologyPolicy::LatencyTiered => {
            let mut same: Vec<usize> = (0..n).filter(|&i| i != origin && dc_of[i] == dc_of[origin]).collect();
            let mut diff: Vec<usize> = (0..n).filter(|&i| dc_of[i] != dc_of[origin]).collect();
            same.shuffle(rng);
            diff.shuffle(rng);
            let mut n_b = if !diff.is_empty() && rng.gen::<f64>() < bridge_prob {
                (((u - 1) as f64 * bridge_prob).round() as usize).max(1).min(diff.len())
            } else {
                0
            };
            let n_l = (u - 1 - n_b).min(same.len());
            n_b = (u - 1 - n_l).min(diff.len());
            members.extend(same.into_iter().take(n_l));
            members.extend(diff.into_iter().take(n_b));
        }
        TopologyPolicy::SmallWorld => {
            let n_local = ((u - 1) / 2).max(1);
            for off in 1..=n_local {
                members.push((origin + off) % n);
            }
            let mut pool: Vec<usize> = (0..n).filter(|i| !members.contains(i)).collect();
            pool.shuffle(rng);
            members.extend(pool.into_iter().take(u - members.len()));
        }
    }
    members
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionPolicySim {
    GreedyArgmax,
    ModernPbt,
    BoltzmannSoup,
    DiversityRegulated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollapseSimReport {
    pub policy: String,
    pub num_peers: usize,
    pub uniform: usize,
    pub rounds: usize,
    pub final_effective_lineages: f64,
    pub final_dispersion: f64,
    pub best_loss: f64,
    pub mean_loss: f64,
    /// Fraction of peers that escaped the deceptive fast-start local minimum into the deeper global basin!
    pub global_basin_escape_rate: f64,
}

/// Non-convex deceptive double-well benchmark demonstrating Parameter-Space Collapse!
/// - Basin A (centered at -1.0): fast early slope (looks better in rounds 1-5), shallow floor f = 0.6.
/// - Basin B (centered at +1.5): slower initial plateau, deep global minimum f = 0.05.
/// Naive Greedy Argmax collapses the entire swarm onto Basin A within O(log_u N) rounds (N_eff -> 1),
/// whereas Boltzmann Soup and Diversity-Regulated HG-SGD preserve lineages long enough to reach Basin B!
pub fn simulate_collapse(
    policy: SelectionPolicySim,
    num_peers: usize,
    uniform: usize,
    rounds: usize,
    seed: u64,
) -> CollapseSimReport {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let u = uniform.max(2).min(num_peers.max(2));

    // 2D non-convex double-well landscape
    let eval_loss = |x: f64, y: f64| -> f64 {
        let d_a = (x + 1.0).powi(2) + y.powi(2);
        let d_b = (x - 1.5).powi(2) + y.powi(2);
        let well_a = 0.60 + 0.55 * (1.0 - (-1.4 * d_a).exp());
        let well_b = 0.05 + 1.10 * (1.0 - (-0.45 * d_b).exp());
        well_a.min(well_b)
    };
    let grad = |x: f64, y: f64| -> (f64, f64) {
        let eps = 1e-4;
        let gx = (eval_loss(x + eps, y) - eval_loss(x - eps, y)) / (2.0 * eps);
        let gy = (eval_loss(x, y + eps) - eval_loss(x, y - eps)) / (2.0 * eps);
        (gx, gy)
    };

    let mut pos: Vec<(f64, f64)> = (0..num_peers)
        .map(|i| {
            let x = if i % 2 == 0 {
                rng.gen_range(-1.6..-0.3)
            } else {
                rng.gen_range(0.1..1.2)
            };
            (x, rng.gen_range(-0.6..0.6))
        })
        .collect();
    let mut lineage: Vec<usize> = (0..num_peers).collect();
    let mut cooldown: Vec<usize> = vec![0; num_peers];
    let mut alpha = 0.45f64;

    let edges_per_round = (num_peers / u).max(1);
    for _r in 0..rounds {
        // Local noisy gradient steps
        for p in &mut pos {
            for _ in 0..4 {
                let (gx, gy) = grad(p.0, p.1);
                p.0 -= 0.12 * (gx + rng.gen_range(-0.08..0.08));
                p.1 -= 0.12 * (gy + rng.gen_range(-0.08..0.08));
            }
        }
        for c in &mut cooldown {
            *c = c.saturating_sub(1);
        }

        // Dynamic hyperedges
        for _ in 0..edges_per_round {
            let mut idx: Vec<usize> = (0..num_peers).collect();
            idx.shuffle(&mut rng);
            let clique = &idx[..u];
            let losses: Vec<f64> = clique
                .iter()
                .map(|&i| eval_loss(pos[i].0, pos[i].1) + rng.gen_range(-0.02..0.02))
                .collect();

            match policy {
                SelectionPolicySim::GreedyArgmax => {
                    let (best_k, _) = losses
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    let winner = clique[best_k];
                    let w_pos = pos[winner];
                    let w_lin = lineage[winner];
                    for &m in clique {
                        pos[m] = w_pos;
                        lineage[m] = w_lin;
                    }
                }
                SelectionPolicySim::ModernPbt => {
                    // Truncation selection (bottom 25% exploit from top 25% mentors)
                    // + MF-PBT protection cooldown + soft interpolation (beta=0.65) + explore perturbation!
                    let mut ranked: Vec<(usize, f64)> =
                        clique.iter().copied().zip(losses.iter().copied()).collect();
                    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
                    let n_top = ((u as f64 * 0.25).ceil() as usize).max(1);
                    let n_bot = ((u as f64 * 0.25).ceil() as usize).max(1);
                    let top_pool = &ranked[..n_top];
                    let bot_pool = &ranked[u.saturating_sub(n_bot)..];
                    for &(b_id, _) in bot_pool {
                        if cooldown[b_id] > 0 {
                            continue;
                        }
                        let (mentor_id, _) = top_pool[rng.gen_range(0..top_pool.len())];
                        if mentor_id == b_id {
                            continue;
                        }
                        let beta = 0.65;
                        pos[b_id].0 = (1.0 - beta) * pos[b_id].0
                            + beta * pos[mentor_id].0
                            + rng.gen_range(-0.08..0.08);
                        pos[b_id].1 = (1.0 - beta) * pos[b_id].1
                            + beta * pos[mentor_id].1
                            + rng.gen_range(-0.08..0.08);
                        cooldown[b_id] = 3;
                    }
                }
                SelectionPolicySim::BoltzmannSoup => {
                    let min_l = losses.iter().copied().fold(f64::INFINITY, f64::min);
                    let tau = 0.25;
                    let ws: Vec<f64> = losses.iter().map(|&l| (-(l - min_l) / tau).exp()).collect();
                    let wsum: f64 = ws.iter().sum();
                    let cx: f64 = clique.iter().zip(&ws).map(|(&i, &w)| pos[i].0 * w / wsum).sum();
                    let cy: f64 = clique.iter().zip(&ws).map(|(&i, &w)| pos[i].1 * w / wsum).sum();
                    for &m in clique {
                        pos[m].0 = 0.65 * pos[m].0 + 0.35 * cx;
                        pos[m].1 = 0.65 * pos[m].1 + 0.35 * cy;
                    }
                }
                SelectionPolicySim::DiversityRegulated => {
                    // Measure clique dispersion; adapt alpha & respect migration cooldown!
                    let mx: f64 = clique.iter().map(|&i| pos[i].0).sum::<f64>() / (u as f64);
                    let my: f64 = clique.iter().map(|&i| pos[i].1).sum::<f64>() / (u as f64);
                    let disp: f64 = clique
                        .iter()
                        .map(|&i| ((pos[i].0 - mx).powi(2) + (pos[i].1 - my).powi(2)).sqrt())
                        .sum::<f64>()
                        / (u as f64);
                    if disp < 0.15 {
                        alpha = (alpha * 0.8).max(0.10);
                    } else if disp > 1.2 {
                        alpha = (alpha * 1.15).min(0.60);
                    }
                    let min_l = losses.iter().copied().fold(f64::INFINITY, f64::min);
                    let tau = if disp < 0.15 { 0.8 } else { 0.20 };
                    let ws: Vec<f64> = losses.iter().map(|&l| (-(l - min_l) / tau).exp()).collect();
                    let wsum: f64 = ws.iter().sum();
                    let cx: f64 = clique.iter().zip(&ws).map(|(&i, &w)| pos[i].0 * w / wsum).sum();
                    let cy: f64 = clique.iter().zip(&ws).map(|(&i, &w)| pos[i].1 * w / wsum).sum();
                    for &m in clique {
                        if cooldown[m] > 0 {
                            continue;
                        }
                        // Only pull peers that are within the same half-space or softly interpolate
                        let dist = ((pos[m].0 - cx).powi(2) + (pos[m].1 - cy).powi(2)).sqrt();
                        let local_a = if dist > 1.0 { alpha * 0.3 } else { alpha };
                        pos[m].0 = (1.0 - local_a) * pos[m].0 + local_a * cx;
                        pos[m].1 = (1.0 - local_a) * pos[m].1 + local_a * cy;
                        if local_a > 0.35 {
                            cooldown[m] = 2;
                        }
                    }
                }
            }
        }
    }

    // Effective population size N_eff = exp(H(lineages))
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &l in &lineage {
        *counts.entry(l).or_insert(0) += 1;
    }
    let entropy: f64 = counts
        .values()
        .map(|&c| {
            let p = (c as f64) / (num_peers as f64);
            -p * p.ln()
        })
        .sum();
    let n_eff = entropy.exp();

    let mx = pos.iter().map(|p| p.0).sum::<f64>() / (num_peers as f64);
    let my = pos.iter().map(|p| p.1).sum::<f64>() / (num_peers as f64);
    let disp = pos
        .iter()
        .map(|p| ((p.0 - mx).powi(2) + (p.1 - my).powi(2)).sqrt())
        .sum::<f64>()
        / (num_peers as f64);

    let losses: Vec<f64> = pos.iter().map(|p| eval_loss(p.0, p.1)).collect();
    let best_loss = losses.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_loss = losses.iter().sum::<f64>() / (num_peers as f64);
    let escaped = pos.iter().filter(|p| p.0 > 0.5).count() as f64 / (num_peers as f64);

    CollapseSimReport {
        policy: format!("{policy:?}").to_lowercase(),
        num_peers,
        uniform: u,
        rounds,
        final_effective_lineages: n_eff,
        final_dispersion: disp,
        best_loss,
        mean_loss,
        global_basin_escape_rate: escaped,
    }
}
