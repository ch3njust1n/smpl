//! Per-fragment DiLoCo Outer Optimizers (Nesterov SGD, Outer AdamW, Direct Average, RDA).
//! State lives purely in host RAM (0 extra GPU VRAM even for 405B parameter models!).

use rayon::prelude::*;
use smpl_core::{OuterOptimConfig, OuterOptimKind};
use std::collections::HashMap;

struct FragmentState {
    step: u64,
    m: Vec<f32>,
    v: Vec<f32>,
}

pub struct FragmentOuterOptimizer {
    cfg: OuterOptimConfig,
    states: HashMap<usize, FragmentState>,
}

impl FragmentOuterOptimizer {
    pub fn new(cfg: OuterOptimConfig) -> Self {
        Self {
            cfg,
            states: HashMap::new(),
        }
    }

    pub fn momentum_for(&self, fragment_id: usize) -> Option<&[f32]> {
        self.states.get(&fragment_id).map(|s| s.m.as_slice())
    }

    pub fn step(
        &mut self,
        fragment_id: usize,
        anchor: &[f32],
        pseudo_grad: &[f32],
        peer_pseudo_grads: Option<&[Vec<f32>]>,
    ) -> Vec<f32> {
        let n = anchor.len();
        let mut g: Vec<f32> = if self.cfg.weight_decay > 0.0 {
            let wd = self.cfg.weight_decay;
            pseudo_grad
                .par_iter()
                .zip(anchor.par_iter())
                .map(|(&gi, &ai)| gi + wd * ai)
                .collect()
        } else {
            pseudo_grad.to_vec()
        };

        let lr = self.cfg.lr;
        let kind = match self.cfg.kind {
            OuterOptimKind::Rda => {
                // Radial-Directional Averaging (Decoupled DiLoCo)
                if let Some(pgs) = peer_pseudo_grads {
                    if pgs.len() >= 2 {
                        let mut unit_sum = vec![0.0f64; n];
                        let mut radius_sum = 0.0f64;
                        let mut count = 0usize;
                        for p in pgs {
                            let norm = p.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                            if norm > 1e-12 {
                                radius_sum += norm;
                                count += 1;
                                let inv = 1.0 / norm;
                                for (u, &x) in unit_sum.iter_mut().zip(p.iter()) {
                                    *u += (x as f64) * inv;
                                }
                            }
                        }
                        if count > 0 {
                            let u_norm = unit_sum.par_iter().map(|&x| x * x).sum::<f64>().sqrt();
                            if u_norm > 1e-12 {
                                let scale = (radius_sum / count as f64) / u_norm;
                                g = unit_sum.into_par_iter().map(|u| (u * scale) as f32).collect();
                            }
                        }
                    }
                }
                OuterOptimKind::Nesterov
            }
            other => other,
        };

        match kind {
            OuterOptimKind::Average => anchor
                .par_iter()
                .zip(g.par_iter())
                .map(|(&a, &gi)| a - lr * gi)
                .collect(),
            OuterOptimKind::Nesterov | OuterOptimKind::Rda => {
                let mu = self.cfg.momentum;
                let st = self.states.entry(fragment_id).or_insert_with(|| FragmentState {
                    step: 0,
                    m: vec![0.0; n],
                    v: Vec::new(),
                });
                if st.m.len() != n {
                    st.m = vec![0.0; n];
                }
                st.step += 1;
                st.m.par_iter_mut()
                    .zip(g.par_iter())
                    .for_each(|(vi, &gi)| *vi = mu * (*vi) + gi);
                anchor
                    .par_iter()
                    .zip(g.par_iter())
                    .zip(st.m.par_iter())
                    .map(|((&a, &gi), &vi)| a - lr * (gi + mu * vi))
                    .collect()
            }
            OuterOptimKind::AdamW => {
                let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
                let st = self.states.entry(fragment_id).or_insert_with(|| FragmentState {
                    step: 0,
                    m: vec![0.0; n],
                    v: vec![0.0; n],
                });
                if st.m.len() != n {
                    st.m = vec![0.0; n];
                    st.v = vec![0.0; n];
                }
                st.step += 1;
                let bc1 = 1.0 - b1.powi(st.step as i32);
                let bc2 = 1.0 - b2.powi(st.step as i32);
                st.m.par_iter_mut()
                    .zip(st.v.par_iter_mut())
                    .zip(g.par_iter())
                    .for_each(|((mi, vi), &gi)| {
                        *mi = b1 * (*mi) + (1.0 - b1) * gi;
                        *vi = b2 * (*vi) + (1.0 - b2) * gi * gi;
                    });
                anchor
                    .par_iter()
                    .zip(st.m.par_iter())
                    .zip(st.v.par_iter())
                    .map(|((&a, &mi), &vi)| {
                        let step_v = (mi / bc1) / ((vi / bc2).sqrt() + eps);
                        a - lr * step_v
                    })
                    .collect()
            }
        }
    }
}
