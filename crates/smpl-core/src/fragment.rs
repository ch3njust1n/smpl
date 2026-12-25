//! Deterministic balanced parameter fragmentation (Greedy Bin-Packing / Strided / Sequential)
//! for Streaming HG-SGD and BitTorrent fragment piece addressing.

use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FragmentStrategy {
    GreedyBinPack,
    Strided,
    Sequential,
}

impl Default for FragmentStrategy {
    fn default() -> Self {
        Self::GreedyBinPack
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSliceSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: u64,
    pub offset_in_fragment: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragmentSpec {
    pub fragment_id: usize,
    pub params: Vec<ParamSliceSpec>,
    pub total_numel: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragmentPlan {
    pub strategy: FragmentStrategy,
    pub fragments: Vec<FragmentSpec>,
    pub total_numel: u64,
}

impl FragmentPlan {
    /// Deterministically partition a parameter schema `(name, shape)` into `num_fragments` balanced fragments.
    /// Every peer derives the exact same fragment layout from the swarm manifest without coordination.
    pub fn build(schema: &[(String, Vec<usize>)], num_fragments: usize, strategy: FragmentStrategy) -> Self {
        assert!(!schema.is_empty(), "model parameter schema cannot be empty");
        let n_frags = num_fragments.max(1).min(schema.len());
        let mut buckets: Vec<Vec<(String, Vec<usize>, u64)>> = vec![Vec::new(); n_frags];

        let items: Vec<(String, Vec<usize>, u64)> = schema
            .iter()
            .map(|(n, s)| {
                let numel: u64 = s.iter().map(|&d| d as u64).product();
                (n.clone(), s.clone(), numel)
            })
            .collect();

        match strategy {
            FragmentStrategy::GreedyBinPack => {
                // Longest-Processing-Time bin packing (Decoupled DiLoCo) minimizes max/mean imbalance
                let mut sorted = items.clone();
                sorted.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                let mut heap: BinaryHeap<Reverse<(u64, usize)>> =
                    (0..n_frags).map(|i| Reverse((0u64, i))).collect();
                for item in sorted {
                    let Reverse((load, fid)) = heap.pop().unwrap();
                    let sz = item.2;
                    buckets[fid].push(item);
                    heap.push(Reverse((load + sz, fid)));
                }
            }
            FragmentStrategy::Strided => {
                // Interleaved across transformer depth (Streaming DiLoCo / MaxText)
                for (i, item) in items.into_iter().enumerate() {
                    buckets[i % n_frags].push(item);
                }
            }
            FragmentStrategy::Sequential => {
                let total: u64 = items.iter().map(|x| x.2).sum();
                let target = (total as f64) / (n_frags as f64);
                let mut fid = 0usize;
                let mut acc = 0u64;
                for item in items {
                    if fid + 1 < n_frags && acc > 0 && (acc as f64 + item.2 as f64 * 0.5) > target {
                        fid += 1;
                        acc = 0;
                    }
                    acc += item.2;
                    buckets[fid].push(item);
                }
            }
        }

        let mut fragments = Vec::new();
        let mut grand_total = 0u64;
        for mut b in buckets {
            if b.is_empty() {
                continue;
            }
            // Deterministic sort inside each fragment ensures byte-identical flat packing across all peers!
            b.sort_by(|x, y| x.0.cmp(&y.0));
            let mut offset = 0u64;
            let mut params = Vec::with_capacity(b.len());
            for (name, shape, numel) in b {
                params.push(ParamSliceSpec {
                    name,
                    shape,
                    numel,
                    offset_in_fragment: offset,
                });
                offset += numel;
            }
            grand_total += offset;
            fragments.push(FragmentSpec {
                fragment_id: fragments.len(),
                params,
                total_numel: offset,
            });
        }

        Self {
            strategy,
            fragments,
            total_numel: grand_total,
        }
    }

    pub fn imbalance_ratio(&self) -> f64 {
        if self.fragments.is_empty() {
            return 1.0;
        }
        let max_n = self.fragments.iter().map(|f| f.total_numel).max().unwrap_or(1) as f64;
        let mean_n = (self.total_numel as f64) / (self.fragments.len() as f64);
        max_n / mean_n.max(1.0)
    }
}
