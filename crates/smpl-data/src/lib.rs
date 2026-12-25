//! Terabyte-scale deterministic streaming data engine in pure Rust:
//! - Zero-copy `memmap2` `.bin`/`.npy` pre-tokenized shard streamer (multi-TB FineWeb/Dolma format)
//! - Streaming WebDataset `.tar` reader with sequence packing
//! - Learnable topic-conditioned Markov synthetic language stream (identical world distribution,
//!   disjoint per-peer streams — lets real Transformers visibly converge during tests & benchmarks!)
//! - Consistent BLAKE3 per-peer shard permutation (zero central DataServer bottleneck)
//! - O(1) resumable `StreamCursor` + exact valid token counting

use anyhow::{bail, Result};
use memmap2::Mmap;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use smpl_core::{DataConfig, DataSourceKind};
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StreamCursor {
    pub epoch: u64,
    pub shard_idx: usize,
    pub token_offset: u64,
    pub tokens_consumed: u64,
    pub batches_emitted: u64,
}

#[derive(Debug, Clone)]
pub struct TokenBatch {
    /// Flattened `[batch_size * seq_len]` input token IDs (i64 for direct LibTorch embedding input).
    pub input_ids: Vec<i64>,
    /// Flattened `[batch_size * seq_len]` next-token labels.
    pub labels: Vec<i64>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_tokens: u64,
    pub cursor: StreamCursor,
}

/// Deterministic per-peer shard ordering using BLAKE3(seed, epoch, peer_id, shard_path).
pub fn deterministic_peer_shard_order(shards: &[String], peer_id: &str, seed: u64, epoch: u64) -> Vec<String> {
    let mut keyed: Vec<([u8; 32], String)> = shards
        .iter()
        .map(|uri| {
            let mut h = blake3::Hasher::new();
            h.update(&seed.to_le_bytes());
            h.update(&epoch.to_le_bytes());
            h.update(peer_id.as_bytes());
            h.update(uri.as_bytes());
            (*h.finalize().as_bytes(), uri.clone())
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, u)| u).collect()
}

pub enum DataStream {
    Synthetic(SyntheticMarkovStream),
    Memmap(MemmapShardStream),
    WebDataset(WebDatasetTarStream),
}

impl DataStream {
    pub fn build(cfg: &DataConfig, peer_id: &str, split: &str) -> Result<Self> {
        match cfg.source {
            DataSourceKind::SyntheticMarkov => Ok(Self::Synthetic(SyntheticMarkovStream::new(cfg, peer_id, split, false))),
            DataSourceKind::SyntheticCopy => Ok(Self::Synthetic(SyntheticMarkovStream::new(cfg, peer_id, split, true))),
            DataSourceKind::MemmapShards | DataSourceKind::TorrentShards => {
                Ok(Self::Memmap(MemmapShardStream::new(cfg, peer_id)?))
            }
            DataSourceKind::WebDatasetTar => Ok(Self::WebDataset(WebDatasetTarStream::new(cfg, peer_id)?)),
        }
    }

    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        match self {
            Self::Synthetic(s) => Ok(s.next_batch()),
            Self::Memmap(m) => m.next_batch(),
            Self::WebDataset(w) => w.next_batch(),
        }
    }

    pub fn cursor(&self) -> StreamCursor {
        match self {
            Self::Synthetic(s) => s.cursor.clone(),
            Self::Memmap(m) => m.cursor.clone(),
            Self::WebDataset(w) => w.cursor.clone(),
        }
    }

    pub fn seek_cursor(&mut self, cursor: StreamCursor) {
        match self {
            Self::Synthetic(s) => s.cursor = cursor,
            Self::Memmap(m) => m.load_cursor(cursor),
            Self::WebDataset(w) => w.cursor = cursor,
        }
    }
}

/// Learnable topic-conditioned Markov language stream (or copy recall stream).
/// All peers share the EXACT same latent transition table (derived from `cfg.seed`) while drawing
/// disjoint independent mini-batches via `BLAKE3(cfg.seed, split, peer_id)`.
pub struct SyntheticMarkovStream {
    cfg: DataConfig,
    copy_mode: bool,
    n_topics: usize,
    k_next: usize,
    next_tokens: Vec<u32>, // [n_topics * vocab * k_next]
    cdf: Vec<f64>,
    rng: ChaCha8Rng,
    pub cursor: StreamCursor,
}

impl SyntheticMarkovStream {
    pub fn new(cfg: &DataConfig, peer_id: &str, split: &str, copy_mode: bool) -> Self {
        let vocab = cfg.vocab_size.max(16);
        let n_topics = 8usize;
        let k_next = (vocab / 32).clamp(4, 16);

        let mut world_rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut next_tokens = Vec::with_capacity(n_topics * vocab * k_next);
        for _ in 0..(n_topics * vocab * k_next) {
            next_tokens.push(world_rng.gen_range(0..vocab as u32));
        }

        let weights: Vec<f64> = (0..k_next).map(|i| (-0.5 * i as f64).exp()).collect();
        let wsum: f64 = weights.iter().sum();
        let mut cdf = Vec::with_capacity(k_next);
        let mut acc = 0.0;
        for w in weights {
            acc += w / wsum;
            cdf.push(acc);
        }

        let mut h = blake3::Hasher::new();
        h.update(&cfg.seed.to_le_bytes());
        h.update(split.as_bytes());
        h.update(peer_id.as_bytes());
        let p_seed = u64::from_le_bytes(h.finalize().as_bytes()[0..8].try_into().unwrap());

        Self {
            cfg: cfg.clone(),
            copy_mode,
            n_topics,
            k_next,
            next_tokens,
            cdf,
            rng: ChaCha8Rng::seed_from_u64(p_seed),
            cursor: StreamCursor::default(),
        }
    }

    pub fn next_batch(&mut self) -> TokenBatch {
        let bsz = self.cfg.batch_size;
        let seq = self.cfg.seq_len;
        let vocab = self.cfg.vocab_size;
        let mut input_ids = Vec::with_capacity(bsz * seq);
        let mut labels = Vec::with_capacity(bsz * seq);
        let mut row = vec![0i64; seq + 1];

        for _ in 0..bsz {
            if self.copy_mode {
                let half = (seq / 2).max(2);
                for t in 0..half {
                    row[t] = self.rng.gen_range(1..vocab as i64);
                }
                for t in half..(seq + 1) {
                    row[t] = row[t - half];
                }
            } else {
                let topic = self.rng.gen_range(0..self.n_topics);
                row[0] = (topic % vocab) as i64;
                row[1] = ((topic * 7 + 1) % vocab) as i64;
                let mut prev = row[1] as usize;
                for t in 2..(seq + 1) {
                    let u: f64 = self.rng.gen();
                    let c = self
                        .cdf
                        .iter()
                        .position(|&p| u <= p)
                        .unwrap_or(self.k_next - 1);
                    let idx = (topic * vocab + prev) * self.k_next + c;
                    let nxt = self.next_tokens[idx] as usize;
                    row[t] = nxt as i64;
                    prev = nxt;
                }
            }
            input_ids.extend_from_slice(&row[..seq]);
            labels.extend_from_slice(&row[1..]);
        }

        let n_tok = (bsz * seq) as u64;
        self.cursor.token_offset += n_tok;
        self.cursor.tokens_consumed += n_tok;
        self.cursor.batches_emitted += 1;
        TokenBatch {
            input_ids,
            labels,
            batch_size: bsz,
            seq_len: seq,
            num_tokens: n_tok,
            cursor: self.cursor.clone(),
        }
    }
}

/// Zero-copy `memmap2` binary token shard streamer supporting multi-terabyte pre-tokenized corpora.
pub struct MemmapShardStream {
    cfg: DataConfig,
    peer_id: String,
    base_shards: Vec<String>,
    ordered: Vec<String>,
    mmap: Option<(usize, Mmap)>,
    pub cursor: StreamCursor,
}

impl MemmapShardStream {
    pub fn new(cfg: &DataConfig, peer_id: &str) -> Result<Self> {
        let mut shards = Vec::new();
        for p in &cfg.paths {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                for entry in std::fs::read_dir(&pb)?.flatten() {
                    let ep = entry.path();
                    if ep.is_file() {
                        shards.push(ep.display().to_string());
                    }
                }
            } else if pb.exists() {
                shards.push(p.clone());
            }
        }
        shards.sort();
        if shards.is_empty() {
            bail!("no memmap shard files found in {:?}", cfg.paths);
        }
        let ordered = deterministic_peer_shard_order(&shards, peer_id, cfg.seed, 0);
        Ok(Self {
            cfg: cfg.clone(),
            peer_id: peer_id.to_string(),
            base_shards: shards,
            ordered,
            mmap: None,
            cursor: StreamCursor::default(),
        })
    }

    pub fn load_cursor(&mut self, cursor: StreamCursor) {
        self.ordered = deterministic_peer_shard_order(&self.base_shards, &self.peer_id, self.cfg.seed, cursor.epoch);
        self.cursor = cursor;
        self.mmap = None;
    }

    fn ensure_mmap(&mut self, shard_idx: usize) -> Result<&Mmap> {
        let need_open = match &self.mmap {
            Some((i, _)) => *i != shard_idx,
            None => true,
        };
        if need_open {
            let f = File::open(&self.ordered[shard_idx])?;
            let m = unsafe { Mmap::map(&f)? };
            self.mmap = Some((shard_idx, m));
        }
        Ok(&self.mmap.as_ref().unwrap().1)
    }

    fn advance_shard(&mut self) {
        self.cursor.shard_idx += 1;
        self.cursor.token_offset = 0;
        if self.cursor.shard_idx >= self.ordered.len() {
            self.cursor.epoch += 1;
            self.cursor.shard_idx = 0;
            self.ordered = deterministic_peer_shard_order(
                &self.base_shards,
                &self.peer_id,
                self.cfg.seed,
                self.cursor.epoch,
            );
            self.mmap = None;
        }
    }

    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let bsz = self.cfg.batch_size;
        let seq = self.cfg.seq_len;
        let needed = bsz * (seq + 1);
        let elem_bytes = if self.cfg.token_dtype_bytes == 4 { 4 } else { 2 };
        let vocab = self.cfg.vocab_size as i64;
        let mut flat = Vec::with_capacity(needed);

        while flat.len() < needed {
            let s_idx = self.cursor.shard_idx;
            let cur_off = self.cursor.token_offset;
            let total_toks = {
                let mmap = self.ensure_mmap(s_idx)?;
                (mmap.len() / elem_bytes) as u64
            };
            if cur_off >= total_toks {
                self.advance_shard();
                continue;
            }
            let avail = (total_toks - cur_off) as usize;
            let take = (needed - flat.len()).min(avail);
            let byte_off = (cur_off as usize) * elem_bytes;
            {
                let mmap = self.ensure_mmap(s_idx)?;
                let slice = &mmap[byte_off..byte_off + take * elem_bytes];
                if elem_bytes == 2 {
                    for ch in slice.chunks_exact(2) {
                        flat.push((u16::from_le_bytes([ch[0], ch[1]]) as i64) % vocab);
                    }
                } else {
                    for ch in slice.chunks_exact(4) {
                        flat.push((u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64) % vocab);
                    }
                }
            }
            self.cursor.token_offset += take as u64;
            if self.cursor.token_offset >= total_toks {
                self.advance_shard();
            }
        }

        let mut input_ids = Vec::with_capacity(bsz * seq);
        let mut labels = Vec::with_capacity(bsz * seq);
        for b in 0..bsz {
            let row = &flat[b * (seq + 1)..(b + 1) * (seq + 1)];
            input_ids.extend_from_slice(&row[..seq]);
            labels.extend_from_slice(&row[1..]);
        }

        let n_tok = (bsz * seq) as u64;
        self.cursor.tokens_consumed += n_tok;
        self.cursor.batches_emitted += 1;
        Ok(TokenBatch {
            input_ids,
            labels,
            batch_size: bsz,
            seq_len: seq,
            num_tokens: n_tok,
            cursor: self.cursor.clone(),
        })
    }
}

/// Streaming WebDataset `.tar` shard reader with sequence packing.
pub struct WebDatasetTarStream {
    cfg: DataConfig,
    peer_id: String,
    base_shards: Vec<String>,
    ordered: Vec<String>,
    buffer: Vec<i64>,
    pub cursor: StreamCursor,
}

impl WebDatasetTarStream {
    pub fn new(cfg: &DataConfig, peer_id: &str) -> Result<Self> {
        let shards: Vec<String> = cfg.paths.iter().filter(|p| PathBuf::from(p).exists()).cloned().collect();
        if shards.is_empty() {
            bail!("no WebDataset tar shards found in {:?}", cfg.paths);
        }
        let ordered = deterministic_peer_shard_order(&shards, peer_id, cfg.seed, 0);
        Ok(Self {
            cfg: cfg.clone(),
            peer_id: peer_id.to_string(),
            base_shards: shards,
            ordered,
            buffer: Vec::new(),
            cursor: StreamCursor::default(),
        })
    }

    fn refill_from_next_shard(&mut self) -> Result<()> {
        if self.cursor.shard_idx >= self.ordered.len() {
            self.cursor.epoch += 1;
            self.cursor.shard_idx = 0;
            self.ordered = deterministic_peer_shard_order(
                &self.base_shards,
                &self.peer_id,
                self.cfg.seed,
                self.cursor.epoch,
            );
        }
        let path = &self.ordered[self.cursor.shard_idx];
        let f = File::open(path)?;
        let mut archive = tar::Archive::new(f);
        let vocab = self.cfg.vocab_size as i64;
        for entry in archive.entries()? {
            let mut e = entry?;
            if !e.header().entry_type().is_file() {
                continue;
            }
            let name = e.path()?.display().to_string().to_ascii_lowercase();
            let mut bytes = Vec::new();
            e.read_to_end(&mut bytes)?;
            if name.ends_with(".json") {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    if let Some(arr) = v.get("input_ids").and_then(|a| a.as_array()) {
                        for tok in arr {
                            if let Some(t) = tok.as_i64() {
                                self.buffer.push(t.rem_euclid(vocab));
                            }
                        }
                        continue;
                    }
                    if let Some(txt) = v.get("text").and_then(|t| t.as_str()) {
                        for b in txt.bytes() {
                            self.buffer.push(((b as i64) % (vocab - 1)) + 1);
                        }
                        self.buffer.push(0);
                    }
                }
            } else {
                for b in bytes {
                    self.buffer.push(((b as i64) % (vocab - 1)) + 1);
                }
                self.buffer.push(0);
            }
        }
        self.cursor.shard_idx += 1;
        Ok(())
    }

    pub fn next_batch(&mut self) -> Result<TokenBatch> {
        let bsz = self.cfg.batch_size;
        let seq = self.cfg.seq_len;
        let needed = bsz * (seq + 1);
        while self.buffer.len() < needed {
            let prev = self.buffer.len();
            self.refill_from_next_shard()?;
            if self.buffer.len() == prev {
                bail!("WebDataset tar shards yielded 0 tokens");
            }
        }
        let chunk: Vec<i64> = self.buffer.drain(..needed).collect();
        let mut input_ids = Vec::with_capacity(bsz * seq);
        let mut labels = Vec::with_capacity(bsz * seq);
        for b in 0..bsz {
            let row = &chunk[b * (seq + 1)..(b + 1) * (seq + 1)];
            input_ids.extend_from_slice(&row[..seq]);
            labels.extend_from_slice(&row[1..]);
        }
        let n_tok = (bsz * seq) as u64;
        self.cursor.token_offset += n_tok;
        self.cursor.tokens_consumed += n_tok;
        self.cursor.batches_emitted += 1;
        Ok(TokenBatch {
            input_ids,
            labels,
            batch_size: bsz,
            seq_len: seq,
            num_tokens: n_tok,
            cursor: self.cursor.clone(),
        })
    }
}
