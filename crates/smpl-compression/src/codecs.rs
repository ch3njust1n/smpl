//! Rayon-parallel native Rust codecs (BF16, INT8, INT4, 4-bit E3M0, Top-K, DeMo Block-DCT) + EF21.

use anyhow::{bail, Result};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use half::{bf16, f16};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use smpl_core::{CodecKind, CompressionConfig};
use std::collections::HashMap;
use std::io::{Read, Write};

const MAGIC: &[u8; 4] = b"SMPC";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PayloadHeader {
    codec: CodecKind,
    numel: usize,
    block_size: usize,
    k_val: usize,
    buffers: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
pub struct CompressedPayload {
    pub codec: CodecKind,
    pub numel: usize,
    pub block_size: usize,
    pub k_val: usize,
    pub buffers: HashMap<String, Vec<u8>>,
}

impl CompressedPayload {
    pub fn raw_bytes(&self) -> usize {
        self.buffers.values().map(|v| v.len()).sum()
    }

    pub fn compression_ratio_vs_fp32(&self) -> f64 {
        (self.numel * 4) as f64 / (self.raw_bytes().max(1) as f64)
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        (self.numel * 2) as f64 / (self.raw_bytes().max(1) as f64)
    }

    pub fn to_bytes(&self, deflate: bool) -> Result<Vec<u8>> {
        let mut keys: Vec<String> = self.buffers.keys().cloned().collect();
        keys.sort();
        let meta_bufs: Vec<(String, usize)> = keys.iter().map(|k| (k.clone(), self.buffers[k].len())).collect();
        let hdr = PayloadHeader {
            codec: self.codec,
            numel: self.numel,
            block_size: self.block_size,
            k_val: self.k_val,
            buffers: meta_bufs,
        };
        let hdr_bytes = serde_json::to_vec(&hdr)?;
        let mut body = Vec::with_capacity(self.raw_bytes());
        for k in &keys {
            body.extend_from_slice(&self.buffers[k]);
        }
        let (wire_flag, final_body) = if deflate && !body.is_empty() {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&body)?;
            (1u8, enc.finish()?)
        } else {
            (0u8, body)
        };
        let mut out = Vec::with_capacity(9 + hdr_bytes.len() + final_body.len());
        out.extend_from_slice(MAGIC);
        out.push(wire_flag);
        out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&final_body);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 9 || &raw[0..4] != MAGIC {
            bail!("invalid CompressedPayload magic");
        }
        let wire_flag = raw[4];
        let hdr_len = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
        if 9 + hdr_len > raw.len() {
            bail!("truncated CompressedPayload header");
        }
        let hdr: PayloadHeader = serde_json::from_slice(&raw[9..9 + hdr_len])?;
        let body = if wire_flag == 1 {
            let mut dec = DeflateDecoder::new(&raw[9 + hdr_len..]);
            let mut v = Vec::new();
            dec.read_to_end(&mut v)?;
            v
        } else {
            raw[9 + hdr_len..].to_vec()
        };
        let mut buffers = HashMap::new();
        let mut off = 0usize;
        for (k, sz) in hdr.buffers {
            if off + sz > body.len() {
                bail!("truncated CompressedPayload buffer '{k}'");
            }
            buffers.insert(k, body[off..off + sz].to_vec());
            off += sz;
        }
        Ok(Self {
            codec: hdr.codec,
            numel: hdr.numel,
            block_size: hdr.block_size,
            k_val: hdr.k_val,
            buffers,
        })
    }
}

/// Per-fragment EF21 / DeMo residual error accumulator living in host RAM.
#[derive(Default)]
pub struct ErrorFeedbackBuffer {
    residuals: HashMap<usize, Vec<f32>>,
}

impl ErrorFeedbackBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_into(&self, fragment_id: usize, input: &[f32]) -> Vec<f32> {
        match self.residuals.get(&fragment_id) {
            Some(res) if res.len() == input.len() => input
                .par_iter()
                .zip(res.par_iter())
                .map(|(&a, &b)| a + b)
                .collect(),
            _ => input.to_vec(),
        }
    }

    pub fn update(&mut self, fragment_id: usize, compensated: &[f32], reconstructed: &[f32]) {
        let res: Vec<f32> = compensated
            .par_iter()
            .zip(reconstructed.par_iter())
            .map(|(&c, &r)| c - r)
            .collect();
        self.residuals.insert(fragment_id, res);
    }

    pub fn residual(&self, fragment_id: usize) -> Option<&[f32]> {
        self.residuals.get(&fragment_id).map(|v| v.as_slice())
    }
}

pub fn compress_with_ef(
    tensor: &[f32],
    fragment_id: usize,
    cfg: &CompressionConfig,
    ef: Option<&mut ErrorFeedbackBuffer>,
    seed: u64,
) -> Result<CompressedPayload> {
    if let Some(ef_buf) = ef {
        let comp = ef_buf.add_into(fragment_id, tensor);
        let payload = compress_tensor(&comp, cfg, seed)?;
        let recon = decompress_tensor(&payload)?;
        ef_buf.update(fragment_id, &comp, &recon);
        Ok(payload)
    } else {
        compress_tensor(tensor, cfg, seed)
    }
}

pub fn compress_tensor(tensor: &[f32], cfg: &CompressionConfig, seed: u64) -> Result<CompressedPayload> {
    let bs = cfg.block_size.max(8);
    let bs_even = if bs % 2 == 0 { bs } else { bs + 1 };
    match cfg.method {
        CodecKind::None => {
            let bytes = bytemuck::cast_slice(tensor).to_vec();
            Ok(CompressedPayload {
                codec: CodecKind::None,
                numel: tensor.len(),
                block_size: 1,
                k_val: tensor.len(),
                buffers: HashMap::from([("data".into(), bytes)]),
            })
        }
        CodecKind::Bf16 => {
            let vals: Vec<u16> = tensor.par_iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
            Ok(CompressedPayload {
                codec: CodecKind::Bf16,
                numel: tensor.len(),
                block_size: 1,
                k_val: tensor.len(),
                buffers: HashMap::from([("data".into(), bytemuck::cast_slice(&vals).to_vec())]),
            })
        }
        CodecKind::Int8 => encode_int8(tensor, bs, cfg.stochastic_rounding, seed),
        CodecKind::Int4 => encode_int4(tensor, bs_even, cfg.stochastic_rounding, seed),
        CodecKind::E3m0 => encode_e3m0(tensor, bs_even, cfg.stochastic_rounding, seed),
        CodecKind::TopK => encode_topk(tensor, cfg.sparsity),
        CodecKind::Demo => encode_demo(tensor, bs.min(256), cfg.sparsity, false),
        CodecKind::DemoInt8 => encode_demo(tensor, bs.min(256), cfg.sparsity, true),
    }
}

pub fn decompress_tensor(payload: &CompressedPayload) -> Result<Vec<f32>> {
    match payload.codec {
        CodecKind::None => {
            let raw = payload.buffers.get("data").ok_or_else(|| anyhow::anyhow!("missing data"))?;
            let floats: &[f32] = bytemuck::cast_slice(raw);
            Ok(floats[..payload.numel].to_vec())
        }
        CodecKind::Bf16 => {
            let raw = payload.buffers.get("data").ok_or_else(|| anyhow::anyhow!("missing data"))?;
            let bits: &[u16] = bytemuck::cast_slice(raw);
            Ok(bits[..payload.numel]
                .par_iter()
                .map(|&b| bf16::from_bits(b).to_f32())
                .collect())
        }
        CodecKind::Int8 => decode_int8(payload),
        CodecKind::Int4 => decode_int4(payload),
        CodecKind::E3m0 => decode_e3m0(payload),
        CodecKind::TopK => decode_topk(payload),
        CodecKind::Demo => decode_demo(payload, false),
        CodecKind::DemoInt8 => decode_demo(payload, true),
    }
}

fn encode_int8(tensor: &[f32], bs: usize, stochastic: bool, seed: u64) -> Result<CompressedPayload> {
    let n = tensor.len();
    let n_blocks = (n + bs - 1) / bs;
    let res: Vec<(u16, Vec<u8>)> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let start = bi * bs;
            let end = (start + bs).min(n);
            let slice = &tensor[start..end];
            let max_abs = slice.iter().fold(0.0f32, |acc, &x| acc.max(x.abs())).max(1e-12);
            let scale_f16 = f16::from_f32(max_abs / 127.0);
            let inv_scale = 1.0 / scale_f16.to_f32().max(1e-12);
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ (bi as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let mut q = vec![0u8; bs];
            for (i, &x) in slice.iter().enumerate() {
                let s = x * inv_scale;
                let r = if stochastic {
                    let fl = s.floor();
                    if rng.gen::<f32>() < (s - fl) { fl + 1.0 } else { fl }
                } else {
                    s.round()
                };
                q[i] = (r.clamp(-127.0, 127.0) as i8) as u8;
            }
            (scale_f16.to_bits(), q)
        })
        .collect();

    let mut scales = Vec::with_capacity(n_blocks);
    let mut q_all = Vec::with_capacity(n_blocks * bs);
    for (sc, qb) in res {
        scales.push(sc);
        q_all.extend_from_slice(&qb);
    }
    Ok(CompressedPayload {
        codec: CodecKind::Int8,
        numel: n,
        block_size: bs,
        k_val: n,
        buffers: HashMap::from([
            ("q".into(), q_all),
            ("scales".into(), bytemuck::cast_slice(&scales).to_vec()),
        ]),
    })
}

fn decode_int8(p: &CompressedPayload) -> Result<Vec<f32>> {
    let bs = p.block_size;
    let q = p.buffers.get("q").ok_or_else(|| anyhow::anyhow!("missing q"))?;
    let scales: &[u16] = bytemuck::cast_slice(p.buffers.get("scales").ok_or_else(|| anyhow::anyhow!("missing scales"))?);
    let mut out: Vec<f32> = scales
        .par_iter()
        .enumerate()
        .flat_map_iter(|(bi, &sb)| {
            let sc = f16::from_bits(sb).to_f32();
            q[bi * bs..(bi + 1) * bs].iter().map(move |&b| (b as i8) as f32 * sc)
        })
        .collect();
    out.truncate(p.numel);
    Ok(out)
}

fn encode_int4(tensor: &[f32], bs: usize, stochastic: bool, seed: u64) -> Result<CompressedPayload> {
    let n = tensor.len();
    let n_blocks = (n + bs - 1) / bs;
    let res: Vec<(u16, Vec<u8>)> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let start = bi * bs;
            let end = (start + bs).min(n);
            let slice = &tensor[start..end];
            let max_abs = slice.iter().fold(0.0f32, |acc, &x| acc.max(x.abs())).max(1e-12);
            let scale_f16 = f16::from_f32(max_abs / 7.0);
            let inv_scale = 1.0 / scale_f16.to_f32().max(1e-12);
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ (bi as u64).wrapping_mul(0x517CC1B727220A95));
            let mut packed = vec![0u8; bs / 2];
            for pair in 0..(bs / 2) {
                let mut nib = [7u8; 2];
                for sub in 0..2 {
                    let idx = pair * 2 + sub;
                    if idx < slice.len() {
                        let s = slice[idx] * inv_scale;
                        let r = if stochastic {
                            let fl = s.floor();
                            if rng.gen::<f32>() < (s - fl) { fl + 1.0 } else { fl }
                        } else {
                            s.round()
                        };
                        nib[sub] = (r.clamp(-7.0, 7.0) as i8 + 7) as u8;
                    }
                }
                packed[pair] = (nib[0] & 0x0F) | ((nib[1] & 0x0F) << 4);
            }
            (scale_f16.to_bits(), packed)
        })
        .collect();

    let mut scales = Vec::with_capacity(n_blocks);
    let mut packed_all = Vec::with_capacity(n_blocks * (bs / 2));
    for (sc, pb) in res {
        scales.push(sc);
        packed_all.extend_from_slice(&pb);
    }
    Ok(CompressedPayload {
        codec: CodecKind::Int4,
        numel: n,
        block_size: bs,
        k_val: n,
        buffers: HashMap::from([
            ("packed".into(), packed_all),
            ("scales".into(), bytemuck::cast_slice(&scales).to_vec()),
        ]),
    })
}

fn decode_int4(p: &CompressedPayload) -> Result<Vec<f32>> {
    let bs = p.block_size;
    let packed = p.buffers.get("packed").ok_or_else(|| anyhow::anyhow!("missing packed"))?;
    let scales: &[u16] = bytemuck::cast_slice(p.buffers.get("scales").ok_or_else(|| anyhow::anyhow!("missing scales"))?);
    let mut out: Vec<f32> = scales
        .par_iter()
        .enumerate()
        .flat_map_iter(|(bi, &sb)| {
            let sc = f16::from_bits(sb).to_f32();
            packed[bi * (bs / 2)..(bi + 1) * (bs / 2)].iter().flat_map(move |&byte| {
                let lo = ((byte & 0x0F) as i32 - 7) as f32 * sc;
                let hi = (((byte >> 4) & 0x0F) as i32 - 7) as f32 * sc;
                [lo, hi]
            })
        })
        .collect();
    out.truncate(p.numel);
    Ok(out)
}

/// Streaming-DiLoCo 4-bit E3M0 log-magnitude codec: 1 sign bit + 3 exponent bits (`0` or `2^(e-7)*scale`).
fn encode_e3m0(tensor: &[f32], bs: usize, stochastic: bool, seed: u64) -> Result<CompressedPayload> {
    let n = tensor.len();
    let n_blocks = (n + bs - 1) / bs;
    let res: Vec<(u16, Vec<u8>)> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let start = bi * bs;
            let end = (start + bs).min(n);
            let slice = &tensor[start..end];
            let max_abs = slice.iter().fold(0.0f32, |acc, &x| acc.max(x.abs())).max(1e-12);
            let scale_f16 = f16::from_f32(max_abs);
            let inv_scale = 1.0 / scale_f16.to_f32().max(1e-12);
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ (bi as u64).wrapping_mul(0xD6E8FEB86659FD93));
            let mut packed = vec![0u8; bs / 2];
            for pair in 0..(bs / 2) {
                let mut nib = [0u8; 2];
                for sub in 0..2 {
                    let idx = pair * 2 + sub;
                    if idx < slice.len() {
                        let norm = slice[idx] * inv_scale;
                        let sign = if norm < 0.0 { 1u8 } else { 0u8 };
                        let mag = norm.abs();
                        let exp_code = if mag < 2.0f32.powi(-7) {
                            0u8
                        } else {
                            let lg = mag.log2().clamp(-7.0, 0.0);
                            let chosen = if stochastic {
                                let lo_e = lg.floor();
                                let lo_v = if lo_e <= -7.0 { 0.0 } else { 2.0f32.powf(lo_e) };
                                let hi_v = 2.0f32.powf((lo_e + 1.0).min(0.0));
                                let prob = ((mag - lo_v) / (hi_v - lo_v).max(1e-12)).clamp(0.0, 1.0);
                                if rng.gen::<f32>() < prob { lo_e + 1.0 } else { lo_e }
                            } else {
                                lg.round()
                            };
                            if chosen < -6.0 { 0u8 } else { ((chosen + 7.0).clamp(1.0, 7.0)) as u8 }
                        };
                        nib[sub] = (sign << 3) | (exp_code & 0x07);
                    }
                }
                packed[pair] = (nib[0] & 0x0F) | ((nib[1] & 0x0F) << 4);
            }
            (scale_f16.to_bits(), packed)
        })
        .collect();

    let mut scales = Vec::with_capacity(n_blocks);
    let mut packed_all = Vec::with_capacity(n_blocks * (bs / 2));
    for (sc, pb) in res {
        scales.push(sc);
        packed_all.extend_from_slice(&pb);
    }
    Ok(CompressedPayload {
        codec: CodecKind::E3m0,
        numel: n,
        block_size: bs,
        k_val: n,
        buffers: HashMap::from([
            ("packed".into(), packed_all),
            ("scales".into(), bytemuck::cast_slice(&scales).to_vec()),
        ]),
    })
}

fn decode_e3m0(p: &CompressedPayload) -> Result<Vec<f32>> {
    let bs = p.block_size;
    let packed = p.buffers.get("packed").ok_or_else(|| anyhow::anyhow!("missing packed"))?;
    let scales: &[u16] = bytemuck::cast_slice(p.buffers.get("scales").ok_or_else(|| anyhow::anyhow!("missing scales"))?);
    let mut out: Vec<f32> = scales
        .par_iter()
        .enumerate()
        .flat_map_iter(|(bi, &sb)| {
            let sc = f16::from_bits(sb).to_f32();
            packed[bi * (bs / 2)..(bi + 1) * (bs / 2)].iter().flat_map(move |&byte| {
                let dec = |n: u8| -> f32 {
                    let e = n & 0x07;
                    if e == 0 {
                        0.0
                    } else {
                        let s = if (n & 0x08) != 0 { -1.0 } else { 1.0 };
                        s * 2.0f32.powi((e as i32) - 7) * sc
                    }
                };
                [dec(byte & 0x0F), dec((byte >> 4) & 0x0F)]
            })
        })
        .collect();
    out.truncate(p.numel);
    Ok(out)
}

fn encode_topk(tensor: &[f32], sparsity: f32) -> Result<CompressedPayload> {
    let n = tensor.len();
    let k = ((n as f32 * sparsity.clamp(1e-5, 1.0)).ceil() as usize).clamp(1, n.max(1));
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if k < n {
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            tensor[b as usize].abs().total_cmp(&tensor[a as usize].abs())
        });
        idx.truncate(k);
    }
    let vals: Vec<u16> = idx.iter().map(|&i| bf16::from_f32(tensor[i as usize]).to_bits()).collect();
    Ok(CompressedPayload {
        codec: CodecKind::TopK,
        numel: n,
        block_size: 1,
        k_val: k,
        buffers: HashMap::from([
            ("indices".into(), bytemuck::cast_slice(&idx).to_vec()),
            ("values".into(), bytemuck::cast_slice(&vals).to_vec()),
        ]),
    })
}

fn decode_topk(p: &CompressedPayload) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; p.numel];
    let idx: &[u32] = bytemuck::cast_slice(p.buffers.get("indices").ok_or_else(|| anyhow::anyhow!("missing indices"))?);
    let vals: &[u16] = bytemuck::cast_slice(p.buffers.get("values").ok_or_else(|| anyhow::anyhow!("missing values"))?);
    for (&i, &vb) in idx.iter().zip(vals.iter()) {
        if (i as usize) < out.len() {
            out[i as usize] = bf16::from_bits(vb).to_f32();
        }
    }
    Ok(out)
}

fn build_dct_matrix(n: usize) -> Vec<f32> {
    let mut mat = vec![0.0f32; n * n];
    let s0 = (1.0 / n as f64).sqrt();
    let s1 = (2.0 / n as f64).sqrt();
    for k in 0..n {
        let scale = if k == 0 { s0 } else { s1 };
        for i in 0..n {
            let angle = std::f64::consts::PI * (2.0 * i as f64 + 1.0) * (k as f64) / (2.0 * n as f64);
            mat[k * n + i] = (scale * angle.cos()) as f32;
        }
    }
    mat
}

/// DeMo: Orthonormal Block-DCT + Per-Block Top-K with 1-byte uint8 local indices (20x-100x compression!).
fn encode_demo(tensor: &[f32], block_size: usize, sparsity: f32, quant_int8: bool) -> Result<CompressedPayload> {
    let n = tensor.len();
    let bs = block_size.clamp(8, 256).min(n.max(8));
    let n_blocks = (n + bs - 1) / bs;
    let k_pb = ((bs as f32 * sparsity.clamp(1e-4, 1.0)).ceil() as usize).clamp(1, bs);
    let dct = build_dct_matrix(bs);

    let blocks_out: Vec<(Vec<u8>, Vec<u8>, u16)> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let start = bi * bs;
            let end = (start + bs).min(n);
            let mut x = vec![0.0f32; bs];
            x[..(end - start)].copy_from_slice(&tensor[start..end]);

            // Forward orthonormal DCT: y[k] = sum_i dct[k, i] * x[i]
            let mut freq = vec![0.0f32; bs];
            for k in 0..bs {
                let row = &dct[k * bs..(k + 1) * bs];
                let mut sum = 0.0f32;
                for i in 0..bs {
                    sum += row[i] * x[i];
                }
                freq[k] = sum;
            }

            let mut order: Vec<usize> = (0..bs).collect();
            if k_pb < bs {
                order.select_nth_unstable_by(k_pb - 1, |&a, &b| freq[b].abs().total_cmp(&freq[a].abs()));
                order.truncate(k_pb);
            }
            let idx_u8: Vec<u8> = order.iter().map(|&i| i as u8).collect();
            if quant_int8 {
                let max_abs = order.iter().fold(0.0f32, |m, &i| m.max(freq[i].abs())).max(1e-12);
                let sc = f16::from_f32(max_abs / 127.0);
                let inv = 1.0 / sc.to_f32().max(1e-12);
                let vals: Vec<u8> = order
                    .iter()
                    .map(|&i| ((freq[i] * inv).round().clamp(-127.0, 127.0) as i8) as u8)
                    .collect();
                (idx_u8, vals, sc.to_bits())
            } else {
                let vals_u16: Vec<u16> = order.iter().map(|&i| bf16::from_f32(freq[i]).to_bits()).collect();
                (idx_u8, bytemuck::cast_slice(&vals_u16).to_vec(), 0u16)
            }
        })
        .collect();

    let mut idx_all = Vec::with_capacity(n_blocks * k_pb);
    let mut vals_all = Vec::with_capacity(n_blocks * k_pb * if quant_int8 { 1 } else { 2 });
    let mut scales = Vec::with_capacity(n_blocks);
    for (ib, vb, sc) in blocks_out {
        idx_all.extend_from_slice(&ib);
        vals_all.extend_from_slice(&vb);
        if quant_int8 {
            scales.push(sc);
        }
    }

    let mut buffers = HashMap::from([("indices".into(), idx_all), ("values".into(), vals_all)]);
    if quant_int8 {
        buffers.insert("scales".into(), bytemuck::cast_slice(&scales).to_vec());
    }
    Ok(CompressedPayload {
        codec: if quant_int8 { CodecKind::DemoInt8 } else { CodecKind::Demo },
        numel: n,
        block_size: bs,
        k_val: k_pb,
        buffers,
    })
}

fn decode_demo(p: &CompressedPayload, quant_int8: bool) -> Result<Vec<f32>> {
    let bs = p.block_size;
    let k_pb = p.k_val;
    let idx_all = p.buffers.get("indices").ok_or_else(|| anyhow::anyhow!("missing indices"))?;
    let vals_all = p.buffers.get("values").ok_or_else(|| anyhow::anyhow!("missing values"))?;
    let scales: Option<&[u16]> = if quant_int8 {
        Some(bytemuck::cast_slice(p.buffers.get("scales").ok_or_else(|| anyhow::anyhow!("missing scales"))?))
    } else {
        None
    };
    let n_blocks = idx_all.len() / k_pb.max(1);
    let dct = build_dct_matrix(bs);

    let mut out: Vec<f32> = (0..n_blocks)
        .into_par_iter()
        .flat_map_iter(|bi| {
            let mut freq = vec![0.0f32; bs];
            let i_slice = &idx_all[bi * k_pb..(bi + 1) * k_pb];
            if let Some(sc_arr) = scales {
                let sc = f16::from_bits(sc_arr[bi]).to_f32();
                let v_slice = &vals_all[bi * k_pb..(bi + 1) * k_pb];
                for (&pos, &qv) in i_slice.iter().zip(v_slice.iter()) {
                    freq[pos as usize] = (qv as i8) as f32 * sc;
                }
            } else {
                let v_u16: &[u16] = bytemuck::cast_slice(&vals_all[bi * k_pb * 2..(bi + 1) * k_pb * 2]);
                for (&pos, &vb) in i_slice.iter().zip(v_u16.iter()) {
                    freq[pos as usize] = bf16::from_bits(vb).to_f32();
                }
            }
            // Inverse orthonormal DCT: x[i] = sum_k dct[k, i] * freq[k]
            let mut x = vec![0.0f32; bs];
            for k in 0..bs {
                let f = freq[k];
                if f == 0.0 {
                    continue;
                }
                let row = &dct[k * bs..(k + 1) * bs];
                for i in 0..bs {
                    x[i] += row[i] * f;
                }
            }
            x.into_iter()
        })
        .collect();
    out.truncate(p.numel);
    Ok(out)
}
