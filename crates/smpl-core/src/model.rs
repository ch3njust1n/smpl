//! Frontier Transformer & Sparse MoE model presets (micro -> 405B dense & 128B MoE)
//! plus analytical zero-memory parameter, VRAM, and WAN bandwidth estimator.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPreset {
    Micro,
    Tiny,
    Small,
    B1,
    B7,
    B70,
    B120,
    B405,
    Moe16B,
    Moe128B,
}

impl ModelPreset {
    pub fn all() -> &'static [ModelPreset] {
        &[
            Self::Micro,
            Self::Tiny,
            Self::Small,
            Self::B1,
            Self::B7,
            Self::B70,
            Self::B120,
            Self::B405,
            Self::Moe16B,
            Self::Moe128B,
        ]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "micro" => Some(Self::Micro),
            "tiny" => Some(Self::Tiny),
            "small" => Some(Self::Small),
            "1b" | "b1" => Some(Self::B1),
            "7b" | "b7" => Some(Self::B7),
            "70b" | "b70" => Some(Self::B70),
            "120b" | "b120" => Some(Self::B120),
            "405b" | "b405" => Some(Self::B405),
            "moe-16b" | "moe16b" => Some(Self::Moe16B),
            "moe-128b" | "moe128b" => Some(Self::Moe128B),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Micro => "micro",
            Self::Tiny => "tiny",
            Self::Small => "small",
            Self::B1 => "1b",
            Self::B7 => "7b",
            Self::B70 => "70b",
            Self::B120 => "120b",
            Self::B405 => "405b",
            Self::Moe16B => "moe-16b",
            Self::Moe128B => "moe-128b",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSpec {
    pub preset: Option<String>,
    pub is_moe: bool,
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub hidden_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f64,
    pub qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_aux_loss_coef: f64,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self::from_preset(ModelPreset::Tiny)
    }
}

impl ModelSpec {
    pub fn from_preset(p: ModelPreset) -> Self {
        match p {
            ModelPreset::Micro => Self {
                preset: Some("micro".into()),
                is_moe: false,
                vocab_size: 1024,
                dim: 128,
                n_layers: 2,
                n_heads: 4,
                n_kv_heads: 2,
                hidden_dim: 384,
                max_seq_len: 256,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::Tiny => Self {
                preset: Some("tiny".into()),
                is_moe: false,
                vocab_size: 4096,
                dim: 256,
                n_layers: 6,
                n_heads: 4,
                n_kv_heads: 2,
                hidden_dim: 768,
                max_seq_len: 512,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::Small => Self {
                preset: Some("small".into()),
                is_moe: false,
                vocab_size: 4096,
                dim: 512,
                n_layers: 8,
                n_heads: 8,
                n_kv_heads: 4,
                hidden_dim: 1408,
                max_seq_len: 1024,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::B1 => Self {
                preset: Some("1b".into()),
                is_moe: false,
                vocab_size: 32_000,
                dim: 2048,
                n_layers: 16,
                n_heads: 16,
                n_kv_heads: 4,
                hidden_dim: 5632,
                max_seq_len: 4096,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::B7 => Self {
                preset: Some("7b".into()),
                is_moe: false,
                vocab_size: 32_000,
                dim: 4096,
                n_layers: 32,
                n_heads: 32,
                n_kv_heads: 8,
                hidden_dim: 11_008,
                max_seq_len: 8192,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::B70 => Self {
                preset: Some("70b".into()),
                is_moe: false,
                vocab_size: 128_256,
                dim: 8192,
                n_layers: 80,
                n_heads: 64,
                n_kv_heads: 8,
                hidden_dim: 28_672,
                max_seq_len: 8192,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::B120 => Self {
                preset: Some("120b".into()),
                is_moe: false,
                vocab_size: 128_256,
                dim: 10_240,
                n_layers: 88,
                n_heads: 80,
                n_kv_heads: 8,
                hidden_dim: 35_840,
                max_seq_len: 8192,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::B405 => Self {
                preset: Some("405b".into()),
                is_moe: false,
                vocab_size: 128_256,
                dim: 16_384,
                n_layers: 126,
                n_heads: 128,
                n_kv_heads: 8,
                hidden_dim: 53_248,
                max_seq_len: 8192,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 1,
                num_experts_per_tok: 1,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::Moe16B => Self {
                preset: Some("moe-16b".into()),
                is_moe: true,
                vocab_size: 32_000,
                dim: 2560,
                n_layers: 28,
                n_heads: 20,
                n_kv_heads: 4,
                hidden_dim: 2048,
                max_seq_len: 4096,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 32,
                num_experts_per_tok: 2,
                moe_aux_loss_coef: 0.01,
            },
            ModelPreset::Moe128B => Self {
                preset: Some("moe-128b".into()),
                is_moe: true,
                vocab_size: 128_256,
                dim: 5120,
                n_layers: 64,
                n_heads: 40,
                n_kv_heads: 8,
                hidden_dim: 3584,
                max_seq_len: 8192,
                rope_theta: 500_000.0,
                qk_norm: true,
                tie_word_embeddings: false,
                num_experts: 32,
                num_experts_per_tok: 2,
                moe_aux_loss_coef: 0.01,
            },
        }
    }

    /// Generate exact `(tensor_name, shape)` schema without allocating a single byte of GPU RAM!
    /// Enables exact 120B/405B fragmentation planning, torrent manifests, and memory estimation.
    pub fn parameter_schema(&self) -> Vec<(String, Vec<usize>)> {
        let mut out = Vec::new();
        let head_dim = self.dim / self.n_heads;
        let kv_dim = self.n_kv_heads * head_dim;

        out.push(("tok_embeddings.weight".into(), vec![self.vocab_size, self.dim]));
        for l in 0..self.n_layers {
            let p = format!("layers.{l}");
            out.push((format!("{p}.attn_norm.weight"), vec![self.dim]));
            out.push((format!("{p}.attn.q_proj.weight"), vec![self.dim, self.dim]));
            out.push((format!("{p}.attn.k_proj.weight"), vec![kv_dim, self.dim]));
            out.push((format!("{p}.attn.v_proj.weight"), vec![kv_dim, self.dim]));
            out.push((format!("{p}.attn.o_proj.weight"), vec![self.dim, self.dim]));
            if self.qk_norm {
                out.push((format!("{p}.attn.q_norm.weight"), vec![head_dim]));
                out.push((format!("{p}.attn.k_norm.weight"), vec![head_dim]));
            }
            out.push((format!("{p}.ffn_norm.weight"), vec![self.dim]));
            if self.is_moe {
                out.push((format!("{p}.ffn.router.weight"), vec![self.num_experts, self.dim]));
                for e in 0..self.num_experts {
                    out.push((format!("{p}.ffn.experts.{e}.gate_proj.weight"), vec![self.hidden_dim, self.dim]));
                    out.push((format!("{p}.ffn.experts.{e}.up_proj.weight"), vec![self.hidden_dim, self.dim]));
                    out.push((format!("{p}.ffn.experts.{e}.down_proj.weight"), vec![self.dim, self.hidden_dim]));
                }
            } else {
                out.push((format!("{p}.ffn.gate_proj.weight"), vec![self.hidden_dim, self.dim]));
                out.push((format!("{p}.ffn.up_proj.weight"), vec![self.hidden_dim, self.dim]));
                out.push((format!("{p}.ffn.down_proj.weight"), vec![self.dim, self.hidden_dim]));
            }
        }
        out.push(("norm.weight".into(), vec![self.dim]));
        if !self.tie_word_embeddings {
            out.push(("lm_head.weight".into(), vec![self.vocab_size, self.dim]));
        }
        out
    }
}

pub fn resolve_model_spec(spec: &ModelSpec) -> ModelSpec {
    if let Some(ref p) = spec.preset {
        if let Some(preset) = ModelPreset::from_name(p) {
            return ModelSpec::from_preset(preset);
        }
    }
    spec.clone()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEstimate {
    pub label: String,
    pub total_params: u64,
    pub active_params: u64,
    pub bf16_weights_gb: f64,
    pub adamw_fp32_state_gb: f64,
    pub min_gpus_80gb_fsdp: usize,
    pub wan_bf16_gb_per_sync: f64,
    pub wan_e3m0_4bit_gb_per_sync: f64,
    pub wan_demo_2pct_gb_per_sync: f64,
    pub peak_frag_gb_at_64_frags_4bit: f64,
    pub torrent_pieces_at_16mb_bf16: u64,
}

pub fn estimate_model(spec: &ModelSpec) -> ModelEstimate {
    let resolved = resolve_model_spec(spec);
    let schema = resolved.parameter_schema();
    let mut total: u64 = 0;
    let mut expert_total: u64 = 0;
    for (name, shape) in &schema {
        let numel: u64 = shape.iter().map(|&d| d as u64).product();
        total += numel;
        if name.contains(".experts.") {
            expert_total += numel;
        }
    }
    let active = if resolved.is_moe && resolved.num_experts > 0 {
        (total - expert_total)
            + (expert_total as f64 * (resolved.num_experts_per_tok as f64 / resolved.num_experts as f64)) as u64
    } else {
        total
    };

    let bf16_gb = (total as f64 * 2.0) / 1e9;
    let adamw_gb = (total as f64 * 16.0) / 1e9;
    let min_gpus = ((adamw_gb / 60.0).ceil() as usize).max(1);
    let e3m0_gb = (total as f64 * 0.53125) / 1e9;
    let demo_2pct_gb = (total as f64 * 0.02 * 3.0) / 1e9; // 1B uint8 local idx + 2B bf16 val
    let pieces_16mb = ((total * 2) + (16 * 1024 * 1024 - 1)) / (16 * 1024 * 1024);

    ModelEstimate {
        label: resolved.preset.unwrap_or_else(|| "custom".into()),
        total_params: total,
        active_params: active,
        bf16_weights_gb: bf16_gb,
        adamw_fp32_state_gb: adamw_gb,
        min_gpus_80gb_fsdp: min_gpus,
        wan_bf16_gb_per_sync: bf16_gb,
        wan_e3m0_4bit_gb_per_sync: e3m0_gb,
        wan_demo_2pct_gb_per_sync: demo_2pct_gb,
        peak_frag_gb_at_64_frags_4bit: e3m0_gb / 64.0,
        torrent_pieces_at_16mb_bf16: pieces_16mb,
    }
}
