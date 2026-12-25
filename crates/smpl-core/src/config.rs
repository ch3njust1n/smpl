//! Strongly-typed configuration schema for SMPL v2 nodes (Trainers, Pure Seeders, Verifiers).

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::fragment::FragmentStrategy;
use crate::model::ModelSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerRole {
    /// Active compute island: downloads missing pieces, trains locally, joins hyperedges, and seeds updates.
    Trainer,
    /// Pure BitTorrent-style seeder (no GPU required): seeds rolling checkpoints, fragment pieces, and TB data shards.
    Seeder,
    /// Lightweight witness/verifier: evaluates held-out validation loss and gossips signed quality attestations.
    Verifier,
}

impl Default for PeerRole {
    fn default() -> Self {
        Self::Trainer
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncStrategy {
    /// Soft token-weighted consensus pull + DiLoCo Outer Nesterov Momentum (anti-collapse default).
    GossipOuter,
    /// Compressed pseudo-gradients + index-free SPARTA sparse parameter averaging (ultra-low WAN bandwidth).
    HybridSparta,
    /// Boltzmann (temperature-scaled softmax-loss) model soup merge — fitness-guided without argmax collapse.
    BoltzmannSoup,
    /// Modern Multi-Frequency / Quality-Diversity PBT: bottom-p% truncation exploit from top-q% Pareto
    /// (fitness + novelty) mentors, soft interpolation, inner hyperparameter perturbation, and cooldown protection.
    ModernPbt,
}

impl Default for SyncStrategy {
    fn default() -> Self {
        Self::GossipOuter
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopologyPolicy {
    Random,
    LatencyTiered,
    SmallWorld,
}

impl Default for TopologyPolicy {
    fn default() -> Self {
        Self::LatencyTiered
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecKind {
    None,
    Bf16,
    Int8,
    Int4,
    E3m0,
    TopK,
    Demo,
    DemoInt8,
}

impl Default for CodecKind {
    fn default() -> Self {
        Self::Int8
    }
}

impl CodecKind {
    pub fn is_sparse(self) -> bool {
        matches!(self, Self::TopK | Self::Demo | Self::DemoInt8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InnerOptimKind {
    AdamW,
    Muon,
    Sgd,
}

impl Default for InnerOptimKind {
    fn default() -> Self {
        Self::Muon
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OuterOptimKind {
    Nesterov,
    AdamW,
    Average,
    Rda,
}

impl Default for OuterOptimKind {
    fn default() -> Self {
        Self::Nesterov
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StalenessMode {
    None,
    Polynomial,
    Exponential,
    Lookahead,
}

impl Default for StalenessMode {
    fn default() -> Self {
        Self::Polynomial
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByzantineFilter {
    None,
    TrimmedMean,
    Median,
    CosineKrum,
}

impl Default for ByzantineFilter {
    fn default() -> Self {
        Self::CosineKrum
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataSourceKind {
    SyntheticMarkov,
    SyntheticCopy,
    MemmapShards,
    WebDatasetTar,
    TorrentShards,
}

impl Default for DataSourceKind {
    fn default() -> Self {
        Self::SyntheticMarkov
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HypergraphConfig {
    /// Hyperedge clique size u (>= 2).
    pub uniform: usize,
    /// Max simultaneous active hyperedges r per peer (>= 1).
    pub regular: usize,
    /// Min distinct new members v relative to active hyperedges (simple hypergraph invariant).
    pub variety: usize,
    /// Number of hyperedge rounds to execute (0 = run continuously until stopped, BitTorrent style!).
    pub hyperepochs: usize,
    /// Inner optimization steps H per hyperedge (for TB-scale streaming data).
    pub local_steps: usize,
    /// Quorum + adaptive grace window inside hyperedges (false = strict barrier).
    pub async_mid: bool,
    /// Minimum clique fraction required to commit when async_mid = true.
    pub quorum_ratio: f64,
    /// Adaptive grace window (ms) after quorum is reached.
    pub grace_window_ms: u64,
    /// Hard round timeout (ms) for fault tolerance against crashed/preempted peers.
    pub round_timeout_ms: u64,
    pub sync_strategy: SyncStrategy,
    pub topology_policy: TopologyPolicy,
    /// Probability of recruiting cross-DC bridge peers under LatencyTiered topology.
    pub cross_dc_bridge_prob: f64,
    /// Toggle outer gradient aggregation (false runs pure Modern PBT without gradient averaging).
    pub use_allreduce: bool,
}

impl Default for HypergraphConfig {
    fn default() -> Self {
        Self {
            uniform: 3,
            regular: 1,
            variety: 1,
            hyperepochs: 12,
            local_steps: 16,
            async_mid: true,
            quorum_ratio: 0.67,
            grace_window_ms: 1500,
            round_timeout_ms: 30_000,
            sync_strategy: SyncStrategy::GossipOuter,
            topology_policy: TopologyPolicy::LatencyTiered,
            cross_dc_bridge_prob: 0.35,
            use_allreduce: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiversityConfig {
    /// Enable closed-loop anti-collapse & LMC basin-drift controller.
    pub enabled: bool,
    /// Target minimum relative parameter dispersion D_min (below this = collapse risk!).
    pub target_dispersion_min: f32,
    /// Target maximum relative parameter dispersion D_max (above this = LMC basin-drift risk!).
    pub target_dispersion_max: f32,
    /// Initial consensus mixing alpha in (0, 1].
    pub base_consensus_alpha: f32,
    pub min_consensus_alpha: f32,
    pub max_consensus_alpha: f32,
    /// Initial Boltzmann softmax temperature tau for fitness-weighted merging.
    pub boltzmann_temp: f32,
    pub min_boltzmann_temp: f32,
    pub max_boltzmann_temp: f32,
    /// Modern PBT truncation: only peers in the bottom `pbt_bottom_frac` of a clique exploit.
    pub pbt_bottom_frac: f32,
    /// Modern PBT mentor pool: exploit selects from the top `pbt_top_frac` (never single argmax!).
    pub pbt_top_frac: f32,
    /// Modern PBT inner LR multiplicative perturbation factor (e.g. 0.2 -> multiply LR by 0.8 or 1.2).
    pub pbt_lr_perturb: f64,
    /// Multi-Frequency PBT protection cooldown (rounds) preventing immediate overwrite of a newly migrated lineage.
    pub migration_cooldown_rounds: usize,
    /// Weight given to parameter-space novelty (distance from centroid) in Pareto mentor selection.
    pub novelty_weight: f32,
    /// Partial interpolation factor beta in (0, 1] for PBT mentor pulls (preserves LMC & diversity).
    pub anchor_blend_beta: f32,
}

impl Default for DiversityConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_dispersion_min: 2e-3,
            target_dispersion_max: 8e-2,
            base_consensus_alpha: 0.5,
            min_consensus_alpha: 0.15,
            max_consensus_alpha: 0.85,
            boltzmann_temp: 0.5,
            min_boltzmann_temp: 0.1,
            max_boltzmann_temp: 5.0,
            pbt_bottom_frac: 0.25,
            pbt_top_frac: 0.25,
            pbt_lr_perturb: 0.20,
            migration_cooldown_rounds: 3,
            novelty_weight: 0.25,
            anchor_blend_beta: 0.65,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FragmentConfig {
    pub num_fragments: usize,
    pub strategy: FragmentStrategy,
    /// Synchronize 1 fragment per round in streaming rotation to eliminate peak WAN bandwidth spikes.
    pub streaming_overlap: bool,
    /// Keep anchor snapshots and outer optimizer states in host RAM (0 extra GPU VRAM).
    pub offload_outer_state_to_cpu: bool,
    /// Optional subset of fragment IDs owned by this node.
    pub owned_fragment_ids: Option<Vec<usize>>,
}

impl Default for FragmentConfig {
    fn default() -> Self {
        Self {
            num_fragments: 4,
            strategy: FragmentStrategy::GreedyBinPack,
            streaming_overlap: true,
            offload_outer_state_to_cpu: true,
            owned_fragment_ids: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionConfig {
    pub method: CodecKind,
    /// Keep fraction k in (0, 1] for TopK / DeMo / DeMoInt8.
    pub sparsity: f32,
    /// Block size for block-scaled quantization and DeMo DCT transforms.
    pub block_size: usize,
    /// Maintain local EF21 / momentum residual buffer.
    pub error_feedback: bool,
    pub stochastic_rounding: bool,
    /// Apply fast deflate wire compression over serialized payloads.
    pub wire_deflate: bool,
    /// Enable index-free SPARTA sparse parameter averaging trickle.
    pub sparta_enabled: bool,
    pub sparta_ratio: f32,
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            method: CodecKind::E3m0,
            sparsity: 0.05,
            block_size: 64,
            error_feedback: true,
            stochastic_rounding: true,
            wire_deflate: false,
            sparta_enabled: true,
            sparta_ratio: 0.005,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InnerOptimConfig {
    pub kind: InnerOptimKind,
    pub lr: f64,
    pub muon_lr: f64,
    pub muon_momentum: f64,
    pub muon_ns_steps: usize,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub grad_clip: f64,
    pub grad_accum_steps: usize,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub min_lr_ratio: f64,
    pub use_bf16: bool,
}

impl Default for InnerOptimConfig {
    fn default() -> Self {
        Self {
            kind: InnerOptimKind::Muon,
            lr: 3e-4,
            muon_lr: 1.5e-2,
            muon_momentum: 0.95,
            muon_ns_steps: 5,
            weight_decay: 0.05,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,
            grad_accum_steps: 1,
            warmup_steps: 20,
            total_steps: 2000,
            min_lr_ratio: 0.1,
            use_bf16: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OuterOptimConfig {
    pub kind: OuterOptimKind,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub token_weighted: bool,
    pub staleness_mode: StalenessMode,
    pub staleness_alpha: f32,
    pub max_staleness: u64,
    pub trust_region_clip: f32,
}

impl Default for OuterOptimConfig {
    fn default() -> Self {
        Self {
            kind: OuterOptimKind::Nesterov,
            lr: 0.7,
            momentum: 0.9,
            weight_decay: 0.0,
            token_weighted: true,
            staleness_mode: StalenessMode::Polynomial,
            staleness_alpha: 0.5,
            max_staleness: 16,
            trust_region_clip: 2.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    pub byzantine_filter: ByzantineFilter,
    pub trim_ratio: f32,
    pub max_norm_ratio: f32,
    pub min_cosine_sim: f32,
    pub smpc_enabled: bool,
    pub smpc_secret: String,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            byzantine_filter: ByzantineFilter::CosineKrum,
            trim_ratio: 0.1,
            max_norm_ratio: 5.0,
            min_cosine_sim: -0.2,
            smpc_enabled: false,
            smpc_secret: "smpl-v2-smpc".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DataConfig {
    pub source: DataSourceKind,
    pub paths: Vec<String>,
    pub seq_len: usize,
    pub batch_size: usize,
    pub val_batches: usize,
    pub vocab_size: usize,
    pub token_dtype_bytes: usize, // 2 = u16, 4 = u32
    pub seed: u64,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            source: DataSourceKind::SyntheticMarkov,
            paths: Vec::new(),
            seq_len: 128,
            batch_size: 8,
            val_batches: 4,
            vocab_size: 4096,
            token_dtype_bytes: 2,
            seed: 1337,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TorrentConfig {
    /// Content-addressed piece size in bytes (default 1 MiB for fast local tests; 4-16 MiB for 100B models).
    pub piece_size: usize,
    /// Directory storing content-addressed BLAKE3 pieces & rolling checkpoints.
    pub storage_dir: String,
    /// Maximum concurrent piece downloads during rarest-first bootstrap.
    pub max_parallel_pieces: usize,
    /// Publish rolling fragment checkpoint pieces to the swarm every N hyperepochs.
    pub seed_every_hyperepochs: usize,
    /// Number of top tit-for-tat contributors unchoked simultaneously.
    pub unchoke_slots: usize,
}

impl Default for TorrentConfig {
    fn default() -> Self {
        Self {
            piece_size: 1024 * 1024,
            storage_dir: ".smpl-store".to_string(),
            max_parallel_pieces: 8,
            seed_every_hyperepochs: 2,
            unchoke_slots: 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkConfig {
    /// Listen multiaddresses (e.g. "/ip4/0.0.0.0/udp/0/quic-v1", "/ip4/0.0.0.0/tcp/0").
    pub listen_addrs: Vec<String>,
    /// Bootstrap peer multiaddresses (optional when mDNS LAN discovery is enabled).
    pub bootstrap_addrs: Vec<String>,
    pub enable_mdns: bool,
    pub enable_kademlia: bool,
    pub region: String,
    pub datacenter: String,
    pub heartbeat_interval_ms: u64,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            listen_addrs: vec![
                "/ip4/127.0.0.1/udp/0/quic-v1".to_string(),
                "/ip4/127.0.0.1/tcp/0".to_string(),
            ],
            bootstrap_addrs: Vec::new(),
            enable_mdns: true,
            enable_kademlia: true,
            region: "local".to_string(),
            datacenter: "dc-0".to_string(),
            heartbeat_interval_ms: 2000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeConfig {
    pub experiment_name: String,
    pub alias: String,
    pub role: PeerRole,
    /// Accelerator device: "auto", "cpu", "cuda:0", "cuda:1", etc.
    pub device: String,
    pub seed: u64,
    pub log_dir: String,
    pub eval_every_hyperepochs: usize,
    pub model: ModelSpec,
    pub hypergraph: HypergraphConfig,
    pub diversity: DiversityConfig,
    pub fragment: FragmentConfig,
    pub compression: CompressionConfig,
    pub inner_optim: InnerOptimConfig,
    pub outer_optim: OuterOptimConfig,
    pub security: SecurityConfig,
    pub data: DataConfig,
    pub torrent: TorrentConfig,
    pub network: NetworkConfig,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            experiment_name: "smpl-hgsgd-v2".to_string(),
            alias: "peer-0".to_string(),
            role: PeerRole::Trainer,
            device: "auto".to_string(),
            seed: 42,
            log_dir: "logs".to_string(),
            eval_every_hyperepochs: 2,
            model: ModelSpec::default(),
            hypergraph: HypergraphConfig::default(),
            diversity: DiversityConfig::default(),
            fragment: FragmentConfig::default(),
            compression: CompressionConfig::default(),
            inner_optim: InnerOptimConfig::default(),
            outer_optim: OuterOptimConfig::default(),
            security: SecurityConfig::default(),
            data: DataConfig::default(),
            torrent: TorrentConfig::default(),
            network: NetworkConfig::default(),
        }
    }
}

impl NodeConfig {
    pub fn from_toml_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&raw)?)
    }

    pub fn to_toml_file(&self, path: impl AsRef<Path>) -> anyhow::Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}
