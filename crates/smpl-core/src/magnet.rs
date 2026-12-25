//! BitTorrent-style Computation Swarm Manifest (`.smpl.toml`) and `smpl://<blake3-infohash>` Magnet URIs.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::config::{
    CompressionConfig, DataConfig, DiversityConfig, FragmentConfig, HypergraphConfig,
    InnerOptimConfig, OuterOptimConfig, SecurityConfig,
};
use crate::model::{resolve_model_spec, ModelSpec};

/// Content-addressed description of a dataset shard seedable over BitTorrent-style P2P.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetShardManifest {
    pub shard_id: String,
    pub total_bytes: u64,
    pub piece_size: usize,
    /// Ordered BLAKE3 piece hashes allowing verified parallel piece fetching from seeders.
    pub piece_hashes: Vec<String>,
}

/// Content-addressed description of a genesis or rolling model checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub version: u64,
    pub fragment_id: Option<usize>,
    pub total_bytes: u64,
    pub piece_size: usize,
    pub piece_hashes: Vec<String>,
    /// BLAKE3 root hash over the ordered `piece_hashes` (Merkle root).
    pub root_hash: String,
}

/// Immutable genesis specification of a decentralized HG-SGD computation swarm.
/// Its canonical BLAKE3 hash IS the swarm's `infohash` (`smpl://<infohash>`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmManifest {
    pub schema_version: u32,
    pub name: String,
    pub description: String,
    pub model: ModelSpec,
    pub hypergraph: HypergraphConfig,
    pub diversity: DiversityConfig,
    pub fragment: FragmentConfig,
    pub compression: CompressionConfig,
    pub inner_optim: InnerOptimConfig,
    pub outer_optim: OuterOptimConfig,
    pub security: SecurityConfig,
    pub data: DataConfig,
    pub piece_size: usize,
    /// Optional genesis checkpoint root hash (if starting from pretrained/seeded weights).
    pub genesis_checkpoint: Option<CheckpointManifest>,
    /// Optional BitTorrent-seeded dataset shards.
    pub dataset_shards: Vec<DatasetShardManifest>,
}

impl SwarmManifest {
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self)?)
    }

    /// Deterministic BLAKE3 swarm infohash (hex-encoded 64 chars).
    pub fn infohash(&self) -> Result<String> {
        let bytes = self.canonical_bytes()?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    pub fn magnet_uri(&self, bootstrap_addrs: &[String]) -> Result<MagnetUri> {
        Ok(MagnetUri {
            infohash: self.infohash()?,
            name: Some(self.name.clone()),
            bootstrap: bootstrap_addrs.to_vec(),
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut m: Self = toml::from_str(&raw)?;
        m.model = resolve_model_spec(&m.model);
        Ok(m)
    }

    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Magnet URI for joining or seeding any SMPL computation swarm:
/// `smpl://<64-hex-blake3-infohash>?dn=<name>&tr=<multiaddr>&tr=<multiaddr>`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MagnetUri {
    pub infohash: String,
    pub name: Option<String>,
    pub bootstrap: Vec<String>,
}

impl MagnetUri {
    pub fn parse(uri: &str) -> Result<Self> {
        let rest = uri
            .strip_prefix("smpl://")
            .ok_or_else(|| anyhow::anyhow!("magnet URI must start with 'smpl://'"))?;
        let (hash_part, query_part) = match rest.split_once('?') {
            Some((h, q)) => (h, Some(q)),
            None => (rest, None),
        };
        let infohash = hash_part.trim().to_ascii_lowercase();
        if infohash.len() != 64 || hex::decode(&infohash).is_err() {
            bail!("invalid BLAKE3 infohash in magnet URI: '{infohash}'");
        }
        let mut name = None;
        let mut bootstrap = Vec::new();
        if let Some(q) = query_part {
            for pair in q.split('&') {
                if let Some((k, v)) = pair.split_once('=') {
                    match k {
                        "dn" => name = Some(v.to_string()),
                        "tr" | "bs" => {
                            if !v.is_empty() {
                                bootstrap.push(v.to_string());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(Self {
            infohash,
            name,
            bootstrap,
        })
    }

    pub fn to_uri_string(&self) -> String {
        let mut s = format!("smpl://{}", self.infohash);
        let mut params = Vec::new();
        if let Some(ref dn) = self.name {
            params.push(format!("dn={dn}"));
        }
        for addr in &self.bootstrap {
            params.push(format!("tr={addr}"));
        }
        if !params.is_empty() {
            s.push('?');
            s.push_str(&params.join("&"));
        }
        s
    }
}

impl std::fmt::Display for MagnetUri {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_uri_string())
    }
}
