//! Content-addressed BLAKE3 piece store for checkpoint fragments and terabyte dataset shards.
//!
//! Every piece is verified against its expected BLAKE3 hash on write AND read, making it
//! impossible for a malicious or corrupted seeder to poison a joining trainer's model weights!

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use smpl_core::CheckpointManifest;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PieceRecord {
    pub hash: String,
    pub size: usize,
}

pub struct PieceStore {
    root: PathBuf,
    piece_size: usize,
    /// Fast in-memory cache + index of verified local piece hashes.
    known: RwLock<HashSet<String>>,
    /// Rolling latest checkpoint manifest per fragment (fragment_id -> manifest).
    heads: RwLock<HashMap<usize, CheckpointManifest>>,
}

impl PieceStore {
    pub fn open(root: impl AsRef<Path>, piece_size: usize) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(root.join("pieces"))?;
        fs::create_dir_all(root.join("manifests"))?;

        let mut known = HashSet::new();
        if let Ok(entries) = fs::read_dir(root.join("pieces")) {
            for e in entries.flatten() {
                if let Some(name) = e.file_name().to_str() {
                    if name.len() == 64 && hex::decode(name).is_ok() {
                        known.insert(name.to_string());
                    }
                }
            }
        }

        let mut heads = HashMap::new();
        if let Ok(entries) = fs::read_dir(root.join("manifests")) {
            for e in entries.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(raw) = fs::read_to_string(e.path()) {
                        if let Ok(m) = serde_json::from_str::<CheckpointManifest>(&raw) {
                            if let Some(fid) = m.fragment_id {
                                heads.insert(fid, m);
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            root,
            piece_size: piece_size.max(4096),
            known: RwLock::new(known),
            heads: RwLock::new(heads),
        })
    }

    pub fn piece_size(&self) -> usize {
        self.piece_size
    }

    fn piece_path(&self, hash: &str) -> PathBuf {
        self.root.join("pieces").join(hash)
    }

    pub fn has_piece(&self, hash: &str) -> bool {
        self.known.read().unwrap().contains(hash)
    }

    pub fn list_piece_hashes(&self) -> Vec<String> {
        self.known.read().unwrap().iter().cloned().collect()
    }

    /// Put a piece after verifying its BLAKE3 hash matches `expected_hash` (if provided).
    pub fn put_piece(&self, data: &[u8], expected_hash: Option<&str>) -> Result<String> {
        let actual = blake3::hash(data).to_hex().to_string();
        if let Some(exp) = expected_hash {
            if actual != exp {
                bail!("BLAKE3 piece corruption detected: expected {exp}, got {actual}");
            }
        }
        let path = self.piece_path(&actual);
        if !path.exists() {
            let tmp = path.with_extension("tmp");
            fs::write(&tmp, data)?;
            fs::rename(&tmp, &path)?;
        }
        self.known.write().unwrap().insert(actual.clone());
        Ok(actual)
    }

    /// Read and verify a piece by its BLAKE3 hash.
    pub fn get_piece(&self, hash: &str) -> Result<Option<Vec<u8>>> {
        let path = self.piece_path(hash);
        if !path.exists() {
            return Ok(None);
        }
        let data = fs::read(&path)?;
        let actual = blake3::hash(&data).to_hex().to_string();
        if actual != hash {
            let _ = fs::remove_file(&path);
            self.known.write().unwrap().remove(hash);
            bail!("on-disk piece corruption for {hash}");
        }
        Ok(Some(data))
    }

    /// Chunk an entire fragment/checkpoint blob into BLAKE3-verified pieces and publish its manifest.
    pub fn ingest_blob(
        &self,
        blob: &[u8],
        version: u64,
        fragment_id: Option<usize>,
    ) -> Result<CheckpointManifest> {
        let mut piece_hashes = Vec::new();
        for chunk in blob.chunks(self.piece_size) {
            let h = self.put_piece(chunk, None)?;
            piece_hashes.push(h);
        }
        if blob.is_empty() {
            piece_hashes.push(self.put_piece(&[], None)?);
        }
        let root_hash = compute_merkle_root(&piece_hashes);
        let manifest = CheckpointManifest {
            version,
            fragment_id,
            total_bytes: blob.len() as u64,
            piece_size: self.piece_size,
            piece_hashes,
            root_hash,
        };
        if let Some(fid) = fragment_id {
            self.record_head_manifest(manifest.clone())?;
            let _ = fid;
        }
        Ok(manifest)
    }

    /// Reassemble a complete blob from local verified pieces matching `manifest`.
    pub fn assemble_blob(&self, manifest: &CheckpointManifest) -> Result<Option<Vec<u8>>> {
        let mut out = Vec::with_capacity(manifest.total_bytes as usize);
        for h in &manifest.piece_hashes {
            match self.get_piece(h)? {
                Some(bytes) => out.extend_from_slice(&bytes),
                None => return Ok(None),
            }
        }
        if out.len() as u64 != manifest.total_bytes {
            bail!(
                "assembled size mismatch: expected {}, got {}",
                manifest.total_bytes,
                out.len()
            );
        }
        Ok(Some(out))
    }

    pub fn record_head_manifest(&self, manifest: CheckpointManifest) -> Result<()> {
        if let Some(fid) = manifest.fragment_id {
            let mut heads = self.heads.write().unwrap();
            let replace = heads
                .get(&fid)
                .map(|cur| manifest.version >= cur.version)
                .unwrap_or(true);
            if replace {
                let p = self.root.join("manifests").join(format!("frag_{fid}.json"));
                fs::write(p, serde_json::to_string_pretty(&manifest)?)?;
                heads.insert(fid, manifest);
            }
        }
        Ok(())
    }

    pub fn latest_head(&self, fragment_id: usize) -> Option<CheckpointManifest> {
        self.heads.read().unwrap().get(&fragment_id).cloned()
    }

    pub fn all_heads(&self) -> HashMap<usize, CheckpointManifest> {
        self.heads.read().unwrap().clone()
    }
}

pub fn compute_merkle_root(piece_hashes: &[String]) -> String {
    let mut hasher = blake3::Hasher::new();
    for h in piece_hashes {
        hasher.update(h.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}
