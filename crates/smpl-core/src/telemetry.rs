//! Structured JSONL telemetry & log inspection (zero-Redis replacement for SMPL 2018's `session.py`).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PeerMetrics {
    pub peer_id: String,
    pub alias: String,
    pub role: String,
    pub swarm_id: String,
    pub hyperepoch: usize,
    pub local_steps: usize,
    pub tokens_processed: u64,
    pub last_train_loss: Option<f64>,
    pub last_val_loss: Option<f64>,
    pub best_val_loss: Option<f64>,
    pub tokens_per_sec: f64,
    pub hyperedges_completed: usize,
    pub hyperedges_timed_out: usize,
    pub bytes_uploaded: u64,
    pub bytes_downloaded: u64,
    pub pieces_seeded: u64,
    pub pieces_fetched: u64,
    pub mean_compression_ratio: f64,
    pub mean_dispersion: f64,
    pub mean_grad_cosine: f64,
    pub effective_population_size: f64,
    pub byzantine_rejected: usize,
    pub sparta_syncs: usize,
    pub elapsed_sec: f64,
}

pub struct TelemetryLogger {
    pub path: PathBuf,
    pub peer_id: String,
    start: Instant,
}

impl TelemetryLogger {
    pub fn new(log_dir: impl AsRef<Path>, experiment: &str, alias: &str) -> Result<Self> {
        let dir = log_dir.as_ref().join(experiment);
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{alias}.jsonl"));
        Ok(Self {
            path,
            peer_id: alias.to_string(),
            start: Instant::now(),
        })
    }

    pub fn emit(&self, event: &str, fields: Value) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let mut obj = match fields {
            Value::Object(m) => m,
            _ => serde_json::Map::new(),
        };
        obj.insert("ts".into(), json!(ts));
        obj.insert("elapsed_s".into(), json!((self.start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));
        obj.insert("peer".into(), json!(self.peer_id));
        obj.insert("event".into(), json!(event));
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&self.path) {
            let _ = writeln!(f, "{}", Value::Object(obj));
        }
    }

    pub fn elapsed_sec(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

pub fn inspect_log_dir(log_dir: impl AsRef<Path>) -> Result<Value> {
    let mut files = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                    out.push(p);
                }
            }
        }
    }
    walk(log_dir.as_ref(), &mut files);
    files.sort();

    let mut peers = BTreeMap::new();
    for path in files {
        let f = fs::File::open(&path)?;
        let reader = BufReader::new(f);
        let mut events: Vec<Value> = Vec::new();
        for line in reader.lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                events.push(v);
            }
        }
        if events.is_empty() {
            continue;
        }
        let peer_name = events
            .last()
            .and_then(|e| e.get("peer"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let train_ev: Vec<&Value> = events.iter().filter(|e| e.get("event") == Some(&json!("local_round"))).collect();
        let he_ev: Vec<&Value> = events
            .iter()
            .filter(|e| e.get("event") == Some(&json!("hyperedge_complete")))
            .collect();
        let eval_ev: Vec<&Value> = events.iter().filter(|e| e.get("event") == Some(&json!("eval"))).collect();
        let final_ev = events.iter().rev().find(|e| e.get("event") == Some(&json!("shutdown"))).cloned();

        peers.insert(
            peer_name,
            json!({
                "events": events.len(),
                "local_rounds": train_ev.len(),
                "hyperedges_completed": he_ev.len(),
                "first_train_loss": train_ev.first().and_then(|e| e.get("loss")),
                "last_train_loss": train_ev.last().and_then(|e| e.get("loss")),
                "best_val_loss": eval_ev.iter().filter_map(|e| e.get("val_loss").and_then(|v| v.as_f64())).reduce(f64::min),
                "final": final_ev,
            }),
        );
    }

    Ok(json!({
        "log_dir": log_dir.as_ref().display().to_string(),
        "peers": peers,
    }))
}
