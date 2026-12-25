//! Core types, content-addressed Computation Torrent manifests (`smpl://<blake3-infohash>`),
//! model presets (up to 405B dense & 128B Sparse MoE), fragment specs, and structured JSONL telemetry.

pub mod config;
pub mod fragment;
pub mod magnet;
pub mod model;
pub mod telemetry;

pub use config::*;
pub use fragment::{FragmentPlan, FragmentSpec, FragmentStrategy};
pub use magnet::{CheckpointManifest, DatasetShardManifest, MagnetUri, SwarmManifest};
pub use model::{ModelEstimate, ModelPreset, ModelSpec, estimate_model, resolve_model_spec};
pub use telemetry::{PeerMetrics, TelemetryLogger, inspect_log_dir};
