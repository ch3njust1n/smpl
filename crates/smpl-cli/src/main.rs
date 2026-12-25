//! Native single-binary CLI for SMPL v2 (Zero Python Runtime, Agent-Friendly `--json` output).
//!
//! Subcommands:
//! - `smpl create`       : Create a BitTorrent-style `.smpl.toml` swarm manifest & `smpl://<infohash>` magnet URI
//! - `smpl seed`         : Run a Pure BitTorrent Seeder (NO GPU required!) serving checkpoints & data shards
//! - `smpl join`         : Join an active swarm as a Trainer/Seeder/Verifier via `smpl://<infohash>` magnet URI
//! - `smpl launch-local` : Launch a local multi-GPU/multi-peer swarm (e.g., Seeder + RTX 4090 + RTX 3090!)
//! - `smpl sim`          : Vectorized Monte Carlo hypergraph mixing, WAN scaling & parameter-space collapse simulator
//! - `smpl estimate`     : Zero-memory parameter, VRAM, WAN bandwidth & torrent piece estimator (micro -> 405B & MoE-128B)
//! - `smpl inspect`      : Inspect structured JSONL telemetry logs (zero-Redis replacement for `session.py`)

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::json;
use smpl_core::{
    estimate_model, inspect_log_dir, resolve_model_spec, CodecKind, FragmentPlan, MagnetUri,
    ModelPreset, ModelSpec, NodeConfig, PeerRole, SwarmManifest, SyncStrategy, TopologyPolicy,
};
use smpl_engine::SmplNode;
use smpl_topology::{simulate_collapse, simulate_hypergraph, SelectionPolicySim};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "smpl",
    version = "2.0.0",
    about = "SMPL v2: Native Rust + LibTorch Hypergraph SGD (HG-SGD) with BitTorrent-Style Computation Seeding"
)]
struct Cli {
    /// Emit machine-readable JSON output (ideal for AI agents & automation).
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Create a content-addressed `.smpl.toml` swarm manifest and `smpl://<blake3-infohash>` magnet URI.
    Create {
        #[arg(long, default_value = "smpl-swarm")]
        name: String,
        #[arg(long, default_value = "small")]
        preset: String,
        #[arg(long, default_value_t = 4)]
        uniform: usize,
        #[arg(long, default_value_t = 16)]
        local_steps: usize,
        #[arg(long, default_value_t = 4)]
        fragments: usize,
        #[arg(long, default_value = "e3m0")]
        codec: String,
        #[arg(long, default_value = "swarm.smpl.toml")]
        out: PathBuf,
    },
    /// Run a Pure BitTorrent Seeder (NO GPU needed) serving rolling checkpoints & dataset shards.
    Seed {
        /// Manifest path (`.smpl.toml`) or magnet URI (`smpl://<infohash>?tr=...`).
        target: String,
        #[arg(long, default_value = "seeder-0")]
        alias: String,
        #[arg(long)]
        bootstrap: Vec<String>,
        #[arg(long, default_value = ".smpl-store")]
        storage_dir: String,
    },
    /// Join an existing swarm as a GPU Trainer, Pure Seeder, or Verifier.
    Join {
        /// Manifest path (`.smpl.toml`) or magnet URI (`smpl://<infohash>?tr=...`).
        target: String,
        #[arg(long, default_value = "trainer-0")]
        alias: String,
        #[arg(long, default_value = "trainer")]
        role: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        bootstrap: Vec<String>,
        #[arg(long)]
        hyperepochs: Option<usize>,
        #[arg(long)]
        local_steps: Option<usize>,
        #[arg(long)]
        codec: Option<String>,
        #[arg(long)]
        strategy: Option<String>,
    },
    /// Launch a local multi-peer swarm (optional Pure Seeder + multiple GPU Trainers, e.g. RTX 4090 + 3090).
    LaunchLocal {
        #[arg(long, default_value = "tiny")]
        preset: String,
        /// Comma-separated devices for trainers (e.g. "cuda:0,cuda:1" or "cpu,cpu,cpu").
        #[arg(long, default_value = "cuda:0,cuda:1")]
        devices: String,
        #[arg(long, default_value_t = true)]
        with_seeder: bool,
        /// Join a latecomer trainer mid-run to demonstrate live BitTorrent bootstrap!
        #[arg(long, default_value_t = false)]
        late_join: bool,
        #[arg(long, default_value_t = 2)]
        uniform: usize,
        #[arg(long, default_value_t = 8)]
        hyperepochs: usize,
        #[arg(long, default_value_t = 12)]
        local_steps: usize,
        #[arg(long, default_value_t = 4)]
        fragments: usize,
        #[arg(long, default_value = "e3m0")]
        codec: String,
        #[arg(long, default_value = "gossip_outer")]
        strategy: String,
        #[arg(long, default_value = "logs/local_swarm")]
        log_dir: String,
    },
    /// Run high-speed Monte Carlo hypergraph mixing, WAN scaling & parameter-space collapse simulations.
    Sim {
        #[arg(long, default_value_t = 64)]
        peers: usize,
        #[arg(long, default_value = "2,4,8,16,64")]
        compare_uniforms: String,
        #[arg(long, default_value_t = 4)]
        dcs: usize,
        #[arg(long, default_value_t = 30)]
        rounds: usize,
        #[arg(long, default_value = "latency_tiered")]
        policy: String,
        #[arg(long, default_value_t = 0.05)]
        dropout: f64,
        #[arg(long, default_value_t = 120.0)]
        params_b: f64,
        #[arg(long, default_value_t = 64)]
        fragments: usize,
        #[arg(long, default_value_t = 20.0)]
        compression_ratio: f64,
        /// Also run the deceptive double-well Parameter-Space Collapse comparison!
        #[arg(long, default_value_t = true)]
        collapse_bench: bool,
    },
    /// Zero-memory parameter, VRAM, WAN bandwidth & BitTorrent piece estimator (micro -> 405B & MoE-128B).
    Estimate {
        #[arg(long, default_value = "120b")]
        preset: String,
        #[arg(long)]
        all: bool,
    },
    /// Inspect structured JSONL telemetry logs across all swarm peers (replaces legacy `session.py`).
    Inspect {
        #[arg(long, default_value = "logs")]
        log_dir: PathBuf,
    },
}

fn parse_codec(s: &str) -> CodecKind {
    match s.to_ascii_lowercase().as_str() {
        "none" => CodecKind::None,
        "bf16" => CodecKind::Bf16,
        "int8" => CodecKind::Int8,
        "int4" => CodecKind::Int4,
        "e3m0" => CodecKind::E3m0,
        "topk" => CodecKind::TopK,
        "demo" => CodecKind::Demo,
        "demo_int8" => CodecKind::DemoInt8,
        _ => CodecKind::E3m0,
    }
}

fn parse_strategy(s: &str) -> SyncStrategy {
    match s.to_ascii_lowercase().as_str() {
        "gossip_outer" => SyncStrategy::GossipOuter,
        "hybrid_sparta" => SyncStrategy::HybridSparta,
        "boltzmann_soup" => SyncStrategy::BoltzmannSoup,
        "modern_pbt" | "pbt" => SyncStrategy::ModernPbt,
        _ => SyncStrategy::GossipOuter,
    }
}

fn parse_policy(s: &str) -> TopologyPolicy {
    match s.to_ascii_lowercase().as_str() {
        "random" => TopologyPolicy::Random,
        "small_world" => TopologyPolicy::SmallWorld,
        _ => TopologyPolicy::LatencyTiered,
    }
}

fn parse_role(s: &str) -> PeerRole {
    match s.to_ascii_lowercase().as_str() {
        "seeder" => PeerRole::Seeder,
        "verifier" | "witness" => PeerRole::Verifier,
        _ => PeerRole::Trainer,
    }
}

fn load_target_manifest(target: &str) -> Result<(Option<SwarmManifest>, Vec<String>)> {
    if target.starts_with("smpl://") {
        let mag = MagnetUri::parse(target)?;
        Ok((None, mag.bootstrap))
    } else {
        let m = SwarmManifest::from_file(target)?;
        Ok((Some(m), Vec::new()))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,libp2p_mdns=warn,libp2p_gossipsub=warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Commands::Create {
            name,
            preset,
            uniform,
            local_steps,
            fragments,
            codec,
            out,
        } => {
            let mut cfg = NodeConfig::default();
            cfg.experiment_name = name.clone();
            cfg.model = resolve_model_spec(&ModelSpec {
                preset: Some(preset),
                ..Default::default()
            });
            cfg.hypergraph.uniform = uniform;
            cfg.hypergraph.local_steps = local_steps;
            cfg.fragment.num_fragments = fragments;
            cfg.compression.method = parse_codec(&codec);

            let manifest = SwarmManifest {
                schema_version: 2,
                name,
                description: "SMPL v2 BitTorrent-style HG-SGD Computation Swarm".into(),
                model: cfg.model.clone(),
                hypergraph: cfg.hypergraph.clone(),
                diversity: cfg.diversity.clone(),
                fragment: cfg.fragment.clone(),
                compression: cfg.compression.clone(),
                inner_optim: cfg.inner_optim.clone(),
                outer_optim: cfg.outer_optim.clone(),
                security: cfg.security.clone(),
                data: cfg.data.clone(),
                piece_size: cfg.torrent.piece_size,
                genesis_checkpoint: None,
                dataset_shards: Vec::new(),
            };
            manifest.to_file(&out)?;
            let infohash = manifest.infohash()?;
            let magnet = manifest.magnet_uri(&[])?;
            let plan = FragmentPlan::build(&manifest.model.parameter_schema(), fragments, cfg.fragment.strategy);

            let payload = json!({
                "manifest_path": out.display().to_string(),
                "infohash": infohash,
                "magnet_uri": magnet.to_uri_string(),
                "total_params": plan.total_numel,
                "fragments": plan.fragments.len(),
                "imbalance_ratio": plan.imbalance_ratio(),
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        }

        Commands::Seed {
            target,
            alias,
            bootstrap,
            storage_dir,
        } => {
            let (manifest, mut bs) = load_target_manifest(&target)?;
            bs.extend(bootstrap);
            let mut cfg = NodeConfig::default();
            cfg.alias = alias;
            cfg.role = PeerRole::Seeder;
            cfg.torrent.storage_dir = storage_dir;
            cfg.network.bootstrap_addrs = bs;
            if let Some(ref m) = manifest {
                cfg.experiment_name = m.name.clone();
                cfg.model = m.model.clone();
                cfg.fragment = m.fragment.clone();
            }
            let node = SmplNode::new(cfg, manifest).await?;
            let handle = node.handle();
            let addrs = handle.listen_addrs().await;
            eprintln!("Pure Seeder listening on: {:?} (Ctrl-C to stop)", addrs);
            let h_sig = handle.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                h_sig.request_stop();
            });
            let metrics = node.run().await?;
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }

        Commands::Join {
            target,
            alias,
            role,
            device,
            bootstrap,
            hyperepochs,
            local_steps,
            codec,
            strategy,
        } => {
            let (manifest, mut bs) = load_target_manifest(&target)?;
            bs.extend(bootstrap);
            let mut cfg = NodeConfig::default();
            cfg.alias = alias;
            cfg.role = parse_role(&role);
            cfg.device = device;
            cfg.network.bootstrap_addrs = bs;
            if let Some(ref m) = manifest {
                cfg.experiment_name = m.name.clone();
                cfg.model = m.model.clone();
                cfg.hypergraph = m.hypergraph.clone();
                cfg.diversity = m.diversity.clone();
                cfg.fragment = m.fragment.clone();
                cfg.compression = m.compression.clone();
                cfg.inner_optim = m.inner_optim.clone();
                cfg.outer_optim = m.outer_optim.clone();
                cfg.security = m.security.clone();
                cfg.data = m.data.clone();
            }
            if let Some(he) = hyperepochs {
                cfg.hypergraph.hyperepochs = he;
            }
            if let Some(ls) = local_steps {
                cfg.hypergraph.local_steps = ls;
            }
            if let Some(c) = codec {
                cfg.compression.method = parse_codec(&c);
            }
            if let Some(s) = strategy {
                cfg.hypergraph.sync_strategy = parse_strategy(&s);
            }
            let node = SmplNode::new(cfg, manifest).await?;
            let metrics = node.run().await?;
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }

        Commands::LaunchLocal {
            preset,
            devices,
            with_seeder,
            late_join,
            uniform,
            hyperepochs,
            local_steps,
            fragments,
            codec,
            strategy,
            log_dir,
        } => {
            let dev_list: Vec<String> = devices
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let base_model = resolve_model_spec(&ModelSpec {
                preset: Some(preset.clone()),
                ..Default::default()
            });

            let mut base_cfg = NodeConfig::default();
            base_cfg.experiment_name = format!("local-{preset}-{codec}");
            base_cfg.model = base_model.clone();
            base_cfg.data.vocab_size = base_model.vocab_size;
            base_cfg.hypergraph.uniform = uniform.min(dev_list.len().max(2));
            base_cfg.hypergraph.hyperepochs = hyperepochs;
            base_cfg.hypergraph.local_steps = local_steps;
            base_cfg.hypergraph.sync_strategy = parse_strategy(&strategy);
            base_cfg.fragment.num_fragments = fragments;
            base_cfg.compression.method = parse_codec(&codec);
            base_cfg.log_dir = log_dir;
            base_cfg.eval_every_hyperepochs = 2;
            base_cfg.torrent.seed_every_hyperepochs = 2;

            let manifest = SwarmManifest {
                schema_version: 2,
                name: base_cfg.experiment_name.clone(),
                description: "Local multi-peer BitTorrent HG-SGD swarm".into(),
                model: base_cfg.model.clone(),
                hypergraph: base_cfg.hypergraph.clone(),
                diversity: base_cfg.diversity.clone(),
                fragment: base_cfg.fragment.clone(),
                compression: base_cfg.compression.clone(),
                inner_optim: base_cfg.inner_optim.clone(),
                outer_optim: base_cfg.outer_optim.clone(),
                security: base_cfg.security.clone(),
                data: base_cfg.data.clone(),
                piece_size: base_cfg.torrent.piece_size,
                genesis_checkpoint: None,
                dataset_shards: Vec::new(),
            };
            let infohash = manifest.infohash()?;

            let mut bootstrap_addrs: Vec<String> = Vec::new();
            let mut seeder_handle = None;
            let mut seeder_task = None;

            if with_seeder {
                let mut s_cfg = base_cfg.clone();
                s_cfg.alias = "seeder-0".into();
                s_cfg.role = PeerRole::Seeder;
                s_cfg.seed = 1000;
                let s_node = SmplNode::new(s_cfg, Some(manifest.clone())).await?;
                let sh = s_node.handle();
                tokio::time::sleep(Duration::from_millis(80)).await;
                bootstrap_addrs.extend(sh.listen_addrs().await);
                seeder_handle = Some(sh);
                seeder_task = Some(tokio::spawn(async move { s_node.run().await }));
            }

            let mut trainer_tasks = Vec::new();
            for (idx, dev) in dev_list.iter().enumerate() {
                let mut t_cfg = base_cfg.clone();
                t_cfg.alias = format!("trainer-{idx}-{}", dev.replace(':', "_"));
                t_cfg.role = PeerRole::Trainer;
                t_cfg.device = dev.clone();
                t_cfg.seed = 42 + idx as u64;
                t_cfg.network.bootstrap_addrs = bootstrap_addrs.clone();
                let t_node = SmplNode::new(t_cfg, Some(manifest.clone())).await?;
                let th = t_node.handle();
                tokio::time::sleep(Duration::from_millis(60)).await;
                bootstrap_addrs.extend(th.listen_addrs().await);
                trainer_tasks.push(tokio::spawn(async move { t_node.run().await }));
            }

            if late_join {
                let mut l_cfg = base_cfg.clone();
                l_cfg.alias = "latecomer-join".into();
                l_cfg.role = PeerRole::Trainer;
                l_cfg.device = dev_list[0].clone();
                l_cfg.seed = 999;
                l_cfg.hypergraph.hyperepochs = (hyperepochs / 2).max(2);
                l_cfg.network.bootstrap_addrs = bootstrap_addrs.clone();
                let mf_clone = manifest.clone();
                trainer_tasks.push(tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(1200)).await;
                    let node = SmplNode::new(l_cfg, Some(mf_clone)).await?;
                    node.run().await
                }));
            }

            let mut results = Vec::new();
            for jh in trainer_tasks {
                results.push(jh.await??);
            }
            if let Some(sh) = seeder_handle {
                sh.request_stop();
            }
            if let Some(st) = seeder_task {
                if let Ok(Ok(sm)) = st.await {
                    results.push(sm);
                }
            }

            let out = json!({
                "swarm_id": infohash,
                "magnet_uri": format!("smpl://{infohash}"),
                "cuda_available": smpl_torch_ffi::cuda_available(),
                "cuda_devices": smpl_torch_ffi::cuda_device_count(),
                "peers": results,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }

        Commands::Sim {
            peers,
            compare_uniforms,
            dcs,
            rounds,
            policy,
            dropout,
            params_b,
            fragments,
            compression_ratio,
            collapse_bench,
        } => {
            let pol = parse_policy(&policy);
            let uniforms: Vec<usize> = compare_uniforms
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            let topo_reports: Vec<_> = uniforms
                .into_iter()
                .map(|u| {
                    simulate_hypergraph(
                        peers,
                        u,
                        dcs,
                        rounds,
                        pol,
                        0.35,
                        dropout,
                        0.75,
                        params_b,
                        fragments,
                        compression_ratio,
                        42,
                    )
                })
                .collect();

            let collapse_reports = if collapse_bench {
                vec![
                    simulate_collapse(SelectionPolicySim::GreedyArgmax, peers, 4, 25, 42),
                    simulate_collapse(SelectionPolicySim::ModernPbt, peers, 4, 25, 42),
                    simulate_collapse(SelectionPolicySim::BoltzmannSoup, peers, 4, 25, 42),
                    simulate_collapse(SelectionPolicySim::DiversityRegulated, peers, 4, 25, 42),
                ]
            } else {
                Vec::new()
            };

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "topology": topo_reports,
                        "collapse_comparison": collapse_reports,
                    }))?
                );
            } else {
                println!("=== Hypergraph Topology & WAN Scaling ({peers} peers, {dcs} DCs, {params_b:.0}B params, {fragments} frags, {compression_ratio:.0}x compression) ===");
                println!(
                    "{:>4} | {:>14} | {:>8} | {:>10} | {:>8} | {:>11} | {:>7}",
                    "u", "policy", "mix_1e-3", "final_var", "p95_ms", "WAN_GB/peer", "goodput"
                );
                println!("{}", "-".repeat(78));
                for r in &topo_reports {
                    let mix = r
                        .mixing_rounds_to_1e3
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| ">max".into());
                    println!(
                        "{:>4} | {:>14} | {:>8} | {:>10.2e} | {:>8.1} | {:>11.2} | {:>6.1}%",
                        r.uniform,
                        r.policy,
                        mix,
                        r.final_consensus_variance,
                        r.p95_round_latency_ms,
                        r.wan_egress_gb_per_peer,
                        r.goodput_ratio * 100.0
                    );
                }

                if !collapse_reports.is_empty() {
                    println!("\n=== Parameter-Space Collapse Benchmark (Deceptive Non-Convex Double-Well, N={peers}, u=4) ===");
                    println!(
                        "{:>20} | {:>10} | {:>10} | {:>9} | {:>9} | {:>12}",
                        "selection_policy", "N_eff", "dispersion", "best_loss", "mean_loss", "global_escape"
                    );
                    println!("{}", "-".repeat(84));
                    for c in &collapse_reports {
                        println!(
                            "{:>20} | {:>10.2} | {:>10.4} | {:>9.4} | {:>9.4} | {:>11.1}%",
                            c.policy,
                            c.final_effective_lineages,
                            c.final_dispersion,
                            c.best_loss,
                            c.mean_loss,
                            c.global_basin_escape_rate * 100.0
                        );
                    }
                }
            }
        }

        Commands::Estimate { preset, all } => {
            let presets: Vec<ModelPreset> = if all {
                ModelPreset::all().to_vec()
            } else {
                vec![ModelPreset::from_name(&preset).unwrap_or(ModelPreset::B120)]
            };
            let ests: Vec<_> = presets
                .into_iter()
                .map(|p| estimate_model(&ModelSpec::from_preset(p)))
                .collect();
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&ests)?);
            } else {
                println!(
                    "{:>10} | {:>10} | {:>9} | {:>8} | {:>9} | {:>9} | {:>10} | {:>10} | {:>10} | {:>10}",
                    "preset",
                    "total_B",
                    "active_B",
                    "BF16_GB",
                    "AdamW_GB",
                    "80GB_GPUs",
                    "4bit_WAN",
                    "DeMo2%_GB",
                    "64f_4b_GB",
                    "16MB_pcs"
                );
                println!("{}", "-".repeat(118));
                for e in &ests {
                    println!(
                        "{:>10} | {:>9.2}B | {:>8.2}B | {:>8.1} | {:>9.1} | {:>9} | {:>9.2}G | {:>9.2}G | {:>9.3}G | {:>10}",
                        e.label,
                        e.total_params as f64 / 1e9,
                        e.active_params as f64 / 1e9,
                        e.bf16_weights_gb,
                        e.adamw_fp32_state_gb,
                        e.min_gpus_80gb_fsdp,
                        e.wan_e3m0_4bit_gb_per_sync,
                        e.wan_demo_2pct_gb_per_sync,
                        e.peak_frag_gb_at_64_frags_4bit,
                        e.torrent_pieces_at_16mb_bf16,
                    );
                }
            }
        }

        Commands::Inspect { log_dir } => {
            let report = inspect_log_dir(&log_dir)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }

    Ok(())
}
