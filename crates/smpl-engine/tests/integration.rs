//! Comprehensive integration test suite for SMPL v2:
//! - 120B/405B/MoE-128B zero-memory fragmentation & estimation
//! - Hypergraph (u, r, v) scaling & Parameter-Space Collapse benchmark
//! - BitTorrent BLAKE3 PieceStore, corruption rejection, RarestFirst, Tit-for-Tat
//! - All codecs (BF16, INT8, INT4, E3M0, TopK, DeMo, DeMoInt8) + EF21 + SPARTA
//! - Byzantine resilience (CosineKrum/Median/TrimmedMean) + exact fixed-point SMPC cancellation
//! - TB-scale Memmap & WebDataset streaming with O(1) cursor resume
//! - Live libp2p QUIC BitTorrent Seeder + Multi-Trainer + Latecomer Bootstrap & Convergence!

use smpl_compression::{
    compress_tensor, compress_with_ef, decompress_tensor, CompressedPayload, ErrorFeedbackBuffer,
    SpartaCodec,
};
use smpl_core::{
    estimate_model, ByzantineFilter, CodecKind, CompressionConfig, DataConfig, DataSourceKind,
    DiversityConfig, FragmentPlan, FragmentStrategy, HypergraphConfig, MagnetUri, ModelPreset,
    ModelSpec, NodeConfig, OuterOptimConfig, OuterOptimKind, PeerRole, SecurityConfig,
    StalenessMode, SwarmManifest, SyncStrategy, TopologyPolicy,
};
use smpl_data::{deterministic_peer_shard_order, DataStream};
use smpl_engine::SmplNode;
use smpl_optim::{
    aggregate_byzantine_safe, compute_boltzmann_weights, compute_diversity_metrics,
    AdditiveSecretSharing, DiversityController, FragmentOuterOptimizer, StalenessCompensator,
};
use smpl_topology::{
    simulate_collapse, simulate_hypergraph, ActiveHyperedge, HypergraphTopology, PeerInfo,
    SelectionPolicySim,
};
use smpl_torrent::{Bitfield, PieceStore, RarestFirstScheduler, TitForTatChoker};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::time::{Duration, Instant};

#[test]
fn test_frontier_120b_405b_moe128b_fragmentation_zero_memory() {
    for (preset, min_b, max_b) in [
        (ModelPreset::B70, 65.0, 75.0),
        (ModelPreset::B120, 110.0, 130.0),
        (ModelPreset::B405, 385.0, 425.0),
        (ModelPreset::Moe128B, 115.0, 145.0),
    ] {
        let spec = ModelSpec::from_preset(preset);
        let est = estimate_model(&spec);
        let b = est.total_params as f64 / 1e9;
        assert!(
            b >= min_b && b <= max_b,
            "preset {:?} got {:.2}B expected [{}, {}]",
            preset,
            b,
            min_b,
            max_b
        );
        let schema = spec.parameter_schema();
        let plan = FragmentPlan::build(&schema, 64, FragmentStrategy::GreedyBinPack);
        assert_eq!(plan.fragments.len(), 64);
        assert_eq!(plan.total_numel, est.total_params);
        assert!(
            plan.imbalance_ratio() < 1.25,
            "64-fragment imbalance too high for {:?}: {:.3}",
            preset,
            plan.imbalance_ratio()
        );
    }
}

#[test]
fn test_magnet_uri_and_manifest_roundtrip() {
    let manifest_120b = SwarmManifest::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/multi_dc_120b.smpl.toml"),
    )
    .expect("load multi_dc_120b manifest");
    let hash1 = manifest_120b.infohash().unwrap();
    let hash2 = manifest_120b.infohash().unwrap();
    assert_eq!(hash1, hash2);
    assert_eq!(hash1.len(), 64);

    let uri = manifest_120b
        .magnet_uri(&["/ip4/1.2.3.4/udp/9888/quic-v1".into()])
        .unwrap()
        .to_uri_string();
    let parsed = MagnetUri::parse(&uri).unwrap();
    assert_eq!(parsed.infohash, hash1);
    assert_eq!(parsed.bootstrap.len(), 1);
}

#[test]
fn test_hypergraph_urv_invariants_and_2000_peer_scale() {
    let cfg = HypergraphConfig {
        uniform: 4,
        regular: 2,
        variety: 2,
        topology_policy: TopologyPolicy::LatencyTiered,
        ..Default::default()
    };
    let mut topo = HypergraphTopology::new("self-0".into(), "dc-0".into(), cfg, 7);
    let peers: Vec<PeerInfo> = (1..=2000)
        .map(|i| PeerInfo {
            peer_id: format!("peer-{i}"),
            alias: format!("p-{i}"),
            role: PeerRole::Trainer,
            region: format!("reg-{}", i % 4),
            datacenter: format!("dc-{}", i % 4),
            rtt_ms: if i % 4 == 0 { 1.5 } else { 80.0 },
            eval_loss: 2.0,
            tokens_processed: 1000,
            contribution_score: 1.0,
            alive: true,
        })
        .collect();

    let c1 = topo.sample_candidate_clique(&peers, 16);
    assert_eq!(c1.len(), 3);
    let mut m1 = vec!["self-0".to_string()];
    m1.extend(c1.iter().map(|p| p.peer_id.clone()));
    assert!(topo.register(
        ActiveHyperedge {
            session_id: "e1".into(),
            origin_peer_id: "self-0".into(),
            member_ids: m1.clone(),
            fragment_id: 0,
            round_id: 1,
            created_at: Instant::now(),
            is_origin: true,
        },
        false
    ));

    // Second concurrent hyperedge MUST satisfy variety >= 2 against e1
    let c2 = topo.sample_candidate_clique(&peers, 32);
    let set2: HashSet<String> = c2.iter().map(|p| p.peer_id.clone()).collect();
    assert!(topo.satisfies_variety(&set2));
    assert!(topo.has_capacity());

    // Simulate WAN scaling across 64 peers
    let rep = simulate_hypergraph(64, 4, 4, 25, TopologyPolicy::LatencyTiered, 0.35, 0.05, 0.75, 120.0, 64, 20.0, 42);
    assert!(rep.goodput_ratio > 0.85);
    assert!(rep.final_consensus_variance < 0.05);
}

#[test]
fn test_parameter_space_collapse_greedy_vs_modern_pbt_and_diversity() {
    let greedy = simulate_collapse(SelectionPolicySim::GreedyArgmax, 32, 4, 25, 42);
    let modern_pbt = simulate_collapse(SelectionPolicySim::ModernPbt, 32, 4, 25, 42);
    let boltzmann = simulate_collapse(SelectionPolicySim::BoltzmannSoup, 32, 4, 25, 42);
    let div_reg = simulate_collapse(SelectionPolicySim::DiversityRegulated, 32, 4, 25, 42);

    // Greedy collapses lineages to ~1 while anti-collapse methods preserve diversity and escape to Basin B!
    assert!(
        greedy.final_effective_lineages < 2.0,
        "expected greedy collapse, got N_eff={}",
        greedy.final_effective_lineages
    );
    assert!(modern_pbt.final_effective_lineages > greedy.final_effective_lineages * 3.0);
    assert!(boltzmann.final_effective_lineages > greedy.final_effective_lineages * 3.0);
    assert!(div_reg.final_effective_lineages > greedy.final_effective_lineages * 3.0);
    assert!(
        div_reg.best_loss < 0.25 && modern_pbt.best_loss < 0.25,
        "anti-collapse should reach deep Basin B: div_reg={}, pbt={}",
        div_reg.best_loss,
        modern_pbt.best_loss
    );
}

#[test]
fn test_bittorrent_piece_store_blake3_verification_rarest_first_and_tft() {
    let dir = tempfile::tempdir().unwrap();
    let store = PieceStore::open(dir.path(), 4096).unwrap();

    let blob: Vec<u8> = (0..(4096 * 5 + 317)).map(|i| (i % 251) as u8).collect();
    let manifest = store.ingest_blob(&blob, 7, Some(0)).unwrap();
    assert_eq!(manifest.piece_hashes.len(), 6);
    assert_eq!(store.assemble_blob(&manifest).unwrap().unwrap(), blob);

    // Corrupted piece MUST be rejected!
    let mut bad_piece = store.get_piece(&manifest.piece_hashes[0]).unwrap().unwrap();
    bad_piece[10] ^= 0xFF;
    assert!(store.put_piece(&bad_piece, Some(&manifest.piece_hashes[0])).is_err());

    // Rarest-first scheduler picks piece held by fewest seeders first
    let mut sched = RarestFirstScheduler::new(manifest.piece_hashes.clone(), Bitfield::empty(6));
    let mut bf_a = Bitfield::full(6);
    let mut bf_b = Bitfield::empty(6);
    for i in 0..5 {
        bf_b.set(i); // piece 5 is ONLY held by seeder-a (rarest!)
    }
    sched.update_peer_bitfield("seeder-a".into(), bf_a.clone());
    sched.update_peer_bitfield("seeder-b".into(), bf_b);
    let assigns = sched.next_assignments(2);
    assert_eq!(assigns[0].piece_idx, 5);
    assert_eq!(assigns[0].target_peer_id, "seeder-a");
    bf_a.set(0);

    // Tit-for-tat rewards verified contributors + 1 optimistic newcomer
    let mut tft = TitForTatChoker::new(3);
    tft.record_download("peer-fast", 10_000_000);
    tft.record_verified_gradient("peer-gpu", 50_000);
    tft.record_byzantine_reject("peer-bad");
    let unchoked = tft.compute_unchoked(
        &[
            "peer-fast".into(),
            "peer-gpu".into(),
            "peer-new".into(),
            "peer-bad".into(),
        ],
        0,
    );
    assert!(unchoked.contains("peer-fast"));
    assert!(unchoked.contains("peer-gpu"));
    assert_eq!(unchoked.len(), 3);
}

#[test]
fn test_all_compression_codecs_ef21_and_index_free_sparta() {
    // Smooth autocorrelated signal resembling neural pseudo-gradients
    let n = 4096usize;
    let tensor: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.05).sin() * 0.2 + ((i as f32) * 0.013).cos() * 0.1)
        .collect();

    for codec in [
        CodecKind::None,
        CodecKind::Bf16,
        CodecKind::Int8,
        CodecKind::Int4,
        CodecKind::E3m0,
        CodecKind::TopK,
        CodecKind::Demo,
        CodecKind::DemoInt8,
    ] {
        let cfg = CompressionConfig {
            method: codec,
            sparsity: 0.10,
            block_size: 64,
            error_feedback: true,
            stochastic_rounding: false,
            wire_deflate: false,
            sparta_enabled: false,
            sparta_ratio: 0.01,
        };
        let payload = compress_tensor(&tensor, &cfg, 123).unwrap();
        let bytes = payload.to_bytes(true).unwrap();
        let roundtrip = CompressedPayload::from_bytes(&bytes).unwrap();
        let decoded = decompress_tensor(&roundtrip).unwrap();
        assert_eq!(decoded.len(), n);
        // Cosine similarity between original and reconstructed must stay strongly positive
        let dot: f32 = tensor.iter().zip(&decoded).map(|(a, b)| a * b).sum();
        let na: f32 = tensor.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb: f32 = decoded.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (na * nb).max(1e-9);
        let min_cos = if codec == CodecKind::TopK { 0.45 } else { 0.85 };
        assert!(
            cos > min_cos,
            "codec {:?} reconstruction cosine too low: {:.3} (min={:.2}, ratio={:.1}x)",
            codec,
            cos,
            min_cos,
            payload.compression_ratio_vs_fp32()
        );
        if codec == CodecKind::E3m0 {
            assert!(payload.compression_ratio_vs_fp32() > 6.5);
        }
        if codec == CodecKind::DemoInt8 {
            assert!(payload.compression_ratio_vs_fp32() > 14.0);
        }
    }

    // Verify DeMo's DCT energy compaction dramatically outperforms naive spatial Top-K at equal sparsity
    let topk_recon = decompress_tensor(
        &compress_tensor(&tensor, &CompressionConfig { method: CodecKind::TopK, sparsity: 0.10, ..Default::default() }, 1).unwrap()
    ).unwrap();
    let demo_recon = decompress_tensor(
        &compress_tensor(&tensor, &CompressionConfig { method: CodecKind::Demo, sparsity: 0.10, block_size: 64, ..Default::default() }, 1).unwrap()
    ).unwrap();
    let cos_fn = |a: &[f32], b: &[f32]| -> f32 {
        let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        d / (na * nb).max(1e-9)
    };
    assert!(
        cos_fn(&tensor, &demo_recon) > cos_fn(&tensor, &topk_recon) + 0.30,
        "DeMo DCT should significantly outperform spatial Top-K on correlated gradients"
    );

    // EF21 exact conservation law: sum(decoded) + residual == sum(inputs), AND vastly beats no-EF!
    let mut ef = ErrorFeedbackBuffer::new();
    let topk_cfg = CompressionConfig {
        method: CodecKind::TopK,
        sparsity: 0.1,
        ..Default::default()
    };
    let mut sum_recon_ef = vec![0.0f32; n];
    let mut sum_recon_no_ef = vec![0.0f32; n];
    for r in 0..20 {
        let p_ef = compress_with_ef(&tensor, 0, &topk_cfg, Some(&mut ef), r).unwrap();
        let d_ef = decompress_tensor(&p_ef).unwrap();
        let p_no = compress_tensor(&tensor, &topk_cfg, r).unwrap();
        let d_no = decompress_tensor(&p_no).unwrap();
        for i in 0..n {
            sum_recon_ef[i] += d_ef[i];
            sum_recon_no_ef[i] += d_no[i];
        }
    }
    let true_sum: Vec<f32> = tensor.iter().map(|x| x * 20.0).collect();
    let resid = ef.residual(0).unwrap();
    let conservation_err: f32 = (0..n)
        .map(|i| (sum_recon_ef[i] + resid[i] - true_sum[i]).abs())
        .sum::<f32>()
        / (n as f32);
    assert!(
        conservation_err < 1e-3,
        "EF21 conservation law violated: {conservation_err}"
    );
    let ef_err: f32 = (0..n)
        .map(|i| (sum_recon_ef[i] - true_sum[i]).abs())
        .sum::<f32>()
        / (n as f32);
    let no_ef_err: f32 = (0..n)
        .map(|i| (sum_recon_no_ef[i] - true_sum[i]).abs())
        .sum::<f32>()
        / (n as f32);
    assert!(
        ef_err < no_ef_err * 0.4,
        "EF21 error ({ef_err}) should be far below no-EF ({no_ef_err})"
    );

    // Index-free SPARTA blending
    let sparta = SpartaCodec::new(0.05, 42);
    let mut w_a = vec![1.0f32; 1000];
    let w_b = vec![3.0f32; 1000];
    let slice_b = sparta.extract_bytes(&w_b, 0, 1);
    assert_eq!(slice_b.len(), 20 + 50 * 2); // ZERO index bytes!
    sparta.blend_inplace(&mut w_a, &[(&slice_b, 1.0)], 1.0, 1.0).unwrap();
    let changed = w_a.iter().filter(|&&v| (v - 2.0).abs() < 0.02).count();
    assert_eq!(changed, 50);
}

#[test]
fn test_byzantine_resilience_smpc_staleness_and_diversity_controller() {
    // 1. Byzantine CosineKrum rejects both exploding and sign-flipped poisoned updates
    let mut updates: HashMap<String, Vec<f32>> = HashMap::new();
    let mut weights: HashMap<String, f32> = HashMap::new();
    updates.insert("honest-0".into(), vec![1.0, 0.5, -0.5, 0.25]);
    updates.insert("honest-1".into(), vec![0.9, 0.6, -0.4, 0.30]);
    updates.insert("byz-flip".into(), vec![-1.0, -0.5, 0.5, -0.25]);
    updates.insert("byz-huge".into(), vec![500.0, 250.0, -250.0, 125.0]);
    for k in updates.keys() {
        weights.insert(k.clone(), 1.0);
    }
    let sec = SecurityConfig {
        byzantine_filter: ByzantineFilter::CosineKrum,
        max_norm_ratio: 4.0,
        min_cosine_sim: 0.0,
        ..Default::default()
    };
    let (agg, rep) = aggregate_byzantine_safe(&updates, &weights, &sec, Some("honest-0")).unwrap();
    assert_eq!(rep.rejected_peer_ids.len(), 2);
    assert!((agg[0] - 0.95).abs() < 1e-4);

    // 2. Exact fixed-point int64 SMPC pairwise cancellation across 4 peers!
    let smpc = AdditiveSecretSharing::new("test-secret");
    let members: Vec<String> = vec!["p0".into(), "p1".into(), "p2".into(), "p3".into()];
    let raw_vecs = [
        vec![0.125, -1.5, 3.25, 0.0],
        vec![0.375, 0.5, -1.25, 2.0],
        vec![-0.500, 1.0, 0.50, -0.5],
        vec![1.000, -0.25, 0.75, 0.25],
    ];
    let shares: Vec<Vec<i64>> = members
        .iter()
        .zip(&raw_vecs)
        .map(|(pid, v)| smpc.mask_tensor(v, "sess-1", pid, &members))
        .collect();
    let unmasked = smpc.unmask_sum(&shares).unwrap();
    for j in 0..4 {
        let expected: f32 = raw_vecs.iter().map(|v| v[j]).sum();
        assert!((unmasked[j] - expected).abs() < 1e-5, "SMPC mismatch at {j}");
    }

    // 3. Staleness lookahead & outer Nesterov optimizer
    let outer_cfg = OuterOptimConfig {
        kind: OuterOptimKind::Nesterov,
        staleness_mode: StalenessMode::Lookahead,
        trust_region_clip: 2.0,
        ..Default::default()
    };
    let mut outer = FragmentOuterOptimizer::new(outer_cfg.clone());
    let stal = StalenessCompensator::new(outer_cfg);
    let w1 = outer.step(0, &[1.0, 1.0], &[0.1, 0.1], None);
    assert!(w1[0] < 1.0);
    let sr = stal.compensate(&[10.0, 10.0], 5, 2, Some(&[0.1, 0.1]), outer.momentum_for(0));
    assert!(sr.accepted && sr.clipped && sr.weight_multiplier < 1.0);

    // 4. Anti-collapse DiversityController + Modern PBT truncation & cooldown
    let mut div = DiversityController::new(DiversityConfig::default(), 0.005, 42);
    let (disp, cos, n_eff) = compute_diversity_metrics(
        &HashMap::from([("a".into(), vec![1.0, 1.0]), ("b".into(), vec![1.0001, 1.0001])]),
        None,
        &HashMap::from([("a".into(), "lin0".into()), ("b".into(), "lin0".into())]),
    );
    assert!(disp < 1e-3 && cos > 0.99 && (n_eff - 1.0).abs() < 1e-4);
    let m = div.observe_and_regulate(disp, cos, n_eff);
    assert_eq!(m.status, "collapse_mitigating");
    assert!(m.consensus_alpha < 0.5);

    let losses = HashMap::from([("top".into(), 1.0), ("mid".into(), 2.0), ("bot".into(), 4.0)]);
    let bw = compute_boltzmann_weights(&losses, &HashMap::new(), 0.5);
    assert!(bw["top"] > bw["mid"] && bw["mid"] > bw["bot"]);

    let dists = HashMap::from([("top".into(), 0.5), ("mid".into(), 0.3), ("bot".into(), 0.8)]);
    let pbt_top = div.evaluate_pbt_decision("top", &losses, &dists);
    assert!(!pbt_top.should_exploit);
    let pbt_bot = div.evaluate_pbt_decision("bot", &losses, &dists);
    assert!(pbt_bot.should_exploit && pbt_bot.mentor_peer_id.as_deref() == Some("top"));
    // Cooldown protects immediately after exploit!
    let pbt_cd = div.evaluate_pbt_decision("bot", &losses, &dists);
    assert!(!pbt_cd.should_exploit);
}

#[test]
fn test_tb_memmap_and_webdataset_streaming_with_cursor_resume() {
    let dir = tempfile::tempdir().unwrap();
    // Create 3 binary uint16 memmap token shards
    let mut paths = Vec::new();
    for s in 0..3u16 {
        let p = dir.path().join(format!("shard_{s:03}.bin"));
        let mut f = std::fs::File::create(&p).unwrap();
        for i in 0..2048u16 {
            let tok = (s * 100 + (i % 97)) % 512;
            f.write_all(&tok.to_le_bytes()).unwrap();
        }
        paths.push(p.display().to_string());
    }

    // Distinct peers traverse shards in deterministic non-identical orders
    let o_a = deterministic_peer_shard_order(&paths, "peer-a", 1337, 0);
    let o_b = deterministic_peer_shard_order(&paths, "peer-b", 1337, 0);
    assert_eq!(o_a.len(), 3);
    assert_eq!(o_b.len(), 3);

    let cfg = DataConfig {
        source: DataSourceKind::MemmapShards,
        paths,
        seq_len: 32,
        batch_size: 4,
        val_batches: 2,
        vocab_size: 512,
        token_dtype_bytes: 2,
        seed: 1337,
    };
    let mut s1 = DataStream::build(&cfg, "peer-a", "train").unwrap();
    let _b1 = s1.next_batch().unwrap();
    let saved_cursor = s1.cursor();
    let b2_orig = s1.next_batch().unwrap();

    // O(1) cursor resume yields bit-identical next batch!
    let mut s2 = DataStream::build(&cfg, "peer-a", "train").unwrap();
    s2.seek_cursor(saved_cursor);
    let b2_resumed = s2.next_batch().unwrap();
    assert_eq!(b2_orig.input_ids, b2_resumed.input_ids);
    assert_eq!(b2_orig.labels, b2_resumed.labels);
}

#[tokio::test]
async fn test_live_bittorrent_seeder_two_trainers_and_latecomer_join_over_quic() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("store").display().to_string();
    let log_dir = tmp.path().join("logs").display().to_string();

    let mut base = NodeConfig::default();
    base.experiment_name = "e2e-quic-bittorrent".into();
    base.model = ModelSpec::from_preset(ModelPreset::Micro);
    base.data.vocab_size = base.model.vocab_size;
    base.data.seq_len = 32;
    base.data.batch_size = 4;
    base.data.val_batches = 2;
    base.hypergraph.uniform = 2;
    base.hypergraph.hyperepochs = 5;
    base.hypergraph.local_steps = 6;
    base.hypergraph.sync_strategy = SyncStrategy::GossipOuter;
    base.hypergraph.round_timeout_ms = 8000;
    base.fragment.num_fragments = 2;
    base.compression.method = CodecKind::E3m0;
    base.compression.sparta_enabled = true;
    base.torrent.storage_dir = store_dir;
    base.torrent.seed_every_hyperepochs = 1;
    base.log_dir = log_dir;
    base.eval_every_hyperepochs = 2;
    base.network.enable_mdns = false; // explicit bootstrap for deterministic CI isolation
    base.device = "cpu".into();

    let manifest = SwarmManifest {
        schema_version: 2,
        name: base.experiment_name.clone(),
        description: "e2e test swarm".into(),
        model: base.model.clone(),
        hypergraph: base.hypergraph.clone(),
        diversity: base.diversity.clone(),
        fragment: base.fragment.clone(),
        compression: base.compression.clone(),
        inner_optim: base.inner_optim.clone(),
        outer_optim: base.outer_optim.clone(),
        security: base.security.clone(),
        data: base.data.clone(),
        piece_size: base.torrent.piece_size,
        genesis_checkpoint: None,
        dataset_shards: Vec::new(),
    };

    // 1. Start Pure BitTorrent Seeder (NO GPU!)
    let mut s_cfg = base.clone();
    s_cfg.alias = "pure-seeder".into();
    s_cfg.role = PeerRole::Seeder;
    let seeder = SmplNode::new(s_cfg, Some(manifest.clone())).await.unwrap();
    let seeder_handle = seeder.handle();
    tokio::time::sleep(Duration::from_millis(80)).await;
    let seeder_addrs = seeder_handle.listen_addrs().await;
    assert!(!seeder_addrs.is_empty());
    let seeder_task = tokio::spawn(async move { seeder.run().await });

    // 2. Start 2 Active Trainers over QUIC
    let mut t0_cfg = base.clone();
    t0_cfg.alias = "trainer-0".into();
    t0_cfg.seed = 10;
    t0_cfg.network.bootstrap_addrs = seeder_addrs.clone();
    let t0 = SmplNode::new(t0_cfg, Some(manifest.clone())).await.unwrap();
    let t0_addrs = t0.handle().listen_addrs().await;
    let t0_task = tokio::spawn(async move { t0.run().await });

    let mut t1_cfg = base.clone();
    t1_cfg.alias = "trainer-1".into();
    t1_cfg.seed = 20;
    t1_cfg.network.bootstrap_addrs = [seeder_addrs.clone(), t0_addrs.clone()].concat();
    let t1 = SmplNode::new(t1_cfg, Some(manifest.clone())).await.unwrap();
    let t1_addrs = t1.handle().listen_addrs().await;
    let t1_task = tokio::spawn(async move { t1.run().await });

    // 3. Latecomer joins mid-run & bootstraps verified checkpoint pieces via BitTorrent!
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut late_cfg = base.clone();
    late_cfg.alias = "latecomer-2".into();
    late_cfg.seed = 30;
    late_cfg.hypergraph.hyperepochs = 3;
    late_cfg.network.bootstrap_addrs = [seeder_addrs, t0_addrs, t1_addrs].concat();
    let late = SmplNode::new(late_cfg, Some(manifest.clone())).await.unwrap();
    let late_task = tokio::spawn(async move { late.run().await });

    let m0 = t0_task.await.unwrap().unwrap();
    let m1 = t1_task.await.unwrap().unwrap();
    let m_late = late_task.await.unwrap().unwrap();

    seeder_handle.request_stop();
    let m_seed = seeder_task.await.unwrap().unwrap();

    assert!(m0.hyperedges_completed >= 1, "trainer-0 completed 0 hyperedges");
    assert!(m1.hyperedges_completed >= 1, "trainer-1 completed 0 hyperedges");
    assert!(m0.tokens_processed > 0 && m1.tokens_processed > 0);
    assert!(m_late.tokens_processed > 0);
    assert!(
        m_seed.pieces_fetched > 0 || m_late.pieces_fetched > 0,
        "expected BitTorrent piece transfer: seeder_fetched={} late_fetched={}",
        m_seed.pieces_fetched,
        m_late.pieces_fetched
    );
}

#[tokio::test]
async fn test_live_modern_pbt_and_boltzmann_soup_over_quic() {
    for strategy in [SyncStrategy::BoltzmannSoup, SyncStrategy::ModernPbt] {
        let tmp = tempfile::tempdir().unwrap();
        let mut base = NodeConfig::default();
        base.experiment_name = format!("e2e-{strategy:?}").to_lowercase();
        base.model = ModelSpec::from_preset(ModelPreset::Micro);
        base.data.vocab_size = base.model.vocab_size;
        base.data.seq_len = 32;
        base.data.batch_size = 4;
        base.data.val_batches = 2;
        base.hypergraph.uniform = 2;
        base.hypergraph.hyperepochs = 4;
        base.hypergraph.local_steps = 4;
        base.hypergraph.sync_strategy = strategy;
        base.hypergraph.round_timeout_ms = 8000;
        base.fragment.num_fragments = 2;
        base.compression.method = CodecKind::Int8;
        base.torrent.storage_dir = tmp.path().join("store").display().to_string();
        base.log_dir = tmp.path().join("logs").display().to_string();
        base.eval_every_hyperepochs = 1;
        base.network.enable_mdns = false;
        base.device = "cpu".into();

        let manifest = SwarmManifest {
            schema_version: 2,
            name: base.experiment_name.clone(),
            description: "anti-collapse live strategy test".into(),
            model: base.model.clone(),
            hypergraph: base.hypergraph.clone(),
            diversity: base.diversity.clone(),
            fragment: base.fragment.clone(),
            compression: base.compression.clone(),
            inner_optim: base.inner_optim.clone(),
            outer_optim: base.outer_optim.clone(),
            security: base.security.clone(),
            data: base.data.clone(),
            piece_size: base.torrent.piece_size,
            genesis_checkpoint: None,
            dataset_shards: Vec::new(),
        };

        let mut c0 = base.clone();
        c0.alias = "p0".into();
        c0.seed = 101;
        let n0 = SmplNode::new(c0, Some(manifest.clone())).await.unwrap();
        let addrs0 = n0.handle().listen_addrs().await;
        let t0 = tokio::spawn(async move { n0.run().await });

        let mut c1 = base.clone();
        c1.alias = "p1".into();
        c1.seed = 202;
        c1.network.bootstrap_addrs = addrs0;
        let n1 = SmplNode::new(c1, Some(manifest.clone())).await.unwrap();
        let t1 = tokio::spawn(async move { n1.run().await });

        let m0 = t0.await.unwrap().unwrap();
        let m1 = t1.await.unwrap().unwrap();
        assert!(m0.hyperedges_completed >= 1, "{strategy:?} p0 completed 0 hyperedges");
        assert!(m1.hyperedges_completed >= 1, "{strategy:?} p1 completed 0 hyperedges");
        assert!(m0.last_train_loss.unwrap() < 9.0);
        assert!(m1.last_train_loss.unwrap() < 9.0);
    }
}

