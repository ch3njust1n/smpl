//! Autonomous SMPL v2 Swarm Node orchestrating:
//! - BitTorrent-style content-addressed seeding & rarest-first parallel bootstrap (`PieceStore` + `TitForTatChoker`)
//! - Trackerless libp2p QUIC + Kademlia DHT + GossipSub + mDNS peer discovery
//! - Dynamic (u, r, v)-simple hypergraph clique formation & quorum-async consensus
//! - Closed-loop Anti-Collapse Diversity Controller + Modern PBT + Boltzmann Soup + DiLoCo Outer Nesterov/RDA
//! - Native C++20 LibTorch 2.13+cu130 GPU execution with zero Python runtime

use anyhow::Result;
use libp2p::PeerId;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use smpl_compression::{
    compress_tensor, compress_with_ef, decompress_tensor, CompressedPayload, ErrorFeedbackBuffer,
    SpartaCodec,
};
use smpl_core::{
    CheckpointManifest, CodecKind, CompressionConfig, FragmentPlan, NodeConfig, PeerMetrics,
    PeerRole, SwarmManifest, SyncStrategy, TelemetryLogger, resolve_model_spec,
};
use smpl_data::DataStream;
use smpl_optim::{
    aggregate_byzantine_safe, compute_boltzmann_weights, compute_diversity_metrics,
    AdditiveSecretSharing, DiversityController, FragmentOuterOptimizer, StalenessCompensator,
};
use smpl_p2p::{
    GossipMessage, IncomingRpc, P2pEvent, P2pHandle, P2pNode, SmplRequest, SmplResponse, UpdateKind,
};
use smpl_topology::{ActiveHyperedge, HypergraphTopology, PeerInfo};
use smpl_torch_ffi::{create_backend, ComputeBackend};
use smpl_torrent::{Bitfield, PieceStore, RarestFirstScheduler, TitForTatChoker};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{watch, Mutex, Notify};
use tracing::{debug, info, warn};

#[derive(Clone)]
struct IncomingUpdate {
    sender_id: String,
    update_kind: UpdateKind,
    tokens: u64,
    version: u64,
    eval_loss: f64,
    lineage_id: String,
    payload: Vec<u8>,
    sparta_payload: Vec<u8>,
}

struct SessionMailbox {
    session_id: String,
    fragment_id: usize,
    round_id: u64,
    member_ids: Vec<String>,
    origin_id: String,
    updates: Mutex<HashMap<String, IncomingUpdate>>,
    notify: Notify,
}

impl SessionMailbox {
    fn new(
        session_id: String,
        fragment_id: usize,
        round_id: u64,
        member_ids: Vec<String>,
        origin_id: String,
    ) -> Self {
        Self {
            session_id,
            fragment_id,
            round_id,
            member_ids,
            origin_id,
            updates: Mutex::new(HashMap::new()),
            notify: Notify::new(),
        }
    }

    async fn insert(&self, upd: IncomingUpdate) {
        self.updates.lock().await.insert(upd.sender_id.clone(), upd);
        self.notify.notify_waiters();
    }
}

struct SharedState {
    peers: HashMap<PeerId, PeerInfo>,
    peer_id_map: HashMap<String, PeerId>,
    topology: HypergraphTopology,
    choker: TitForTatChoker,
    mailboxes: HashMap<String, Arc<SessionMailbox>>,
    pending_incoming: VecDeque<Arc<SessionMailbox>>,
    sparta_inbox: VecDeque<(usize, u64, f32, Vec<u8>)>,
    fragment_versions: HashMap<usize, u64>,
    last_val_loss: f64,
    tokens_processed: u64,
    lineage_id: String,
    manifest: SwarmManifest,
    /// Pending newly-announced remote checkpoint heads for Pure Seeders to mirror proactively.
    seeder_fetch_queue: VecDeque<(PeerId, CheckpointManifest)>,
}

#[derive(Clone)]
pub struct SwarmNodeHandle {
    pub peer_id: PeerId,
    pub swarm_id: String,
    pub p2p: P2pHandle,
    stop_tx: watch::Sender<bool>,
}

impl SwarmNodeHandle {
    pub async fn listen_addrs(&self) -> Vec<String> {
        self.p2p.listen_addrs().await
    }

    pub fn request_stop(&self) {
        let _ = self.stop_tx.send(true);
    }
}

pub struct SmplNode {
    cfg: NodeConfig,
    swarm_id: String,
    plan: FragmentPlan,
    p2p: P2pHandle,
    events_rx: Option<tokio::sync::mpsc::Receiver<P2pEvent>>,
    rpc_rx: Option<tokio::sync::mpsc::Receiver<IncomingRpc>>,
    piece_store: Arc<PieceStore>,
    shared: Arc<Mutex<SharedState>>,
    backend: Option<Arc<Mutex<Box<dyn ComputeBackend>>>>,
    anchors: HashMap<usize, Vec<f32>>,
    outer_optim: FragmentOuterOptimizer,
    staleness: StalenessCompensator,
    diversity: DiversityController,
    ef_buf: Option<ErrorFeedbackBuffer>,
    sparta: SpartaCodec,
    smpc: AdditiveSecretSharing,
    train_data: Option<DataStream>,
    val_data: Option<DataStream>,
    telemetry: TelemetryLogger,
    metrics: PeerMetrics,
    pieces_seeded: Arc<AtomicU64>,
    pieces_fetched: Arc<AtomicU64>,
    stop_tx: watch::Sender<bool>,
    stop_rx: watch::Receiver<bool>,
    rng: ChaCha8Rng,
    stream_cursor: usize,
    round_counter: u64,
    global_step: usize,
    pbt_lr_mult: f64,
}

impl SmplNode {
    pub async fn new(cfg: NodeConfig, manifest_opt: Option<SwarmManifest>) -> Result<Self> {
        let resolved_model = resolve_model_spec(&cfg.model);
        let manifest = match manifest_opt {
            Some(m) => m,
            None => SwarmManifest {
                schema_version: 2,
                name: cfg.experiment_name.clone(),
                description: "SMPL v2 Hypergraph SGD Swarm".into(),
                model: resolved_model.clone(),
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
            },
        };
        let swarm_id = manifest.infohash()?;
        let schema = manifest.model.parameter_schema();
        let plan = FragmentPlan::build(&schema, cfg.fragment.num_fragments, cfg.fragment.strategy);

        let p2p_node = P2pNode::spawn(&swarm_id, &cfg.network).await?;
        let self_peer_id_str = p2p_node.handle.peer_id.to_string();

        let store_path = PathBuf::from(&cfg.torrent.storage_dir)
            .join(&swarm_id[..12])
            .join(&cfg.alias);
        let piece_store = Arc::new(PieceStore::open(&store_path, cfg.torrent.piece_size)?);

        let mut frag_versions = HashMap::new();
        for f in &plan.fragments {
            frag_versions.insert(f.fragment_id, 0u64);
        }

        let topology = HypergraphTopology::new(
            self_peer_id_str.clone(),
            cfg.network.datacenter.clone(),
            cfg.hypergraph.clone(),
            cfg.seed,
        );
        let choker = TitForTatChoker::new(cfg.torrent.unchoke_slots);

        let shared = Arc::new(Mutex::new(SharedState {
            peers: HashMap::new(),
            peer_id_map: HashMap::new(),
            topology,
            choker,
            mailboxes: HashMap::new(),
            pending_incoming: VecDeque::new(),
            sparta_inbox: VecDeque::new(),
            fragment_versions: frag_versions,
            last_val_loss: f64::INFINITY,
            tokens_processed: 0,
            lineage_id: cfg.alias.clone(),
            manifest: manifest.clone(),
            seeder_fetch_queue: VecDeque::new(),
        }));

        // Pure Seeders require ZERO GPU or model allocation!
        let (backend, anchors, train_data, val_data) = if cfg.role == PeerRole::Seeder {
            (None, HashMap::new(), None, None)
        } else {
            let b = create_backend(&manifest.model, &cfg.inner_optim, &cfg.device, cfg.seed, &plan)?;
            let mut anc = HashMap::new();
            for f in &plan.fragments {
                anc.insert(f.fragment_id, b.extract_fragment(f)?);
            }
            let td = if cfg.role == PeerRole::Trainer {
                Some(DataStream::build(&cfg.data, &cfg.alias, "train")?)
            } else {
                None
            };
            let vd = Some(DataStream::build(&cfg.data, &cfg.alias, "val")?);
            (Some(Arc::new(Mutex::new(b))), anc, td, vd)
        };

        let telemetry = TelemetryLogger::new(&cfg.log_dir, &cfg.experiment_name, &cfg.alias)?;
        let mut metrics = PeerMetrics::default();
        metrics.peer_id = self_peer_id_str;
        metrics.alias = cfg.alias.clone();
        metrics.role = format!("{:?}", cfg.role).to_lowercase();
        metrics.swarm_id = swarm_id.clone();

        let (stop_tx, stop_rx) = watch::channel(false);

        Ok(Self {
            outer_optim: FragmentOuterOptimizer::new(cfg.outer_optim.clone()),
            staleness: StalenessCompensator::new(cfg.outer_optim.clone()),
            diversity: DiversityController::new(cfg.diversity.clone(), cfg.compression.sparta_ratio, cfg.seed),
            ef_buf: if cfg.compression.error_feedback {
                Some(ErrorFeedbackBuffer::new())
            } else {
                None
            },
            sparta: SpartaCodec::new(cfg.compression.sparta_ratio, cfg.seed),
            smpc: AdditiveSecretSharing::new(cfg.security.smpc_secret.clone()),
            rng: ChaCha8Rng::seed_from_u64(cfg.seed ^ 0xA5A5_5A5A),
            cfg,
            swarm_id,
            plan,
            p2p: p2p_node.handle,
            events_rx: Some(p2p_node.events_rx),
            rpc_rx: Some(p2p_node.rpc_rx),
            piece_store,
            shared,
            backend,
            anchors,
            train_data,
            val_data,
            telemetry,
            metrics,
            pieces_seeded: Arc::new(AtomicU64::new(0)),
            pieces_fetched: Arc::new(AtomicU64::new(0)),
            stop_tx,
            stop_rx,
            stream_cursor: 0,
            round_counter: 0,
            global_step: 0,
            pbt_lr_mult: 1.0,
        })
    }

    pub fn handle(&self) -> SwarmNodeHandle {
        SwarmNodeHandle {
            peer_id: self.p2p.peer_id,
            swarm_id: self.swarm_id.clone(),
            p2p: self.p2p.clone(),
            stop_tx: self.stop_tx.clone(),
        }
    }

    /// Seed initial fragment weights into the local BitTorrent PieceStore and announce to Kademlia DHT.
    async fn seed_fragment(&self, fragment_id: usize, version: u64) -> Result<Option<CheckpointManifest>> {
        let Some(ref backend_arc) = self.backend else {
            return Ok(None);
        };
        let spec = &self.plan.fragments[fragment_id];
        let st_bytes = {
            let b = backend_arc.lock().await;
            b.export_fragment_safetensors(spec)?
        };
        let manifest = self.piece_store.ingest_blob(&st_bytes, version, Some(fragment_id))?;
        let _ = self.p2p.announce_provider(self.swarm_id.clone()).await;
        for h in &manifest.piece_hashes {
            let _ = self.p2p.announce_provider(h.clone()).await;
        }
        let _ = self
            .p2p
            .publish_gossip(GossipMessage::HeadAnnounce {
                peer_id: self.p2p.peer_id.to_string(),
                manifest: manifest.clone(),
            })
            .await;
        Ok(Some(manifest))
    }

    /// BitTorrent rarest-first parallel piece bootstrap: pull latest verified fragment checkpoints from seeders!
    pub async fn bootstrap_from_swarm(&mut self) -> Result<usize> {
        let peers: Vec<PeerId> = {
            let st = self.shared.lock().await;
            st.peers.keys().copied().collect()
        };
        if peers.is_empty() {
            return Ok(0);
        }

        // Collect latest fragment heads across all connected seeders & trainers
        let mut best_heads: HashMap<usize, (CheckpointManifest, Vec<PeerId>)> = HashMap::new();
        for pid in &peers {
            if let Ok((SmplResponse::Heads(heads), _)) =
                self.p2p.call_rpc(*pid, SmplRequest::GetHeads, Duration::from_secs(5)).await
            {
                for (fid, mf) in heads {
                    let entry = best_heads.entry(fid).or_insert_with(|| (mf.clone(), Vec::new()));
                    if mf.version > entry.0.version {
                        *entry = (mf, vec![*pid]);
                    } else if mf.version == entry.0.version && mf.root_hash == entry.0.root_hash {
                        entry.1.push(*pid);
                    }
                }
            }
        }

        let mut loaded_fragments = 0usize;
        for (fid, (head_mf, holders)) in best_heads {
            let local_ver = self
                .shared
                .lock()
                .await
                .fragment_versions
                .get(&fid)
                .copied()
                .unwrap_or(0);
            if head_mf.version <= local_ver && local_ver > 0 {
                continue;
            }
            if self.download_manifest_pieces(&head_mf, &holders).await? {
                if let Some(blob) = self.piece_store.assemble_blob(&head_mf)? {
                    if let Some(ref backend_arc) = self.backend {
                        let spec = &self.plan.fragments[fid];
                        {
                            let mut b = backend_arc.lock().await;
                            b.import_fragment_safetensors(spec, &blob)?;
                            self.anchors.insert(fid, b.extract_fragment(spec)?);
                        }
                        self.shared.lock().await.fragment_versions.insert(fid, head_mf.version);
                        loaded_fragments += 1;
                        info!(
                            "[{}] BitTorrent bootstrapped fragment {fid} v{} ({} pieces, {} KB) from {} peer(s)",
                            self.cfg.alias,
                            head_mf.version,
                            head_mf.piece_hashes.len(),
                            head_mf.total_bytes / 1024,
                            holders.len()
                        );
                    }
                }
            }
        }
        Ok(loaded_fragments)
    }

    async fn download_manifest_pieces(&self, manifest: &CheckpointManifest, holders: &[PeerId]) -> Result<bool> {
        let n = manifest.piece_hashes.len();
        let mut local_bf = Bitfield::empty(n);
        for (i, h) in manifest.piece_hashes.iter().enumerate() {
            if self.piece_store.has_piece(h) {
                local_bf.set(i);
            }
        }
        if local_bf.is_complete() {
            self.piece_store.record_head_manifest(manifest.clone())?;
            return Ok(true);
        }

        let mut sched = RarestFirstScheduler::new(manifest.piece_hashes.clone(), local_bf);
        for h_pid in holders {
            sched.update_peer_bitfield(h_pid.to_string(), Bitfield::full(n));
        }

        let peer_lookup: HashMap<String, PeerId> = holders.iter().map(|p| (p.to_string(), *p)).collect();
        let max_par = self.cfg.torrent.max_parallel_pieces.max(1);

        for _attempt in 0..(n * 2 + 4) {
            if sched.is_complete() {
                self.piece_store.record_head_manifest(manifest.clone())?;
                return Ok(true);
            }
            let assignments = sched.next_assignments(max_par);
            if assignments.is_empty() {
                break;
            }
            let mut handles = Vec::with_capacity(assignments.len());
            for a in assignments {
                let Some(&target) = peer_lookup.get(&a.target_peer_id) else {
                    sched.mark_failed(a.piece_idx);
                    continue;
                };
                let p2p = self.p2p.clone();
                let store = self.piece_store.clone();
                let fetched_ctr = self.pieces_fetched.clone();
                handles.push(tokio::spawn(async move {
                    let res = p2p
                        .call_rpc(
                            target,
                            SmplRequest::GetPiece {
                                piece_hash: a.piece_hash.clone(),
                            },
                            Duration::from_secs(10),
                        )
                        .await;
                    match res {
                        Ok((SmplResponse::Piece { data: Some(bytes), .. }, _)) => {
                            let sz = bytes.len() as u64;
                            if store.put_piece(&bytes, Some(&a.piece_hash)).is_ok() {
                                fetched_ctr.fetch_add(1, Ordering::Relaxed);
                                return (a.piece_idx, a.target_peer_id, Some(sz));
                            }
                        }
                        _ => {}
                    }
                    (a.piece_idx, a.target_peer_id, None)
                }));
            }
            for jh in handles {
                if let Ok((idx, from_pid, ok_bytes)) = jh.await {
                    if let Some(sz) = ok_bytes {
                        sched.mark_downloaded(idx);
                        self.shared.lock().await.choker.record_download(&from_pid, sz);
                    } else {
                        sched.mark_failed(idx);
                    }
                }
            }
        }
        Ok(sched.is_complete())
    }

    fn spawn_background_tasks(&mut self) -> Vec<tokio::task::JoinHandle<()>> {
        let mut tasks = Vec::new();
        let events_rx = self.events_rx.take().expect("events_rx already taken");
        let rpc_rx = self.rpc_rx.take().expect("rpc_rx already taken");

        // 1. P2P Events (Peer discovery, disconnects, GossipSub Presence & HeadAnnounce)
        {
            let shared = self.shared.clone();
            let p2p = self.p2p.clone();
            let alias = self.cfg.alias.clone();
            let role = self.cfg.role;
            let mut stop_rx = self.stop_rx.clone();
            tasks.push(tokio::spawn(async move {
                let mut rx = events_rx;
                loop {
                    tokio::select! {
                        _ = stop_rx.changed() => { if *stop_rx.borrow() { break; } }
                        ev = rx.recv() => {
                            let Some(ev) = ev else { break };
                            match ev {
                                P2pEvent::PeerDiscovered(pid) => {
                                    let mut st = shared.lock().await;
                                    let pid_s = pid.to_string();
                                    st.peer_id_map.insert(pid_s.clone(), pid);
                                    st.peers.entry(pid).or_insert_with(|| PeerInfo {
                                        peer_id: pid_s,
                                        alias: "discovered".into(),
                                        role: PeerRole::Trainer,
                                        region: "unknown".into(),
                                        datacenter: "unknown".into(),
                                        rtt_ms: 10.0,
                                        eval_loss: f64::INFINITY,
                                        tokens_processed: 0,
                                        contribution_score: 0.0,
                                        alive: true,
                                    }).alive = true;
                                    let el = if st.last_val_loss.is_finite() { Some(st.last_val_loss) } else { None };
                                    let toks = st.tokens_processed;
                                    let fvers = st.fragment_versions.clone();
                                    drop(st);
                                    // Immediately advertise our true role (Trainer/Seeder/Verifier) to newly connected peer!
                                    let addrs = p2p.listen_addrs().await;
                                    let _ = p2p.publish_gossip(GossipMessage::Presence {
                                        peer_id: p2p.peer_id.to_string(),
                                        alias: alias.clone(),
                                        role,
                                        region: "local".into(),
                                        datacenter: "dc-0".into(),
                                        eval_loss: el,
                                        tokens_processed: toks,
                                        fragment_versions: fvers,
                                        listen_addrs: addrs,
                                    }).await;
                                }
                                P2pEvent::PeerDisconnected(pid) => {
                                    let mut st = shared.lock().await;
                                    if let Some(p) = st.peers.get_mut(&pid) {
                                        p.alive = false;
                                    }
                                }
                                P2pEvent::Gossip { from, message } => {
                                    match message {
                                        GossipMessage::Presence {
                                            peer_id,
                                            alias: peer_alias,
                                            role: peer_role,
                                            region,
                                            datacenter,
                                            eval_loss,
                                            tokens_processed,
                                            ..
                                        } => {
                                            let mut st = shared.lock().await;
                                            st.peer_id_map.insert(peer_id.clone(), from);
                                            let score = st.choker.score(&peer_id);
                                            st.peers.insert(from, PeerInfo {
                                                peer_id,
                                                alias: peer_alias,
                                                role: peer_role,
                                                region,
                                                datacenter,
                                                rtt_ms: 5.0,
                                                eval_loss: eval_loss.unwrap_or(f64::INFINITY),
                                                tokens_processed,
                                                contribution_score: score,
                                                alive: true,
                                            });
                                        }
                                        GossipMessage::HeadAnnounce { manifest, .. } => {
                                            debug!("[{alias}] observed head announce frag={:?} v{}", manifest.fragment_id, manifest.version);
                                            if role == PeerRole::Seeder || role == PeerRole::Verifier {
                                                shared.lock().await.seeder_fetch_queue.push_back((from, manifest));
                                            }
                                        }
                                        GossipMessage::EvalAttestation { verifier_peer_id, val_loss, step, .. } => {
                                            debug!("[{alias}] verifier {verifier_peer_id} attested val_loss={val_loss:.4} at step {step}");
                                        }
                                    }
                                }
                                P2pEvent::Listening(_) => {
                                    let _ = p2p.announce_provider(shared.lock().await.manifest.infohash().unwrap_or_default()).await;
                                }
                            }
                        }
                    }
                }
            }));
        }

        // 2. Incoming Binary RPC Handler (BitTorrent piece serving + HG-SGD clique RPCs)
        {
            let shared = self.shared.clone();
            let store = self.piece_store.clone();
            let backend_opt = self.backend.clone();
            let plan = self.plan.clone();
            let seeded_ctr = self.pieces_seeded.clone();
            let role = self.cfg.role;
            let mut stop_rx = self.stop_rx.clone();
            tasks.push(tokio::spawn(async move {
                let mut rx = rpc_rx;
                loop {
                    tokio::select! {
                        _ = stop_rx.changed() => { if *stop_rx.borrow() { break; } }
                        req = rx.recv() => {
                            let Some(IncomingRpc { peer_id, request, responder }) = req else { break };
                            let resp = match request {
                                SmplRequest::GetManifest => {
                                    let m = shared.lock().await.manifest.clone();
                                    SmplResponse::Manifest(Some(m))
                                }
                                SmplRequest::GetHeads => {
                                    SmplResponse::Heads(store.all_heads())
                                }
                                SmplRequest::GetPiece { piece_hash } => {
                                    match store.get_piece(&piece_hash) {
                                        Ok(Some(data)) => {
                                            let sz = data.len() as u64;
                                            seeded_ctr.fetch_add(1, Ordering::Relaxed);
                                            shared.lock().await.choker.record_upload(&peer_id.to_string(), sz);
                                            SmplResponse::Piece { piece_hash, data: Some(data) }
                                        }
                                        _ => SmplResponse::Piece { piece_hash, data: None },
                                    }
                                }
                                SmplRequest::GetFragmentSnapshot { fragment_id } => {
                                    if let Some(ref b_arc) = backend_opt {
                                        let flat = b_arc.lock().await.extract_fragment(&plan.fragments[fragment_id]).ok();
                                        let ver = shared.lock().await.fragment_versions.get(&fragment_id).copied().unwrap_or(0);
                                        let payload = flat.and_then(|v| {
                                            let c = CompressionConfig { method: CodecKind::Bf16, ..Default::default() };
                                            compress_tensor(&v, &c, 0).ok().and_then(|p| p.to_bytes(false).ok())
                                        });
                                        SmplResponse::FragmentSnapshot { fragment_id, version: ver, payload }
                                    } else {
                                        SmplResponse::FragmentSnapshot { fragment_id, version: 0, payload: None }
                                    }
                                }
                                SmplRequest::ProposeHyperedge {
                                    session_id,
                                    origin_id,
                                    member_ids,
                                    fragment_id,
                                    round_id,
                                    ..
                                } => {
                                    shared.lock().await.peer_id_map.insert(peer_id.to_string(), peer_id);
                                    if role != PeerRole::Trainer {
                                        SmplResponse::ProposalReply {
                                            accepted: false,
                                            reason: Some("not_a_trainer".into()),
                                            fragment_version: 0,
                                            eval_loss: None,
                                        }
                                    } else {
                                        let mut st = shared.lock().await;
                                        if st.mailboxes.contains_key(&session_id) {
                                            let ver = st.fragment_versions.get(&fragment_id).copied().unwrap_or(0);
                                            SmplResponse::ProposalReply {
                                                accepted: true,
                                                reason: None,
                                                fragment_version: ver,
                                                eval_loss: st.last_val_loss.is_finite().then_some(st.last_val_loss),
                                            }
                                        } else if !st.topology.has_capacity() {
                                            SmplResponse::ProposalReply {
                                                accepted: false,
                                                reason: Some("at_capacity".into()),
                                                fragment_version: 0,
                                                eval_loss: None,
                                            }
                                        } else {
                                            let edge = ActiveHyperedge {
                                                session_id: session_id.clone(),
                                                origin_peer_id: origin_id.clone(),
                                                member_ids: member_ids.clone(),
                                                fragment_id,
                                                round_id,
                                                created_at: Instant::now(),
                                                is_origin: false,
                                            };
                                            if st.topology.register(edge, false) {
                                                let mb = Arc::new(SessionMailbox::new(
                                                    session_id.clone(),
                                                    fragment_id,
                                                    round_id,
                                                    member_ids,
                                                    origin_id,
                                                ));
                                                st.mailboxes.insert(session_id, mb.clone());
                                                st.pending_incoming.push_back(mb);
                                                let ver = st.fragment_versions.get(&fragment_id).copied().unwrap_or(0);
                                                SmplResponse::ProposalReply {
                                                    accepted: true,
                                                    reason: None,
                                                    fragment_version: ver,
                                                    eval_loss: st.last_val_loss.is_finite().then_some(st.last_val_loss),
                                                }
                                            } else {
                                                SmplResponse::ProposalReply {
                                                    accepted: false,
                                                    reason: Some("register_failed".into()),
                                                    fragment_version: 0,
                                                    eval_loss: None,
                                                }
                                            }
                                        }
                                    }
                                }
                                SmplRequest::SubmitUpdate {
                                    session_id,
                                    origin_id,
                                    member_ids,
                                    fragment_id,
                                    round_id,
                                    update_kind,
                                    tokens,
                                    version,
                                    eval_loss,
                                    lineage_id,
                                    payload,
                                    sparta_payload,
                                } => {
                                    let mb = {
                                        let mut st = shared.lock().await;
                                        st.mailboxes
                                            .entry(session_id.clone())
                                            .or_insert_with(|| {
                                                Arc::new(SessionMailbox::new(
                                                    session_id,
                                                    fragment_id,
                                                    round_id,
                                                    member_ids,
                                                    origin_id,
                                                ))
                                            })
                                            .clone()
                                    };
                                    mb.insert(IncomingUpdate {
                                        sender_id: peer_id.to_string(),
                                        update_kind,
                                        tokens,
                                        version,
                                        eval_loss: eval_loss.unwrap_or(f64::INFINITY),
                                        lineage_id,
                                        payload,
                                        sparta_payload,
                                    })
                                    .await;
                                    SmplResponse::Ack { ok: true }
                                }
                                SmplRequest::SpartaGossip {
                                    fragment_id,
                                    round_id,
                                    tokens,
                                    payload,
                                } => {
                                    let mut st = shared.lock().await;
                                    if st.sparta_inbox.len() < 16 {
                                        st.sparta_inbox.push_back((fragment_id, round_id, tokens as f32, payload));
                                    }
                                    SmplResponse::Ack { ok: true }
                                }
                            };
                            let _ = responder.send(resp);
                        }
                    }
                }
            }));
        }

        // 3. Periodic GossipSub Presence Heartbeat
        {
            let p2p = self.p2p.clone();
            let shared = self.shared.clone();
            let alias = self.cfg.alias.clone();
            let role = self.cfg.role;
            let region = self.cfg.network.region.clone();
            let dc = self.cfg.network.datacenter.clone();
            let hb_ms = self.cfg.network.heartbeat_interval_ms.max(250);
            let mut stop_rx = self.stop_rx.clone();
            tasks.push(tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_millis(hb_ms));
                loop {
                    tokio::select! {
                        _ = stop_rx.changed() => { if *stop_rx.borrow() { break; } }
                        _ = tick.tick() => {
                            let addrs = p2p.listen_addrs().await;
                            let (eval_loss, tokens, fvers) = {
                                let st = shared.lock().await;
                                let el = if st.last_val_loss.is_finite() { Some(st.last_val_loss) } else { None };
                                (el, st.tokens_processed, st.fragment_versions.clone())
                            };
                            let _ = p2p.publish_gossip(GossipMessage::Presence {
                                peer_id: p2p.peer_id.to_string(),
                                alias: alias.clone(),
                                role,
                                region: region.clone(),
                                datacenter: dc.clone(),
                                eval_loss,
                                tokens_processed: tokens,
                                fragment_versions: fvers,
                                listen_addrs: addrs,
                            }).await;
                        }
                    }
                }
            }));
        }

        tasks
    }

    /// Run this node in its configured role (`Trainer`, `Seeder`, or `Verifier`) until completion or stop signal.
    pub async fn run(mut self) -> Result<PeerMetrics> {
        let bg_tasks = self.spawn_background_tasks();
        let _ = self.p2p.announce_provider(self.swarm_id.clone()).await;

        let dev_name = match &self.backend {
            Some(b) => b.lock().await.device_name(),
            None => "none (pure seeder)".into(),
        };
        let total_params = match &self.backend {
            Some(b) => b.lock().await.total_params(),
            None => self.plan.total_numel,
        };
        self.telemetry.emit(
            "start",
            json!({
                "role": format!("{:?}", self.cfg.role).to_lowercase(),
                "swarm_id": self.swarm_id,
                "device": dev_name,
                "total_params": total_params,
                "num_fragments": self.plan.fragments.len(),
                "codec": format!("{:?}", self.cfg.compression.method).to_lowercase(),
                "sync_strategy": format!("{:?}", self.cfg.hypergraph.sync_strategy).to_lowercase(),
            }),
        );

        // Brief discovery window so mDNS / bootstrap peers connect before bootstrap
        tokio::time::sleep(Duration::from_millis(250)).await;

        match self.cfg.role {
            PeerRole::Seeder => self.run_seeder_loop().await?,
            PeerRole::Verifier => self.run_verifier_loop().await?,
            PeerRole::Trainer => self.run_trainer_loop().await?,
        }

        // Clean shutdown & final telemetry
        let _ = self.stop_tx.send(true);
        for t in bg_tasks {
            t.abort();
        }
        self.metrics.bytes_uploaded = self.p2p.bytes_uploaded.load(Ordering::Relaxed);
        self.metrics.bytes_downloaded = self.p2p.bytes_downloaded.load(Ordering::Relaxed);
        self.metrics.pieces_seeded = self.pieces_seeded.load(Ordering::Relaxed);
        self.metrics.pieces_fetched = self.pieces_fetched.load(Ordering::Relaxed);
        self.metrics.elapsed_sec = self.telemetry.elapsed_sec();
        self.telemetry.emit("shutdown", serde_json::to_value(&self.metrics)?);
        self.p2p.shutdown().await;
        Ok(self.metrics)
    }

    async fn run_seeder_loop(&mut self) -> Result<()> {
        info!("[{}] Pure Seeder active for swarm smpl://{}", self.cfg.alias, self.swarm_id);
        let mut stop_rx = self.stop_rx.clone();
        loop {
            if *stop_rx.borrow() {
                break;
            }
            let next_item = self.shared.lock().await.seeder_fetch_queue.pop_front();
            if let Some((from_peer, mf)) = next_item {
                if let Ok(true) = self.download_manifest_pieces(&mf, &[from_peer]).await {
                    for h in &mf.piece_hashes {
                        let _ = self.p2p.announce_provider(h.clone()).await;
                    }
                    info!(
                        "[{}] Seeder mirrored & verified frag={:?} v{} ({} pieces)",
                        self.cfg.alias,
                        mf.fragment_id,
                        mf.version,
                        mf.piece_hashes.len()
                    );
                }
            } else {
                tokio::select! {
                    _ = stop_rx.changed() => break,
                    _ = tokio::time::sleep(Duration::from_millis(150)) => {}
                }
            }
        }
        Ok(())
    }

    async fn run_verifier_loop(&mut self) -> Result<()> {
        info!("[{}] Verifier/Witness active for swarm smpl://{}", self.cfg.alias, self.swarm_id);
        let mut stop_rx = self.stop_rx.clone();
        while !*stop_rx.borrow() {
            let next_item = self.shared.lock().await.seeder_fetch_queue.pop_front();
            if let Some((from_peer, mf)) = next_item {
                if let Ok(true) = self.download_manifest_pieces(&mf, &[from_peer]).await {
                    if let (Some(fid), Ok(Some(blob))) = (mf.fragment_id, self.piece_store.assemble_blob(&mf)) {
                        if let Some(ref b_arc) = self.backend {
                            let spec = &self.plan.fragments[fid];
                            let _ = b_arc.lock().await.import_fragment_safetensors(spec, &blob);
                            if let Ok(val_loss) = self.evaluate_val_loss().await {
                                self.metrics.last_val_loss = Some(val_loss);
                                let _ = self
                                    .p2p
                                    .publish_gossip(GossipMessage::EvalAttestation {
                                        verifier_peer_id: self.p2p.peer_id.to_string(),
                                        fragment_root_hash: mf.root_hash.clone(),
                                        val_loss,
                                        step: mf.version,
                                    })
                                    .await;
                                self.telemetry.emit("eval_attestation", json!({ "val_loss": val_loss, "version": mf.version }));
                            }
                        }
                    }
                }
            } else {
                tokio::select! {
                    _ = stop_rx.changed() => break,
                    _ = tokio::time::sleep(Duration::from_millis(200)) => {}
                }
            }
        }
        Ok(())
    }

    async fn evaluate_val_loss(&mut self) -> Result<f64> {
        let Some(ref backend_arc) = self.backend else {
            return Ok(f64::INFINITY);
        };
        let Some(ref mut vd) = self.val_data else {
            return Ok(f64::INFINITY);
        };
        let mut batches = Vec::with_capacity(self.cfg.data.val_batches);
        for _ in 0..self.cfg.data.val_batches {
            batches.push(vd.next_batch()?);
        }
        let b_clone = backend_arc.clone();
        let loss = tokio::task::spawn_blocking(move || -> Result<f64> {
            let mut b = b_clone.blocking_lock();
            let mut sum = 0.0f64;
            for batch in &batches {
                sum += b.eval_step(&batch.input_ids, &batch.labels, batch.batch_size, batch.seq_len)?;
            }
            Ok(sum / batches.len().max(1) as f64)
        })
        .await??;
        Ok(loss)
    }

    async fn run_trainer_loop(&mut self) -> Result<()> {
        // Attempt BitTorrent bootstrap from any existing seeders / active peers in the swarm!
        let _ = self.bootstrap_from_swarm().await;

        // Baseline validation loss
        if self.cfg.eval_every_hyperepochs > 0 {
            if let Ok(v0) = self.evaluate_val_loss().await {
                self.metrics.last_val_loss = Some(v0);
                self.metrics.best_val_loss = Some(v0);
                self.shared.lock().await.last_val_loss = v0;
                self.telemetry.emit("eval", json!({ "hyperepoch": 0, "val_loss": v0 }));
            }
        }

        // Seed initial fragment 0 so newcomers/pure seeders have a valid genesis piece immediately
        let _ = self.seed_fragment(0, 0).await;

        let mut comp_ratios = Vec::new();
        let mut dispersions = Vec::new();
        let mut cosines = Vec::new();
        let mut he = 0usize;

        loop {
            if *self.stop_rx.borrow() {
                break;
            }
            if self.cfg.hypergraph.hyperepochs > 0 && he >= self.cfg.hypergraph.hyperepochs {
                break;
            }
            he += 1;

            // 1. Run H local optimization steps on GPU off the Tokio event loop!
            let (train_loss, tokens_in_round, dt_sec) = self.run_local_steps().await?;
            self.metrics.local_steps = self.global_step;
            self.metrics.tokens_processed += tokens_in_round;
            self.metrics.last_train_loss = Some(train_loss);
            self.metrics.tokens_per_sec = (tokens_in_round as f64) / dt_sec.max(1e-6);
            self.shared.lock().await.tokens_processed = self.metrics.tokens_processed;

            self.telemetry.emit(
                "local_round",
                json!({
                    "hyperepoch": he,
                    "global_step": self.global_step,
                    "loss": train_loss,
                    "tokens": tokens_in_round,
                    "tokens_per_sec": self.metrics.tokens_per_sec,
                    "pbt_lr_mult": self.pbt_lr_mult,
                }),
            );

            // Optional SPARTA background parameter trickle
            if self.cfg.compression.sparta_enabled {
                let sp_fid = he % self.plan.fragments.len();
                self.send_sparta_trickle(sp_fid, he as u64, tokens_in_round).await;
                self.drain_sparta_inbox().await;
            }

            // 2. Dynamic Asynchronous (u, r, v)-Hyperedge Formation & Consensus Sync
            let pending_mb = self.shared.lock().await.pending_incoming.pop_front();
            let mailbox = if let Some(mb) = pending_mb {
                Some(mb)
            } else {
                let fid = self.next_streaming_fragment_id();
                let jitter_ms = self.rng.gen_range(20..90);
                tokio::time::sleep(Duration::from_millis(jitter_ms)).await;
                let maybe_in = self.shared.lock().await.pending_incoming.pop_front();
                if let Some(mb) = maybe_in {
                    Some(mb)
                } else {
                    self.propose_hyperedge(fid).await
                }
            };

            if let Some(mb) = mailbox {
                let sync_fid = mb.fragment_id;
                if let Ok((cr, div_m)) = self.execute_hyperedge_sync(mb, tokens_in_round.max(1)).await {
                    comp_ratios.push(cr);
                    if let Some(dm) = div_m {
                        dispersions.push(dm.dispersion as f64);
                        cosines.push(dm.mean_grad_cosine as f64);
                        self.metrics.effective_population_size = dm.effective_lineages as f64;
                    }
                    // Periodically seed updated fragment pieces BitTorrent-style!
                    if self.cfg.torrent.seed_every_hyperepochs > 0
                        && (he % self.cfg.torrent.seed_every_hyperepochs == 0)
                    {
                        let ver = self
                            .shared
                            .lock()
                            .await
                            .fragment_versions
                            .get(&sync_fid)
                            .copied()
                            .unwrap_or(he as u64);
                        let _ = self.seed_fragment(sync_fid, ver).await;
                    }
                }
            }

            self.metrics.hyperepoch = he;
            if !comp_ratios.is_empty() {
                self.metrics.mean_compression_ratio = comp_ratios.iter().sum::<f64>() / comp_ratios.len() as f64;
            }
            if !dispersions.is_empty() {
                self.metrics.mean_dispersion = dispersions.iter().sum::<f64>() / dispersions.len() as f64;
            }
            if !cosines.is_empty() {
                self.metrics.mean_grad_cosine = cosines.iter().sum::<f64>() / cosines.len() as f64;
            }

            // 3. Periodic Validation Evaluation
            if self.cfg.eval_every_hyperepochs > 0 && (he % self.cfg.eval_every_hyperepochs == 0) {
                if let Ok(vl) = self.evaluate_val_loss().await {
                    self.metrics.last_val_loss = Some(vl);
                    self.metrics.best_val_loss = Some(
                        self.metrics
                            .best_val_loss
                            .map(|b| b.min(vl))
                            .unwrap_or(vl),
                    );
                    self.shared.lock().await.last_val_loss = vl;
                    self.telemetry.emit("eval", json!({ "hyperepoch": he, "val_loss": vl }));
                }
            }
        }

        // Graceful leave: seed final state of all fragments so remaining swarm & newcomers keep our work!
        for f in &self.plan.fragments {
            let ver = self
                .shared
                .lock()
                .await
                .fragment_versions
                .get(&f.fragment_id)
                .copied()
                .unwrap_or(he as u64)
                + 1;
            let _ = self.seed_fragment(f.fragment_id, ver).await;
        }
        Ok(())
    }

    fn next_streaming_fragment_id(&mut self) -> usize {
        if let Some(ref owned) = self.cfg.fragment.owned_fragment_ids {
            if !owned.is_empty() {
                let fid = owned[self.stream_cursor % owned.len()];
                self.stream_cursor += 1;
                return fid.min(self.plan.fragments.len() - 1);
            }
        }
        let fid = self.stream_cursor % self.plan.fragments.len();
        self.stream_cursor += 1;
        fid
    }

    async fn run_local_steps(&mut self) -> Result<(f64, u64, f64)> {
        let Some(ref backend_arc) = self.backend else {
            return Ok((0.0, 0, 1e-6));
        };
        let Some(ref mut td) = self.train_data else {
            return Ok((0.0, 0, 1e-6));
        };
        let steps = self.cfg.hypergraph.local_steps.max(1);
        let mut batches = Vec::with_capacity(steps);
        let mut tokens = 0u64;
        for _ in 0..steps {
            let b = td.next_batch()?;
            tokens += b.num_tokens;
            batches.push(b);
        }
        let b_clone = backend_arc.clone();
        let t0 = Instant::now();
        let mean_loss = tokio::task::spawn_blocking(move || -> Result<f64> {
            let mut b = b_clone.blocking_lock();
            let mut sum = 0.0f64;
            for batch in &batches {
                sum += b.train_step(&batch.input_ids, &batch.labels, batch.batch_size, batch.seq_len)?;
            }
            Ok(sum / batches.len().max(1) as f64)
        })
        .await??;
        self.global_step += steps;
        Ok((mean_loss, tokens, t0.elapsed().as_secs_f64()))
    }

    async fn propose_hyperedge(&mut self, fragment_id: usize) -> Option<Arc<SessionMailbox>> {
        let (candidates, peer_lookup, frag_ver, eval_loss) = {
            let mut st = self.shared.lock().await;
            if !st.topology.reserve_slot() {
                return None;
            }
            let peers_vec: Vec<PeerInfo> = st.peers.values().cloned().collect();
            let cands = st.topology.sample_candidate_clique(&peers_vec, 32);
            if cands.is_empty() {
                st.topology.release_slot();
                return None;
            }
            let lookup = st.peer_id_map.clone();
            let fv = st.fragment_versions.get(&fragment_id).copied().unwrap_or(0);
            let el = st.last_val_loss;
            (cands, lookup, fv, el)
        };

        self.round_counter += 1;
        let round_id = self.round_counter;
        let session_id = format!("he-{}-{}-{:08x}", self.cfg.alias, round_id, self.rng.gen::<u32>());
        let self_pid = self.p2p.peer_id.to_string();
        let mut proposed_members = vec![self_pid.clone()];
        for c in &candidates {
            proposed_members.push(c.peer_id.clone());
        }

        let mut tasks = Vec::new();
        for c in candidates {
            if let Some(&target) = peer_lookup.get(&c.peer_id) {
                let p2p = self.p2p.clone();
                let req = SmplRequest::ProposeHyperedge {
                    session_id: session_id.clone(),
                    origin_id: self_pid.clone(),
                    member_ids: proposed_members.clone(),
                    fragment_id,
                    round_id,
                    origin_version: frag_ver,
                    origin_eval_loss: eval_loss.is_finite().then_some(eval_loss),
                };
                tasks.push(tokio::spawn(async move {
                    let res = p2p.call_rpc(target, req, Duration::from_secs(5)).await;
                    (c.peer_id, target, res)
                }));
            }
        }

        let mut accepted_ids = vec![self_pid.clone()];
        let mut learned_non_trainer = false;
        for jh in tasks {
            if let Ok((pid_s, target, Ok((reply, rtt)))) = jh.await {
                match reply {
                    SmplResponse::ProposalReply { accepted: true, .. } => {
                        accepted_ids.push(pid_s);
                        if let Some(p) = self.shared.lock().await.peers.get_mut(&target) {
                            p.rtt_ms = 0.7 * p.rtt_ms + 0.3 * rtt;
                        }
                    }
                    SmplResponse::ProposalReply {
                        accepted: false,
                        reason: Some(ref r),
                        ..
                    } if r == "not_a_trainer" => {
                        // Immediately record that this peer is a Pure Seeder/Verifier so we never invite it again!
                        if let Some(p) = self.shared.lock().await.peers.get_mut(&target) {
                            p.role = PeerRole::Seeder;
                        }
                        learned_non_trainer = true;
                    }
                    _ => {}
                }
            }
        }

        if accepted_ids.len() < 2 {
            self.shared.lock().await.topology.release_slot();
            if learned_non_trainer {
                return Box::pin(self.propose_hyperedge(fragment_id)).await;
            }
            return None;
        }

        let edge = ActiveHyperedge {
            session_id: session_id.clone(),
            origin_peer_id: self_pid.clone(),
            member_ids: accepted_ids.clone(),
            fragment_id,
            round_id,
            created_at: Instant::now(),
            is_origin: true,
        };
        let mb = Arc::new(SessionMailbox::new(
            session_id.clone(),
            fragment_id,
            round_id,
            accepted_ids,
            self_pid,
        ));
        let mut st = self.shared.lock().await;
        if !st.topology.register(edge, true) {
            return None;
        }
        st.mailboxes.insert(session_id, mb.clone());
        Some(mb)
    }

    async fn send_sparta_trickle(&mut self, fragment_id: usize, round_id: u64, tokens: u64) {
        let target_opt = {
            let st = self.shared.lock().await;
            let alive: Vec<PeerId> = st
                .peers
                .iter()
                .filter(|(_, p)| p.alive && p.role == PeerRole::Trainer)
                .map(|(k, _)| *k)
                .collect();
            if alive.is_empty() {
                None
            } else {
                Some(alive[self.rng.gen_range(0..alive.len())])
            }
        };
        let (Some(target), Some(ref b_arc)) = (target_opt, &self.backend) else {
            return;
        };
        let spec = &self.plan.fragments[fragment_id];
        let Ok(flat) = b_arc.lock().await.extract_fragment(spec) else {
            return;
        };
        self.sparta.ratio = self.diversity.sparta_ratio;
        let bytes = self.sparta.extract_bytes(&flat, fragment_id, round_id);
        let _ = self
            .p2p
            .call_rpc(
                target,
                SmplRequest::SpartaGossip {
                    fragment_id,
                    round_id,
                    tokens,
                    payload: bytes,
                },
                Duration::from_secs(3),
            )
            .await;
    }

    async fn drain_sparta_inbox(&mut self) {
        let items: Vec<_> = {
            let mut st = self.shared.lock().await;
            st.sparta_inbox.drain(..).collect()
        };
        if items.is_empty() {
            return;
        }
        let Some(ref b_arc) = self.backend else {
            return;
        };
        let local_w = (self.cfg.hypergraph.local_steps * self.cfg.data.batch_size) as f32;
        for (fid, _, pw, raw) in items {
            if fid >= self.plan.fragments.len() {
                continue;
            }
            let spec = &self.plan.fragments[fid];
            let mut b = b_arc.lock().await;
            if let Ok(mut flat) = b.extract_fragment(spec) {
                if self.sparta.blend_inplace(&mut flat, &[(&raw, pw)], local_w, 0.5).is_ok() {
                    let _ = b.apply_fragment(spec, &flat);
                    self.metrics.sparta_syncs += 1;
                }
            }
        }
    }

    async fn execute_hyperedge_sync(
        &mut self,
        mailbox: Arc<SessionMailbox>,
        tokens_in_round: u64,
    ) -> Result<(f64, Option<smpl_optim::CliqueDiversityMetrics>)> {
        let fid = mailbox.fragment_id;
        let self_pid = self.p2p.peer_id.to_string();
        let remote_ids: Vec<String> = mailbox
            .member_ids
            .iter()
            .filter(|id| *id != &self_pid)
            .cloned()
            .collect();

        if remote_ids.is_empty() || self.backend.is_none() {
            let mut st = self.shared.lock().await;
            st.topology.release(&mailbox.session_id, true);
            st.mailboxes.remove(&mailbox.session_id);
            return Ok((1.0, None));
        }

        let spec = self.plan.fragments[fid].clone();
        let current_flat = self.backend.as_ref().unwrap().lock().await.extract_fragment(&spec)?;
        let anchor_flat = self
            .anchors
            .entry(fid)
            .or_insert_with(|| current_flat.clone())
            .clone();
        let local_pg: Vec<f32> = anchor_flat
            .iter()
            .zip(current_flat.iter())
            .map(|(&a, &c)| a - c)
            .collect();

        let (local_ver, eval_loss, lineage_id, peer_lookup) = {
            let st = self.shared.lock().await;
            (
                st.fragment_versions.get(&fid).copied().unwrap_or(0),
                st.last_val_loss,
                st.lineage_id.clone(),
                st.peer_id_map.clone(),
            )
        };

        let strategy = self.cfg.hypergraph.sync_strategy;
        let use_smpc = self.cfg.security.smpc_enabled && mailbox.member_ids.len() >= 2;
        let is_sparse = self.cfg.compression.method.is_sparse();

        let (update_kind, main_bytes, comp_ratio, sparta_bytes, local_smpc_share) = if use_smpc {
            let share = self.smpc.mask_tensor(&local_pg, &mailbox.session_id, &self_pid, &mailbox.member_ids);
            let raw = bytemuck::cast_slice(&share).to_vec();
            (UpdateKind::SmpcShare, raw, 0.5, Vec::new(), Some(share))
        } else if matches!(strategy, SyncStrategy::GossipOuter | SyncStrategy::BoltzmannSoup | SyncStrategy::ModernPbt)
            && !is_sparse
        {
            let payload = compress_tensor(&current_flat, &self.cfg.compression, mailbox.round_id)?;
            let cr = payload.compression_ratio_vs_fp32();
            let raw = payload.to_bytes(self.cfg.compression.wire_deflate)?;
            (UpdateKind::Weights, raw, cr, Vec::new(), None)
        } else {
            let payload = compress_with_ef(
                &local_pg,
                fid,
                &self.cfg.compression,
                self.ef_buf.as_mut(),
                mailbox.round_id,
            )?;
            let cr = payload.compression_ratio_vs_fp32();
            let raw = payload.to_bytes(self.cfg.compression.wire_deflate)?;
            let sp = if self.cfg.compression.sparta_enabled || strategy == SyncStrategy::HybridSparta {
                self.sparta.ratio = self.diversity.sparta_ratio;
                self.sparta.extract_bytes(&current_flat, fid, mailbox.round_id)
            } else {
                Vec::new()
            };
            (UpdateKind::PseudoGrad, raw, cr, sp, None)
        };

        // Push compressed update to all clique members in parallel
        let mut push_tasks = Vec::new();
        for r_pid_s in &remote_ids {
            if let Some(target) = peer_lookup
                .get(r_pid_s)
                .copied()
                .or_else(|| r_pid_s.parse::<PeerId>().ok())
            {
                let p2p = self.p2p.clone();
                let req = SmplRequest::SubmitUpdate {
                    session_id: mailbox.session_id.clone(),
                    origin_id: mailbox.origin_id.clone(),
                    member_ids: mailbox.member_ids.clone(),
                    fragment_id: fid,
                    round_id: mailbox.round_id,
                    update_kind,
                    tokens: tokens_in_round,
                    version: local_ver,
                    eval_loss: eval_loss.is_finite().then_some(eval_loss),
                    lineage_id: lineage_id.clone(),
                    payload: main_bytes.clone(),
                    sparta_payload: sparta_bytes.clone(),
                };
                push_tasks.push(tokio::spawn(async move {
                    let _ = p2p.call_rpc(target, req, Duration::from_secs(15)).await;
                }));
            }
        }
        for t in push_tasks {
            let _ = t.await;
        }

        // Wait with Quorum + Adaptive Grace Window (async_mid fault tolerance!)
        let expected_remote = remote_ids.len();
        let quorum_remote = if self.cfg.hypergraph.async_mid && !use_smpc {
            let q_tot = ((mailbox.member_ids.len() as f64 * self.cfg.hypergraph.quorum_ratio).ceil() as usize).max(2);
            q_tot.saturating_sub(1).max(1).min(expected_remote)
        } else {
            expected_remote
        };
        let deadline = Instant::now() + Duration::from_millis(self.cfg.hypergraph.round_timeout_ms);
        let grace = Duration::from_millis(self.cfg.hypergraph.grace_window_ms);
        let mut quorum_hit: Option<Instant> = None;

        loop {
            let got = mailbox.updates.lock().await.len();
            if got >= expected_remote {
                break;
            }
            let now = Instant::now();
            if got >= quorum_remote {
                let q_at = *quorum_hit.get_or_insert(now);
                let rem = (q_at + grace).saturating_duration_since(now);
                if rem.is_zero() {
                    break;
                }
                let _ = tokio::time::timeout(rem.min(deadline.saturating_duration_since(now)), mailbox.notify.notified()).await;
            } else {
                if now >= deadline {
                    self.metrics.hyperedges_timed_out += 1;
                    break;
                }
                let wait = Duration::from_millis(250).min(deadline.saturating_duration_since(now));
                let _ = tokio::time::timeout(wait, mailbox.notify.notified()).await;
            }
        }

        let received = mailbox.updates.lock().await.clone();
        let mut div_metrics_out = None;

        if !received.is_empty() && self.cfg.hypergraph.use_allreduce {
            let (new_weights, div_m, accepted_tokens, new_lr_mult) = self.aggregate_and_step(
                fid,
                local_ver,
                tokens_in_round,
                eval_loss,
                &lineage_id,
                &anchor_flat,
                &current_flat,
                &local_pg,
                &received,
                local_smpc_share,
            )?;
            div_metrics_out = div_m;

            // Update GPU model weights, PBT LR multiplier & host anchor + increment Lamport version!
            {
                let mut b = self.backend.as_ref().unwrap().lock().await;
                b.apply_fragment(&spec, &new_weights)?;
                if let Some(m) = new_lr_mult {
                    b.set_lr_multiplier(m);
                }
            }
            self.anchors.insert(fid, new_weights);
            {
                let mut st = self.shared.lock().await;
                *st.fragment_versions.entry(fid).or_insert(0) += 1;
                for (pid_s, tok) in accepted_tokens {
                    st.choker.record_verified_gradient(&pid_s, tok);
                }
            }
        }

        {
            let mut st = self.shared.lock().await;
            st.topology.release(&mailbox.session_id, !received.is_empty());
            st.mailboxes.remove(&mailbox.session_id);
        }
        if !received.is_empty() {
            self.metrics.hyperedges_completed += 1;
        }
        self.telemetry.emit(
            "hyperedge_complete",
            json!({
                "session_id": mailbox.session_id,
                "fragment_id": fid,
                "clique_size": mailbox.member_ids.len(),
                "received": received.len(),
                "compression_ratio": comp_ratio,
                "payload_kb": (main_bytes.len() + sparta_bytes.len()) as f64 / 1024.0,
                "diversity": div_metrics_out,
            }),
        );
        Ok((comp_ratio, div_metrics_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_and_step(
        &mut self,
        fid: usize,
        local_ver: u64,
        tokens_in_round: u64,
        local_eval_loss: f64,
        local_lineage: &str,
        anchor: &[f32],
        current: &[f32],
        local_pg: &[f32],
        received: &HashMap<String, IncomingUpdate>,
        local_smpc_share: Option<Vec<i64>>,
    ) -> Result<(
        Vec<f32>,
        Option<smpl_optim::CliqueDiversityMetrics>,
        Vec<(String, u64)>,
        Option<f64>,
    )> {
        let self_pid = self.p2p.peer_id.to_string();

        if let Some(my_share) = local_smpc_share {
            let mut shares = vec![my_share];
            let mut tok_credits = Vec::new();
            for (pid, upd) in received {
                if upd.update_kind == UpdateKind::SmpcShare {
                    let s: Vec<i64> = bytemuck::cast_slice(&upd.payload).to_vec();
                    shares.push(s);
                    tok_credits.push((pid.clone(), upd.tokens));
                }
            }
            let sum_pg = self.smpc.unmask_sum(&shares)?;
            let inv = 1.0 / (shares.len() as f32);
            let avg_pg: Vec<f32> = sum_pg.into_iter().map(|x| x * inv).collect();
            let next_w = self.outer_optim.step(fid, anchor, &avg_pg, None);
            return Ok((next_w, None, tok_credits, None));
        }

        let outer_m = self.outer_optim.momentum_for(fid).map(|s| s.to_vec());
        let local_tok_w = if self.cfg.outer_optim.token_weighted {
            tokens_in_round as f32
        } else {
            1.0
        };

        let mut weight_map: HashMap<String, Vec<f32>> = HashMap::new();
        let mut pg_map: HashMap<String, Vec<f32>> = HashMap::new();
        let mut tok_weights: HashMap<String, f32> = HashMap::new();
        let mut peer_losses: HashMap<String, f64> = HashMap::from([(self_pid.clone(), local_eval_loss)]);
        let mut lineages: HashMap<String, String> = HashMap::from([(self_pid.clone(), local_lineage.to_string())]);
        let mut sparta_slices: Vec<(&[u8], f32)> = Vec::new();
        let mut tok_credits = Vec::new();

        for (pid, upd) in received {
            let cp = CompressedPayload::from_bytes(&upd.payload)?;
            let decoded = decompress_tensor(&cp)?;
            let raw_w = if self.cfg.outer_optim.token_weighted {
                upd.tokens as f32
            } else {
                1.0
            };
            peer_losses.insert(pid.clone(), upd.eval_loss);
            lineages.insert(pid.clone(), upd.lineage_id.clone());

            match upd.update_kind {
                UpdateKind::Weights => {
                    let eff_pg: Vec<f32> = anchor.iter().zip(decoded.iter()).map(|(&a, &d)| a - d).collect();
                    let sr = self.staleness.compensate(
                        &eff_pg,
                        local_ver,
                        upd.version,
                        Some(local_pg),
                        outer_m.as_deref(),
                    );
                    if sr.accepted && sr.weight_multiplier > 0.0 {
                        let comp_w: Vec<f32> = anchor.iter().zip(sr.tensor.iter()).map(|(&a, &g)| a - g).collect();
                        weight_map.insert(pid.clone(), comp_w);
                        pg_map.insert(pid.clone(), sr.tensor);
                        tok_weights.insert(pid.clone(), raw_w * sr.weight_multiplier);
                        tok_credits.push((pid.clone(), upd.tokens));
                    }
                }
                UpdateKind::PseudoGrad => {
                    let sr = self.staleness.compensate(
                        &decoded,
                        local_ver,
                        upd.version,
                        Some(local_pg),
                        outer_m.as_deref(),
                    );
                    if sr.accepted && sr.weight_multiplier > 0.0 {
                        let implied_w: Vec<f32> = anchor.iter().zip(sr.tensor.iter()).map(|(&a, &g)| a - g).collect();
                        weight_map.insert(pid.clone(), implied_w);
                        pg_map.insert(pid.clone(), sr.tensor);
                        tok_weights.insert(pid.clone(), raw_w * sr.weight_multiplier);
                        tok_credits.push((pid.clone(), upd.tokens));
                    }
                }
                UpdateKind::SmpcShare => {}
            }
            if !upd.sparta_payload.is_empty() {
                sparta_slices.push((upd.sparta_payload.as_slice(), raw_w));
            }
        }

        if pg_map.is_empty() {
            return Ok((current.to_vec(), None, Vec::new(), None));
        }

        weight_map.insert(self_pid.clone(), current.to_vec());
        pg_map.insert(self_pid.clone(), local_pg.to_vec());
        tok_weights.insert(self_pid.clone(), local_tok_w);

        // 1. Measure geometric diversity & run Closed-Loop Anti-Collapse Controller!
        let (disp, mean_cos, n_eff) = compute_diversity_metrics(&weight_map, Some(&pg_map), &lineages);
        let div_metrics = self.diversity.observe_and_regulate(disp, mean_cos, n_eff);
        let alpha = div_metrics.consensus_alpha;

        // 2. Select aggregation weights according to SyncStrategy (no greedy argmax or epsilon-greedy!)
        let strategy = self.cfg.hypergraph.sync_strategy;
        let agg_weights = match strategy {
            SyncStrategy::BoltzmannSoup => {
                compute_boltzmann_weights(&peer_losses, &tok_weights, div_metrics.boltzmann_temp)
            }
            _ => tok_weights,
        };

        // 3. Modern PBT (Bottom-p% truncation -> Pareto top-q% mentor soft blend + LR perturb + cooldown)
        if strategy == SyncStrategy::ModernPbt {
            let mut centroid = vec![0.0f32; current.len()];
            let inv_n = 1.0 / (weight_map.len() as f32);
            for v in weight_map.values() {
                for (c, &x) in centroid.iter_mut().zip(v.iter()) {
                    *c += x * inv_n;
                }
            }
            let dists: HashMap<String, f32> = weight_map
                .iter()
                .map(|(k, v)| {
                    let d = v
                        .iter()
                        .zip(centroid.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum::<f32>()
                        .sqrt();
                    (k.clone(), d)
                })
                .collect();
            let decision = self
                .diversity
                .evaluate_pbt_decision(&self_pid, &peer_losses, &dists);
            if decision.should_exploit {
                if let Some(mentor_id) = decision.mentor_peer_id {
                    if let Some(mentor_w) = weight_map.get(&mentor_id) {
                        let beta = decision.blend_beta;
                        let blended: Vec<f32> = current
                            .iter()
                            .zip(mentor_w.iter())
                            .map(|(&c, &m)| (1.0 - beta) * c + beta * m)
                            .collect();
                        self.pbt_lr_mult = (self.pbt_lr_mult * decision.lr_multiplier).clamp(0.1, 5.0);
                        return Ok((blended, Some(div_metrics), tok_credits, Some(self.pbt_lr_mult)));
                    }
                }
            }
        }

        // 4. Byzantine-resilient aggregation + DiLoCo Outer Nesterov / RDA step!
        let is_dense_weights = received.values().any(|u| u.update_kind == UpdateKind::Weights);
        let mut next_w = if is_dense_weights {
            let (consensus_w, report) =
                aggregate_byzantine_safe(&weight_map, &agg_weights, &self.cfg.security, Some(&self_pid))?;
            self.metrics.byzantine_rejected += report.rejected_peer_ids.len();
            let blended_target: Vec<f32> = current
                .iter()
                .zip(consensus_w.iter())
                .map(|(&c, &cw)| (1.0 - alpha) * c + alpha * cw)
                .collect();
            let eff_pg: Vec<f32> = anchor
                .iter()
                .zip(blended_target.iter())
                .map(|(&a, &t)| a - t)
                .collect();
            let peer_pgs: Vec<Vec<f32>> = pg_map.values().cloned().collect();
            self.outer_optim.step(fid, anchor, &eff_pg, Some(&peer_pgs))
        } else {
            let (avg_pg, report) =
                aggregate_byzantine_safe(&pg_map, &agg_weights, &self.cfg.security, Some(&self_pid))?;
            self.metrics.byzantine_rejected += report.rejected_peer_ids.len();
            let peer_pgs: Vec<Vec<f32>> = pg_map.values().cloned().collect();
            let mut w = self.outer_optim.step(fid, anchor, &avg_pg, Some(&peer_pgs));
            if !sparta_slices.is_empty() {
                let n_sp = self.sparta.blend_inplace(&mut w, &sparta_slices, local_tok_w, alpha)?;
                self.metrics.sparta_syncs += n_sp;
            }
            w
        };

        // Safety clamp against non-finite corruption
        if !next_w.iter().all(|x| x.is_finite()) {
            warn!("[{}] non-finite outer update detected on frag {fid}; falling back to local weights", self.cfg.alias);
            next_w = current.to_vec();
        }
        Ok((next_w, Some(div_metrics), tok_credits, None))
    }
}
