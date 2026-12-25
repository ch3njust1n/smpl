//! Async libp2p Swarm actor supporting QUIC + TCP/Noise/Yamux, Kademlia DHT, GossipSub, mDNS,
//! Identify, and binary multiplexed RPCs.

use crate::codec::{SmplProtocol, SmplRpcCodec};
use crate::messages::{GossipMessage, SmplRequest, SmplResponse};
use anyhow::{anyhow, Result};
use futures::StreamExt;
use libp2p::gossipsub::{self, IdentTopic};
use libp2p::identify;
use libp2p::kad::{self, store::MemoryStore, QueryId, RecordKey};
use libp2p::mdns;
use libp2p::request_response::{self, OutboundRequestId, ProtocolSupport, ResponseChannel};
use libp2p::swarm::{NetworkBehaviour, SwarmEvent};
use libp2p::{noise, yamux, Multiaddr, PeerId, Swarm, SwarmBuilder};
use smpl_core::NetworkConfig;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, info, warn};

#[derive(NetworkBehaviour)]
struct SmplBehaviour {
    gossipsub: gossipsub::Behaviour,
    kademlia: kad::Behaviour<MemoryStore>,
    mdns: mdns::tokio::Behaviour,
    identify: identify::Behaviour,
    rpc: request_response::Behaviour<SmplRpcCodec>,
}

pub struct IncomingRpc {
    pub peer_id: PeerId,
    pub request: SmplRequest,
    pub responder: oneshot::Sender<SmplResponse>,
}

#[derive(Debug, Clone)]
pub enum P2pEvent {
    Listening(String),
    PeerDiscovered(PeerId),
    PeerDisconnected(PeerId),
    Gossip { from: PeerId, message: GossipMessage },
}

enum P2pCommand {
    Dial(Multiaddr, oneshot::Sender<Result<()>>),
    PublishGossip(GossipMessage),
    AnnounceProvider(String),
    FindProviders(String, oneshot::Sender<Vec<PeerId>>),
    CallRpc {
        peer_id: PeerId,
        request: SmplRequest,
        reply: oneshot::Sender<Result<(SmplResponse, f64)>>,
    },
    SendRpcReply {
        channel_id: u64,
        response: SmplResponse,
    },
    GetListenAddrs(oneshot::Sender<Vec<String>>),
    Shutdown,
}

#[derive(Clone)]
pub struct P2pHandle {
    pub peer_id: PeerId,
    cmd_tx: mpsc::Sender<P2pCommand>,
    pub bytes_uploaded: Arc<AtomicU64>,
    pub bytes_downloaded: Arc<AtomicU64>,
}

impl P2pHandle {
    pub async fn dial(&self, addr: &str) -> Result<()> {
        let ma: Multiaddr = addr.parse()?;
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(P2pCommand::Dial(ma, tx))
            .await
            .map_err(|_| anyhow!("p2p swarm stopped"))?;
        rx.await.map_err(|_| anyhow!("dial canceled"))?
    }

    pub async fn publish_gossip(&self, msg: GossipMessage) -> Result<()> {
        self.cmd_tx
            .send(P2pCommand::PublishGossip(msg))
            .await
            .map_err(|_| anyhow!("p2p swarm stopped"))
    }

    pub async fn announce_provider(&self, key: impl Into<String>) -> Result<()> {
        self.cmd_tx
            .send(P2pCommand::AnnounceProvider(key.into()))
            .await
            .map_err(|_| anyhow!("p2p swarm stopped"))
    }

    pub async fn find_providers(&self, key: impl Into<String>, timeout: Duration) -> Vec<PeerId> {
        let (tx, rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(P2pCommand::FindProviders(key.into(), tx))
            .await
            .is_err()
        {
            return Vec::new();
        }
        tokio::time::timeout(timeout, rx).await.ok().and_then(|r| r.ok()).unwrap_or_default()
    }

    pub async fn call_rpc(
        &self,
        peer_id: PeerId,
        request: SmplRequest,
        timeout: Duration,
    ) -> Result<(SmplResponse, f64)> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(P2pCommand::CallRpc {
                peer_id,
                request,
                reply: tx,
            })
            .await
            .map_err(|_| anyhow!("p2p swarm stopped"))?;
        tokio::time::timeout(timeout, rx)
            .await
            .map_err(|_| anyhow!("RPC timeout to {peer_id}"))?
            .map_err(|_| anyhow!("RPC reply channel closed"))?
    }

    pub async fn listen_addrs(&self) -> Vec<String> {
        let (tx, rx) = oneshot::channel();
        if self.cmd_tx.send(P2pCommand::GetListenAddrs(tx)).await.is_err() {
            return Vec::new();
        }
        rx.await.unwrap_or_default()
    }

    pub async fn shutdown(&self) {
        let _ = self.cmd_tx.send(P2pCommand::Shutdown).await;
    }
}

pub struct P2pNode {
    pub handle: P2pHandle,
    pub events_rx: mpsc::Receiver<P2pEvent>,
    pub rpc_rx: mpsc::Receiver<IncomingRpc>,
}

impl P2pNode {
    pub async fn spawn(swarm_id: &str, cfg: &NetworkConfig) -> Result<Self> {
        let swarm = SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(tcp::Config::default(), noise::Config::new, yamux::Config::default)?
            .with_quic()
            .with_behaviour(|key| {
                let peer_id = key.public().to_peer_id();
                let gossip_cfg = gossipsub::ConfigBuilder::default()
                    .heartbeat_interval(Duration::from_millis(500))
                    .validation_mode(gossipsub::ValidationMode::Permissive)
                    .max_transmit_size(4 * 1024 * 1024)
                    .build()
                    .expect("valid gossipsub config");
                let gossipsub = gossipsub::Behaviour::new(
                    gossipsub::MessageAuthenticity::Signed(key.clone()),
                    gossip_cfg,
                )
                .expect("gossipsub init");

                let mut kad_cfg = kad::Config::new(libp2p::StreamProtocol::new("/smpl/kad/2.0.0"));
                kad_cfg.set_query_timeout(Duration::from_secs(10));
                let store = MemoryStore::new(peer_id);
                let mut kademlia = kad::Behaviour::with_config(peer_id, store, kad_cfg);
                kademlia.set_mode(Some(kad::Mode::Server));

                let mdns = mdns::tokio::Behaviour::new(mdns::Config::default(), peer_id)
                    .expect("mdns init");

                let identify = identify::Behaviour::new(identify::Config::new(
                    "/smpl/id/2.0.0".to_string(),
                    key.public(),
                ));

                let rpc = request_response::Behaviour::with_codec(
                    SmplRpcCodec,
                    [(SmplProtocol, ProtocolSupport::Full)],
                    request_response::Config::default().with_request_timeout(Duration::from_secs(60)),
                );

                Ok(SmplBehaviour {
                    gossipsub,
                    kademlia,
                    mdns,
                    identify,
                    rpc,
                })
            })?
            .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
            .build();

        let local_peer_id = *swarm.local_peer_id();
        let topic = IdentTopic::new(format!("smpl/v2/{swarm_id}"));
        let (cmd_tx, cmd_rx) = mpsc::channel(256);
        let (events_tx, events_rx) = mpsc::channel(512);
        let (rpc_tx, rpc_rx) = mpsc::channel(256);
        let bytes_up = Arc::new(AtomicU64::new(0));
        let bytes_dn = Arc::new(AtomicU64::new(0));

        let handle = P2pHandle {
            peer_id: local_peer_id,
            cmd_tx: cmd_tx.clone(),
            bytes_uploaded: bytes_up.clone(),
            bytes_downloaded: bytes_dn.clone(),
        };

        let cfg_clone = cfg.clone();
        tokio::spawn(run_swarm_loop(
            swarm,
            topic,
            cfg_clone,
            cmd_tx,
            cmd_rx,
            events_tx,
            rpc_tx,
            bytes_up,
            bytes_dn,
        ));

        // Brief yield so listeners bind cleanly before returning
        tokio::time::sleep(Duration::from_millis(40)).await;
        Ok(Self {
            handle,
            events_rx,
            rpc_rx,
        })
    }
}

use libp2p::tcp;

#[allow(clippy::too_many_arguments)]
async fn run_swarm_loop(
    mut swarm: Swarm<SmplBehaviour>,
    topic: IdentTopic,
    cfg: NetworkConfig,
    cmd_tx_self: mpsc::Sender<P2pCommand>,
    mut cmd_rx: mpsc::Receiver<P2pCommand>,
    events_tx: mpsc::Sender<P2pEvent>,
    rpc_tx: mpsc::Sender<IncomingRpc>,
    bytes_up: Arc<AtomicU64>,
    bytes_dn: Arc<AtomicU64>,
) {
    let _ = swarm.behaviour_mut().gossipsub.subscribe(&topic);

    for addr_str in &cfg.listen_addrs {
        match addr_str.parse::<Multiaddr>() {
            Ok(ma) => {
                if let Err(e) = swarm.listen_on(ma) {
                    warn!("listen_on({addr_str}) failed: {e}");
                }
            }
            Err(e) => warn!("invalid listen multiaddr {addr_str}: {e}"),
        }
    }

    for bs in &cfg.bootstrap_addrs {
        if let Ok(ma) = bs.parse::<Multiaddr>() {
            if let Err(e) = swarm.dial(ma) {
                debug!("initial dial({bs}) deferred: {e}");
            }
        }
    }

    let mut listen_addrs: Vec<String> = Vec::new();
    let mut pending_outbound: HashMap<OutboundRequestId, (Instant, oneshot::Sender<Result<(SmplResponse, f64)>>)> =
        HashMap::new();
    let mut pending_inbound: HashMap<u64, ResponseChannel<SmplResponse>> = HashMap::new();
    let mut next_chan_id: u64 = 1;
    let mut provider_queries: HashMap<QueryId, (HashSet<PeerId>, oneshot::Sender<Vec<PeerId>>)> = HashMap::new();

    loop {
        tokio::select! {
            cmd = cmd_rx.recv() => {
                let Some(cmd) = cmd else { break };
                match cmd {
                    P2pCommand::Dial(ma, tx) => {
                        let res = swarm.dial(ma).map_err(|e| anyhow!("{e}"));
                        let _ = tx.send(res);
                    }
                    P2pCommand::PublishGossip(msg) => {
                        if let Ok(bytes) = serde_json::to_vec(&msg) {
                            bytes_up.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            let _ = swarm.behaviour_mut().gossipsub.publish(topic.clone(), bytes);
                        }
                    }
                    P2pCommand::AnnounceProvider(key) => {
                        if cfg.enable_kademlia {
                            let rec_key = RecordKey::new(&key.as_bytes());
                            let _ = swarm.behaviour_mut().kademlia.start_providing(rec_key);
                        }
                    }
                    P2pCommand::FindProviders(key, tx) => {
                        if cfg.enable_kademlia {
                            let rec_key = RecordKey::new(&key.as_bytes());
                            let qid = swarm.behaviour_mut().kademlia.get_providers(rec_key);
                            provider_queries.insert(qid, (HashSet::new(), tx));
                        } else {
                            let _ = tx.send(Vec::new());
                        }
                    }
                    P2pCommand::CallRpc { peer_id, request, reply } => {
                        let est = estimate_req_bytes(&request);
                        bytes_up.fetch_add(est, Ordering::Relaxed);
                        let id = swarm.behaviour_mut().rpc.send_request(&peer_id, request);
                        pending_outbound.insert(id, (Instant::now(), reply));
                    }
                    P2pCommand::SendRpcReply { channel_id, response } => {
                        if let Some(ch) = pending_inbound.remove(&channel_id) {
                            bytes_up.fetch_add(estimate_resp_bytes(&response), Ordering::Relaxed);
                            let _ = swarm.behaviour_mut().rpc.send_response(ch, response);
                        }
                    }
                    P2pCommand::GetListenAddrs(tx) => {
                        let _ = tx.send(listen_addrs.clone());
                    }
                    P2pCommand::Shutdown => break,
                }
            }
            event = swarm.select_next_some() => {
                match event {
                    SwarmEvent::NewListenAddr { address, .. } => {
                        let full = format!("{address}/p2p/{}", swarm.local_peer_id());
                        info!("smpl-p2p listening on {full}");
                        listen_addrs.push(full.clone());
                        let _ = events_tx.try_send(P2pEvent::Listening(full));
                    }
                    SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                        let _ = events_tx.try_send(P2pEvent::PeerDiscovered(peer_id));
                    }
                    SwarmEvent::ConnectionClosed { peer_id, num_established, .. } => {
                        if num_established == 0 {
                            let _ = events_tx.try_send(P2pEvent::PeerDisconnected(peer_id));
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Mdns(mdns::Event::Discovered(list))) => {
                        if cfg.enable_mdns {
                            for (pid, addr) in list {
                                swarm.behaviour_mut().gossipsub.add_explicit_peer(&pid);
                                swarm.behaviour_mut().kademlia.add_address(&pid, addr.clone());
                                let _ = swarm.dial(addr);
                                let _ = events_tx.try_send(P2pEvent::PeerDiscovered(pid));
                            }
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Identify(identify::Event::Received { peer_id, info, .. })) => {
                        for addr in info.listen_addrs {
                            swarm.behaviour_mut().kademlia.add_address(&peer_id, addr);
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Gossipsub(gossipsub::Event::Message {
                        propagation_source,
                        message,
                        ..
                    })) => {
                        bytes_dn.fetch_add(message.data.len() as u64, Ordering::Relaxed);
                        if let Ok(parsed) = serde_json::from_slice::<GossipMessage>(&message.data) {
                            let _ = events_tx.try_send(P2pEvent::Gossip {
                                from: message.source.unwrap_or(propagation_source),
                                message: parsed,
                            });
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Kademlia(kad::Event::OutboundQueryProgressed {
                        id,
                        result: kad::QueryResult::GetProviders(Ok(kad::GetProvidersOk::FoundProviders { providers, .. })),
                        step,
                        ..
                    })) => {
                        if let Some((set, _)) = provider_queries.get_mut(&id) {
                            set.extend(providers);
                        }
                        if step.last {
                            if let Some((set, tx)) = provider_queries.remove(&id) {
                                let _ = tx.send(set.into_iter().collect());
                            }
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Kademlia(kad::Event::OutboundQueryProgressed {
                        id,
                        step,
                        ..
                    })) if step.last => {
                        if let Some((set, tx)) = provider_queries.remove(&id) {
                            let _ = tx.send(set.into_iter().collect());
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Rpc(request_response::Event::Message {
                        peer,
                        message,
                    })) => {
                        match message {
                            request_response::Message::Request { request, channel, .. } => {
                                bytes_dn.fetch_add(estimate_req_bytes(&request), Ordering::Relaxed);
                                let cid = next_chan_id;
                                next_chan_id += 1;
                                pending_inbound.insert(cid, channel);
                                let (resp_tx, resp_rx) = oneshot::channel();
                                let cmd_clone = cmd_tx_self.clone();
                                tokio::spawn(async move {
                                    let response = resp_rx.await.unwrap_or_else(|_| SmplResponse::Error("dropped".into()));
                                    let _ = cmd_clone.send(P2pCommand::SendRpcReply { channel_id: cid, response }).await;
                                });
                                let _ = rpc_tx.try_send(IncomingRpc {
                                    peer_id: peer,
                                    request,
                                    responder: resp_tx,
                                });
                            }
                            request_response::Message::Response { request_id, response } => {
                                bytes_dn.fetch_add(estimate_resp_bytes(&response), Ordering::Relaxed);
                                if let Some((t0, reply)) = pending_outbound.remove(&request_id) {
                                    let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    let _ = reply.send(Ok((response, rtt_ms)));
                                }
                            }
                        }
                    }
                    SwarmEvent::Behaviour(SmplBehaviourEvent::Rpc(request_response::Event::OutboundFailure {
                        request_id,
                        error,
                        ..
                    })) => {
                        if let Some((_, reply)) = pending_outbound.remove(&request_id) {
                            let _ = reply.send(Err(anyhow!("outbound RPC error: {error}")));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn estimate_req_bytes(req: &SmplRequest) -> u64 {
    match req {
        SmplRequest::SubmitUpdate {
            payload,
            sparta_payload,
            ..
        } => (payload.len() + sparta_payload.len() + 128) as u64,
        SmplRequest::SpartaGossip { payload, .. } => (payload.len() + 64) as u64,
        _ => 128,
    }
}

fn estimate_resp_bytes(resp: &SmplResponse) -> u64 {
    match resp {
        SmplResponse::Piece { data: Some(d), .. } => (d.len() + 96) as u64,
        SmplResponse::FragmentSnapshot { payload: Some(p), .. } => (p.len() + 64) as u64,
        _ => 128,
    }
}
