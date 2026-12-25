# SMPL v2 Architecture & Design Guide

> **Simultaneous Multi-Party Learning (SMPL v2)** — Native Rust + C++20/LibTorch implementation of **Hypergraph Stochastic Gradient Descent (HG-SGD)** for decentralized asynchronous training across multi-datacenter compute islands and commodity GPUs, with BitTorrent-style permissionless computation seeding.

---

## 1. Why Native Rust + C++20/LibTorch (Zero Python Runtime)?

Original SMPL (2017–2018) ran in Python 2.7 with PyTorch 0.4, local Redis, and JSON-serialized weight lists. At 100B+ parameters and terabyte datasets, Python runtime overhead (GIL contention, GC pauses, pickle/JSON serialization, and fragile virtualenvs) becomes the bottleneck for both networking and agent-driven orchestration.

SMPL v2 follows the architecture pioneered in modern decentralized LLM stacks (such as Nous Research's Psyche):
* **Rust Workspace (`smpl-*`):** Owns 100% of the P2P swarm (`libp2p` QUIC + Kademlia DHT + GossipSub + mDNS), BitTorrent piece store & BLAKE3 Merkle verification, $(u, r, v)$-hypergraph topology, Rayon-parallel compression codecs, closed-loop anti-collapse diversity controller, Byzantine/SMPC security, terabyte-scale zero-copy `memmap2` / WebDataset data streaming, SafeTensors checkpointing, and the single native `smpl` CLI (`--json` agent-ready output).
* **Thin C++20 LibTorch FFI Bridge (`crates/smpl-torch-ffi`):** Compiled directly against the host's LibTorch C++ libraries (`libtorch_cuda.so` + `libc10_cuda.so`) with embedded RPATH—zero Python interpreter at runtime, zero `tch-rs` version lock-in—giving direct access to battle-tested GPU ML kernels:
  * FlashAttention / Memory-Efficient SDPA (`at::scaled_dot_product_attention`)
  * BF16 Tensor Core mixed-precision matmuls (cuBLASLt)
  * Full C++ autograd over modern Decoder-Only Transformer & Sparse MoE layers (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm)
  * Native GPU **Muon** (5-step quintic Newton-Schulz orthogonalized momentum for 2D weight matrices + Aux AdamW for 1D/embeddings)
* **Pure-Rust Seeder / Fallback Builds (`--no-default-features`):** Pure seeders (storage + bandwidth nodes with **no GPU**) and CI runners build and execute cleanly with zero LibTorch/CUDA dependency.

---

## 2. Why HG-SGD Sits Between Pairwise Gossip and Global DiLoCo

| Algorithm | Clique Size $u$ | Mixing Rate | Tail Straggler Latency | Coordinator Bottleneck |
|---|---|---|---|---|
| **Pairwise Gossip (D-SGD / SPICE)** | $u = 2$ | Slow (small $\lambda_2$ gap) | $O(1)$ | None |
| **Global DiLoCo / Streaming DiLoCo** | $u = N$ | Fast (1-step global avg) | $O(N)$ WAN stragglers | Global barrier / central syncer |
| **HG-SGD (SMPL v2)** | $2 < u \ll N$ (e.g. $u=4,8,16$) | Exponentially faster than $u=2$ | Bounded to $O(u)$ (+ quorum!) | None (fully decentralized) |

In SMPL v2, every peer participates in dynamic **$(u, r, v)$-simple hypergraphs**:
* **`uniform` ($u$):** Hyperedge clique size.
* **`regular` ($r$):** Maximum simultaneous active hyperedges per peer.
* **`variety` ($v$):** Every newly proposed hyperedge $e$ must differ from every active hyperedge $e'$ by at least $v$ members ($u - |e \cap e'| \ge v$), preventing redundant overlapping cliques.
* **$O(u)$ Sampling:** Replaces SMPL v1's $O(N^u)$ `itertools.combinations` with $O(u)$ randomized rejection sampling under `random`, `latency_tiered` (mixing fast intra-DC peers with cross-DC bridge peers), or `small_world` policies.
* **Deadlock-Free Slot Reservation & Quorum-Async (`async_mid`):** Before proposing a hyperedge, peers reserve a local capacity slot (`reserve_slot`) to prevent symmetric proposal deadlocks. Inside a hyperedge, `async_mid = true` commits once a quorum (`quorum_ratio`, e.g. 75%) reports plus a brief `grace_window_ms`, so spot preemptions or home-GPU dropouts never stall training.

---

## 3. BitTorrent-Style Permissionless Computation Seeding

Anyone can start, seed, join, or leave a training run asynchronously using content-addressed manifests (`smpl://<64-hex-blake3-infohash>`):

1. **Manifest & Infohash (`crates/smpl-core/src/magnet.rs`):** A `.smpl.toml` manifest defines model schema, fragment layout, dataset shards, compression, optimizers, and anti-collapse settings. Its canonical BLAKE3 hash is the swarm's `infohash`.
2. **Peer Roles (`crates/smpl-engine`):**
   * **Trainer (`smpl join`):** Discovers peers trackerlessly via Kademlia DHT + mDNS over QUIC; pulls the latest BLAKE3-verified SafeTensors fragment pieces in parallel (**rarest-first scheduling**) from seeders and active trainers; trains locally for $H$ steps; synchronizes via dynamic hyperedges; and continuously seeds its updated verified fragment pieces back into the swarm.
   * **Pure Seeder (`smpl seed` — NO GPU required!):** Subscribes to GossipSub `HeadAnnounce` messages, downloads & BLAKE3-verifies rolling checkpoint pieces and TB dataset shards, advertises them in the Kademlia DHT, and serves joining newcomers—offloading upload bandwidth from GPU trainers and eliminating centralized S3 egress.
   * **Verifier / Witness (`smpl join --role verifier`):** Fetches published checkpoint heads, computes held-out validation perplexity, and broadcasts signed `EvalAttestation` messages over GossipSub.
3. **Compute-Aware Tit-for-Tat (`crates/smpl-torrent/src/tit_for_tat.rs`):** Tracks both seeded bytes *and* verified training tokens contributed per neighbor, rewarding cooperative peers with unchoke slots and higher clique priority while maintaining 1 optimistic unchoke slot so newcomers can bootstrap.

### Reading Note: `libp2p` vs. `iroh`
SMPL v2 uses **`libp2p` (QUIC + TCP/Noise/Yamux + Kademlia DHT + GossipSub + mDNS + Identify + Request-Response)** paired with our custom ML-aware BLAKE3 piece store (`smpl-torrent`):
* **`libp2p` strengths:** Mature trackerless Kademlia DHT, native GossipSub pub-sub mesh, automatic LAN mDNS discovery, TCP fallback when corporate firewalls block UDP/QUIC, and AutoNAT/Relay/DCUtR hole punching in a single unified Rust swarm.
* **`iroh` strengths:** Built-in `iroh-blobs` verified BLAKE3 streaming and managed relay infrastructure out of the box (used by Nous Psyche). Because SMPL v2 isolates networking behind `smpl-p2p::P2pHandle`, an alternative `iroh` transport backend can be plugged in later without touching topology, torrent scheduling, compression, or optimization crates.

---

## 4. Solving Parameter-Space Collapse (Discarding Greedy & Epsilon-Greedy Selection)

Original SMPL selected the highest-accuracy peer in a hyperedge (`argmax` or $\epsilon$-greedy) and overwrote all other clique members. Across a connected hypergraph of diameter $O(\log_u N)$, this causes **parameter-space collapse**: one early-lucky lineage floods the entire swarm, discarding the compute of the other $u-1$ peers and trapping training in a sharp local minimum.

Conversely, completely unconstrained local exploration causes **basin drift**—peers wander into permutation-mismatched basins where averaging weights hits a high-loss barrier (loss of **Linear Mode Connectivity, LMC**).

SMPL v2 completely removes greedy argmax and $\epsilon$-greedy selection, replacing them with four modern, mathematically principled mechanisms in `crates/smpl-optim/src/diversity.rs`:

1. **Soft Token-Weighted Consensus + DiLoCo Outer Nesterov (`gossip_outer`, Default):**
   $$\bar{\theta}_e = \sum_{j \in e} w_j \theta_j, \qquad g_{\text{eff},i} = \theta_i^{(0)} - \big((1-\alpha)\theta_i^{(H)} + \alpha \bar{\theta}_e\big)$$
   Every peer's tokens contribute proportionally; no monotonic `update_best` discard gate ever freezes exploration.
2. **Boltzmann (Softmax-Loss) Model Soup (`boltzmann_soup`):**
   $$w_j \propto T_j \cdot \exp\!\left(-\frac{\mathcal{L}_j - \min_{k \in e}\mathcal{L}_k}{\tau}\right)$$
   Better models exert stronger gravitational pull without erasing runner-up trajectories.
3. **Modern Multi-Frequency / Pareto PBT (`modern_pbt`):**
   * **Truncation:** Only peers in the bottom $p\%$ (default 25%) of a hyperedge trigger exploit; top peers never overwrite each other.
   * **Pareto Fitness + Novelty Mentors:** Exploit selects randomly from the top $q\%$ (25%) scored by both low loss *and* parameter-space distance from centroid.
   * **Soft Interpolation + Hyperparameter Perturbation + Cooldown:** Interpolates weights ($\beta = 0.65$) instead of 100% cloning, perturbs inner LR ($\times (1 \pm 0.2)$), and enters a multi-round **MF-PBT protection cooldown** so slower-burn lineages have time to pay off.
4. **Closed-Loop LMC Diversity Controller:** Tracks live relative parameter dispersion $D_\theta(e)$, pseudo-gradient cosine alignment $\bar{c}_g(e)$, and effective population size $N_{\text{eff}} = \exp(H(\text{lineages}))$:
   * If $D_\theta < D_{\min}$ (*collapse risk*): automatically lowers consensus pull $\alpha$, raises Boltzmann temperature $\tau$, and lowers SPARTA ratio.
   * If $D_\theta > D_{\max}$ or $\bar{c}_g < 0.05$ (*basin drift / LMC risk*): tightens consensus pull $\alpha$ and raises the **SPARTA** sparse parameter tether ratio $\rho$.

---

## 5. Scaling to 100B+ Parameters & Terabytes of Data

| Challenge | SMPL v2 Mechanism | Impact at 120B Parameters / 10 TB Corpus |
|---|---|---|
| **240 GB BF16 sync spikes** | Greedy bin-packed / strided **Parameter Fragmentation** ($P = 64$) + Streaming Overlap (`crates/smpl-core/src/fragment.rs`) | Only 1/64th of the model (~1.87B params) crosses WAN per round. |
| **Outer optimizer VRAM blowup** | Host-RAM offloaded anchors & Outer Nesterov/AdamW/RDA buffers | **0 extra GPU VRAM** for outer states. |
| **WAN bandwidth bottleneck** | **4-bit E3M0** (log-magnitude, ~7.5× vs FP32), **DeMo / DeMoInt8** (orthonormal Block-DCT + Top-$k$, 20–50×), **Top-K + EF21**, and **index-free SPARTA** | A 120B fragment drops from 3.75 GB (BF16) to **~0.99 GB (4-bit E3M0)** or **~0.11 GB (DeMo 2%)**! |
| **Heterogeneous GPUs & WAN lag** | Token-weighted merging + Polynomial/Exponential/Momentum Look-Ahead staleness compensation + HeLoCo trust-region clipping | RTX 4090 & RTX 3090 (or cross-continent H100 islands) train together with zero global barrier. |
| **Untrusted commodity nodes** | Ed25519 libp2p identities, BLAKE3 piece verification, **Cosine-Krum / Median / Trimmed-Mean** Byzantine filters, and exact fixed-point int64 modular **SMPC** | Rejects corrupted pieces, NaNs, exploding norms, and sign-flipped gradients. |
| **Terabyte datasets** | Zero-copy `memmap2` `.bin` shards + streaming WebDataset `.tar` + BitTorrent data shards, deterministic BLAKE3 per-peer shard ordering, sequence packing, and $O(1)$ resumable `StreamCursor` | Zero full-dataset download, zero central DataServer, exact resume after crashes. |
