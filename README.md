# SMPL v2 — Simultaneous Multi-Party Learning

> **Native Rust + C++20/LibTorch implementation of Hypergraph Stochastic Gradient Descent (HG-SGD)** for decentralized asynchronous training across multi-datacenter clusters and commodity GPUs, with **BitTorrent-style permissionless computation seeding** and **closed-loop anti-collapse diversity control**.

*(The original 2017–2018 Python 2 / PyTorch 0.4 research prototype is preserved intact on the `master` branch; SMPL v2 lives on branch `v2`.)*

---

## Highlights

* **Zero Python Runtime (Single Native `smpl` Binary):**
  * **Rust** workspace (`crates/smpl-*`) owns P2P networking (`libp2p` QUIC + TCP/Noise/Yamux + Kademlia DHT + GossipSub + mDNS), BitTorrent piece storage & BLAKE3 verification, $(u, r, v)$-hypergraph topology, Rayon-parallel compression codecs, closed-loop anti-collapse diversity control, Byzantine/SMPC security, terabyte-scale zero-copy `memmap2` / WebDataset streaming, and agent-ready `--json` CLI output.
  * **Thin C++20 LibTorch Bridge (`crates/smpl-torch-ffi`)** links directly against installed LibTorch (`libtorch_cuda.so`) with embedded RPATH, providing native FlashAttention/SDPA, BF16 Tensor Core matmuls, RoPE/SwiGLU/GQA/Sparse-MoE Transformer blocks, and native GPU **Muon** (Newton-Schulz orthogonalized momentum) + AdamW.
  * **Pure-Rust Seeder Builds (`--no-default-features`):** Pure seeders (storage + bandwidth nodes with no GPU) compile and run with zero LibTorch or CUDA dependency.
* **BitTorrent-Style Permissionless Swarming & Seeding:**
  * Publish any training run as a content-addressed `.smpl.toml` manifest & `smpl://<blake3-infohash>` magnet URI (`smpl create`).
  * Anyone can **seed** rolling BLAKE3-verified SafeTensors fragment pieces & dataset shards without a GPU (`smpl seed`).
  * Anyone with a GPU can **join** mid-training (`smpl join`), download latest verified fragment pieces in parallel (**rarest-first scheduling**) from seeders & trainers, enter dynamic hyperedges, and leave/crash without stalling the swarm.
  * Compute- and bandwidth-aware **Tit-for-Tat unchoking** (with optimistic unchoking for newcomers) discourages free-riding.
* **Anti-Collapse Diversity Control (No Greedy or Epsilon-Greedy Overwrites):**
  * Replaces greedy argmax / $\epsilon$-greedy parameter copying with **Soft Token-Weighted Consensus + DiLoCo Outer Nesterov** (`gossip_outer`), **Boltzmann Model Soup** (`boltzmann_soup`), and **Modern Multi-Frequency / Pareto PBT** (`modern_pbt`: bottom-$p\%$ truncation, top-$q\%$ Pareto fitness+novelty mentors, soft interpolation $\beta < 1$, inner LR perturbation, and cooldown protection).
  * Closed-loop controller monitors live parameter dispersion $D_\theta$, gradient cosine alignment $\bar{c}_g$, and effective lineages $N_{\text{eff}}$, keeping the swarm inside the Linear Mode Connectivity sweet spot $[D_{\min}, D_{\max}]$.
* **Built for 100B+ Parameters & Terabytes of Data:**
  * Balanced greedy bin-packed / strided **Parameter Fragmentation** ($P = 64$ fragments) + streaming overlap + host-RAM outer optimizer state (0 extra GPU VRAM).
  * Codecs: **4-bit E3M0** (Streaming DiLoCo), **DeMo / DeMoInt8** (orthonormal Block-DCT + Top-$k$), **INT4/INT8**, **Top-K + EF21**, and index-free **SPARTA** parameter gossip.
  * **Terabyte-scale data:** Zero-copy `memmap2` `.bin` shards, streaming WebDataset `.tar`, deterministic BLAKE3 per-peer shard ordering, sequence packing, exact token accounting, and $O(1)$ resumable `StreamCursor`.
  * **Security:** Ed25519 libp2p identities, BLAKE3 piece verification, **Cosine-Krum / Median / Trimmed-Mean** Byzantine filters, and exact fixed-point int64 modular **SMPC**.

---

## Quick Start

### Build
```bash
# Full GPU + LibTorch native binary (auto-discovers installed LibTorch and embeds RPATH)
cargo build --release --bin smpl

# Pure-Rust Seeder binary (zero LibTorch / zero CUDA dependency!)
cargo build --release --bin smpl --no-default-features

# Run all workspace unit & live libp2p QUIC BitTorrent integration tests
cargo test --workspace
```

### 1. Create & Seed a Computation Swarm (BitTorrent-Style)
```bash
# Create a swarm manifest + smpl://<blake3-infohash> magnet URI
./target/release/smpl create --name my-llm-swarm --preset small --uniform 4 --fragments 8 --codec e3m0 --out swarm.smpl.toml

# Start a Pure Seeder (NO GPU needed — seeds rolling checkpoints & dataset shards)
./target/release/smpl seed swarm.smpl.toml --alias seeder-0

# Join from any machine with a GPU (automatically bootstraps latest verified pieces in parallel!)
./target/release/smpl join swarm.smpl.toml --alias rtx4090 --device cuda:0 --bootstrap /ip4/<SEEDER_IP>/udp/<PORT>/quic-v1/p2p/<SEEDER_ID>
```

### 2. Local Heterogeneous Multi-GPU Swarm (Pure Seeder + RTX 4090 + RTX 3090 + Latecomer Join)
```bash
./target/release/smpl launch-local \
  --preset tiny \
  --devices cuda:0,cuda:1 \
  --with-seeder \
  --late-join \
  --uniform 2 \
  --hyperepochs 8 \
  --local-steps 16 \
  --fragments 4 \
  --codec e3m0 \
  --strategy gossip_outer
```

### 3. Frontier 100B–405B Scale Estimator & Hypergraph / Collapse Simulator
```bash
# Zero-memory parameter, VRAM, WAN bandwidth & 16MB torrent piece estimator (micro -> 405B & MoE-128B)
./target/release/smpl estimate --all

# Compare HG-SGD (u=4, 8, 16) vs Pairwise Gossip (u=2) vs Global DiLoCo (u=64)
# AND benchmark Parameter-Space Collapse (Greedy vs Modern PBT vs Boltzmann Soup vs Diversity-Regulated)
./target/release/smpl sim --peers 64 --compare-uniforms 2,4,8,16,64 --dcs 4 --params-b 120 --fragments 64 --compression-ratio 20

# Inspect structured JSONL telemetry (replaces legacy Redis `session.py`)
./target/release/smpl inspect --log-dir logs/local_swarm
```

---

## Verified Benchmarks (`parkourtheory-public`: RTX 4090 + RTX 3090, LibTorch 2.13+cu130, Rust 1.101)

### 1. Real Heterogeneous Dual-GPU BitTorrent HG-SGD Runs (Zero Python Runtime)
| Run | Model / Codec / Strategy | Peer (Role / Device) | Throughput | Hyperedges (Timeouts) | Compression | BitTorrent Pieces | Loss (`start -> end`, Val) |
|---|---|---|---:|---:|---:|---:|---|
| **Run A** (E3M0 + Muon + SPARTA + Latecomer Join) | `tiny` (6L RoPE/GQA/SwiGLU) · `e3m0` · `gossip_outer` | `trainer-0` (RTX 4090) | 59.3k tok/s | 8 (0) | **7.53×** | 42 seeded | `8.336 -> 8.136` (val `8.126`) |
| | | `trainer-1` (RTX 3090) | 62.8k tok/s | 6 (0) | **7.53×** | 35 seeded | `8.333 -> 8.133` (val `8.112`) |
| | | `latecomer-join` (joined mid-run) | 45.5k tok/s | 4 (0) | **7.53×** | **7 fetched**, 14 seeded | `8.317 -> 8.196` (val `8.209`) |
| | | `seeder-0` (**Pure Seeder, 0 GPU**) | — | — | — | **84 mirrored** (82 MB) | — |
| **Run B** (DeMo-INT8 + Boltzmann Soup + SPARTA) | `small` (~29M) · `demo_int8` · `boltzmann_soup` | `trainer-0` (RTX 4090) | 46.9k tok/s | 8 (0) | **25.6×** | 108 seeded | `8.366 -> 8.165` (val `8.138`) |
| | | `trainer-1` (RTX 3090) | 33.2k tok/s | 8 (0) | **25.6×** | 108 seeded | `8.351 -> 8.151` (val `8.145`) |
| | | `seeder-0` (**Pure Seeder, 0 GPU**) | — | — | — | **216 mirrored** (223 MB) | — |

### 2. Frontier Scale Estimates (`smpl estimate --all`)
| Preset | Total Params | Active Params | BF16 Weights | AdamW State | 80GB GPUs / Island | 4-bit WAN / Full Sync | DeMo 2% WAN | Per-Fragment (64 frags, 4-bit) | 16 MB Torrent Pieces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `70b` | 70.55B | 70.55B | 141.1 GB | 1,129 GB | 19 | 37.48 GB | 4.23 GB | **0.586 GB** | 8,411 |
| `120b` | 119.82B | 119.82B | 239.6 GB | 1,917 GB | 32 | 63.65 GB | 7.19 GB | **0.995 GB** | 14,284 |
| `405b` | 405.85B | 405.85B | 811.7 GB | 6,494 GB | 109 | 215.61 GB | 24.35 GB | **3.369 GB** | 48,382 |
| `moe-128b` | 118.09B | 12.40B | 236.2 GB | 1,890 GB | 32 | 62.74 GB | 7.09 GB | **0.980 GB** | 14,078 |

### 3. Hypergraph Scaling & Parameter-Space Collapse (`smpl sim`)
* **64 peers across 4 DCs, 120B params, 64 fragments, 5% dropout:** Hyperedge size $u = 8$ mixes **1.7× faster** than pairwise gossip ($u = 2$: 17 rounds $\to$ 10 rounds), raises goodput from **89.9% $\to$ 99.2%**, and uses **3× less WAN egress** than global DiLoCo ($u = 64$: 5.27 GB/peer $\to$ 1.79 GB/peer).
* **Parameter-space collapse (deceptive double-well, $N=64, u=4$):** Naive `greedy_argmax` collapses effective lineages to **$N_{\text{eff}} = 1.26$** (98% collapse), while `modern_pbt` and `boltzmann_soup` maintain **$N_{\text{eff}} = 64.00$** while converging to the global basin (`loss = 0.0500`).

---

## Documentation
* [ARCHITECTURE.md](ARCHITECTURE.md) — Deep dive into Rust+LibTorch FFI, BitTorrent swarming (`libp2p` vs `iroh`), Anti-Collapse Diversity Control, and 100B+ / TB-scale engineering.
* [READING_LIST.md](READING_LIST.md) — Curated papers with arXiv links for every algorithm implemented in SMPL v2 (DiLoCo, Streaming DiLoCo, Decoupled DiLoCo, DeMo, SPARTA, Muon, MF-PBT, Model Soups, Linear Mode Connectivity, EF21, Krum/Median, Practical Secure Aggregation, Kademlia, BitTorrent, GossipSub).
