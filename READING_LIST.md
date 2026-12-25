# SMPL v2 Curated Reading List

Every algorithmic and systems component added to SMPL v2 maps directly to recent decentralized training, optimization, anti-collapse, and P2P systems literature.

---

## 1. Low-Communication & Asynchronous Decentralized LLM Training
* **DiLoCo (Inner/Outer Loop + Outer Nesterov SGD):**
  Douillard et al., *DiLoCo: Distributed Low-Communication Training of Language Models* (2023) — [arXiv:2311.08105](https://arxiv.org/abs/2311.08105)
* **Streaming DiLoCo (Parameter Fragmentation, Overlapped Sync & 4-bit E3M0 Quantization):**
  Douillard et al., *Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch* (2025) — [arXiv:2501.18512](https://arxiv.org/abs/2501.18512)
* **DiLoCo Scaling Laws:**
  Charles, Douillard et al., *Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo* (2025) — [arXiv:2503.09799](https://arxiv.org/abs/2503.09799)
* **Decoupled / Asynchronous DiLoCo (Quorums, Token-Weighted Merging, Radial-Directional Averaging & Resilience):**
  Douillard, Rush, Donchev, Charles, ..., Dean, *Decoupled DiLoCo for Resilient Distributed Pre-training* (2026) — [arXiv:2604.21428](https://arxiv.org/abs/2604.21428)
* **OpenDiLoCo & INTELLECT-1 (Cross-Continent Decentralized Pretraining):**
  Jaghouar, Ong, Hagemann, *OpenDiLoCo: An Open-Source Framework for Globally Distributed Low-Communication Training* (2024) — [arXiv:2407.07852](https://arxiv.org/abs/2407.07852)
  Jaghouar et al., *INTELLECT-1 Technical Report* (2024) — [arXiv:2412.01152](https://arxiv.org/abs/2412.01152)
* **SWARM Parallelism (Commodity / Unreliable Peer Swarms):**
  Ryabinin, Dettmers, Diskin, Borzunov, *SWARM Parallelism: Training Large Models Can Be Surprisingly Communication-Efficient* (2023) — [arXiv:2301.11913](https://arxiv.org/abs/2301.11913)
* **Intra-Island Frontier Parallelism (PyTorch FSDP2 / DTensor / 4D Parallelism):**
  Liang et al., *TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training* (2024) — [arXiv:2410.06511](https://arxiv.org/abs/2410.06511)

---

## 2. Gradient Compression, Error Feedback & Basin Tethering
* **DeMo (Orthonormal Block-DCT + Top-K + Residual Momentum Error Feedback):**
  Peng, Quesnelle, Kingma (Nous Research), *DeMo: Decoupled Momentum Optimization* (2024) — [arXiv:2411.19870](https://arxiv.org/abs/2411.19870)
* **SPARTA (Sparse Parameter Averaging to Prevent Basin Drift):**
  Beton, Reed, Howes, Cheema, Baioumy (EXO Labs), *Improving the Efficiency of Distributed Training using Sparse Parameter Averaging* (ICLR MCDC Workshop, 2025)
* **EF21 (Provable Error Feedback for Biased Compressors like Top-K):**
  Gorbunov, Kovalev, Bernthal, Richtárik, *EF21: A New, Simpler, Theoretically Better, and Practically Faster Error Feedback* (2021) — [arXiv:2106.05292](https://arxiv.org/abs/2106.05292)

---

## 3. Modern Inner Optimizers for Frontier LLMs
* **Muon (Newton-Schulz Orthogonalized Momentum for 2D Hidden Matrices):**
  Liu, Su, Yao, ..., Yang (Moonshot AI & UCLA), *Muon is Scalable for LLM Training* (2025) — [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)

---

## 4. Solving Parameter-Space Collapse, PBT & Linear Mode Connectivity
* **Population-Based Training (Original Truncation Selection + Perturbation):**
  Jaderberg et al. (DeepMind), *Population Based Training of Neural Networks* (2017) — [arXiv:1711.09846](https://arxiv.org/abs/1711.09846)
* **Multi-Frequency PBT (Asymmetric Migration & Protection Cooldowns Against Greedy Collapse):**
  *Multiple-Frequencies Population-Based Training* (2025) — [arXiv:2506.03225](https://arxiv.org/abs/2506.03225)
* **Bayesian Generational PBT (Mitigating Greedy Short-Horizon Bias):**
  Wan et al., *Bayesian Generational Population-Based Training* (2022) — [arXiv:2207.09405](https://arxiv.org/abs/2207.09405)
* **Model Soups (Weighted Parameter Merging Beats Argmax Selection):**
  Wortsman et al., *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time* (2022) — [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
* **Linear Mode Connectivity (Why Unconstrained Drift Breaks Averaging):**
  Frankle, Dziugaite, Roy, Carbin, *Linear Mode Connectivity and the Lottery Ticket Hypothesis* (2020) — [arXiv:1912.05671](https://arxiv.org/abs/1912.05671)

---

## 5. Security, Byzantine Resilience & Multi-Party Privacy
* **Krum (Distance/Similarity-Based Byzantine Gradient Filtering):**
  Blanchard, El Mhamdi, Guerraoui, Stainer, *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent* (NeurIPS 2017) — [arXiv:1703.02757](https://arxiv.org/abs/1703.02757)
* **Coordinate-Wise Median & Trimmed Mean (Optimal Statistical Byzantine Rates):**
  Yin, Chen, Kannan, Bartlett, *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates* (ICML 2018) — [arXiv:1803.01498](https://arxiv.org/abs/1803.01498)
* **Practical Secure Aggregation (Pairwise Mask Cancellation SMPC):**
  Bonawitz et al. (Google), *Practical Secure Aggregation for Federated Learning on User-Held Data* (CCS 2017) — [arXiv:1611.04482](https://arxiv.org/abs/1611.04482)

---

## 6. BitTorrent-Style P2P Networking & Content-Addressed Seeding
* **Kademlia DHT (Trackerless XOR-Metric Peer & Provider Routing):**
  Maymounkov & Mazières, *Kademlia: A Peer-to-Peer Information System Based on the XOR Metric* (IPTPS 2002)
* **BitTorrent Tit-for-Tat & Rarest-First Piece Scheduling:**
  Bram Cohen, *Incentives Build Robustness in BitTorrent* (P2PEcon 2003)
* **GossipSub v1.1 (Resilient P2P Pub-Sub Mesh in libp2p):**
  Vyzovitis et al., *GossipSub: Attack-Resilient Message Propagation in the Filecoin and ETH2.0 Networks* (2020) — [arXiv:2007.02754](https://arxiv.org/abs/2007.02754)
