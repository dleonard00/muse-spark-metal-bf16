# `THEORY.md` — Roofline & Theoretical Ceilings (`muse_spark_bf16`)

## 1. Measured Cluster Hardware (`bottom` + `mac-rank1`)

| Resource | Single Mac Studio (`M5 Ultra`) | Dual-Node Cluster (`world_size = 2`) | Source / Measurement |
|---|---:|---:|---|
| GPU Cores / Compute | 80 cores (`applegpu_g17d`, Metal 4.1 NAX) | 160 cores (`~128 TFLOPS` BF16→FP32 NAX peak; `~64 TFLOPS` @ 50% MFU) | `./muse-spark-bf16 hw-bench` |
| CPU Cores | 36 cores (`QOS_CLASS_USER_INTERACTIVE`) | 72 cores | `./muse-spark-bf16 cluster` |
| Unified Memory | `512 GiB` (`549.76 GB`) | `1,024 GiB` (`1,099.51 GB`, `1.000 TiB` pooled) | `hw.memsize` |
| Operational Wired Cap | **`<= 440.0 GiB`** (`472.45 GB`), `swap < 1 GiB` | **`<= 880.0 GiB`** (`944.89 GB`) | `SPEC.md` §3.1 / `tools/mem_macos.sh` |
| GPU D2D DRAM Bandwidth | **`990.7 GB/s`** (UltraFusion striped) | **`1,981.4 GB/s`** | `./muse-spark-bf16 hw-bench` |
| Internal NVMe Read BW | **`14.8–15.3 GB/s`** (`F_NOCACHE` 16-thread) | **`~30.0 GB/s`** aggregate | Measured shard streaming |
| TB5 RDMA Interconnect | 4 × RoCEv2 UC (`IBV_MTU_4096`) | `rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4` (`~25–28 GB/s` 4-rail algbw; `~11.7 µs` small msg) | `./muse-spark-bf16 cluster` & `verify-rdma` |

---

## 2. Primary Model: `Muse-Spark-Open-816B-A42B` (Native BF16 — `1.644 TB` > `1.099 TB` Pooled RAM)

### 2.1 Footprint & Residency Arithmetic
- **Total Checkpoint Tensor Bytes:** `1,644,333,137,920 B` (`1.644 TB` / `1,531.4 GiB` > `1.000 TiB` pooled RAM).
- **Non-Expert Tensor Bytes:** `46,605,303,808 B` (`43.40 GiB`). Under TP=2 + Rank-0 Vision/Audio (`3.81 GiB`):
  - Rank 0 Tier-0 + Scratch + KV (`32K` BF16): `~30.7 GiB`.
  - Rank 1 Tier-0 + Scratch + KV (`32K` BF16): `~26.9 GiB`.
- **Routed Experts (`62` layers × `256` experts = `15,872` experts, `96 MiB` / `100.66 MB` each):**
  - Per-rank EP=2 partition (`128` experts/layer = `7,936` experts/rank): `798,863,917,056 B` (`744.0 GiB/rank`).
  - Maximum Tier-1 RAM Residency under `<= 440 GiB/node` cap (leaving `~16 GiB` OS/RSS margin + `~3 GiB` Conveyor):
    - **`~390 GiB/rank`** (`~4,160 / 7,936` local experts = **`52.4%` of all experts resident in RAM**, `47.6%` on NVMe).

### 2.2 Decode (`B = 1`) Bandwidth & NVMe Tiering Ceiling
Per emitted token (`top_k = 8` across 62 layers = `496` expert activations cluster-wide, `248` per rank):
- **Tier-0 Dense + LM Head DRAM Read per Rank:** `23.40 GB` (62L `qkvg` + `o_proj` + `router` + `pre/post_expert_proj`) + `1.66 GB` (`lm_head_local`) + `0.13 GB` (`KV` @ 1K) = **`25.19 GB/rank`**.
- **Active Experts Read per Rank (`248 × 100.66 MB`):** **`24.96 GB/rank`**.
- **Hypothetical 100%-RAM Ceiling (infeasible for 1.644 TB on 1 TiB RAM):** `50.15 GB / 990.7 GB/s` = `50.6 ms` + `~2.0 ms` RDMA = `52.6 ms/tok` (**`19.0 tok/s`**).
- **True Tiered RAM + NVMe Roofline (`<= 440 GiB/node` cap):**
  With Tier-1 hit rate $h$ and per-node `F_NOCACHE` NVMe bandwidth $BW_{\text{NVMe}} = 15.0\text{ GB/s}$:
  $$B_{\text{NVMe}}(h) = (1 - h) \times 24.96\text{ GB/rank/tok}, \qquad T_{\text{floor}}(h) = \max\!\left(52.6\text{ ms},\; \frac{B_{\text{NVMe}}(h)}{15.0\text{ GB/s}}\right)$$

| Regime | Tier-1 / Node | Hit Rate $h$ | NVMe Read / Rank / Tok | Effective NVMe BW | Theoretical Floor | Practical Ceiling (`c1` Decode) |
|---|---:|---:|---:|---:|---:|---:|
| **Locked Baseline (`M2A`)** | `253 GiB` (`34%`, un-warmed, cyclic FIFO thrash) | `~0.45–0.74` | `6.5–13.7 GB` | `~3.5 GB/s` (2 MiB bounce + mutex `@memcpy`) | `~1,900 ms/tok` | `0.40–0.52 tok/s` (measured) |
| **Uniform Routing (`390 GiB` Tier-1)** | `390 GiB` (`52.4%`, layer-stratified) | `0.524` | `11.88 GB` | `15.0 GB/s` (overlapped) | `792 ms/tok` | **`1.26 tok/s`** |
| **Natural Skew + Hot Pin (`390 GiB` Tier-1)** | `390 GiB` (`52.4%`, pre-warmed + LFU) | `0.72–0.80` | `4.99–6.99 GB` | `15.0 GB/s` (overlapped) | `333–466 ms/tok` | **`2.15–3.00 tok/s`** |
| **Warm Domain / Speculative Verify ($\alpha = 2.2$)** | `390 GiB` (`52.4%`) | `0.80–0.85` | `1.70–2.27 GB/tok` | `15.0 GB/s` | `150–220 ms/tok` | **`4.50–6.60 tok/s`** |

### 2.3 Prefill & TTFT Ceiling (`Muse-Spark-Open-816B-A42B`)
- **Active FLOPs / Token:** `2 × 42.4B = 84.8 GFLOP/tok` (+ attention `~0.27 GFLOP/tok` @ 1K).
- **Compute Ceiling (@ 50% MFU = `64 TFLOPS` cluster):** **`~750 tok/s`** (warm RAM).
- **Tiered Cold Prefill Ceiling (`T = 512..1024`):** Each layer touches `~110/128` local experts; with `52.4%` (`67/128`) already pre-warmed in Tier-1 RAM and stream-through Conveyor staging for the remaining `~43` cold experts/layer (`62 × 43 × 100.66 MB = 268 GB/rank` @ `15.0 GB/s` = **`17.9 s`**, or **`57–115 tok/s`** at `T = 1024..2048` vs `14.07 tok/s` baseline; warm prefix `RadixCache` hit TTFT **`< 250 ms`**).
- **Startup Floor:** Tier-0 (`27 GiB/rank`) + optional Tier-1 pre-warm (`385 GiB/rank`) @ `15 GB/s` = `~2.0 s` (lazy Tier-1) to `~27 s` (full parallel Tier-1 pre-warm).

---

## 3. Secondary Model: `Kimi-K3.1-Pro` (Native MXFP4 MoE + BF16 KDA/DSA/MoonViT — `1.561 TB` > `1.099 TB` Pooled RAM)

- **Total Checkpoint Tensor Bytes:** `1,561,217,377,280 B` (`1.561 TB` / `1,454.0 GiB` across 96 shards).
- **Architecture:** 93 layers (Layer 0 dense MLP + 92 Latent MoE layers: `896` MXFP4 `group_size=32` experts/layer = `82,432` experts total, `41,216` experts/rank under EP=2, `top_k = 16`, `~16.875 MiB` per expert + 2 BF16 shared experts TP=2; 69 KDA linear-attention layers + 24 Gated-DSA NoPE MLA layers; `AttnRes` `block_size = 12`; `MoonViT-V2` image tower).
- **Tiered Residency (`<= 440 GiB/node`):**
  - Tier-0 Dense + Shared Experts + Recurrent KDA/MLA KV + Scratch: `~72 GiB/rank`.
  - Tier-1 Expert Bank: **`~348 GiB/rank`** (`~21,120 / 41,216` local experts = **`51.2%` resident in RAM**).
- **Decode Bandwidth & Tiering Ceiling (`B = 1`, `top_k = 16` × 92L = `736` local experts/rank/tok × `17.69 MB` = `13.02 GB/rank/tok` active experts + `~65 GB/rank` dense/shared):**
  - DRAM time (`78 GB / 990.7 GB/s` = `78.7 ms`) + 186 4-rail RDMA AllReduces (`~2.8 ms`).
  - NVMe read at $h = 0.70$: `0.30 × 13.02 GB = 3.91 GB/rank/tok` @ `15.0 GB/s` = **`260 ms/tok` (`~3.8 tok/s` ceiling; `~2.0–3.5 tok/s` practical)**.
