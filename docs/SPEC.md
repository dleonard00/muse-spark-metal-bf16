# Technical Specification: `muse_spark_bf16`

**Project Directory:** `.`  
**Primary Model:** `$HOME/models/Muse-Spark-Open-816B-A42B` (accessible via `$HOME/models/Muse-Spark-Open-816B-A42B` on both Macs, native `bfloat16`, 1.644 TB)  
**Reference Concept:** `https://github.com/magnitudedev/magnitude` (hardware-spread tiered inference + expert banking + predictive conveyor prefetching)  
**Primary Purpose:** Production / daily local inference use across dual Apple M5 Ultra Mac Studios over dual-rail Thunderbolt 5 RDMA, supporting **all modalities** (text, image, audio, video).

---

## 1. Verified Environment & Hardware Discovery

All environment facts below were directly measured on both cluster nodes on `2026-12-06`:

### 1.1 Cluster Nodes & Hardware Topology

| Property | Rank 0 (`bottom`, Coordinator) | Rank 1 (`mac-rank1`, Worker) | Pooled / Combined |
|---|---|---|---|
| **Hostname / User** | `bottom` (`bottom`) | `mac-rank1.local` (`rank1`, SSH alias `mac-rank1`) | 2 nodes |
| **Model / Chip** | Mac Studio (`Mac17,15`), Apple M5 Ultra | Mac Studio (`Mac17,15`), Apple M5 Ultra | Dual M5 Ultra |
| **macOS Version** | `27.2.1` (Build `26B131`) | `27.2.1` (Build `26B131`) | `arm64` |
| **CPU Cores** | 36 (12 Super + 24 Performance) | 36 (12 Super + 24 Performance) | 72 cores |
| **GPU** | 80-core Apple M5 Ultra (Metal 4 / 4.1 NAX) | 80-core Apple M5 Ultra (Metal 4 / 4.1 NAX) | 160 GPU cores |
| **Unified RAM** | **512 GiB** (`549,755,813,888` bytes) | **512 GiB** (`549,755,813,888` bytes) | **1,024 GiB (1.0 TiB)** |
| **Wired GPU Limit** | `iogpu.wired_limit_mb = 500000` (~488.3 GiB) | `iogpu.wired_limit_mb = 500000` (~488.3 GiB) | ~976.6 GiB max wired |
| **Safe Working RAM Budget** | **<= 440 GiB** (`gateway` ceiling: `460.0 GB`) | **<= 440 GiB** (`gateway` ceiling: `460.0 GB`) | **<= 880 GiB** |
| **NVMe SSD Capacity** | 7.3 TiB total (~673 GiB free at discovery) | 7.3 TiB total (~1.4 TiB free before sync) | 14.6 TiB total |
| **LAN IP (`en0`)** | `192.0.2.1` | `192.0.2.10` | LAN |
| **TB5 Link 0 (`Thunderbolt 1` / `en2`)** | `192.168.0.13/30` (`rdma_en2`) | `192.168.0.14/30` (`rdma_en2`) | Point-to-point RDMA Rail |
| **TB5 Link 1 (`Thunderbolt 2` / `en13`)** | `192.168.0.1/30` (`rdma_en13`) | `192.168.0.2/30` (`rdma_en13`) | Point-to-point RDMA Rail |
| **TB5 Link 2 (`Thunderbolt 3` / `en3`)** | `192.168.0.9/30` (`rdma_en3`) | `192.168.0.10/30` (`rdma_en3`) | Point-to-point RDMA Rail |
| **TB5 Link 3 (`Thunderbolt 4` / `en4`)** | `192.168.0.5/30` (`rdma_en4`) | `192.168.0.6/30` (`rdma_en4`) | Point-to-point RDMA Rail |

**Parallel Model Sync Coordination:**
- A separate `Model Sync Engineer` is syncing `$HOME/models/Muse-Spark-Open-816B-A42B` to `mac-rank1` in parallel (making the model locally available on `mac-rank1`, e.g., at `$HOME/models/Muse-Spark-Open-816B-A42B` / `$HOME/models/Muse-Spark-Open-816B-A42B`).
- **Hard Rule:** `muse_spark_bf16` workers and scripts MUST NOT start any duplicate copy of `Muse-Spark-Open-816B-A42B` to `mac-rank1` or delete any models on `mac-rank1`.

### 1.2 Measured Hardware Ceilings (from `muse-spark-metal/THEORY.md` on this exact pair)

- **GPU DRAM Bandwidth (grid-striped 2 GiB D2D):** `990.7 GB/s` per Mac (**`~1,981 GB/s`** combined; single-die contiguous saturates at `~342 GB/s`, so Metal kernels **must** stripe threadgroups across memory channels).
- **Metal 4.1 NAX BF16xBF16->FP32 (`4096^3`):** `120.8 TFLOPS` (`bottom`) / `120.6 TFLOPS` (`tops`) = **`241.4 TFLOPS`** combined.
- **Dual-Rail TB5 RDMA (`librdma.dylib` / `libibverbs`, `rdma_en13` + `rdma_en4`):**
  - 4 KB RTT: `6.5 us`
  - 16 KB BF16 AllReduce: `11.7 us`
  - 64 KB BF16 AllReduce: `12.3 us`
  - 16 MiB FP32 AllReduce: `1.985 ms` (`8.45 GB/s` algbw, `~16.9 GB/s` bidirectional wire BW; 128 MiB BF16 pipelined reaches `14.35 GB/s` algbw / `28.7 GB/s` wire).

### 1.3 Installed Toolchains, Ports & Active Cluster Services

- **On `bottom` (Build & Coordinator Node):** `zig 0.17.1`, `rustc 1.100.1` / `cargo 1.100.1`, `uv 0.13.13`, `python3 3.15.2`, Xcode 27.2.0 (`MacOSX27.2.sdk`, `xcrun metal -std=metal4.1`), `clang++`.
- **On `mac-rank1` (Worker Node):** passwordless SSH (`ssh -o BatchMode=yes mac-rank1`), `/opt/homebrew/bin/uv` (`0.13.12`), `/opt/homebrew/bin/ffmpeg` (`9.1`), system `python3` (`3.9.6`). Binaries and `.metallib` are compiled on `bottom` and `scp`ed to `$PEER_ROOT/bin/`.
- **Port Allocation & Gateway Coexistence:**
  - `cluster.toml` occupies ports `8001`, `8020`, `8021..8121` (`inkling-2-mini-exl3`), `8080..8104` (including `qwen-image` `port_range = [8095, 8195]`), and `11234`.
  - **`muse_spark_bf16` default HTTP port:** **`8196`** (outside all existing `port_range` pools) and default RDMA bootstrap TCP port **`52670`**.
  - **Gateway registration compatibility:** `muse_spark_bf16` conforms to `cluster.toml` dual-Mac contract (`exclusive = true`, `memory_gb = 460.0`, `gpu_share = 1.0`, `multi_mac = true`, `url = "http://127.0.0.1:8196"`, `apis = ["/v1/chat/completions", "/v1/responses"]`), without modifying `cluster.toml` unless explicitly requested.
  - **Mutual-exclusion preflight:** `com.mlx-serve.server` is currently running on `bottom` (~30 GiB RSS). `./mr start` and `bench` MUST check both Macs for conflicting GPU inference processes (`mlx-serve`, `mlx_vlm`, `muse-spark-metal`, `ergo-metal`, `omlx`, `llama-server`, `vllm`) and fail fast with actionable guidance (stop conflicting GPU services or pass explicit opt-in `--stop-conflicts` flag; never silently killing user services).
- **Existing Read-Only References:**
  - TB5 P2P Links (`com.muse-spark.tb-net` + newly added cables): `en2` (`192.168.0.13<->.14`, `rdma_en2`), `en13` (`192.168.0.1<->.2`, `rdma_en13`), `en3` (`192.168.0.9<->.10`, `rdma_en3`), `en4` (`192.168.0.5<->.6`, `rdma_en4`), with `bridge0` down.
  - `tests/fixtures/`: multimodal fixtures (`face.jpeg`, `2420 N 930 E.m4a`, `v15044gf0000dboi6k7og65usu5j7960.MP4`, `video.MP4`, `video2.MP4`).
  - `$HOME/ai/muse-spark-metal-fp8/tools/`: `kld_corpus.txt` and `ref_logits_true_bf16_4k.bin` (`MSLG` v1 true unquantized 816B BF16 reference logits).

---

## 2. Reference Analysis (`magnitudedev/magnitude`) & Dual-Mac Adaptation Design

### 2.1 How `magnitudedev/magnitude` Works

Inspecting `https://github.com/magnitudedev/magnitude` (`inference/`):
1. **Core Concept (Hardware-Spread Inference):** Spreads sparse MoE models across **GPU VRAM -> System RAM -> NVMe SSD** tiers:
   - Shared/dense layers + hot experts stay GPU/VRAM resident.
   - Next tier of frequently used experts lives in a **Host Tier** (`HostTier`) / **Expert Bank** (`ExpertBank`) governed by a strict **Memory Ledger** (`memory::ledger`) that accounts for committed vs. cache bytes and yields under OS memory pressure without OS swap thrashing.
   - Cold experts remain on **NVMe SSD**, read directly (bypassing OS page cache) via dedicated storage threads (`StorageThread`) into a bounded **Conveyor** (`experts/conveyor.rs`), which prefetches/lands upcoming experts ahead of GPU execution rounds.
2. **Why `magnitude` Cannot Be Used Unmodified:**
   - `inference/docs/overview.md` explicitly states: *"Training, distributed tensor execution, and new generation policies are outside this architecture."*
   - `magnitude` has no `libibverbs`/RDMA transport, no multi-node coordinator/worker protocol, no `Muse-Spark` audio tower, and targets GGUF/packaged models rather than raw 65-shard 1.644 TB HF BF16 safetensors.

### 2.2 Adapted Architecture for `muse_spark_bf16`

We will build `.` as a standalone, production-grade **Zig 0.17.1 + Metal 4.1 (`xcrun metal -std=metal4.1`) + Objective-C++/ObjC native bridges + C11 `libibverbs` dual-rail RDMA** engine implementing Magnitude's hardware-spread architecture across **2 M5 Ultra Mac Studios over 2x TB5 RDMA**.

#### 2.2.1 Hybrid TP=2 + EP=2 Forward Pass & Exact Collective Schedule

- **Replication vs. Sharding Policy (Zero Dimension Ambiguity):**
  - **Replicated on both ranks (`~11.3 GiB/rank`):** `embed_tokens` (`[202048, 8192]` BF16, 3.08 GiB), `pre_expert_proj` (`[4096, 8192]` BF16, 64 MiB/L) and `post_expert_proj` (`[8192, 4096]` BF16, 64 MiB/L -> `7.75 GiB` total for 62L), `62x` norms, residual gates, and F32 routers (`0.50 GiB`). Replicating `pre_expert_proj`/`post_expert_proj` eliminates 2 extra collectives per layer (`~3.88 GiB` each projection).
  - **TP=2 Sharded 50/50 (`~14.1 GiB/rank`):**
    - `qkvg_proj` (`[18432, 8192]` -> `[9216, 8192]` per rank: `64 Q + 8 K + 8 V + 64 Gate` heads, 8.72 GiB/rank),
    - `o_proj` (`[8192, 8192]` -> `[8192, 4096]` col-sharded per rank, 3.88 GiB/rank),
    - `lm_head` (`[202048, 8192]` -> `[101024, 8192]` row-sharded per rank, 1.54 GiB/rank),
    - KV cache (`8 KV` heads per rank -> `~1.0 GiB/rank` at 64K ctx BF16, `~16.0 GiB/rank` at 1M ctx).
  - **Rank 0 Only (`~3.81 GiB`):** `vision_tower` + `vision_adapter` + `vision_projection` (`3.59 GiB`) + `audio_tower` (`0.22 GiB`). Encoded `[N_media_tokens, 8192]` BF16 embeddings are broadcast over dual-rail RDMA to Rank 1 before Layer 0.
  - **EP=2 Routed Experts (`256` experts/layer, `1,488 GiB` total):**
    - Rank 0 (`bottom`) owns Experts `0..127` (`744.0 GiB` total across 62L);
    - Rank 1 (`tops`) owns Experts `128..255` (`744.0 GiB` total across 62L).
    - **100% Contiguous File Offsets:** Each expert (`64 MiB gate_up + 32 MiB down = 96 MiB`) is contiguous in its safetensors shard on both Macs — zero strided column slicing and zero intermediate repack files.

- **Exact Per-Layer Execution & Collective Order (Layer `l = 0..61`):**
  1. `input_layernorm` (zero-centered `(1+w)`, `eps=1e-5`) -> BF16 `[B, 8192]` (replicated).
  2. **TP=2 Attention:** `qkvg_proj` (`[9216, 8192]`) -> `qk_norm` (weightless `RMSNorm(head_dim=64, eps=1e-5)` on Q & K) -> neighbor-interleaved RoPE `(2i, 2i+1)` on SWA layers (`theta=500000.0`; NoPE on full-attn layers) -> KV store -> GQA (`qk_scale_factor=5.4730064863875`) -> `o_norm` (weightless `RMSNorm(64, eps=1e-5)` per head, then `* sigmoid(gate)`) -> TP=2 `o_proj` (`[8192, 4096]`) -> **RDMA `AllReduceSum([B, 8192])`**.
  3. **`norm_add_norm` (`flags=2`):** weightless `post_attention_layernorm` (`RMSNorm(8192, eps=1e-8)`) -> residual gate `(alpha * stream + beta * normed)` -> `pre_feedforward_layernorm` (`(1+w)`, `eps=1e-5`) -> BF16 `[B, 8192]`.
  4. **Router & Pre-Expert (Replicated):**
     - F32 `router_gemv` (`[256, 8192]`) -> multiply logits by `output_multiplier` (`0.17677669529663687`) **before** `sigmoid` -> add `e_score_correction_bias` -> Top-8 selection (lowest-index tie-break) -> normalize `w_k = score_k / (sum(scores) + 1e-15) * 1.0`.
     - Replicated `pre_expert_proj` (`[4096, 8192]`) -> `pre_expert_norm` (`(1+w)`, `eps=1e-5`) -> BF16 `[B, 4096]`.
  5. **EP=2 MoE (Exact `post_expert_norm` Ordering):**
     - Rank 0 processes only active experts with `id in [0, 127]`; Rank 1 processes only `id in [128, 255]`.
     - For each local active `(b, k)`: `gate_up_proj` + `SwiGLU` -> `down_proj` -> **`post_expert_norm` (`InputScaledRMSNorm(4096, eps=1e-8)` where `(1+w)*x` in FP32 -> BF16 -> `RMSNorm(1e-8)`) applied per expert BEFORE multiplying by `w_k` and summing across local active experts into `[B, 4096]`** (zero-filled if a rank has 0 local active experts for token `b`).
  6. **RDMA `AllReduceSum([B, 4096])`:** Sums Rank 0 and Rank 1 partial `[B, 4096]` outputs across dual-rail TB5 RDMA (`8 KB/token` in decode).
  7. **Post-Expert & Residual:** Replicated `post_expert_proj` (`[8192, 4096]`) -> `norm_add_norm` (`flags=1`): `post_feedforward_layernorm` (`InputScaledRMSNorm(8192, eps=1e-8)` with `(1+w)*x` in FP32 -> BF16 -> `RMSNorm(1e-8)`) -> residual gate -> F32 hidden stream.
  8. **Output Head (after Layer 61):** `model.language_model.norm` (`(1+w)`, `eps=1e-5`) -> TP=2 `lm_head` (`[101024, 8192]` per rank) -> `* output_multiplier` (`0.17677669529663687`) -> `20.0 * tanh(logits / 20.0)` -> `AllGather` (or distributed argmax/sampling).

#### 2.2.2 Magnitude-Style 3-Tier Memory Ledger & Conveyor (`<= 440 GiB/Node`)

Explicit per-node memory budget breakdown (`node_budget = 440 GiB` out of `512 GiB` physical / `488.3 GiB` wired limit):
- **Tier 0 (Pinned Resident GPU/UMA Arena):** `~29.3 GiB` (Rank 0) / `~25.5 GiB` (Rank 1) dense weights + `~4–16 GiB` paged KV cache (`BF16`) + `~4–8 GiB` activation scratch = **`~38–54 GiB/node`**.
- **Conveyor Staging Ring (`conveyor_slots = 32` x `96 MiB`):** **`3.0 GiB/node`** pinned `storageModeShared` `MTLBuffer`s for async NVMe `pread` landing.
- **OS & Driver Headroom:** **`>= 72 GiB/node`** unallocated (`512 - 440 = 72 GiB` physical margin) preventing macOS `iogpu.dynamic_lwm` stalls and swap.
- **Tier 1 (Hot Expert Bank in Unified RAM):** `tier1_budget = node_budget - tier0 - kv - conveyor - safety_margin` -> **`~350–370 GiB/node`** (`~3,730–3,940` slots of `96 MiB` per node; **`~700–740 GiB` pooled = ~47–50% of all 15,872 experts resident in RAM**).
  - Allocated in **`16 GiB` `storageModeShared` `MTLBuffer` slabs** (`<= 360 GiB` Metal limit), registered in `MTLResidencySet`, and GPU-striped first-touched before CPU `pread` so pages distribute evenly across M5 Ultra memory channels.
- **Tier 2 (Cold NVMe Expert Bank + `F_NOCACHE` Direct Read):**
  - Remaining cold experts (`~374–394 GiB/node`) stay on NVMe SSD (`0` RAM cost).
  - Reads use `open(..., O_RDONLY)` + `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)` with 16 KiB-aligned `pread` into Conveyor `MTLBuffer`s (using thread-local 16 KiB-aligned bounce buffers for unaligned safetensors head/tail boundaries).

#### 2.2.3 Multi-Rail TB5 RDMA Transport (`N >= 2` Active Rails, up to 4: `rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4`)

- Uses `librdma.dylib` (`IBV_QPT_UC`) with **`N >= 2` dynamic data rails** (2 rails in M1/M2 baseline, e.g., `rdma_en13` + `rdma_en4`, or **all 4 rails** `rdma_en2` + `rdma_en13` + `rdma_en3` + `rdma_en4` when `MAX_RAILS` is raised to `4` in M3) and **one isolated control QP** (`ctrl_ctx`/`ctrl_pd`/`ctrl_qp`) for drop-free 64-byte rendezvous and strict LIFO teardown (eliminating `kr=0xe00002c2`).
- **`IBV_QPT_UC` Safety & Bounded Polling:**
  - Every data exchange MUST post exact-length `ibv_post_recv` on both ranks AND complete a `ctrl_qp` 64-byte rendezvous barrier (`rdma_barrier`) **before** any `ibv_post_send` is posted (guaranteeing zero UC packet drops and zero `LOC_LEN_ERR`).
  - `poll_data_rails` and `rdma_barrier` MUST enforce a bounded poll timeout (configurable, default `30 s` for control/init, `10 s` for inference steps) returning a structured timeout error instead of spinning indefinitely if a peer dies.
- **Multi-Rail Striping (`N >= 2`):** Automatically discovers active `rdma_en*` devices with IPv4-mapped GIDs (`len(rdma_rails) >= 2`, up to `MAX_RAILS`); stripes messages `>= 32 KiB` evenly across all `N` active rails (`1/N` per rail), and round-robins rails for `< 32 KiB` collectives (or splits when configured) so **every** active rail in `rdma_rails` carries live model traffic and reports `per_rail_bytes_sent[i] > 0`.

---

## 3. `Muse-Spark-Open-816B-A42B` Model Contract

Verified directly from `config.json`, `generation_config.json`, `processor_config.json`, `chat_template.jinja`, and all 65 safetensors headers:

### 3.1 Exact Safetensors Byte Reconciliation
- **`model_tensor_bytes`:** **`1,644,333,137,920`** bytes (`BF16`: `1,643,812,980,736` + `F32`: `520,157,184`).
- **`model_disk_bytes`:** **`1,644,333,393,864`** bytes (`65` shards, `2,000` tensors, includes `255,944` bytes of safetensors JSON headers).
- **Logical Partition Reconciliation:**
  - `non_expert_tensor_bytes`: `46,605,303,808` bytes (`43.40 GiB`: language dense/attn/embed/lm_head/routers `42,513,348,608`, vision `3,856,274,432`, audio `235,680,768`).
  - `rank0_expert_bytes` (Experts `0..127` across 62L): `798,863,917,056` bytes (`744.00 GiB`).
  - `rank1_expert_bytes` (Experts `128..255` across 62L): `798,863,917,056` bytes (`744.00 GiB`).
  - **Identity:** `non_expert_tensor_bytes + rank0_expert_bytes + rank1_expert_bytes == 1,644,333,137,920 == model_tensor_bytes`.

### 3.2 Language Backbone Tensor Layout & Architecture (`text_config`)
- `hidden_size=8192`, `num_hidden_layers=62`, `vocab_size=202048`, `tie_word_embeddings=false`, `num_attention_heads=128`, `num_key_value_heads=16`, `head_dim=64`.
- **Safetensors Tensor Names (per layer `L`):**
  - `model.language_model.layers.{L}.self_attn.{q_proj,k_proj,v_proj,gate_proj,o_proj}.weight` (separate tensors in safetensors; engine fuses local TP=2 slices of `q/k/v/gate` into `qkvg_proj` `[9216, 8192]` at load time with Q/K RoPE row interleaving).
  - Norms & residual gates: `input_layernorm.weight`, `pre_feedforward_layernorm.weight`, `post_feedforward_layernorm.weight`, `mlp.pre_expert_norm.weight`, `mlp.experts.post_expert_norm.weight` (zero-centered `(1+w)` at load), `post_attention_residual_gate.gate`, `post_feedforward_residual_gate.gate` (`temp=0.3`).
  - Weightless norms: `embed_norm` (`RMSNorm(8192, eps=1e-5)` on `embed_tokens` and `get_audio_features` output), `perception_emb_norm` (`RMSNorm(8192, eps=1e-5)` on vision output), `qk_norm` (`RMSNorm(64, eps=1e-5)`), `o_norm` (`RMSNorm(64, eps=1e-5)` before `* sigmoid(gate)`), `post_attention_layernorm` (`RMSNorm(8192, eps=1e-8)`).
  - Input-scaled norms: `post_expert_norm` (`(1+w)*x` in FP32 -> BF16 -> `RMSNorm(4096, eps=1e-8)`) and `post_feedforward_layernorm` (`(1+w)*x` in FP32 -> BF16 -> `RMSNorm(8192, eps=1e-8)`).
  - Router: `mlp.gate.weight` (`[256, 8192]` F32), `mlp.gate.e_score_correction_bias` (`[256]` F32).
  - Experts: `mlp.experts.gate_up_proj` (`[256, 8192, 4096]` BF16), `mlp.experts.down_proj` (`[256, 4096, 4096]` BF16).
- **Attention Schedule:** Layers `{1, 5, 9, ..., 57, 61}` (16 layers) use `"full_attention"` with `layer_rope_theta = 0` (**NoPE**); remaining 46 layers use `"sliding_attention"` (`sliding_window = 2048`, `rope_theta = 500000.0`).

### 3.3 Multimodal & Tokenizer Contracts
- **Tokenizer:** Primary source is `tokenizer.json` (200,000 BPE tokens + 439,802 merges + special tokens `bos=200000`, `eos=[200001, 200008]`, `eom=200007` [non-stopping], `pad=200018`, `audio=200038 <|audio|>`, `video=200091 <|video|>`, `image=200092 <|patch|>`), validated for bit-identical encoding against `l4_200k_base` / HuggingFace `AutoTokenizer`.
- **Chat Template (`chat_template.jinja`):** `<|start|>system<|message|>...<|eot|>`, `<|start|>user<|message|>...<|eot|>`, `<|start|>assistant`, `reasoning_effort` in `{low: 8, medium: 32, high: 256, xhigh: 512}`, recipients (`self`, `commentary`, `user`, tools), `<atem:function_calls>` parsing.
- **Vision & Video (`vision_config` + `processor_config.json`):**
  - Separate `q_proj`, `k_proj`, `v_proj`, `proj` + biases (`[1536, 1536]` + `[1536]`); `fc1/fc2` + biases (`8960`/`1536`); `LayerNorm` with weights & biases (`norm1`, `norm2`, `ln_pre`, `ln_post`, `eps=1e-5`); 50 layers (window attention except every 4th+last full attention); axial RoPE (`theta=10000`).
  - `patch_size=14`, `temporal_patch=2`, `merge_size=2`: still images are duplicated across `temporal_patch=2` frames (`14*14*3*2 = 1176` input channels into `patch_embedding.weight` `[1536, 1176]`), resized to `<= 4096` tokens (`max_image_tokens`).
  - Video samples at `fps=2.0`, `max_frames=600`, `max_video_frame_tokens=256`, formatting `"Time: {timestamp:.2f}s"` metadata per 2-frame temporal group.
  - Bias-free `vision_adapter` (`[4096, 6144]` -> GELU -> `[4096, 4096]`) -> bias-free `vision_projection` (`[8192, 4096]`) -> weightless `perception_emb_norm` (`RMSNorm(8192, eps=1e-5)`).
- **Audio (`audio_config` + `processor_config.json`):**
  - 24 kHz mono F32 PCM (`ExtAudioFile` / `ffmpeg`), generating `ceil(samples / 1920)` `<|audio|>` tokens (`patch_sizes=[16,6,5,4]`, `1920` samples/token).
  - 4 stages (`hidden=[256, 512, 1024, 2048]`, `depths=[2, 2, 2, 2]`): each `AudioConvBlock` applies **causal** depthwise Conv1d (`[C, 1, 7]`, left-padded by `6` zeros) + bias -> `RMSNorm(1e-6)` -> MLP (`fc1+bias -> GELU -> fc2+bias`) + residual.
  - Final `audio_tower.norm` (`RMSNorm(2048, eps=1e-6)`) -> `audio_tower.proj` (`[8192, 2048]` + bias) -> `audio_tower.post_proj_norm` (`RMSNorm(8192, eps=1e-6)`) -> `embed_norm` (`RMSNorm(8192, eps=1e-5)`).

---

## 4. Shared Contracts & Interfaces

### 4.1 CLI Entrypoints (`zig-out/bin/muse-spark-bf16` & `./mr`)

```text
muse-spark-bf16 <command> [flags]
  cluster       [--json]                  Auto-discover dual-Mac nodes, TB5 IPs, RDMA devices, RAM, disk
  inspect-model [--model <dir>]           Validate local/peer shard byte sizes & BF16 tensor footprint
  verify-rdma   [--bytes <N>]             Dual-rail RDMA ping-pong & AllReduce check across rdma_en13+rdma_en4
  serve         --rank <0|1> [opts]       Run production OpenAI HTTP/SSE server (Rank 0) + RDMA Worker (Rank 1)
  generate      --rank <0|1> [opts]       Single-prompt CLI inference (text + optional --image/--video/--audio)
  bench         --rank <0|1> [opts]       Reproducible prefill/decode/TTFT benchmark with telemetry JSON output
  logits        --rank <0|1> [opts]       Export MSLG v1 FP32 logits for a token corpus (quality parity)
  kld           --ref <bin> --test <bin>  Compute FP64 mean/p95 KLD, Top-1 & Top-5 match between two MSLG files
  hw-bench      [--solo]                  Measure M5 Ultra DRAM BW, NAX TFLOPS, NVMe F_NOCACHE BW, RDMA BW
```

Control wrapper `./mr` (in `./mr`):
- `./mr build` — compiles `zig-out/bin/muse-spark-bf16` + `zig-out/bin/muse_spark_bf16.metallib`
- `./mr sync` — copies binary + `.metallib` to `mac-rank1:$PEER_ROOT/bin/` (never touches model weights!)
- `./mr cluster` — auto-discovers topology, shard completeness, & RDMA link health
- `./mr start [--stop-conflicts] [flags...]` / `./mr stop` / `./mr restart` / `./mr status` / `./mr logs [-f]`
- `./mr test` — runs unit tests + host/GPU/RDMA integration checks
- `./mr verify` — runs full acceptance verification suite (RDMA dual-rail, >1 TB BF16 footprint, coherent text & multimodal generation)

### 4.2 Cluster, Shard Validation & Worker Liveness Contract (`src/cluster.zig`, `src/shard_locator.zig`)
- **Cluster Discovery:** Queries `librdma.dylib` (`ibv_get_device_list`) for all active `rdma_en*` devices with IPv4-mapped GIDs (`rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4`); inspects TB5 routes (`192.168.0.13<->.14`, `192.168.0.1<->.2`, `192.168.0.9<->.10`, `192.168.0.5<->.6`), `hostfile.json` / `cluster.toml` hints, and SSH reachability of `mac-rank1`; enforces `node_budget <= 440 GiB`.
- **Shard Validation (`shard_locator.zig`):** Validates every shard referenced in `model.safetensors.index.json` by checking exact file size against safetensors header `data_end` bounds + `stat.size`, ignoring `.tmp` / incomplete files. Production/M1 execution requires verified complete local shards on both ranks (emitting a clear diagnostic if `Model Sync Engineer` is still transferring shards); an optional TCP tensor-slice fallback may assist dev testing on incomplete nodes without introducing deadlock-prone async RDMA RPCs.
- **Rank 1 Coordinator-Liveness Watchdog & Daemon Lifecycle:**
  - Rank 1 monitors the Rank 0 TCP control socket (`SO_KEEPALIVE` + periodic heartbeat/EOF). If Rank 0 disconnects, crashes, or is SIGKILL'd, Rank 1 aborts cleanly within `<= 2 s`, runs strict LIFO `rdma_destroy`, and releases all `~440 GiB` of wired/UMA allocations.
  - `./mr start` supports `launchd` (`AbandonProcessGroup` / `caffeinate -is`) and `SIGTERM` graceful drain before `rdma_destroy`.

### 4.3 HTTP/SSE Server API (`src/server.zig`, default port `8196`)
- `GET /health` -> `{"status":"ok","ready":true,"model":"Muse-Spark-Open-816B-A42B","precision":"bfloat16","world_size":2,"rdma_rails":[...]}` (`N >= 2` active rails)
- `GET /v1/models` -> OpenAI model list (`input_modalities: ["text","image","audio","video"]`)
- `GET /v1/cluster/telemetry` -> Live JSON telemetry (§4.5)
- `POST /v1/chat/completions` -> `messages` (`string` or multimodal `text`, `image_url`, `video_url`, `input_audio`), `stream` SSE, `tools`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens`, `reasoning_effort`, bounded concurrency queue, and request timeouts.
- `POST /v1/responses` -> Native Responses API (Milestone 2C follow-up after `/v1/chat/completions`).
- Invalid requests return structured HTTP `400`/`503` JSON errors; SIGTERM drains in-flight requests cleanly.

### 4.4 Tiered Expert Bank & Conveyor API (`src/tier_bank.zig`)
- `ExpertKey = struct { layer: u16, expert: u16 }` (`0..127` on Rank 0, `128..255` on Rank 1).
- `init(metal_ctx, store, rank, tier1_budget_bytes, conveyor_slots)`:
  - `tier1_budget_bytes = node_budget - tier0_bytes - kv_bytes - conveyor_bytes - safety_margin` (strictly keeping total node footprint `<= 440 GiB`; `~350–370 GiB` Tier-1 expert RAM/node).
  - Allocates `16 GiB` `storageModeShared` `MTLBuffer` slabs (`<= 360 GiB` Metal limit), registered in `MTLResidencySet`, GPU-striped first-touched before CPU `pread`.
- `getOrStage(layer, expert_id) -> ExpertPtrs`: Tier-1 hit -> immediate `gpu_addr`; miss -> promotes landed Conveyor slot (LFU/LRU eviction) or issues 16 KiB-aligned `F_NOCACHE` `pread` into a Conveyor slot.
- `prefetchLayer(layer, predicted_experts[])`: asynchronously enqueues `F_NOCACHE` `pread`s on the Storage Thread Pool ahead of layer execution.
- `checkMemoryPressure()`: samples `vm_stat` + `ioreg AGXAccelerator` + `ps rss`; shrinks Tier-1 Bank cache if footprint approaches `440 GiB`.

### 4.5 Telemetry & Proof Schema (`JSON`)
Every `bench`, `generate`, and `/v1/cluster/telemetry` output emits:
- **Cluster & RDMA Proof:** `world_size` (`2`), `nodes` (`["bottom","mac-rank1"]`), `rdma_rails` (dynamic list of `N >= 2` active rails, e.g. `["rdma_en13","rdma_en4"]` in M1/M2 or `["rdma_en2","rdma_en13","rdma_en3","rdma_en4"]` with 4-rail striping), `per_rail_bytes_sent`, `per_rail_bytes_recv`, `rdma_allreduce_ops`, `rdma_allreduce_ms_total`.
- **Precision & >1 TB Footprint Proof (No Double-Counting):** `precision: "bfloat16"`, `model_tensor_bytes` (`1644333137920`), `model_disk_bytes` (`1644333393864`), `pooled_ram_bytes` (`1099511627776`), `non_expert_tensor_bytes` (`46605303808`), `rank0_expert_partition_bytes` (`798863917056`), `rank1_expert_partition_bytes` (`798863917056`), `rank0_dense_ram_bytes`, `rank0_expert_ram_bytes`, `rank0_expert_ssd_bytes`, `rank1_dense_ram_bytes`, `rank1_expert_ram_bytes`, `rank1_expert_ssd_bytes`, `rank0_kv_ram_bytes`, `rank1_kv_ram_bytes`, `rank0_peak_wired_bytes`, `rank1_peak_wired_bytes`, `max_swap_used_bytes`.
- **Tiered Bank & Performance Metrics:** `expert_hits`, `expert_misses`, `expert_hit_rate`, `ssd_bytes_read`, `prefetch_hits`, `evictions`, `ttft_ms`, `prefill_tokens`, `prefill_tok_s`, `decode_tokens`, `decode_tok_s`, `wall_ms`.

---

## 5. Milestones & Disjoint File Ownership

Execution proceeds sequentially through Milestones **1 -> 2A -> 2B -> 2C -> 3** with clean, disjoint file ownership:

### Milestone 1 — Cluster Discovery, Dual-Rail RDMA, Native Bridges & Tiered Weight Bank
- **Goal:** Build and test the distributed substrate: auto-discovery, dual-rail TB5 RDMA (`rdma_en13` + `rdma_en4` with `ctrl_qp` rendezvous + bounded poll timeouts + Rank 1 liveness watchdog), Metal 4.1 bridge (`16 GiB` `MTLBuffer` slabs + `MTLResidencySet`), macOS media bridge, `F_NOCACHE` safetensors reader, shard validator (`shard_locator.zig`), and Magnitude-style `tier_bank`.
- **Files Owned:** `build.zig`, `native/rdma_transport.{h,c}`, `native/metal_bridge.{h,mm}`, `native/media_macos.{h,m}`, `src/tiger.zig`, `src/constants.zig`, `src/cluster.zig`, `src/rdma.zig`, `src/metal.zig`, `src/arena.zig`, `src/safetensors.zig`, `src/shard_locator.zig`, `src/tier_bank.zig`.
- **Verification:** `zig build test` passes; `verify-rdma` confirms dual-rail AllReduce across both Macs (`rdma_en13` + `rdma_en4`); `cluster` & `inspect-model` verify nodes, links, and local shard byte sizes (`1,644,333,137,920` tensor bytes).

### Milestone 2A — Text BF16 Kernels, Engine, CLI & Reference Logit Parity
- **Goal:** Implement Metal 4.1 BF16/F32 language & MoE kernels, `tokenizer.json`/`l4_200k_base` tokenizer (verified against HF `AutoTokenizer`), `chat_template`, paged KV cache, distributed TP=2 + EP=2 engine, and CLI (`generate`, `bench`, `logits`, `kld`).
- **Files Owned:** `metal/common.metal`, `metal/kernels_bf16.metal`, `metal/kernels_attention.metal`, `metal/kernels_moe.metal`, `src/kernels.zig`, `src/tokenizer.zig`, `src/chat_template.zig`, `src/kv_cache.zig`, `src/engine.zig`, `src/main.zig`.
- **Verification:**
  1. `logits` + `kld` against `results/ref_logits_true_bf16_4k.bin` achieves **`Top-1 >= 98%`**, **`Top-5 == 100%`**, **`mean_kld < 0.005`** (proving exact BF16 forward-pass math!).
  2. End-to-end dual-node text generation produces coherent completions; `results/baseline_bench.json`, `results/baseline_outputs.json`, and `results/baseline_logits.bin` are locked.

### Milestone 2B — Multimodal Encoders (Vision, Audio, Video)
- **Goal:** Implement 50L BF16 ViT + adapter/projection + `perception_emb_norm`, 4-stage causal Conv1d BF16 audio tower + `post_proj_norm` + `embed_norm`, video frame sampling (`Time: {timestamp:.2f}s`), and Rank 0 -> Rank 1 RDMA embedding broadcast, integrated into `engine.zig` / `generate`.
- **Files Owned:** `metal/kernels_vision.metal`, `metal/kernels_audio.metal`, `src/multimodal.zig` (+ multimodal hook in `src/engine.zig` / `src/kernels.zig` / `src/main.zig`).
- **Verification:** Dual-node CLI generation succeeds on `face.jpeg` (image), `2420 N 930 E.m4a` (audio), and `v15044gf0000dboi6k7og65usu5j7960.MP4` (video) with coherent non-degenerate outputs; baseline multimodal outputs locked in `results/baseline_multimodal.json`.

### Milestone 2C — Production HTTP/SSE Server, `./mr` Daemon & Gateway Coexistence
- **Goal:** Production OpenAI server on port `8196` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/cluster/telemetry`, then `/v1/responses`), bounded concurrency & request timeouts, `./mr` cluster CLI (`start`/`stop`/`status`/`logs`/`verify`), mutual-exclusion preflight, `launchd` + `caffeinate -is`, and graceful SIGTERM drain.
- **Files Owned:** `src/server.zig`, `mr`, `com.muse-spark-bf16.plist.template` (+ `serve` subcommand wiring in `src/main.zig`).
- **Verification:** `./mr start`, health/models/telemetry checks, chat completions + streaming + tool calling + multimodal HTTP E2E pass, and clean `./mr stop` with zero leaked processes or RDMA warnings.

### Milestone 3 — R3 Quality-Preserving Optimization, Ceilings, Benchmark & Quality Suite
- **Goal:** Following `$HOME/ai/.agents/skills/inference-optimisation/SKILL.md`:
  1. Compute exact hardware & NVMe-tiered rooflines in `THEORY.md` and `configs/ceiling.json`.
  2. Build reproducible benchmark, memory watchdog, and quality-parity suite (`tools/`, `tests/`, `PLAN.md`, `ledger.jsonl`).
  3. Iteratively apply **lossless** optimization levers using `Control -> Candidate -> Control` A/B runs:
     - **Lever 1:** Frequency/Zipfian hot-expert pinning + adaptive LFU/LRU replacement in `tier_bank.zig`.
     - **Lever 2:** Predictive cross-layer expert prefetching into zero-copy `MTLBuffer` Conveyor slots overlapped with Metal layer compute.
     - **Lever 3:** Metal 4.1 NAX BF16xBF16->FP32 grid-striped GEMV/GEMM + fused SwiGLU + FlashPrefill/FlashDecode kernels.
     - **Lever 4:** **4-rail TB5 RDMA striping (`MAX_RAILS = 4` across `rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4`)** A/B tested against the 2-rail baseline + pipelined RDMA overlap during prefill + GCD NEON reduction.
     - **Lever 5:** Paged `RadixCache` prefix reuse + lossless speculative decoding (`src/speculative.zig`, e.g. Prompt Lookup / N-gram PLD + lossless verification).
- **Files Owned:** `THEORY.md`, `PLAN.md`, `ledger.jsonl`, `best-config.json`, `configs/*`, `tools/*`, `tests/*`, `src/speculative.zig`, `src/radix_cache.zig` (+ authorized R3 optimization edits to `src/tier_bank.zig`, `src/engine.zig`, `src/kv_cache.zig`, `metal/*.metal`, `src/kernels.zig`, `native/rdma_transport.c`).

---

## 6. Acceptance & Verification Plan

Every acceptance criterion in `ORIGINAL_REQUEST.md` maps to a concrete automated check run from `.`:

1. **Distributed Dual-Node Execution via Multi-Rail TB5 RDMA (`N >= 2` Links):**
   - Command: `./mr verify --check-rdma`
   - Pass condition: Both `bottom` (Rank 0) and `mac-rank1` (Rank 1) execute simultaneously; `/v1/cluster/telemetry` and `bench` logs confirm `world_size == 2`, `len(rdma_rails) >= 2` (2 rails in baseline, 4 rails `["rdma_en2", "rdma_en13", "rdma_en3", "rdma_en4"]` with 4-rail striping), `per_rail_bytes_sent[i] > 0` for **every** active rail `i` in `rdma_rails`, and `rdma_allreduce_ops >= 124` per token.
2. **Native BF16 & >1 TB Model Footprint Telemetry:**
   - Command: `./mr verify --check-footprint`
   - Pass condition: Confirms `precision == "bfloat16"`, `model_tensor_bytes == 1644333137920` (`> 1 TB` pooled RAM `1099511627776`), logical partition reconciliation (`non_expert_tensor_bytes + rank0_expert_partition_bytes + rank1_expert_partition_bytes == model_tensor_bytes`), active RAM+NVMe tiered residency on both ranks, and `max_node_wired <= 440 GiB` with `max_swap_used_bytes < 1 GiB`.
3. **Coherent End-to-End Generation Across All Modalities:**
   - Command: `./mr verify --check-modalities` (`uv run tools/test_modalities.py --base-url http://127.0.0.1:8196`)
   - Pass condition: 100% pass across Text (greedy + SSE stream + tool calling), Image (`face.jpeg`), Audio (`2420 N 930 E.m4a`), and Video (`v15044gf0000dboi6k7og65usu5j7960.MP4`) producing coherent, non-degenerate outputs.
4. **Reproducible Speedup (Baseline vs. Post-Optimization):**
   - Command: `uv run tools/bench_ab.py --baseline results/baseline_bench.json --optimized results/optimized_bench.json`
   - Pass condition: Identical prompt suite across cold prefill (TTFT ms, prefill tok/s) and decode (tok/s) demonstrates verified speedup (`Control -> Candidate -> Control`) within memory caps.
5. **Automated Quality Preservation:**
   - Command: `uv run tools/verify_quality.py --baseline-dir results/baseline --optimized-dir results/optimized`
   - Pass condition:
     - **Greedy Token Equivalence:** `100%` (or exact match within BF16 accumulation associativity) on multi-domain text + multimodal prompts at `temperature=0.0`.
     - **Logit / Distribution Parity:** `muse-spark-bf16 kld` between baseline and optimized `MSLG` logits on `kld_corpus.txt` achieves `Top-1 >= 98%`, `Top-5 == 100%`, and `mean_kld < 0.01` (target `< 1e-3`).
