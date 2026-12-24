# `muse_spark_bf16` — Learnings & Prioritized Engineering Roadmap (`TODO.md`)

**Updated:** 2026-12-07  
**Cluster:** Dual Apple M5 Ultra Mac Studios (`bottom` + `mac-rank1`, `1,024 GiB` / `1.000 TiB` pooled RAM, `<= 440 GiB/node` operational wired budget, `4 × TB5 RoCEv2 UC RDMA` rails: `rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4`)  
**Models Proven Above 1 TB Pooled RAM:**
- **`Muse-Spark-Open-816B-A42B`** (`muse-spark-bf16`): `1.644 TB` (`1,531.4 GiB`) unquantized native BF16 — Text, Image, Audio, Video (`--ctx 131072`) → **`2.45 tok/s` decode (`2.77` peak, `6.09×` CLI / `3.40×` HTTP speedup)**, **`48.18 tok/s` prefill** (`~168 tok/s` @ 10K video), **`100%` greedy & logit parity (`mean_kld = 0.0`)**.
- **`Kimi-K3.1-Pro`** (`kimi-k3.1-pro`): `1.561 TB` (`1,454.0 GiB`) native MXFP4 routed experts + BF16 KDA/DSA/MoonViT-V2 — Text, Image (`--ctx 65536`) → **`1.60 tok/s` decode (`1.78` peak, `1.79×` CLI speedup)**, **`26.35 tok/s` prefill (`1.84×` CLI / `1.47×` HTTP speedup)**.

---

## Part 1 — Key Hardware, Engine & Model Learnings

### 1.1 Tiered Unified Memory + NVMe Physics (>1 TB Models on 1 TiB Pooled RAM)
- **Belady Cyclic Thrashing Kills Naive Global Caches:** With a global unstratified LFU expert cache (`246–253 GiB/node`), a single `512`-token prefill sweeps nearly all `62`–`92` layers (`>7,000` distinct experts/rank) through `~2,700` RAM slots—evicting Layers `0..37` before Decode Token 1 even starts (`0.40–0.72 tok/s`, `75.6 TB` SSD churn over 6 runs).
- **Layer-Stratified Tier-1 + Stream-Through Prefill Solved Thrashing (`+119%` single-step jump):** Partitioning Tier-1 evenly across layers (`~61–64` pinned/warm slots per layer on Muse-Spark, `~230` per layer on Kimi), pre-warming hot experts in parallel at boot (`~27s` at `14+ GB/s`), and streaming cold prefill misses through a bounded `conveyor` (with global unpinned spill fallback) prevented prefill from polluting the decode working set and cut SSD reads by **92.4%** (`75.6 TB -> 5.78 TB`).
- **Saturating Internal Apple NVMe (`14.8–15.3 GB/s` per node) Requires Sub-Expert Parallel Queue Depth:** Single-threaded `2 MiB` bounce-buffered reads + mutex-held `96 MiB` CPU `@memcpy` capped effective NVMe throughput at `~3.5 GB/s`. Switching to **direct-to-Tier-1 zero-copy `16 KiB`-aligned `F_NOCACHE` `pread`** striped across **6 parallel `16 MiB` sub-expert tasks** on a 16-thread storage pool lifted single-miss effective bandwidth to `14.8 GB/s`.
- **Confidence-Filtered Cross-Layer Lookahead Beats Blind Lookahead:** Predicting Layer `l+1` router top-K from Layer `l`'s post-attention stream overlaps NVMe `pread` with Layer `l` MoE + RDMA + Layer `l+1` Attention without changing math (100% lossless). Filtering speculative prefetches to the **top-3 highest-confidence** cold experts cut wasted speculative SSD reads by **34%** and improved both decode (`2.28 -> 2.45 tok/s`) and prefill (`40.2 -> 48.2 tok/s`).

### 1.2 Apple TB5 `libibverbs` / `librdma.dylib` Hardware Quirks
- **Hard 3-WR Receive Queue Ceiling per UC QP:** Apple's `librdma.dylib` (`IBV_QPT_UC`) rejects the 3rd simultaneous `ibv_post_recv` WR on a single rail with `rc = -12` (`-ENOMEM`). Any collective wave must cap per-rail in-flight chunks to **`<= 2 × 1 MiB` WRs/rail** (`max_exchange_wave_bytes = min(slot_bytes, num_rails * 2 MiB)`), which makes transfers resilient across `1, 2, 3,` or `4` active TB5 rails.
- **`ctrl_cq` Single-WC Polling & Bounded Bootstrap:** Polling multiple control WCs in one `ibv_poll_cq` call without per-WC RX slot reposting silently leaks control credits under rapid barrier bursts; polling `1` WC at a time with immediate `ctrl_post_rx_slot` + `30s` `poll()` timeouts on `tcp_bootstrap` `accept()` eliminated hangs and credit starvation.
- **4-Rail `/30` Subnet Pairing Scales Cleanly:** Striping across all 4 TB5 rails (`rdma_en2`, `rdma_en13`, `rdma_en3`, `rdma_en4`) balanced traffic to the byte (`2.14 GB × 4` on Muse-Spark; `1.88 GB × 4` on Kimi), though per-collective latency (`~0.89–1.18 ms/op` across `124–210` ops/tok) shows synchronization/doorbell overhead—not wire bandwidth—is now the primary RDMA bottleneck.

### 1.3 Metal 4.1 `MTLResidencySet`, NAX Kernels & Numerical Parity
- **Immediate `commitResidency()` on Arena Teardown Is Mandatory:** `MTLResidencySet.removeAllocation` only marks residency dirty; `GpuArena.deinit` must call `commitResidency()` immediately or multi-GiB temporary layer-wise prefill slabs stay wired in IOGPU memory after long multimodal prefills.
- **Split-K FlashDecode Tradeoff on Sliding-Window Layers:** Running 2-pass `flash_decode_splitk` at short contexts (`eff_len >= 512`) altered FP32 tree-reduction rounding enough to flip greedy tie-breaks on `4.2K–10K` multimodal prompts while adding `62` extra GPU barriers/token on `8,192`-window SWA layers. Raising the split-K threshold to `16,384` restored **100% (`7/7`) bit-exact greedy parity** across all modalities while keeping long-context (`42.7K–55.7K`) decode fast.
- **Small-Batch Dispatch Regime (`B = 1..16` vs `B >= 32`):** Metal 4.1 `BM = 32` NAX matrix tiles waste up to `97%` of rows during `B = 1` decode and small-batch routed MoE buckets; specialized scalar-register `gemv_bf16` (no stack-spilled `acc[8]` arrays) and `B <= 16` SIMT MoE kernels significantly outperformed tiled GEMM at low batch sizes.

### 1.4 Model & Evaluation Learnings from Gateway + `gbench`
- **Thinking-Budget Starvation When `max_tokens` Is Small:** Reasoning-first defaults (`default_effort = "xhigh"` on Muse-Spark, `"max"` on Kimi) spend `300–2,000+` tokens inside `<think>...</think>`. When a caller or benchmark passes `max_tokens = 128..512` (e.g., `gbench` Golden Set `safety_boundary` on Kimi at `max_tokens = 512`), the model exhausts `max_tokens` mid-thought and returns empty `content: ""` despite reasoning safely internally.
- **`Kimi-K3.1-Pro` High-Res `MoonViT-V2` Token Count vs Gated-DSA `index_topk = 2048`:** Kimi's `preprocessor_config.json` allows up to `16,384+` merged visual tokens (`in_patch_limit = 65536`), which matches MLX `MoonViT-V2` features (`cos > 0.985`), **but** Kimi's 24 Gated-DSA attention layers only attend to `index_topk = 2,048` tokens per head/query. On high-resolution desktop UI screenshots (`screenspot`) or 50MP photos (`8640×5760` → `16,485` tokens), up to **`87.6%` of visual patches are sparse-pruned per layer** and prefill takes `~6–8 min/sample`.
- **Full-Vocab Nucleus Sampling Matters on Kimi:** Kimi's official `temperature = 1.0, top_p = 0.95, top_k = 0` distribution spreads probability mass beyond per-rank Top-64 logits; adding `eval_mode = 2` full-`163,840`-vocab `allGather` avoided artificial tail truncation.
- **`gbench` Harness Blockquote Extraction False Negative:** `muse-spark-bf16` scored `15/16` (`93.75%`) on Golden Set; its sole miss (`code_canonical`) emitted valid Python followed by a Markdown blockquote `> ```python` tip, and `gbench` concatenated the literal `> ` prefix into `exec()`.

---

## Part 2 — Prioritized Next Steps

### P0 — High-Impact Throughput Multipliers (Biggest Remaining Gap to Roofline)

- [ ] **1. Lossless Speculative Decoding (`src/speculative.zig`) for Both Models (`2–3×` Decode Speedup Target)**
  - **Why:** Single-token decode reads `5–11 GB` from NVMe per token; verifying $K = 4..6$ draft tokens in one target forward pass amortizes every NVMe `pread` and Tier-0 dense weight sweep across all accepted tokens (`THEORY.md` projects **`4.5–6.6 tok/s`** on `Muse-Spark-Open-816B-A42B` and **`3.0–3.8 tok/s`** on `Kimi-K3.1-Pro` with zero quality degradation).
  - **Action (`Muse-Spark`):** Load/wire the `DFlash2` draft head (or lightweight RAM-resident draft model) into `src/speculative.zig` and verify $K$ tokens in parallel using batched BF16 target forward + rejection sampling (`100%` target distribution equivalence).
  - **Action (`Kimi-K3.1-Pro`):** Implement **Tier-1-Only Self-Speculation** (draft $K = 3..4$ steps substituting/renormalizing over already-resident Tier-1 experts in `< 80 ms/step` with zero NVMe waits, while firing async NVMe prefetches for the true routed experts needed by the exact batch-$K$ target verification pass).

- [ ] **2. Resolution-Aware `MoonViT-V2` Smart Resize (`max_image_tokens <= 2048`) & Grounding Audit for `Kimi-K3.1-Pro`**
  - **Why:** Aligning default merged image token count (`<= 2,048` tokens, ~`1,536–2,048 px` longest edge) with Gated-DSA's `index_topk = 2048` prevents `87%` sparse-attention patch pruning on UI screenshots (`screenspot`) and high-MP photos while cutting image prefill time by **`8–15×`**.
  - **Action:** Support OpenAI `image_url.detail` (`"auto"` → cap `<= 2,048` merged tokens; `"low"` → `<= 512`; `"high"` → full `in_patch_limit = 65536`) in `src/models/kimi_k3/vision.zig` & `src/server.zig`, and verify `ScreenSpot-v2` bounding-box/point coordinate normalization (`[0, 1]` vs `[0, 1000]` vs pixel coordinates) under thinking and non-thinking modes.

- [ ] **3. Sub-Millisecond RDMA Collectives (`1.18 ms/op -> < 0.20 ms/op`)**
  - **Why:** `Muse-Spark` runs `124` AllReduces/tok (`~146 ms/tok` overhead) and `Kimi` runs `186–210` ops/tok (`~185 ms/tok` overhead), even though 8–14 KB payloads take `< 15 µs` on the wire across 4 TB5 rails.
  - **Action:** Replace redundant `ctrl_qp` pre-exchange barriers on fixed-sequence decode collectives with credit-tracked UC immediate completions (`IBV_WC_RECV_RDMA_WITH_IMM` / sequence tags), use adaptive `~50 µs` hybrid spin-then-poll CQ waits during active decode, and overlap Kimi's local TP=2 `shared_experts` Metal compute with remote EP=2 routed-expert execution.

---

### P1 — Engine Kernel, Caching & Production Serving Improvements

- [ ] **4. Fused Metal 4.1 MXFP4 (`E2M1` + `E8M0`) MoE Kernels for `Kimi-K3.1-Pro`**
  - **Why:** Kimi dispatches `16` routed experts across `92` layers (`1,472` expert invocations/token) plus `78 GB/rank` of dense/shared weights.
  - **Action:** Fuse `top_k = 16` expert gather + register-level MXFP4 `group_size=32` `E2M1×E8M0` dequantization + `SiTU-GLU` (`beta1=4.0, beta2=25.0`) + `routed_expert_up_proj` accumulation into fewer Metal dispatches (`metal/kernels_kimi.metal`), cutting GPU launch overhead and intermediate DRAM traffic.

- [ ] **5. Persistent Empirical Hot-Expert Profile Across Restarts + 2-Layer Kimi Lookahead**
  - **Why:** Current startup pre-warm uses static router-bias / uniform heuristics (`89.9%` hit rate on Muse-Spark, `71.7%` on Kimi). Real language/code/vision traffic exhibits strong Zipfian expert skew across layers.
  - **Action:** Persist per-layer `u64` expert activation histograms (`logs/<model>_expert_profile.bin`) on clean `./mr stop` and seed `TierBank` startup pre-warming from observed hit frequencies; extend Kimi's lookahead prefetch from `l+1` to `(l+1, l+2)` top-confidence cold experts to hide more of Kimi's `~417` NVMe misses/tok behind its `78.7 ms` dense compute window.

- [ ] **6. Adaptive Thinking-Budget Guard (`max_thinking_tokens`) for Low-`max_tokens` Calls**
  - **Why:** Prevents empty `content: ""` responses when clients or eval suites send `max_tokens <= 1024` without disabling reasoning (`kimi-k3.1-pro` `safety_boundary`, `extractive VQA`, short JSON/classification calls).
  - **Action:** When `thinking` is enabled and `max_tokens` is finite, cap thinking generation to `floor(max_tokens * 0.70)` (unless explicitly overridden via `max_thinking_tokens`), gracefully inject the closing thought delimiter, and reserve the remaining `>= 30%` budget for visible `content` / tool calls.

- [ ] **7. Chunked Prefill Scheduling & Fast Cooperative Abort Across Ranks**
  - **Why:** Today a `55K`-token prefill holds the distributed engine mutex for `~520s` before queued (`max_concurrency = 4`) requests or mid-prefill client disconnects take effect.
  - **Action:** Slice prefills `> 2,048` tokens into `512`–`1,024`-token scheduling quanta in `src/server.zig` / `engine*.zig`, check socket disconnect (`EPOLLHUP` / `EV_EOF`) at every layer/chunk boundary via a 1-word Rank-0→Rank-1 abort flag, and interleave active decode tokens between prefill chunks for bounded tail TTFT.

- [ ] **8. Media Embedding Cache by Content Hash (`SHA-256`)**
  - **Why:** Multi-turn image/audio/video chats currently re-decode and re-run Vision/Audio encoders (`3.6s` on `face.jpeg`, `4.0s` on 76-frame video) on every turn before hitting `RadixCache` prefix KV reuse.
  - **Action:** Add a bounded (`~2 GiB`) LRU media-feature cache keyed by `(model_id, sha256(media_bytes), preprocess_params)` on Rank 0 so turn-2+ multimodal requests hit `RadixCache` directly in `< 250 ms`.

---

### P2 — Long-Context Scaling, Gateway Observability & Benchmark Follow-Up

- [ ] **9. Optional `FP8` / `Q8_0` KV Cache Mode for `256K–1M` Context Within `<= 440 GiB/node`**
  - **Why:** Both models natively support `1,048,576` (`1M`) tokens, and `Muse-Spark` / `Kimi` are currently defaulted to `131,072` / `65,536` in BF16 KV so KV slabs don't cannibalize the `348–376 GiB/node` Tier-1 expert RAM bank.
  - **Action:** Add `--kv-dtype fp8` (gated by `verify_quality.py` KLD `< 0.005` and 128K+ needle-in-a-haystack verification), doubling/quadrupling usable context (`262K–512K+`) with zero reduction in Tier-1 expert residency.

- [ ] **10. Gateway Cluster Telemetry Passthrough & Soak Endurance Suite**
  - **Why:** `muse-spark-bf16` exposes rich per-rail RDMA, Tier-1 hit rate, NVMe read bytes, and per-node wired memory via `/v1/cluster/telemetry`, which Gateway (`:8090`) does not yet surface in `/gateway/status`.
  - **Action:** Poll/attach backend `/v1/cluster/telemetry` into Gateway's status view for `multi_mac = true` Magnitude backends, and add a 4-hour mixed multimodal + hot-switch + `c=4` concurrency soak script (`tools/soak_cluster.py`).

- [ ] **11. Resume Full `gbench` Tier 2 & Tier 3 Leaderboard Runs After P0 Lands**
  - **Why:** All completed `gbench` results are preserved on disk (`Tier 1` complete for both models; `Tier 2` `4/15` complete for `kimi-k3.1-pro` at `70.9%` avg), and `--skip-existing` resumes cleanly without repeating finished suites.
  - **Action:** Fix `gbench`'s Markdown blockquote `> ```python` extractor in `code_canonical`, land P0.1 (speculative decoding), P0.2 (`max_image_tokens <= 2048`), and P1.6 (adaptive thinking budget), then resume `local/run-evals.sh kimi-k3.1-pro`, `local/run-evals.sh muse-spark-bf16`, and `local/run-evals-full.sh`.
