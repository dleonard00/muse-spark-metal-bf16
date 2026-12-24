# `PLAN.md` — Milestone 3 & Phase 2 Inference Hill-Climb Log

Follows `$HOME/ai/.agents/skills/inference-optimisation/SKILL.md` strictly:
- Ceilings computed first in `THEORY.md` and `configs/ceiling.json`.
- One lever per experiment, with its own config in `configs/` and `Control -> Candidate -> Control` (`>= 6` decode samples on fixed 6-prompt panel via `tools/bench_ab.py`, medians reported).
- Hard invariants on every run: `<= 440 GiB/node` wired memory (`tools/mem_macos.sh` + `tools/verify_footprint.py`), `swap < 1 GiB`, native `bfloat16` precision (`Muse-Spark-Open-816B-A42B`), greedy `T=0.0` equivalence + `MSLG` v1 KLD parity (`tools/verify_quality.py`).

## Baseline Diagnosis (from `results/baseline_bench.json` & Live M2C Telemetry)
- **Locked M2A CLI `bench` (`512` prefill + `64` decode, cold start):**
  - `prefill_tok_s = 14.074`, `ttft_ms = 36,386.9 ms`, `decode_tok_s = 0.402`, `ssd_bytes_read = 1,376.8 GiB`, `rank0_peak_wired = 281.4 GiB`, `rank1_peak_wired = 280.7 GiB`.
- **Live M2C HTTP Server Telemetry:**
  - `decode_tok_s = 0.523`, `evictions = 249,086`, `prefetch_hits = 252,881` (`25.6 TB` SSD read).
- **Identified Root Bottlenecks (ordered by `ceiling gap × likelihood`):**
  1. **L1 — 4-Rail TB5 RDMA (`rdma_en2,rdma_en13,rdma_en3,rdma_en4`) + Parallel GCD NEON F32/BF16 AllReduce + Subnet-Matched QP Pairing:** Currently hardcoded `MAX_RAILS = 2`, leaving 2 active TB5 links unused and running single-threaded F32 reduction on `o_proj`.
  2. **L2 — Expanded `~388 GiB/node` Layer-Stratified Tier-1 Bank + Parallel Startup Pre-Warm + Zero-Copy Direct-to-Tier1 `F_NOCACHE` I/O + Prefill Stream-Through:**
     - `metal_safe_cap = 280 GiB` leaves `~145 GiB/node` below our `440 GiB/node` budget unused (`33%` vs `52%` expert residency), and `num_storage_threads = 4` under-utilizes the 16-way NVMe controller.
     - Global unstratified LFU + cold-start empty slabs cause a 512-token prefill to sweep all 62 layers (`~7,130` experts/rank) through `2,699` slots, evicting Layers `0..37` before Decode Token 1 begins (**Belady cyclic thrashing**).
     - `getOrStage` holds `bank.mu` across a single-threaded `96 MiB` CPU `@memcpy` from `conveyor_buf` to `tier1_slots`, and `safetensors.preadAll` bounces through `2 MiB` chunks (`48` syscalls/expert).
  3. **L3 — Cross-Layer Lookahead Router Prefetching + Small-Batch MoE Dispatch (`B <= 128`) & Scalar-Register GEMV (`gemv_bf16`):**
     - Overlap Layer `l` MoE + RDMA + Layer `l+1` Attention with async `StorageThreadPool` `pread` of Layer `l+1` predicted experts (`pre_ffn_norm` + `router` on Layer `l` post-attn stream; 100% lossless since Layer `l+1` still runs its exact router).
     - Fix `stripe_tile_id` on `moe_ep_prefill_*`, avoid `BM=32` NAX tile waste on `B <= 64`, and hoist `acc[8]` stack-spilling arrays in `gemv_bf16` / `gemv_bf16_to_f32` / `lm_head_sharded_bf16`.
  4. **L4 — Prefix `RadixCache` (`cached_tokens > 0` for shared prefixes / multi-turn):**
     - Reuse KV blocks across turns/shared system prompts without re-prefilling.

---

## Experiment Log

| Step | Config | Lever Changed | `decode_tok_s` (median, `n=6`) | `prefill_tok_s` | `ttft_ms` | `mem_peak_gib` | SSD Read (`6`-run) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Control 0** | `configs/baseline.json` (`ctrl0_baseline`) | Baseline M2C (2 RDMA rails `rdma_en13,rdma_en4`, `246 GiB` unstratified LFU Tier-1, 4 storage threads, `2 MiB` bounce, CPU `96 MiB` `@memcpy`) | **0.719** | **25.111** | **36,159.66** | 291.219 | 75.61 TB | Locked baseline |
| **Exp 1 (L1)** | `configs/exp1_4rail.json` (`exp1_4rail`) | 4-rail TB5 RDMA (`rdma_en2,rdma_en13,rdma_en3,rdma_en4`) + `/30` subnet QP pairing + even 4-rail chunk partitioning + 8-way GCD NEON `f32` AllReduce | **0.814** (`+13.2%`) | **26.127** (`+4.0%`) | **34,752.96** (`-3.9%`) | 291.215 | 14.60 TB | **ACCEPTED** |
| **Exp 2 (L2)** | `configs/exp2_tierbank.json` (`exp2_tierbank`) | `360 GiB/node` layer-stratified Tier-1 (`3,840` slots/rank, `61–62`/layer) + 16-thread router-bias startup prewarm + direct-to-Tier1 zero-copy `F_NOCACHE` `pread` (`8 MiB` bounce) + `80`-slot prefill stream-through | **1.786** (`2.48x` base, `+119.4%`) | **37.623** (`1.50x` base) | **24,134.07** (`-33.3%`) | 409.608 | 7.57 TB | **ACCEPTED** |
| **Exp 3 (L3)** | `configs/exp3_substripe_lookahead.json` (`exp3_substripe_lookahead`) | 6-way `16 MiB` sub-expert NVMe striping (`14.8 GB/s` single-miss queue depth) + `376 GiB/node` Tier-1 (`4,010` slots/rank, `90.3%` hit rate) + `b_cnt==1` scalar-register GEMV + `B<=16` SIMT MoE + cross-layer `l+1` lookahead | **2.282** (`3.17x` base, `+27.8%`) | **40.214** (`1.60x` base) | **22,579.13** (`-37.6%`) | 425.562 | 8.76 TB | **ACCEPTED** |
| **Exp 4 (L4)** | `configs/exp4_top3_lookahead_prefix_kv.json` (`exp4_top3_lookahead_prefix_kv`) | Top-3 highest-confidence cross-layer lookahead filter (`-34%` speculative NVMe reads) + SWA-safe exact Prefix KV Caching (`>= 16` shared prefix tokens, `cached_tokens` telemetry) | **2.447** (**`3.40x` base**, peak `2.765`) | **48.182** (**`1.92x` base**, `+19.8%`) | **18,845.40** (**`-47.9%` base**) | 425.576 (`<= 440`) | **5.78 TB** (`-92.4%`) | **ACCEPTED (WINNER -> `best-config.json`)** |
