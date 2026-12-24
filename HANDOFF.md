# `muse_spark_bf16` Completion & Architecture Reference

**Timestamp:** 2026-12-07T07:38:00Z  
**Project Directory:** `.`  
**Status:** **ALL MILESTONES & PHASES COMPLETE & LIVE-VERIFIED** (M1, M2A, M2B, M2C, M3 `Muse-Spark-Open-816B-A42B` Optimization, Phase 2 `Kimi-K3.1-Pro` Multimodal + Optimization, Phase 3 `gateway` Integration).  
**Build & Offline Tests:**
- `zig build -Doptimize=ReleaseFast && zig build test --summary all`: **52/52 Zig unit tests passed**
- `uv run pytest tests/test_acceptance_suite.py`: **10/10 offline tests passed** (**13/13** with `MAGNITUDE_RDMA_LIVE=1`)
- `gateway`: `.venv/bin/python -m unittest discover -s tests -v`: **101/101 tests passed**

---

## 1. Cluster Hardware Topology (4 TB5 RDMA Rails Active)

| Property | Rank 0 (`bottom`, Coordinator) | Rank 1 (`mac-rank1`, Worker) |
|---|---|---|
| **Chip / RAM** | Apple M5 Ultra, **512 GiB** (`iogpu.wired_limit_mb=500000`) | Apple M5 Ultra, **512 GiB** (`iogpu.wired_limit_mb=500000`) |
| **Pooled RAM** | **1.000 TiB** (`1,099,511,627,776 B`) | Per-node hard cap: **`<= 440.0 GiB`**, `swap < 1 GiB` |
| **TB5 RDMA Rail 0** | `en2` / `rdma_en2` (`192.168.0.13/30`) | `en2` / `rdma_en2` (`192.168.0.14/30`) |
| **TB5 RDMA Rail 1** | `en13` / `rdma_en13` (`192.168.0.1/30`) | `en13` / `rdma_en13` (`192.168.0.2/30`) |
| **TB5 RDMA Rail 2** | `en3` / `rdma_en3` (`192.168.0.9/30`) | `en3` / `rdma_en3` (`192.168.0.10/30`) |
| **TB5 RDMA Rail 3** | `en4` / `rdma_en4` (`192.168.0.5/30`) | `en4` / `rdma_en4` (`192.168.0.6/30`) |

---

## 2. Verified Models (> 1 TiB Pooled RAM Each)

### A. `Muse-Spark-Open-816B-A42B` (Native Unquantized `bfloat16`, `1.644 TB`)
- **Footprint Reconciliation (`tools/verify_footprint.py` -> `"ok": true`):**
  - `model_tensor_bytes = 1,644,333,137,920` (`65/65` shards, `2,000` tensors; `46,605,303,808` non-expert + `2 × 798,863,917,056` EP=2 expert partitions).
- **Modalities (`12/12 PASS` in `tools/test_modalities.py --strict-responses`):**
  - `["text", "image", "audio", "video"]` + `<atem:function_calls>` OpenAI `tool_calls` + `/v1/chat/completions` + `/v1/responses` (JSON + SSE).
- **Milestone 3 Quality-Preserving Optimization (`results/optimized_bench.json`, `best-config.json`, `THEORY.md`, `PLAN.md`, `ledger.jsonl`):**
  - `decode_tok_s`: **`2.447 tok/s` median (`2.765 tok/s` peak)** vs `0.719 tok/s` live 6-prompt baseline (**`3.405x` speedup**, `6.09x` vs single-shot M2A cold `0.402 tok/s`).
  - `prefill_tok_s`: **`48.182 tok/s`** (`1.919x` vs `25.111 tok/s`), `ttft_ms`: **`18,845.40 ms`** (`-47.9%`), `ssd_bytes_read`: **`-92.4%`** (`75.61 TB -> 5.78 TB`).
  - Peak node wired: **`423.366 GiB <= 440.0 GiB`**, `swap = 173 MiB < 1 GiB`.
  - Quality gate (`tools/verify_quality.py` -> `"ok": true`): **bit-for-bit `0.0` KLD / `0.0` max_abs_diff** vs `results/baseline/logits.bin`, and **64/64 (100%) Top-1 & Top-5, `mean_kld = 0.00643 < 0.01`** vs external reference BF16 logits.

### B. `Kimi-K3.1-Pro` (Native `mxfp4_bf16` 2.8T / A104B, `1.561 TB`)
- **Architecture (`src/models/kimi_k3/{chat_xtml,vision,engine_kimi}.zig`, `metal/kernels_kimi.metal`):**
  - 93 layers (`hidden=7168`, `vocab=163,840`, `AttnRes block=12`): 69 KDA recurrent delta-rule layers + 24 Gated-DSA NoPE MLA layers with Top-2048 Sparse Indexer + Layer 0 Dense SiTU-GLU + 92 Latent MoE layers (`896` MXFP4 `group_size=32` routed experts, `top_k=16`, `448` experts/rank + BF16 shared experts) + Rank 0 `MoonViT-V2` (27 blocks, Metal 4.1 NAX FlashAttention) + `PatchMergerV2` + `tiktoken.model` BPE (`100%` bit-exact Python parity) + XTML chat template & streaming tool-call parser.
- **Footprint Reconciliation (`tools/verify_footprint.py` -> `"ok": true`):**
  - `model_tensor_bytes = 1,561,217,377,280` (`96/96` shards, `497,340` tensors; `114,761,311,232` non-expert + `2 × 723,228,033,024` EP=2 expert partitions).
- **Modalities (`12/12 PASS` in `tools/test_modalities.py --strict-responses`, `results/kimi_modalities_report.json`):**
  - `["text", "image"]` (verified on 50MP `8640×5760` `face.jpeg` = `16,598` prompt tokens exercising layer-wise long prefill + Top-2048 Sparse DSA Indexer!), XTML `<tools><call>` OpenAI `tool_calls`, `reasoning_effort=high`, `/v1/chat/completions` + `/v1/responses` (JSON + SSE), and HTTP `400` rejection on unsupported audio/video.
- **Quality-Preserving Optimization (`results/kimi_baseline_bench.json` -> `results/kimi_optimized_bench.json`, `bench_ab.py` `"accepted": true`):**
  - 4-rail TB5 RDMA + `324 GiB/rank` router-bias stratified Tier-1 prewarm + `512`-slot stream-through Conveyor + 6-way `16 KiB`-aligned sub-expert NVMe striping + fused command buffers + Top-6 cross-layer lookahead + KDA-snapshot-safe Prefix Caching:
  - Live 6-prompt panel: `decode_tok_s` **`1.491 -> 1.601 tok/s` (`1.779 tok/s` peak)**, `prefill_tok_s` **`17.880 -> 26.348 tok/s` (`1.474x`)**, `ttft_ms` **`25,951.47 -> 17,610.61 ms` (`-32.1%`)**, `expert_hit_rate` **`49.66% -> 71.74%`**, `ssd_bytes_read` **`-32.9%`**.
  - CLI 512+32 benchmark (`kimi_baseline_cli_bench.json` -> `kimi_optimized_cli_bench.json`): `decode_tok_s` **`0.894 -> 1.240 tok/s` (`1.387x`)**, `prefill_tok_s` **`14.357 -> 24.688 tok/s` (`1.720x`)**, **100% bit-identical greedy `sample_output`**.
  - KDA + MLA Prefix Cache reuse: **`20,440 ms -> 3,186 ms` (`6.42x` speedup, `514/515` `cached_tokens`, 100% exact greedy parity)**.
  - Peak node wired: **`406.13 GiB <= 440.0 GiB`**, `swap = 173 MiB < 1 GiB`.

---

## 3. `gateway` Integration (Phase 3 — `12/12 PASS` in `tools/test_gateway_e2e.py`)

- Added `[backends.magnitude-muse-bf16]`, `[backends.magnitude-kimi-k31]`, `[[models]] id = "muse-spark-bf16"`, and `[[models]] id = "kimi-k3.1-pro"` to `cluster.toml` + `SKIP_CONFLICT_CHECK=1` & Rank 1 path translation in `./mr`.
- Verified `101/101` gateway `pytest` tests (`tests/test_dual_slot.py` updated for 13 dual-Mac distributed models), `./gw restart && ./gw rescan`, `available: true` on `["bottom", "tops"]`, cold auto-launch of `muse-spark-bf16` (SSE + image + audio + video + `/v1/responses`), pre-load HTTP `400` audio modality guard on `kimi-k3.1-pro` without evicting `muse-spark-bf16`, live hot-switch `muse-spark-bf16 -> kimi-k3.1-pro` (SSE + alias `kimi-k3.1` tool calling + image + `/v1/responses`), and `./gw unload` releasing 100% of GPU memory with zero leaked processes on either Mac Studio (`results/gateway_e2e_report.json`).
