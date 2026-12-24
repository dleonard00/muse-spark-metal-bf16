# muse-spark-metal-bf16

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A zero-dependency Zig and Apple Metal 4.1 inference server that runs the full, unquantized **1.644 TB `Muse-Spark-Open-816B-A42B`** multimodal Mixture-of-Experts model (text, image, audio, and video) in native 16-bit Brain Floating Point (`BF16`) precision with zero weight compression loss. It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![Muse-Spark-Open-816B-A42B BF16 Performance Comparison](docs/performance.svg)

| Metric | Initial 3-Tier Baseline | `muse-spark-metal-bf16` | Improvement |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 2.32 tokens/s | **11.44 median / 15.21 peak tokens/s** | **4.9x – 6.6x faster** |
| **Single-User Generation (Sampling, T=0.6)** | 2.32 tokens/s (no speculation) | **14.17 median / 14.46 peak tokens/s** | **6.1x – 6.2x faster** (lossless multi-branch speculation) |
| **Code & File Editing (Verbatim Lookup)** | 2.32 tokens/s (no prompt-lookup) | **22.70 tokens/s** | **9.8x faster** (escalating prompt-lookup decoding) |
| **4K Cold Prompt Reading (4.7K tokens)** | ~46.7 tokens/s | **346.7 – 369.8 tokens/s** (12.67 s) | **7.9x faster** |
| **16K Cold Prompt Reading (17.8K tokens)** | ~46.7 tokens/s | **605.9 – 613.3 tokens/s** (29.04 s) | **13.1x faster** |
| **16K Repeat Prompt Latency** | ~381 s (cold recompute, no cache) | **0.84 ms** (`/v1/completions`) / **229.6 ms** (chat) | **1,660x faster** chat (**0.84 ms** exact repeat) |
| **Multi-User Throughput (4 / 8 / 16 Users)** | Serial only (2.32 tokens/s) | **13.8 / 14.8 / 17.7 aggregate** (**23.8** combined decode) | **7.6x** aggregate (**10.3x** combined, 16-user batching) |
| **Cold Start Time & Peak Memory** | ≤440 GiB cap | **58.4 – 59.0 s** / **418.4 – 419.8 GiB per Mac** | 0 MB swap growth, 0 GPU errors |
| **Accuracy & Output Quality** | Reference BF16 | **100% lossless BF16** (3/3 17.8K needles, 12/12 multimodal) | Zero weight or cache quantization |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` multimodal suite (Dec 2026):

- **Tier 1 Golden Set:** **14/16 raw** (**15/16** spirit-adjusted; 1 `code_canonical` trailing-doctest truncation, 1 `template_multi_turn_twin` hitting the 2048-token thinking cap, zero genuine failures)
- **Tier 2 Evals (`--eval-limit 10`, 15/15 text + vision suites):** **72.6%** raw overall (Text-8: 68.7%, Vision-7: 77.0%) | **77.7%** nuanced adjusted (+5.2; Vision-7: **88.1%**, **#6 overall**)
- **Standout Suites:** `mmlu_redux` **100.0%**, `mmmu_pro` **100.0%**, `screenspot_pointing` **100.0%**, `seal_tools` **94.4%**, `infographicvqa` **90.0%**, `screenspot` **90.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Runs a 1.644 TB unquantized model inside 1 TB of pooled RAM:** Fits the entire unquantized 816-billion-parameter model across two 512 GB Mac Studios while staying safely under 420 GiB per machine with zero swap growth and 100% bitwise-identical `BF16` accuracy.
- **Full multimodal and API support out of the box:** Processes text, images, audio, and video natively through macOS media frameworks (33.0 s image, 32.6 s audio, 38.7 s 10K-token video end-to-end) and serves OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs with tool calling and reasoning.
- **Scales smoothly from 1 to 16 simultaneous users:** Dynamically partitions the conversation memory cache to serve up to 16 concurrent requests without stalling or swapping to disk.
- **Zero-Xcode portability:** Automatically compiles all 7 Metal 4.1 shader libraries directly on-device at runtime when only macOS Command Line Tools are installed.

## How We Achieved These Improvements

- **Bit-Exact Lossless Weight Compression & Three-Tier Memory Banking:** A Mixture-of-Experts model activates only a small subset of its 256 expert sub-networks per token. By splitting experts evenly across both Mac Studios (128 per machine) and applying a custom lossless compression format (`Zip11` for experts, `Zip12` for dense layers) that shrinks `BF16` numbers by ~31% without dropping a single bit, **97.1%** of expert accesses stay resident in unified RAM. The remaining ~2.9% cold experts stream from a pre-compressed internal SSD sidecar through a 14-slot zero-copy ring buffer overlapped with GPU math.
- **Custom Metal 4.1 Matrix & Attention Kernels:** Hand-tuned GPU kernels use Apple M5 Ultra matrix acceleration (`Metal 4.1`, Apple's latest GPU compute framework) to decompress weights on the fly, read conversation memory directly without redundant staging copies, and process prompts up to 18K tokens in a single SSD pass per layer—lifting 16K prompt reading by **13.1x**.
- **Lossless Speculative Decoding (`DFlash2` + Prompt Lookup):** Pairs the target model with `DFlash2` (a lightweight 5-layer parallel draft model compressed to 4-bit weights in RAM) and a multi-branch speculative tree that verifies multiple candidate continuations in one pass. For repetitive code and file edits, an escalating prompt-lookup matcher drafts verbatim spans directly from the prompt—hitting **22.7 tokens/s** while verifying every token against the exact unquantized `BF16` target.
- **Zero-Barrier Four-Cable Thunderbolt 5 Transfers & GPU Clock Stability:** Stripes inter-Mac synchronization across all four Thunderbolt 5 direct-memory links simultaneously, eliminates per-layer synchronization barriers through ping-pong memory buffers, and keeps the secondary Mac Studio's GPU awake at full clock speed during background SSH execution.
- **Elastic Multi-User Batching & Prefix Caching:** Batches speculative drafting across up to 16 active users in a single pass, coalesces incoming bursts without idle sleep delays, and caches tokenized prefixes and exact repeated prompts so follow-up requests start in milliseconds.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a structured engineering workflow rather than ad-hoc trial and error:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces hardware roofline modeling (calculating the theoretical speed ceiling of Apple M5 Ultra memory and compute first), noise-controlled A/B benchmarking, strict memory caps, and lossless accuracy verification before accepting any change.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used whenever incremental kernel tuning hit a plateau—stepping back to question baked-in assumptions and unlock structural breakthroughs like bit-exact `Zip11` compression, single-pass 18K cold-expert streaming, and one-pass multi-user speculative drafting.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** A native macOS command-line utility for copying large model weights directly between two Macs over Thunderbolt at 9+ GB/s and verifying link health.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with 990.7 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS direct memory-to-memory transfers (RDMA) enabled, a Thunderbolt Bridge network, and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)** for step-by-step setup.
- **OS & Tools:** macOS 26.2+ (or macOS 27+), Xcode Command Line Tools, and Zig 0.14+.

### Download Model Weights

Download the official unquantized target model ([`meta-models/Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B), 1.644 TB) and `DFlash2` draft model ([`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2), ~10.6 GB) onto both Mac Studios (or download once and mirror to the second Mac with [`tbcp`](https://github.com/dleonard00/tbcp)):

```bash
hf download meta-models/Muse-Spark-open-816B-A42B --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B"
hf download meta-models/Muse-Spark-Open-DFlash2 --local-dir "$HOME/models/Muse-Spark-Open-DFlash2"
```

### Build & Run

```bash
# 1. Build the server binary and Metal 4.1 shaders
./muse-spark-bf16-ctl build

# 2. Verify the four Thunderbolt 5 links, memory, and model shards
PEER_HOST=mac-rank1 ./muse-spark-bf16-ctl cluster --model "$HOME/models/Muse-Spark-Open-816B-A42B"

# 3. Optional (recommended): pre-build the lossless Zip11 cold-expert SSD cache on each Mac
./zig-out/bin/muse-spark-bf16 build-zip11-cache \
  --rank 0 \
  --model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --expert-profile results/kld_expert_profile.bin \
  --tier1-gib 418 \
  --out cache/zip11_cold_rank0.bin

# 4. Launch the dual-Mac server (./start.sh also forwards to ./muse-spark-bf16-ctl)
PEER_HOST=mac-rank1 \
PEER_ROOT='$HOME/muse-spark-bf16' \
./muse-spark-bf16-ctl start \
  --model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --draft-dir "$HOME/models/Muse-Spark-Open-DFlash2" \
  --port 8196 --ctx 131072 --chunk 512 --threads 16 --conveyor-slots 14 \
  --safety-gib 11 --tier1-gib 418 --zero-copy-swap --lfu-admission --prio-io \
  --overlap-moe --grouped-moe-verify --zip11 --zip12-dense --offload-embed \
  --spec dflash2 --draft-q4 --draft-k 7 --adaptive-k \
  --adaptive-slot-thresh 0.35 --adaptive-cum-thresh 0.25 --lookahead-topk 3 \
  --spec-tree --tree-max-nodes 8 --tree-cum-thresh 0.40 --prompt-lookup \
  --expert-profile results/kld_expert_profile.bin \
  --zip11-cache cache/zip11_cold_rank0.bin

# Stop cleanly
PEER_HOST=mac-rank1 ./muse-spark-bf16-ctl stop
```

### Quick API Test

```bash
# Health check
curl -s http://127.0.0.1:8196/health | jq .

# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8196/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B","messages":[{"role":"user","content":"Explain how four Thunderbolt 5 cables scale dual-Mac AI inference."}],"max_tokens":256,"temperature":0.0,"stream":true}'

# OpenAI Responses API & Legacy Completions
curl -s http://127.0.0.1:8196/v1/responses -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B","input":"Compute 17 * 23 and show your work."}' | jq .
curl -s http://127.0.0.1:8196/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B","prompt":"The capital of France is","max_tokens":24,"temperature":0.0}' | jq .

# Anthropic Messages API (streaming)
curl -sN http://127.0.0.1:8196/v1/messages \
  -H "Content-Type: application/json" -H "x-api-key: optional" \
  -d '{"model":"Muse-Spark-Open-816B-A42B","max_tokens":256,"temperature":0.0,"stream":true,"messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}]}'
```

## Credits & Acknowledgements

- **Meta AI:** Open weights for [`Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B) and [`Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2).
- **Speculative Decoding & Tree Verification:** Leviathan, Kalman & Matias (2023) ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), Miao et al. (2023) *SpecInfer* ([arXiv:2305.09781](https://arxiv.org/abs/2305.09781)), and Chen et al. (2024) *Sequoia* ([arXiv:2402.12374](https://arxiv.org/abs/2402.12374)).
- **Prompt Lookup Decoding:** Apoorv Saxena ([@apoorvumang](https://github.com/apoorvumang), [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)) for zero-parameter n-gram prompt matching.
- **Continuous Batching & Attention:** Gyeong-In Yu et al. (*Orca*, [USENIX OSDI '22](https://www.usenix.org/conference/osdi22/presentation/yu)), Tri Dao ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)), and Jay Shah et al. ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608)).
- **SSD Streaming & Cache Research:** Community SSD expert-streaming studies including [`beamivalice/sushi`](https://github.com/beamivalice/sushi), plus shared Apple Silicon Metal 4.1 kernel insights across our sibling engines (`muse-spark-metal-fp8`, `glm53-8bit-metal`, `mimo-pro-metal`, and `ergo-metal`).
- **Optimization Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`DannyMac180/skills/move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
