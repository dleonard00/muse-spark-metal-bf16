const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const rdma_mod = @import("rdma.zig");
const arena_mod = @import("arena.zig");
const safetensors = @import("safetensors.zig");
const shard_locator = @import("shard_locator.zig");
const tier_bank_mod = @import("tier_bank.zig");
const kernels_mod = @import("kernels.zig");
const kv_cache_mod = @import("kv_cache.zig");
const speculative = @import("speculative.zig");
const bf16_zip12 = @import("bf16_zip12.zig");
const bf16_zip11 = @import("bf16_zip11.zig");
const bf16_zip10 = @import("bf16_zip10.zig");
pub const mm_mod = @import("multimodal.zig");
const tokenizer_mod = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;
const SafetensorsStore = safetensors.SafetensorsStore;
const TensorInfo = safetensors.TensorInfo;
const TierBank = tier_bank_mod.TierBank;
const KernelSet = kernels_mod.KernelSet;
const KvCache = kv_cache_mod.KvCache;

const Timespec = extern struct { tv_sec: i64, tv_nsec: i64 };
extern "c" fn clock_gettime(clk_id: i32, tp: *Timespec) i32;
extern "c" fn pthread_mutex_trylock(mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn usleep(usec: u32) c_int;
const CFile = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*CFile;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *CFile) usize;
extern "c" fn fclose(stream: *CFile) c_int;
const CLOCK_MONOTONIC: i32 = 6;

const MexpHeader = extern struct {
    magic: [4]u8 = .{ 'M', 'E', 'X', 'P' },
    version: u32 = 1,
    num_layers: u32 = constants.NUM_LAYERS,
    num_experts: u32 = constants.NUM_EXPERTS,
};

pub fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

// ============================================================================
// Exact BF16 / Norm / Residual Gate / RoPE Helpers
// ============================================================================

pub inline fn bf16ToF32(b: u16) f32 {
    return kernels_mod.bf16ToF32(b);
}

pub inline fn f32ToBf16(x: f32) u16 {
    return kernels_mod.f32ToBf16(x);
}

/// Zero-centered norm gain transform: `(1.0 + weight.astype(f32)).astype(bf16)`.
pub inline fn normGainBf16(raw_bf16: u16) u16 {
    return f32ToBf16(1.0 + bf16ToF32(raw_bf16));
}

pub const ResidualGateCoeff = struct {
    alpha: f32,
    beta: f32,
};

/// Residual gate coefficients matching `mlx_vlm/models/muse_spark/language.py`:
///   w = gate.astype(f32) / 0.3
///   beta = sigmoid(w)
///   alpha = sqrt(clip(sigmoid(-w) * (1.0 + beta), 1e-3, None))
pub inline fn residualGateCoefficients(gate_bf16: u16) ResidualGateCoeff {
    const w: f32 = bf16ToF32(gate_bf16) / constants.RESIDUAL_GATE_TEMP;
    const beta: f32 = 1.0 / (1.0 + @exp(-w));
    const sig_neg_w: f32 = 1.0 / (1.0 + @exp(w));
    const alpha: f32 = @sqrt(@max(sig_neg_w * (1.0 + beta), constants.RESIDUAL_GATE_EPS));
    return .{ .alpha = alpha, .beta = beta };
}

/// Reorders Q/K projection rows inside each `head_dim`-wide head from HuggingFace
/// split-half layout `(i, i + head_dim/2)` into neighbor-interleaved `(2i, 2i+1)`
/// so Metal `qk_norm_rope_kv_store` uses `simd_shuffle_xor(x, 1)` directly.
pub fn interleaveRopeRows(
    src: []const u8,
    dst: []u8,
    num_rows: usize,
    row_bytes: usize,
    head_dim: usize,
) void {
    constants.assertAlways(num_rows % head_dim == 0, "num_rows must be multiple of head_dim");
    constants.assertEq(usize, src.len, num_rows * row_bytes, "interleave src size");
    constants.assertEq(usize, dst.len, num_rows * row_bytes, "interleave dst size");
    const half = head_dim / 2;
    const num_heads = num_rows / head_dim;
    for (0..num_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const s0 = (base + i) * row_bytes;
            const s1 = (base + half + i) * row_bytes;
            const d0 = (base + 2 * i) * row_bytes;
            const d1 = (base + 2 * i + 1) * row_bytes;
            @memcpy(dst[d0 .. d0 + row_bytes], src[s0 .. s0 + row_bytes]);
            @memcpy(dst[d1 .. d1 + row_bytes], src[s1 .. s1 + row_bytes]);
        }
    }
}

// ============================================================================
// Sampling & Distributed Logit Reduction
// ============================================================================

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 42,
    repetition_penalty: f32 = 1.0,
};

pub const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    pub fn nextF32(self: *SplitMix64) f32 {
        const u = self.nextU64() >> 40; // 24-bit uniform
        return @as(f32, @floatFromInt(u)) / @as(f32, 16777216.0);
    }
};

pub fn greedyArgmaxFromLocalTopK(r0: *const kernels_mod.LocalTopKOutput, r1: *const kernels_mod.LocalTopKOutput) u32 {
    const e0 = r0.entries[0];
    const e1 = r1.entries[0];
    if (e0.logit > e1.logit) return e0.token_id;
    if (e1.logit > e0.logit) return e1.token_id;
    return @min(e0.token_id, e1.token_id);
}

pub fn sampleFromLocalTopK(
    r0: *const kernels_mod.LocalTopKOutput,
    r1: *const kernels_mod.LocalTopKOutput,
    params: SamplingParams,
    rng: *SplitMix64,
) u32 {
    if (params.temperature <= 0.0) {
        return greedyArgmaxFromLocalTopK(r0, r1);
    }

    var merged: [128]kernels_mod.TopKEntry = undefined;
    var n: usize = 0;
    const c0 = @min(@as(usize, r0.count), 64);
    const c1 = @min(@as(usize, r1.count), 64);
    for (0..c0) |i| {
        merged[n] = r0.entries[i];
        n += 1;
    }
    for (0..c1) |i| {
        merged[n] = r1.entries[i];
        n += 1;
    }
    if (n == 0) return constants.EOS_TOKEN_ID_0;

    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    const k_keep: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), n) else @min(@as(usize, 64), n);
    const max_l = merged[0].logit;
    const inv_t = 1.0 / params.temperature;

    var probs: [128]f32 = undefined;
    var sum_p: f32 = 0.0;
    for (0..k_keep) |i| {
        const p = @exp((merged[i].logit - max_l) * inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return merged[0].token_id;
    for (0..k_keep) |i| probs[i] /= sum_p;

    // Top-p nucleus filter
    var nuc_end: usize = k_keep;
    if (params.top_p > 0.0 and params.top_p < 1.0) {
        var cum: f32 = 0.0;
        for (0..k_keep) |i| {
            cum += probs[i];
            if (cum >= params.top_p) {
                nuc_end = i + 1;
                break;
            }
        }
        var nuc_sum: f32 = 0.0;
        for (0..nuc_end) |i| nuc_sum += probs[i];
        if (nuc_sum > 0.0) {
            for (0..nuc_end) |i| probs[i] /= nuc_sum;
        }
    }

    const u = rng.nextF32();
    var acc: f32 = 0.0;
    for (0..nuc_end) |i| {
        acc += probs[i];
        if (u <= acc) return merged[i].token_id;
    }
    return merged[nuc_end - 1].token_id;
}

pub fn sampleFromFullLogits(
    logits_in: []const f32,
    history_tokens: []const u32,
    params: SamplingParams,
    rng: *SplitMix64,
    scratch: []f32,
    indices: []u32,
) u32 {
    constants.assertAlways(logits_in.len <= scratch.len, "scratch >= vocab");
    constants.assertAlways(logits_in.len <= indices.len, "indices >= vocab");
    const V = logits_in.len;
    @memcpy(scratch[0..V], logits_in);

    if (params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) {
        for (history_tokens) |tid| {
            if (tid < V) {
                const v = scratch[tid];
                scratch[tid] = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
            }
        }
    }

    if (params.temperature <= 0.0) {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..V) |i| {
            if (scratch[i] > best_v) {
                best_v = scratch[i];
                best_i = @intCast(i);
            }
        }
        return best_i;
    }

    for (0..V) |i| indices[i] = @intCast(i);
    const k_keep: usize = if (params.top_k > 0 and params.top_k < V) params.top_k else V;

    // Sort top candidates if top_k or top_p is restrictive; fast partial pass if k_keep small
    if (k_keep < V or (params.top_p > 0.0 and params.top_p < 1.0)) {
        std.mem.sort(u32, indices[0..V], scratch, struct {
            fn lessThan(vals: []f32, a: u32, b: u32) bool {
                if (vals[a] != vals[b]) return vals[a] > vals[b];
                return a < b;
            }
        }.lessThan);
    }

    var max_v: f32 = -std.math.inf(f32);
    for (0..k_keep) |i| {
        const v = scratch[indices[i]];
        if (v > max_v) max_v = v;
    }

    const inv_t = 1.0 / params.temperature;
    var sum_p: f64 = 0.0;
    for (0..k_keep) |i| {
        const idx = indices[i];
        const p = @exp(@as(f64, (scratch[idx] - max_v) * inv_t));
        scratch[idx] = @floatCast(p);
        sum_p += p;
    }
    if (sum_p <= 0.0) return indices[0];

    var nuc_end: usize = k_keep;
    if (params.top_p > 0.0 and params.top_p < 1.0) {
        var cum: f64 = 0.0;
        for (0..k_keep) |i| {
            cum += @as(f64, scratch[indices[i]]) / sum_p;
            if (cum >= @as(f64, params.top_p)) {
                nuc_end = i + 1;
                break;
            }
        }
        var nuc_sum: f64 = 0.0;
        for (0..nuc_end) |i| nuc_sum += @as(f64, scratch[indices[i]]);
        sum_p = nuc_sum;
    }

    const target: f64 = @as(f64, rng.nextF32()) * sum_p;
    var acc: f64 = 0.0;
    for (0..nuc_end) |i| {
        acc += @as(f64, scratch[indices[i]]);
        if (target <= acc) return indices[i];
    }
    return indices[nuc_end - 1];
}

// ============================================================================
// Telemetry & Proof Schema (§4.5)
// ============================================================================

pub const RankTelemetry = extern struct {
    dense_ram_bytes: u64 = 0,
    expert_ram_bytes: u64 = 0,
    expert_ssd_bytes: u64 = 0,
    kv_ram_bytes: u64 = 0,
    peak_wired_bytes: u64 = 0,
    swap_used_bytes: u64 = 0,
    expert_hits: u64 = 0,
    expert_misses: u64 = 0,
    ssd_bytes_read: u64 = 0,
    prefetch_hits: u64 = 0,
    evictions: u64 = 0,
    _pad: u64 = 0,
};

pub const TelemetryReport = struct {
    world_size: u32,
    nodes: [2][]const u8,
    num_rails: usize = 2,
    rdma_rails: [rdma_mod.MAX_RAILS][]const u8 = .{ "rdma_en13", "rdma_en4", "", "" },
    per_rail_bytes_sent: [rdma_mod.MAX_RAILS]u64 = @splat(0),
    per_rail_bytes_recv: [rdma_mod.MAX_RAILS]u64 = @splat(0),
    rdma_allreduce_ops: u64,
    rdma_allreduce_ms_total: f64,
    precision: []const u8 = "bfloat16",
    model_tensor_bytes: u64,
    model_disk_bytes: u64,
    pooled_ram_bytes: u64 = 1_099_511_627_776, // 2 x 512 GiB unified RAM
    non_expert_tensor_bytes: u64,
    rank0_expert_partition_bytes: u64,
    rank1_expert_partition_bytes: u64,
    rank0_dense_ram_bytes: u64,
    rank0_expert_ram_bytes: u64,
    rank0_expert_ssd_bytes: u64,
    rank1_dense_ram_bytes: u64,
    rank1_expert_ram_bytes: u64,
    rank1_expert_ssd_bytes: u64,
    rank0_kv_ram_bytes: u64,
    rank1_kv_ram_bytes: u64,
    rank0_peak_wired_bytes: u64,
    rank1_peak_wired_bytes: u64,
    max_swap_used_bytes: u64,
    expert_hits: u64,
    expert_misses: u64,
    expert_hit_rate: f64,
    ssd_bytes_read: u64,
    prefetch_hits: u64,
    evictions: u64,
    ttft_ms: f64,
    prefill_tokens: u64,
    prefill_tok_s: f64,
    decode_tokens: u64,
    decode_tok_s: f64,
    wall_ms: f64,
    spec_cycles: u64 = 0,
    spec_acc_len: f64 = 1.0,
    spec_accept_pct: f64 = 0.0,
    spec_draft_ms: f64 = 0.0,
    spec_verify_ms: f64 = 0.0,
    spec_tree_cycles: u64 = 0,
    spec_tree_side_accepts: u64 = 0,
    spec_lookup_cycles: u64 = 0,
    spec_lookup_accepted: u64 = 0,
    prof_decode_calls: u64 = 0,
    prof_rdma_o_ms: f64 = 0.0,
    prof_cb1_ms: f64 = 0.0,
    prof_moe_io_ms: f64 = 0.0,
    prof_moe_gpu_ms: f64 = 0.0,
    prof_rdma_moe_ms: f64 = 0.0,
    prof_cb3_ms: f64 = 0.0,

    pub fn appendJsonFields(self: *const TelemetryReport, allocator: Allocator, out: *std.ArrayList(u8)) !void {
        const n_r = @max(@as(usize, 1), @min(self.num_rails, rdma_mod.MAX_RAILS));
        const s0 = try std.fmt.allocPrint(
            allocator,
            "  \"world_size\": {d},\n  \"nodes\": [\"{s}\", \"{s}\"],\n  \"rdma_rails\": [",
            .{ self.world_size, self.nodes[0], self.nodes[1] },
        );
        defer allocator.free(s0);
        try out.appendSlice(allocator, s0);

        var num_buf: [64]u8 = undefined;
        for (0..n_r) |idx| {
            if (idx > 0) try out.appendSlice(allocator, ", ");
            try out.append(allocator, '"');
            try out.appendSlice(allocator, self.rdma_rails[idx]);
            try out.append(allocator, '"');
        }
        try out.appendSlice(allocator, "],\n  \"per_rail_bytes_sent\": [");
        for (0..n_r) |idx| {
            if (idx > 0) try out.appendSlice(allocator, ", ");
            try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{self.per_rail_bytes_sent[idx]}) catch "0");
        }
        try out.appendSlice(allocator, "],\n  \"per_rail_bytes_recv\": [");
        for (0..n_r) |idx| {
            if (idx > 0) try out.appendSlice(allocator, ", ");
            try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{self.per_rail_bytes_recv[idx]}) catch "0");
        }
        try out.appendSlice(allocator, "],\n");

        const s1 = try std.fmt.allocPrint(
            allocator,
            \\  "rdma_allreduce_ops": {d},
            \\  "rdma_allreduce_ms_total": {d:.3},
            \\  "precision": "{s}",
            \\  "model_tensor_bytes": {d},
            \\  "model_disk_bytes": {d},
            \\  "pooled_ram_bytes": {d},
            \\  "non_expert_tensor_bytes": {d},
            \\  "rank0_expert_partition_bytes": {d},
            \\  "rank1_expert_partition_bytes": {d},
            \\  "rank0_dense_ram_bytes": {d},
            \\  "rank0_expert_ram_bytes": {d},
            \\  "rank0_expert_ssd_bytes": {d},
            \\
        ,
            .{
                self.rdma_allreduce_ops,
                self.rdma_allreduce_ms_total,
                self.precision,
                self.model_tensor_bytes,
                self.model_disk_bytes,
                self.pooled_ram_bytes,
                self.non_expert_tensor_bytes,
                self.rank0_expert_partition_bytes,
                self.rank1_expert_partition_bytes,
                self.rank0_dense_ram_bytes,
                self.rank0_expert_ram_bytes,
                self.rank0_expert_ssd_bytes,
            },
        );
        defer allocator.free(s1);
        try out.appendSlice(allocator, s1);

        const s2 = try std.fmt.allocPrint(
            allocator,
            \\  "rank1_dense_ram_bytes": {d},
            \\  "rank1_expert_ram_bytes": {d},
            \\  "rank1_expert_ssd_bytes": {d},
            \\  "rank0_kv_ram_bytes": {d},
            \\  "rank1_kv_ram_bytes": {d},
            \\  "rank0_peak_wired_bytes": {d},
            \\  "rank1_peak_wired_bytes": {d},
            \\  "max_swap_used_bytes": {d},
            \\  "expert_hits": {d},
            \\  "expert_misses": {d},
            \\  "expert_hit_rate": {d:.6},
            \\  "ssd_bytes_read": {d},
            \\  "prefetch_hits": {d},
            \\  "evictions": {d},
            \\  "ttft_ms": {d:.3},
            \\  "prefill_tokens": {d},
            \\  "prefill_tok_s": {d:.3},
            \\  "decode_tokens": {d},
            \\  "decode_tok_s": {d:.3},
            \\  "wall_ms": {d:.3},
            \\  "spec_cycles": {d},
            \\  "spec_acc_len": {d:.3},
            \\  "spec_accept_pct": {d:.2},
            \\  "spec_draft_ms": {d:.2},
            \\  "spec_verify_ms": {d:.2},
        ,
            .{
                self.rank1_dense_ram_bytes,
                self.rank1_expert_ram_bytes,
                self.rank1_expert_ssd_bytes,
                self.rank0_kv_ram_bytes,
                self.rank1_kv_ram_bytes,
                self.rank0_peak_wired_bytes,
                self.rank1_peak_wired_bytes,
                self.max_swap_used_bytes,
                self.expert_hits,
                self.expert_misses,
                self.expert_hit_rate,
                self.ssd_bytes_read,
                self.prefetch_hits,
                self.evictions,
                self.ttft_ms,
                self.prefill_tokens,
                self.prefill_tok_s,
                self.decode_tokens,
                self.decode_tok_s,
                self.wall_ms,
                self.spec_cycles,
                self.spec_acc_len,
                self.spec_accept_pct,
                self.spec_draft_ms,
                self.spec_verify_ms,
            },
        );
        defer allocator.free(s2);
        try out.appendSlice(allocator, s2);

        const s3 = try std.fmt.allocPrint(
            allocator,
            \\
            \\  "spec_tree_cycles": {d},
            \\  "spec_tree_side_accepts": {d},
            \\  "spec_lookup_cycles": {d},
            \\  "spec_lookup_accepted": {d},
            \\  "prof_decode_calls": {d},
            \\  "prof_rdma_o_ms": {d:.2},
            \\  "prof_cb1_ms": {d:.2},
            \\  "prof_moe_io_ms": {d:.2},
            \\  "prof_moe_gpu_ms": {d:.2},
            \\  "prof_rdma_moe_ms": {d:.2},
            \\  "prof_cb3_ms": {d:.2}
        ,
            .{
                self.spec_tree_cycles,
                self.spec_tree_side_accepts,
                self.spec_lookup_cycles,
                self.spec_lookup_accepted,
                self.prof_decode_calls,
                self.prof_rdma_o_ms,
                self.prof_cb1_ms,
                self.prof_moe_io_ms,
                self.prof_moe_gpu_ms,
                self.prof_rdma_moe_ms,
                self.prof_cb3_ms,
            },
        );
        defer allocator.free(s3);
        try out.appendSlice(allocator, s3);
    }
};

// ============================================================================
// Engine Configuration & GPU Allocations
// ============================================================================

pub const EngineConfig = struct {
    model_dir: ?[]const u8 = null,
    metallib_path: [:0]const u8,
    rank: u32 = 0,
    peer_ip: ?[:0]const u8 = null,
    rdma_port: u16 = constants.DEFAULT_RDMA_PORT,
    dev0: ?[:0]const u8 = "auto",
    dev1: ?[:0]const u8 = "auto",
    solo: bool = false,
    num_layers: usize = constants.NUM_LAYERS,
    max_ctx: usize = 131072,
    swa_capacity: usize = 17408, // 8 x 2176 lossless SWA-2048 slots (or 16 x 1088 elastic c16!)
    prefill_chunk: usize = 512,
    kv_mode: kernels_mod.KvMode = .bf16,
    node_budget_bytes: u64 = constants.NODE_RAM_BUDGET_BYTES,
    tier1_budget_bytes: usize = 372 * 1024 * 1024 * 1024, // 372 GiB/node at <=64K ctx (368 GiB at 128K+ ctx alongside 12 GiB 128-slot conveyor)
    conveyor_slots: usize = constants.EXPERTS_PER_RANK, // 128 x 96 MiB = 12.0 GiB stream-through conveyor (covers 100% of 128 local experts/layer!)
    safety_margin_bytes: usize = constants.DEFAULT_SAFETY_MARGIN_BYTES,
    load_threads: usize = 16,
    gpu_first_touch: bool = true,
    load_multimodal: bool = true,
    prewarm_tier1: bool = true,
    // Flag-gated optimization levers (all default off for exact baseline reproduction)
    zero_copy_swap: bool = false,
    lfu_admission: bool = false,
    prio_io: bool = false,
    overlap_moe: bool = false,
    grouped_moe_verify: bool = false,
    zip12: bool = false,
    zip11: bool = false,
    zip10: bool = false,
    zip12_dense: bool = false,
    offload_embed: bool = false,
    raw_conveyor: bool = false,
    spec_dflash2: bool = false,
    draft_q4: bool = false,
    draft_dir: ?[]const u8 = null,
    draft_k: usize = speculative.MAX_DRAFT_TOKENS,
    adaptive_k: bool = false,
    bayes_pruner: bool = false,
    adaptive_slot_thresh: f64 = 0.25,
    adaptive_cum_thresh: f64 = 0.08,
    spec_tree: bool = false,
    tree_max_nodes: usize = 8,
    tree_cum_thresh: f64 = 0.18,
    prompt_lookup: bool = false,
    fast_rdma: bool = false,
    lookahead_topk: usize = 3,
    expert_profile_path: ?[]const u8 = null,
    save_expert_profile_path: ?[]const u8 = null,
    zip11_cache_path: ?[]const u8 = null,
};

pub const LayerWeights = struct {
    input_layernorm: GpuSlice,
    pre_feedforward_layernorm: GpuSlice,
    post_feedforward_layernorm: GpuSlice,
    pre_expert_norm: GpuSlice,
    post_expert_norm: GpuSlice,
    add_attn_alpha: GpuSlice,
    add_attn_beta: GpuSlice,
    add_ffn_alpha: GpuSlice,
    add_ffn_beta: GpuSlice,
    qkvg_proj: GpuSlice,
    o_proj: GpuSlice,
    router_weight: GpuSlice,
    router_bias: GpuSlice,
    pre_expert_proj: GpuSlice,
    post_expert_proj: GpuSlice,
};

pub const DenseWeights = struct {
    arena: GpuArena,
    embed_tokens: GpuSlice,
    final_norm: GpuSlice,
    lm_head_local: GpuSlice,
    layers: [constants.NUM_LAYERS]LayerWeights,
    num_layers: usize,
};

pub const MAX_EVAL_BATCH: usize = 128;
pub const MAX_DECODE_SPLITS: usize = 16;

pub const ScratchBuffers = struct {
    arena: GpuArena,
    token_ids: GpuSlice, // [B_MAX] u32
    hidden_a: GpuSlice, // [B_MAX, H] F32
    hidden_b: GpuSlice, // [B_MAX, H] F32
    norm_buf: GpuSlice, // [B_MAX, H] BF16
    qkvg_buf: GpuSlice, // [B_MAX, QKVG_local] BF16
    q_buf: GpuSlice, // [B_MAX, Q_local] BF16
    attn_out: GpuSlice, // [B_MAX, Q_local] BF16
    branch_buf: GpuSlice, // [B_MAX, H] BF16
    branch_buf_f32: GpuSlice, // [B_MAX, H] F32
    decode_partial_o: GpuSlice, // [8 * MAX_DECODE_SPLITS * HQ_local, HEAD_DIM] F32
    decode_partial_ml: GpuSlice, // [8 * MAX_DECODE_SPLITS * HQ_local, 2] F32
    router_logits: GpuSlice, // [B_MAX, E] F32
    expert_inds: GpuSlice, // [B_MAX, KTOP] u32
    expert_weights: GpuSlice, // [B_MAX, KTOP] F32
    expert_offsets: GpuSlice, // [E + 1 + E] u32
    sorted_routes: GpuSlice, // [B_MAX, KTOP] u32
    moe_pre_raw: GpuSlice, // [B_MAX, MH] BF16
    moe_pre_norm: GpuSlice, // [B_MAX, MH] BF16
    moe_mid: GpuSlice, // [B_MAX, KTOP, MI] BF16
    moe_down: GpuSlice, // [B_MAX, KTOP, MH] BF16
    moe_combined: GpuSlice, // [B_MAX, MH] BF16
    moe_combined_f32: GpuSlice, // [B_MAX, MH] F32
    expert_ptrs: GpuSlice, // [E] ExpertAddrEntry
    expert_ptrs_warm: GpuSlice, // [E] ExpertAddrEntry (warm-only subset for --overlap-moe)
    expert_ptrs_cold: GpuSlice, // [E] ExpertAddrEntry (cold-only subset for --overlap-moe)
    active_experts: GpuSlice, // [E] u32 (compact active local expert list for --grouped-moe-verify)
    eval_hidden_f32: GpuSlice, // [MAX_EVAL_BATCH, H] F32
    eval_hidden_bf16: GpuSlice, // [MAX_EVAL_BATCH, H] BF16
    lm_logits_local: GpuSlice, // [MAX_EVAL_BATCH, V_local] F32
    topk_local: GpuSlice, // [MAX_EVAL_BATCH] LocalTopKOutput
    lookahead_norm_buf: GpuSlice, // [8, H] BF16
    lookahead_logits: GpuSlice, // [8, E] F32
    lookahead_inds: GpuSlice, // [8, KTOP] u32
    lookahead_weights: GpuSlice, // [8, KTOP] F32
    embed_stage: GpuSlice, // [B_MAX, H] BF16 (used when --offload-embed)
    multi_pos: GpuSlice, // [B_MAX] u32 packed (slot_id << 24) | local_pos for M37-2
    dummy_zero: GpuSlice, // [64] u8
};

// ============================================================================
// Control RPC Protocol (Rank 0 -> Rank 1)
// ============================================================================

const CtrlOp = enum(u32) {
    shutdown = 0,
    reset_kv = 1,
    forward_chunk = 2,
    eval_logits_final = 3,
    collect_telemetry = 4,
    forward_prefill_layerwise = 5,
    forward_chunk_media = 6,
    forward_prefill_layerwise_media = 7,
    set_kv_pos = 8,
    draft_ingest_ctx = 9,
    draft_propose_dflash2 = 10,
    gather_expert_hist = 11,
    forward_chunk_tree = 12,
    compact_tree_kv = 13,
    warm_gpu = 14,
    forward_chunk_ms = 15,
    draft_set_slot = 16,
    set_ms_strides = 17,
    draft_ingest_ctx_ms = 18,
    draft_propose_dflash2_ms = 19,
};

const TreeMaskPayload = extern struct {
    depths: [16]u32,
    masks: [16]u32,
};

const CtrlHeader = extern struct {
    op: u32,
    arg0: u32 = 0,
    arg1: u32 = 0,
    arg2: u32 = 0,
};

const EvalSaveItem = extern struct {
    chunk_row: u32,
    eval_slot: u32,
};

pub const GenerateResult = struct {
    tokens: []u32,
    ttft_ms: f64,
    prefill_tokens: u64,
    prefill_ms: f64,
    decode_tokens: u64,
    decode_ms: f64,
    wall_ms: f64,
    telemetry: TelemetryReport,

    pub fn deinit(self: *GenerateResult, allocator: Allocator) void {
        allocator.free(self.tokens);
    }
};

// ============================================================================
// Parallel Dense Weight Loader
// ============================================================================

const DenseJobKind = enum {
    embed,
    final_norm,
    lm_head,
    layer,
};

const DenseLoadJob = struct {
    kind: DenseJobKind,
    layer: usize = 0,
};

const DenseLoadShared = struct {
    store: *const SafetensorsStore,
    weights: *DenseWeights,
    rank: u32,
    world_size: u32,
    hq_local: usize,
    hk_local: usize,
    v_local: usize,
    vocab_offset: usize,
    zip12_dense: bool = false,
    offload_embed: bool = false,
    raw_conveyor: bool = false,
    jobs: []const DenseLoadJob,
    next: std.atomic.Value(usize),
    has_err: std.atomic.Value(bool),
    err_msg: [256]u8 = @splat(0),
};

fn loadZeroCenteredNorm(store: *const SafetensorsStore, name: []const u8, dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    try store.readTensorFull(info, scratch[0..dst.size]);
    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..dst.size]));
    const dst_u16 = dst.asSlice(u16);
    for (0..dst_u16.len) |i| {
        dst_u16[i] = normGainBf16(src_u16[i]);
    }
}

fn loadResidualGate(store: *const SafetensorsStore, name: []const u8, alpha_dst: GpuSlice, beta_dst: GpuSlice, scratch: []u8) !void {
    const info = try store.getRequired(name);
    const nb = info.nbytes();
    try store.readTensorFull(info, scratch[0..nb]);
    const src_u16: []const u16 = @ptrCast(@alignCast(scratch[0..nb]));
    const a_out = alpha_dst.asSlice(f32);
    const b_out = beta_dst.asSlice(f32);
    for (0..info.numel()) |i| {
        const c = residualGateCoefficients(src_u16[i]);
        a_out[i] = c.alpha;
        b_out[i] = c.beta;
    }
}

fn loadColSharded2D(
    store: *const SafetensorsStore,
    info: TensorInfo,
    num_rows: usize,
    full_cols: usize,
    col_start: usize,
    col_count: usize,
    dst: []u8,
    scratch: []u8,
) !void {
    const elem_bytes = info.dtype.byteSize();
    const full_row_bytes = full_cols * elem_bytes;
    const dst_row_bytes = col_count * elem_bytes;
    const col_byte_off = col_start * elem_bytes;
    constants.assertEq(usize, dst.len, num_rows * dst_row_bytes, "loadColSharded2D dst length");

    if (col_start == 0 and col_count == full_cols) {
        try store.readTensorFull(info, dst);
        return;
    }

    const rows_per_chunk = @max(@as(usize, 1), scratch.len / full_row_bytes);
    var r: usize = 0;
    while (r < num_rows) {
        const batch = @min(rows_per_chunk, num_rows - r);
        const chunk_bytes = batch * full_row_bytes;
        try store.readRows(info, r, batch, scratch[0..chunk_bytes]);
        for (0..batch) |i| {
            const s = scratch[i * full_row_bytes + col_byte_off .. i * full_row_bytes + col_byte_off + dst_row_bytes];
            const d = dst[(r + i) * dst_row_bytes .. (r + i + 1) * dst_row_bytes];
            @memcpy(d, s);
        }
        r += batch;
    }
}

fn loadQkvgSharded(
    store: *const SafetensorsStore,
    layer: usize,
    rank: u32,
    hq_local: usize,
    hk_local: usize,
    out: []u8,
    scratch: []u8,
) !void {
    const H = constants.HIDDEN_SIZE;
    const row_bytes = H * 2;
    const head_dim = constants.HEAD_DIM;
    const q_rows = hq_local * head_dim;
    const k_rows = hk_local * head_dim;
    const q_start = @as(usize, rank) * q_rows;
    const k_start = @as(usize, rank) * k_rows;

    var nb: [128]u8 = undefined;
    const q_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{layer}) catch unreachable);
    const k_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{layer}) catch unreachable);
    const v_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{layer}) catch unreachable);
    const g_info = try store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{layer}) catch unreachable);

    const heads_per_chunk = @max(@as(usize, 1), scratch.len / (head_dim * row_bytes));
    const chunk_rows = heads_per_chunk * head_dim;

    // 1. Q [q_rows, 8192] RoPE-interleaved -> dst rows [0 .. q_rows)
    var done: usize = 0;
    while (done < q_rows) {
        const batch = @min(chunk_rows, q_rows - done);
        const bytes_cnt = batch * row_bytes;
        try store.readRows(q_info, q_start + done, batch, scratch[0..bytes_cnt]);
        interleaveRopeRows(scratch[0..bytes_cnt], out[done * row_bytes .. (done + batch) * row_bytes], batch, row_bytes, head_dim);
        done += batch;
    }

    // 2. K [k_rows, 8192] RoPE-interleaved -> dst rows [q_rows .. q_rows + k_rows)
    done = 0;
    while (done < k_rows) {
        const batch = @min(chunk_rows, k_rows - done);
        const bytes_cnt = batch * row_bytes;
        try store.readRows(k_info, k_start + done, batch, scratch[0..bytes_cnt]);
        interleaveRopeRows(
            scratch[0..bytes_cnt],
            out[(q_rows + done) * row_bytes .. (q_rows + done + batch) * row_bytes],
            batch,
            row_bytes,
            head_dim,
        );
        done += batch;
    }

    // 3. V [k_rows, 8192] direct -> dst rows [q_rows + k_rows .. q_rows + 2*k_rows)
    const v_off = (q_rows + k_rows) * row_bytes;
    try store.readRows(v_info, k_start, k_rows, out[v_off .. v_off + k_rows * row_bytes]);

    // 4. Gate [q_rows, 8192] direct -> dst rows [q_rows + 2*k_rows .. 2*q_rows + 2*k_rows)
    const g_off = (q_rows + 2 * k_rows) * row_bytes;
    try store.readRows(g_info, q_start, q_rows, out[g_off .. g_off + q_rows * row_bytes]);
}

fn denseLoadWorker(shared: *DenseLoadShared) void {
    metal.setQosInteractive();
    const alloc = std.heap.c_allocator;
    const bounce = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(bounce);
    const scratch = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(scratch);
    const q_local_tmp = shared.hq_local * constants.HEAD_DIM;
    const kv_local_tmp = shared.hk_local * constants.HEAD_DIM;
    const qkvg_local_tmp = 2 * q_local_tmp + 2 * kv_local_tmp;
    const max_dense_raw = @max(
        qkvg_local_tmp * constants.HIDDEN_SIZE * 2,
        @max(constants.HIDDEN_SIZE * q_local_tmp * 2, constants.MOE_HIDDEN_SIZE * constants.HIDDEN_SIZE * 2),
    );
    const zip_raw_opt: ?[]u8 = if (shared.zip12_dense)
        (alloc.alignedAlloc(u8, .@"64", max_dense_raw) catch {
            shared.has_err.store(true, .release);
            return;
        })
    else
        null;
    defer if (zip_raw_opt) |zr| alloc.free(zr);
    safetensors.setThreadBounceBuf(bounce);
    defer safetensors.setThreadBounceBuf(null);

    const store = shared.store;
    const w = shared.weights;

    while (!shared.has_err.load(.acquire)) {
        const idx = shared.next.fetchAdd(1, .acq_rel);
        if (idx >= shared.jobs.len) break;
        const job = shared.jobs[idx];

        const res: anyerror!void = switch (job.kind) {
            .embed => blk: {
                if (shared.offload_embed) break :blk;
                const info = store.getRequired("model.language_model.embed_tokens.weight") catch |e| break :blk e;
                store.readTensorFull(info, w.embed_tokens.asBytes()) catch |e| break :blk e;
            },
            .final_norm => blk: {
                // Note: model.language_model.norm.weight is NOT zero-centered! Read directly.
                const info = store.getRequired("model.language_model.norm.weight") catch |e| break :blk e;
                store.readTensorFull(info, w.final_norm.asBytes()) catch |e| break :blk e;
            },
            .lm_head => blk: {
                const info = store.getRequired("lm_head.weight") catch |e| break :blk e;
                store.readRows(info, shared.vocab_offset, shared.v_local, w.lm_head_local.asBytes()) catch |e| break :blk e;
            },
            .layer => blk: {
                const l = job.layer;
                const lw = &w.layers[l];
                var nb: [128]u8 = undefined;

                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{l}) catch unreachable, lw.input_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{l}) catch unreachable, lw.pre_feedforward_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{l}) catch unreachable, lw.post_feedforward_layernorm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_norm.weight", .{l}) catch unreachable, lw.pre_expert_norm, scratch) catch |e| break :blk e;
                loadZeroCenteredNorm(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.post_expert_norm.weight", .{l}) catch unreachable, lw.post_expert_norm, scratch) catch |e| break :blk e;

                loadResidualGate(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_residual_gate.gate", .{l}) catch unreachable, lw.add_attn_alpha, lw.add_attn_beta, scratch) catch |e| break :blk e;
                loadResidualGate(store, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_residual_gate.gate", .{l}) catch unreachable, lw.add_ffn_alpha, lw.add_ffn_beta, scratch) catch |e| break :blk e;

                const q_local = shared.hq_local * constants.HEAD_DIM;
                const o_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                const rw_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(rw_info, lw.router_weight.asBytes()) catch |e| break :blk e;
                const rb_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}) catch unreachable) catch |e| break :blk e;
                store.readTensorFull(rb_info, lw.router_bias.asBytes()) catch |e| break :blk e;
                const pre_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                const post_info = store.getRequired(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.post_expert_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;

                if (zip_raw_opt) |zraw| {
                    const qkvg_nb = qkvg_local_tmp * constants.HIDDEN_SIZE * 2;
                    loadQkvgSharded(store, l, shared.rank, shared.hq_local, shared.hk_local, zraw[0..qkvg_nb], scratch) catch |e| break :blk e;
                    _ = bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(zraw[0..qkvg_nb]))), qkvg_local_tmp, constants.HIDDEN_SIZE, lw.qkvg_proj.asBytes()) catch |e| break :blk e;

                    const o_nb = constants.HIDDEN_SIZE * q_local * 2;
                    loadColSharded2D(store, o_info, constants.HIDDEN_SIZE, constants.Q_DIM, @as(usize, shared.rank) * q_local, q_local, zraw[0..o_nb], scratch) catch |e| break :blk e;
                    _ = bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(zraw[0..o_nb]))), constants.HIDDEN_SIZE, q_local, lw.o_proj.asBytes()) catch |e| break :blk e;

                    const pre_nb = constants.MOE_HIDDEN_SIZE * constants.HIDDEN_SIZE * 2;
                    store.readTensorFull(pre_info, zraw[0..pre_nb]) catch |e| break :blk e;
                    _ = bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(zraw[0..pre_nb]))), constants.MOE_HIDDEN_SIZE, constants.HIDDEN_SIZE, lw.pre_expert_proj.asBytes()) catch |e| break :blk e;

                    const post_nb = constants.HIDDEN_SIZE * constants.MOE_HIDDEN_SIZE * 2;
                    store.readTensorFull(post_info, zraw[0..post_nb]) catch |e| break :blk e;
                    _ = bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(zraw[0..post_nb]))), constants.HIDDEN_SIZE, constants.MOE_HIDDEN_SIZE, lw.post_expert_proj.asBytes()) catch |e| break :blk e;
                } else {
                    loadQkvgSharded(store, l, shared.rank, shared.hq_local, shared.hk_local, lw.qkvg_proj.asBytes(), scratch) catch |e| break :blk e;
                    loadColSharded2D(
                        store,
                        o_info,
                        constants.HIDDEN_SIZE,
                        constants.Q_DIM,
                        @as(usize, shared.rank) * q_local,
                        q_local,
                        lw.o_proj.asBytes(),
                        scratch,
                    ) catch |e| break :blk e;
                    store.readTensorFull(pre_info, lw.pre_expert_proj.asBytes()) catch |e| break :blk e;
                    store.readTensorFull(post_info, lw.post_expert_proj.asBytes()) catch |e| break :blk e;
                }
            },
        };
        if (res) |_| {} else |err| {
            _ = std.fmt.bufPrint(&shared.err_msg, "{s} (layer={d})", .{ @errorName(err), job.layer }) catch {};
            shared.has_err.store(true, .release);
            return;
        }
    }
}

// ============================================================================
// Distributed TP=2 + EP=2 Engine
// ============================================================================

pub const MAX_BATCH_SLOTS: usize = 16;
pub const MS_SLOT_MAX_CTX_C8: usize = 16384;
pub const MS_SLOT_SWA_C8: usize = 2176;
pub const MS_SLOT_FULL_C16: usize = 8192;
pub const MS_SLOT_MAX_CTX_C16: usize = 1088; // exact non-wrapping SWA for c=9..16 (16 * 1088 == 17408!)
pub const MS_SLOT_MAX_CTX: usize = MS_SLOT_MAX_CTX_C8;

pub const BatchJob = struct {
    prompt_tokens: []const u32,
    max_new_tokens: usize,
    sampling: SamplingParams,
    on_token_ctx: ?*anyopaque,
    on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool,
    done: bool = false,
    err: ?anyerror = null,
    result: Engine.ServerRunResult = .{
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .cached_tokens = 0,
        .finish_reason = .length,
    },
};

pub const Engine = struct {
    allocator: Allocator,
    cfg: EngineConfig,
    world_size: u32,
    hq_local: usize,
    hk_local: usize,
    q_local: usize,
    kv_local: usize,
    qkvg_local: usize,
    v_local: usize,
    vocab_offset: usize,

    inspection: shard_locator.ModelInspection,
    store: SafetensorsStore,
    ctx: metal.Context,
    ks: KernelSet,
    rdma: ?rdma_mod.Rdma = null,

    weights: DenseWeights,
    mm_weights: ?mm_mod.MultimodalWeights = null,
    mm_encoder: ?mm_mod.MultimodalEncoder = null,
    kv: KvCache,
    scratch: ScratchBuffers,
    spec: ?speculative.Speculator = null,
    zip11_sidecar: ?*bf16_zip11.Zip11Sidecar = null,
    bank: *TierBank,

    kv_pos: usize = 0,
    draft_kv_synced_pos: usize = 0,
    kv_token_history: std.ArrayList(u32) = .empty,
    kv_had_media: bool = false,
    exact_cache_valid: bool = false,
    exact_cache_prompt_len: usize = 0,
    exact_cache_prompt_hash: u64 = 0,
    exact_cache_local_topk: kernels_mod.LocalTopKOutput = undefined,
    exact_cache_peer_topk: kernels_mod.LocalTopKOutput = undefined,
    exact_cache_has_tok1: bool = false,
    exact_cache_tok0: u32 = 0,
    exact_cache_local_topk1: kernels_mod.LocalTopKOutput = undefined,
    exact_cache_peer_topk1: kernels_mod.LocalTopKOutput = undefined,
    stream_is_a: bool = true,
    active_tree_mode: bool = false,
    active_spec_verify: bool = false,
    active_multi_slot: bool = false,
    active_ms_full_stride: u32 = MS_SLOT_MAX_CTX_C8,
    active_ms_swa_stride: u32 = MS_SLOT_SWA_C8,
    active_tree_depths: [16]u32 = @splat(0),
    active_tree_masks: [16]u32 = @splat(0),
    peak_wired_bytes: u64 = 0,
    unique_buf: [constants.NUM_EXPERTS]u16 = undefined,
    seen_epoch: [constants.NUM_EXPERTS]u64 = @splat(0),
    epoch_ctr: u64 = 0,

    // Production server serialization, continuous batching (M37-2 / R6-3) & cumulative telemetry state
    serve_mu: constants.SyncMutex = .{},
    batch_mu: constants.SyncMutex = .{},
    batch_cv: constants.SyncCond = .{},
    batch_leader_active: bool = false,
    pending_jobs: [32]?*BatchJob = @splat(null),
    pending_count: usize = 0,
    inflight_http_accepts: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    telemetry_cache_mu: constants.SyncMutex = .{},
    cached_telemetry_json: ?[]u8 = null,
    cum_prefill_tokens: u64 = 0,
    cum_prefill_ms: f64 = 0.0,
    cum_decode_tokens: u64 = 0,
    cum_decode_ms: f64 = 0.0,
    last_ttft_ms: f64 = 0.0,
    last_wall_ms: f64 = 0.0,
    last_req_end_ns: u64 = 0,
    prof_decode_calls: u64 = 0,
    prof_rdma_o_ns: u64 = 0,
    prof_cb1_ns: u64 = 0,
    prof_moe_io_ns: u64 = 0,
    prof_moe_gpu_ns: u64 = 0,
    prof_rdma_moe_ns: u64 = 0,
    prof_cb3_ns: u64 = 0,
    embed_cache_tags: ?[]u32 = null,
    embed_cache_data: ?[]u8 = null,
    embed_bounce: ?[]u8 = null,

    pub fn init(allocator: Allocator, cfg: EngineConfig) !*Engine {
        constants.assertAlways(cfg.rank == 0 or cfg.rank == 1, "rank must be 0 or 1");
        constants.assertAlways(!cfg.solo or cfg.rank == 0, "solo mode requires rank 0");
        constants.assertAlways(cfg.num_layers > 0 and cfg.num_layers <= constants.NUM_LAYERS, "valid num_layers");
        constants.assertAlways(cfg.prefill_chunk >= 1, "prefill_chunk >= 1");
        constants.assertAlways(
            cfg.swa_capacity >= constants.SLIDING_WINDOW + cfg.prefill_chunk,
            "swa_capacity must exceed SLIDING_WINDOW + prefill_chunk",
        );

        const eng = try allocator.create(Engine);
        errdefer allocator.destroy(eng);

        const resolved_dir = try shard_locator.resolveModelDir(allocator, cfg.model_dir);
        defer allocator.free(resolved_dir);

        var inspection = try shard_locator.inspectModelDir(allocator, resolved_dir);
        errdefer inspection.deinit(allocator);
        if (!inspection.isComplete()) {
            return error.IncompleteModelDirectory;
        }

        var store = try SafetensorsStore.openDir(allocator, resolved_dir);
        errdefer store.deinit();

        metal.setQosInteractive();
        var ctx = try metal.Context.init(cfg.metallib_path);
        errdefer ctx.deinit();

        var ks = try KernelSet.init(&ctx);
        errdefer ks.deinit();

        var rdma_opt: ?rdma_mod.Rdma = null;
        if (!cfg.solo) {
            const ip = cfg.peer_ip orelse (if (cfg.rank == 0) "0.0.0.0" else return error.MissingPeerIp);
            var r = try rdma_mod.Rdma.init(@intCast(cfg.rank), 2, ip, cfg.rdma_port, cfg.dev0, cfg.dev1);
            r.setPollTimeoutMs(180_000);
            rdma_opt = r;
        }
        errdefer if (rdma_opt) |*r| r.deinit();

        const world_size: u32 = if (cfg.solo) 1 else 2;
        const hq_local = constants.NUM_Q_HEADS / world_size;
        const hk_local = constants.NUM_KV_HEADS / world_size;
        const q_local = hq_local * constants.HEAD_DIM;
        const kv_local = hk_local * constants.HEAD_DIM;
        const qkvg_local = 2 * q_local + 2 * kv_local;
        const v_local = constants.VOCAB_SIZE / world_size;
        const vocab_offset = @as(usize, cfg.rank) * v_local;

        // 1. Plan & allocate Tier-0 dense weights (~25.5 GiB for TP=2)
        const H = constants.HIDDEN_SIZE;
        const MH = constants.MOE_HIDDEN_SIZE;
        const E = constants.NUM_EXPERTS;

        const embed_alloc_bytes: usize = if (cfg.offload_embed) 64 else constants.VOCAB_SIZE * H * 2;
        const qkvg_alloc_bytes: usize = if (cfg.zip12_dense) bf16_zip12.matrixLayout(qkvg_local, H).total_bytes else qkvg_local * H * 2;
        const o_alloc_bytes: usize = if (cfg.zip12_dense) bf16_zip12.matrixLayout(H, q_local).total_bytes else H * q_local * 2;
        const pre_alloc_bytes: usize = if (cfg.zip12_dense) bf16_zip12.matrixLayout(MH, H).total_bytes else MH * H * 2;
        const post_alloc_bytes: usize = if (cfg.zip12_dense) bf16_zip12.matrixLayout(H, MH).total_bytes else H * MH * 2;

        var w_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        w_plan.reserveDefault(embed_alloc_bytes); // embed_tokens
        w_plan.reserveDefault(H * 2); // final_norm
        w_plan.reserveDefault(v_local * H * 2); // lm_head_local
        for (0..cfg.num_layers) |_| {
            w_plan.reserveDefault(H * 2); // input_layernorm
            w_plan.reserveDefault(H * 2); // pre_feedforward_layernorm
            w_plan.reserveDefault(H * 2); // post_feedforward_layernorm
            w_plan.reserveDefault(MH * 2); // pre_expert_norm
            w_plan.reserveDefault(MH * 2); // post_expert_norm
            w_plan.reserveDefault(H * 4); // add_attn_alpha
            w_plan.reserveDefault(H * 4); // add_attn_beta
            w_plan.reserveDefault(H * 4); // add_ffn_alpha
            w_plan.reserveDefault(H * 4); // add_ffn_beta
            w_plan.reserveDefault(qkvg_alloc_bytes); // qkvg_proj
            w_plan.reserveDefault(o_alloc_bytes); // o_proj
            w_plan.reserveDefault(E * H * 4); // router_weight
            w_plan.reserveDefault(E * 4); // router_bias
            w_plan.reserveDefault(pre_alloc_bytes); // pre_expert_proj
            w_plan.reserveDefault(post_alloc_bytes); // post_expert_proj
        }

        var w_arena = try GpuArena.initFromPlan(&ctx, &w_plan);
        errdefer w_arena.deinit(&ctx);
        try w_arena.commit(&ctx);
        if (cfg.gpu_first_touch) {
            try w_arena.firstTouchStriped(&ctx);
        }

        var weights = DenseWeights{
            .arena = w_arena,
            .embed_tokens = w_arena.allocDefault(embed_alloc_bytes),
            .final_norm = w_arena.allocDefault(H * 2),
            .lm_head_local = w_arena.allocDefault(v_local * H * 2),
            .layers = undefined,
            .num_layers = cfg.num_layers,
        };
        for (0..cfg.num_layers) |l| {
            weights.layers[l] = .{
                .input_layernorm = w_arena.allocDefault(H * 2),
                .pre_feedforward_layernorm = w_arena.allocDefault(H * 2),
                .post_feedforward_layernorm = w_arena.allocDefault(H * 2),
                .pre_expert_norm = w_arena.allocDefault(MH * 2),
                .post_expert_norm = w_arena.allocDefault(MH * 2),
                .add_attn_alpha = w_arena.allocDefault(H * 4),
                .add_attn_beta = w_arena.allocDefault(H * 4),
                .add_ffn_alpha = w_arena.allocDefault(H * 4),
                .add_ffn_beta = w_arena.allocDefault(H * 4),
                .qkvg_proj = w_arena.allocDefault(qkvg_alloc_bytes),
                .o_proj = w_arena.allocDefault(o_alloc_bytes),
                .router_weight = w_arena.allocDefault(E * H * 4),
                .router_bias = w_arena.allocDefault(E * 4),
                .pre_expert_proj = w_arena.allocDefault(pre_alloc_bytes),
                .post_expert_proj = w_arena.allocDefault(post_alloc_bytes),
            };
        }

        // Parallel F_NOCACHE load of all Tier-0 dense weights
        {
            const n_jobs = 3 + cfg.num_layers;
            const jobs = try allocator.alloc(DenseLoadJob, n_jobs);
            defer allocator.free(jobs);
            jobs[0] = .{ .kind = .embed };
            jobs[1] = .{ .kind = .final_norm };
            jobs[2] = .{ .kind = .lm_head };
            for (0..cfg.num_layers) |l| {
                jobs[3 + l] = .{ .kind = .layer, .layer = l };
            }

            var shared = DenseLoadShared{
                .store = &store,
                .weights = &weights,
                .rank = cfg.rank,
                .world_size = world_size,
                .hq_local = hq_local,
                .hk_local = hk_local,
                .v_local = v_local,
                .vocab_offset = vocab_offset,
                .zip12_dense = cfg.zip12_dense,
                .offload_embed = cfg.offload_embed,
                .jobs = jobs,
                .next = std.atomic.Value(usize).init(0),
                .has_err = std.atomic.Value(bool).init(false),
            };
            const n_th = @max(@as(usize, 1), @min(cfg.load_threads, 16));
            const threads = try allocator.alloc(std.Thread, n_th);
            defer allocator.free(threads);
            for (0..n_th) |t| {
                threads[t] = try std.Thread.spawn(.{}, denseLoadWorker, .{&shared});
            }
            for (threads) |th| th.join();
            if (shared.has_err.load(.acquire)) {
                return error.DenseWeightLoadFailed;
            }
        }

        // 1b. Load Rank-0 Vision + Audio towers (~3.81 GiB) if enabled
        var mm_weights_opt: ?mm_mod.MultimodalWeights = null;
        var mm_encoder_opt: ?mm_mod.MultimodalEncoder = null;
        if (cfg.rank == 0 and cfg.load_multimodal) {
            mm_weights_opt = try mm_mod.MultimodalWeights.load(allocator, &ctx, &store, cfg.load_threads, cfg.gpu_first_touch);
            mm_encoder_opt = try mm_mod.MultimodalEncoder.init(&ctx, mm_weights_opt.?.vision, mm_weights_opt.?.audio);
        }
        errdefer {
            if (mm_encoder_opt) |*enc| enc.deinit();
            if (mm_weights_opt) |*mw| mw.deinit(&ctx);
        }

        var eff_cfg = cfg;
        if (eff_cfg.max_ctx < 32768 and eff_cfg.swa_capacity == 17408) {
            eff_cfg.swa_capacity = @min(@as(usize, 10240), @max(eff_cfg.max_ctx, constants.SLIDING_WINDOW + eff_cfg.prefill_chunk));
        }
        // 2. Allocate KV Cache
        var kv = try KvCache.init(&ctx, eff_cfg.kv_mode, eff_cfg.max_ctx, eff_cfg.swa_capacity, eff_cfg.num_layers, eff_cfg.gpu_first_touch);
        errdefer kv.deinit(&ctx);

        // 3. Allocate Scratch Buffers
        const B_MAX = cfg.prefill_chunk;
        const KTOP = constants.TOP_K;
        const MI = constants.MOE_INTERMEDIATE_SIZE;
        var s_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        s_plan.reserveDefault(B_MAX * 4); // token_ids
        s_plan.reserveDefault(B_MAX * H * 4); // hidden_a
        s_plan.reserveDefault(B_MAX * H * 4); // hidden_b
        s_plan.reserveDefault(B_MAX * H * 2); // norm_buf
        s_plan.reserveDefault(B_MAX * qkvg_local * 2); // qkvg_buf
        s_plan.reserveDefault(B_MAX * q_local * 2); // q_buf
        s_plan.reserveDefault(B_MAX * q_local * 2); // attn_out
        s_plan.reserveDefault(B_MAX * H * 2); // branch_buf
        s_plan.reserveDefault(B_MAX * H * 4); // branch_buf_f32
        s_plan.reserveDefault(16 * MAX_DECODE_SPLITS * hq_local * constants.HEAD_DIM * 4); // decode_partial_o
        s_plan.reserveDefault(16 * MAX_DECODE_SPLITS * hq_local * 8); // decode_partial_ml
        s_plan.reserveDefault(B_MAX * E * 4); // router_logits
        s_plan.reserveDefault(B_MAX * KTOP * 4); // expert_inds
        s_plan.reserveDefault(B_MAX * KTOP * 4); // expert_weights
        s_plan.reserveDefault((2 * E + 1) * 4); // expert_offsets
        s_plan.reserveDefault(B_MAX * KTOP * 4); // sorted_routes
        s_plan.reserveDefault(B_MAX * MH * 2); // moe_pre_raw
        s_plan.reserveDefault(B_MAX * MH * 2); // moe_pre_norm
        s_plan.reserveDefault(B_MAX * KTOP * MI * 2); // moe_mid
        s_plan.reserveDefault(B_MAX * KTOP * MH * 2); // moe_down
        s_plan.reserveDefault(B_MAX * MH * 2); // moe_combined
        s_plan.reserveDefault(B_MAX * MH * 4); // moe_combined_f32
        s_plan.reserveDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)); // expert_ptrs
        s_plan.reserveDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)); // expert_ptrs_warm
        s_plan.reserveDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)); // expert_ptrs_cold
        s_plan.reserveDefault(E * 4); // active_experts
        s_plan.reserveDefault(MAX_EVAL_BATCH * H * 4); // eval_hidden_f32
        s_plan.reserveDefault(MAX_EVAL_BATCH * H * 2); // eval_hidden_bf16
        s_plan.reserveDefault(MAX_EVAL_BATCH * v_local * 4); // lm_logits_local
        s_plan.reserveDefault(MAX_EVAL_BATCH * @sizeOf(kernels_mod.LocalTopKOutput)); // topk_local
        s_plan.reserveDefault(16 * H * 2); // lookahead_norm_buf
        s_plan.reserveDefault(16 * E * 4); // lookahead_logits
        s_plan.reserveDefault(16 * KTOP * 4); // lookahead_inds
        s_plan.reserveDefault(16 * KTOP * 4); // lookahead_weights
        s_plan.reserveDefault(B_MAX * H * 2); // embed_stage
        s_plan.reserveDefault(B_MAX * 4); // multi_pos
        s_plan.reserveDefault(64); // dummy_zero

        var s_arena = try GpuArena.initFromPlan(&ctx, &s_plan);
        errdefer s_arena.deinit(&ctx);
        try s_arena.commit(&ctx);
        if (cfg.gpu_first_touch) {
            try s_arena.firstTouchStriped(&ctx);
        }

        const scratch = ScratchBuffers{
            .arena = s_arena,
            .token_ids = s_arena.allocDefault(B_MAX * 4),
            .hidden_a = s_arena.allocDefault(B_MAX * H * 4),
            .hidden_b = s_arena.allocDefault(B_MAX * H * 4),
            .norm_buf = s_arena.allocDefault(B_MAX * H * 2),
            .qkvg_buf = s_arena.allocDefault(B_MAX * qkvg_local * 2),
            .q_buf = s_arena.allocDefault(B_MAX * q_local * 2),
            .attn_out = s_arena.allocDefault(B_MAX * q_local * 2),
            .branch_buf = s_arena.allocDefault(B_MAX * H * 2),
            .branch_buf_f32 = s_arena.allocDefault(B_MAX * H * 4),
            .decode_partial_o = s_arena.allocDefault(16 * MAX_DECODE_SPLITS * hq_local * constants.HEAD_DIM * 4),
            .decode_partial_ml = s_arena.allocDefault(16 * MAX_DECODE_SPLITS * hq_local * 8),
            .router_logits = s_arena.allocDefault(B_MAX * E * 4),
            .expert_inds = s_arena.allocDefault(B_MAX * KTOP * 4),
            .expert_weights = s_arena.allocDefault(B_MAX * KTOP * 4),
            .expert_offsets = s_arena.allocDefault((2 * E + 1) * 4),
            .sorted_routes = s_arena.allocDefault(B_MAX * KTOP * 4),
            .moe_pre_raw = s_arena.allocDefault(B_MAX * MH * 2),
            .moe_pre_norm = s_arena.allocDefault(B_MAX * MH * 2),
            .moe_mid = s_arena.allocDefault(B_MAX * KTOP * MI * 2),
            .moe_down = s_arena.allocDefault(B_MAX * KTOP * MH * 2),
            .moe_combined = s_arena.allocDefault(B_MAX * MH * 2),
            .moe_combined_f32 = s_arena.allocDefault(B_MAX * MH * 4),
            .expert_ptrs = s_arena.allocDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)),
            .expert_ptrs_warm = s_arena.allocDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)),
            .expert_ptrs_cold = s_arena.allocDefault(E * @sizeOf(kernels_mod.ExpertAddrEntry)),
            .active_experts = s_arena.allocDefault(E * 4),
            .eval_hidden_f32 = s_arena.allocDefault(MAX_EVAL_BATCH * H * 4),
            .eval_hidden_bf16 = s_arena.allocDefault(MAX_EVAL_BATCH * H * 2),
            .lm_logits_local = s_arena.allocDefault(MAX_EVAL_BATCH * v_local * 4),
            .topk_local = s_arena.allocDefault(MAX_EVAL_BATCH * @sizeOf(kernels_mod.LocalTopKOutput)),
            .lookahead_norm_buf = s_arena.allocDefault(16 * H * 2),
            .lookahead_logits = s_arena.allocDefault(16 * E * 4),
            .lookahead_inds = s_arena.allocDefault(16 * KTOP * 4),
            .lookahead_weights = s_arena.allocDefault(16 * KTOP * 4),
            .embed_stage = s_arena.allocDefault(B_MAX * H * 2),
            .multi_pos = s_arena.allocDefault(B_MAX * 4),
            .dummy_zero = s_arena.allocDefault(64),
        };
        @memset(scratch.dummy_zero.asBytes(), 0);

        // 3b. Optional BF16 TP=2 DFlash2 Speculative Drafter (~4.8 GiB/rank, accounted in tier0_total)
        var spec_opt: ?speculative.Speculator = null;
        if (cfg.spec_dflash2) {
            var sp_init = try speculative.Speculator.init(
                allocator,
                &ctx,
                cfg.draft_dir,
                cfg.rank,
                world_size,
                cfg.gpu_first_touch,
                cfg.draft_k,
                cfg.adaptive_k,
                cfg.zip12_dense,
                cfg.draft_q4,
            );
            sp_init.bayes_pruner = cfg.bayes_pruner;
            sp_init.adaptive_slot_thresh = cfg.adaptive_slot_thresh;
            sp_init.adaptive_cum_thresh = cfg.adaptive_cum_thresh;
            sp_init.spec_tree = cfg.spec_tree;
            sp_init.tree_max_nodes = cfg.tree_max_nodes;
            sp_init.tree_cum_thresh = cfg.tree_cum_thresh;
            sp_init.prompt_lookup = cfg.prompt_lookup;
            spec_opt = sp_init;
        }
        errdefer if (spec_opt) |*sp| sp.deinit(&ctx);

        // 4. Initialize Layer-Stratified TierBank inside remaining node budget (<= 440 GiB node cap)
        // Account for temporary layerwise prefill arena headroom (`max_ctx * 8192 * 4` B) so total wired stays <= 440 GiB even at full 128K+ prefill.
        const mm_total: usize = if (mm_weights_opt) |*mw| mw.arena.total_capacity else 0;
        const spec_total: usize = if (spec_opt) |*sp| sp.totalBytes() else 0;
        const tier0_total = w_arena.total_capacity + s_arena.total_capacity + mm_total + spec_total;
        const base_kv_bytes: usize = 1314914304; // 32K KV baseline (1.225 GiB)
        const extra_kv_and_prefill: usize = if (cfg.max_ctx > 65536)
            (kv.totalBytes() -| base_kv_bytes) + (cfg.max_ctx * constants.HIDDEN_SIZE * 4) / 2
        else
            0;
        const adj_tier1_budget: usize = if (cfg.tier1_budget_bytes > extra_kv_and_prefill and cfg.tier1_budget_bytes >= 368 * 1024 * 1024 * 1024)
            @max(366 * 1024 * 1024 * 1024, cfg.tier1_budget_bytes - extra_kv_and_prefill)
        else
            cfg.tier1_budget_bytes;
        var zip11_sidecar_opt: ?*bf16_zip11.Zip11Sidecar = null;
        if (cfg.zip11) {
            if (cfg.zip11_cache_path) |zpath| {
                zip11_sidecar_opt = bf16_zip11.Zip11Sidecar.openReadOnly(allocator, zpath, cfg.rank) catch |err| blk: {
                    std.debug.print("[zip11-sidecar] rank={d} warning: could not open '{s}': {s} (falling back to raw safetensors)\n", .{ cfg.rank, zpath, @errorName(err) });
                    break :blk null;
                };
            }
        }
        errdefer if (zip11_sidecar_opt) |sc| sc.deinit(allocator);

        const bank = try TierBank.init(allocator, &ctx, &store, .{
            .rank = cfg.rank,
            .num_layers = cfg.num_layers,
            .num_experts = constants.NUM_EXPERTS,
            .experts_per_rank = if (cfg.solo) constants.NUM_EXPERTS else constants.EXPERTS_PER_RANK,
            .tier1_budget_bytes = adj_tier1_budget,
            .conveyor_slots = cfg.conveyor_slots,
            .expert_gate_up_bytes = if (cfg.zip10) bf16_zip10.ZIP10_GATE_UP_BYTES else if (cfg.zip11) bf16_zip11.ZIP11_GATE_UP_BYTES else if (cfg.zip12) bf16_zip12.ZIP12_GATE_UP_BYTES else constants.EXPERT_GATE_UP_BYTES,
            .expert_down_bytes = if (cfg.zip10) bf16_zip10.ZIP10_DOWN_BYTES else if (cfg.zip11) bf16_zip11.ZIP11_DOWN_BYTES else if (cfg.zip12) bf16_zip12.ZIP12_DOWN_BYTES else constants.EXPERT_DOWN_BYTES,
            .num_storage_threads = @max(@as(usize, 4), @min(cfg.load_threads, 16)),
            .node_budget_bytes = @intCast(cfg.node_budget_bytes),
            .tier0_bytes = tier0_total,
            .kv_bytes = kv.totalBytes(),
            .safety_margin_bytes = cfg.safety_margin_bytes,
            .gpu_first_touch = cfg.gpu_first_touch,
            .stratify_by_layer = true,
            .zero_copy_conveyor_swap = cfg.zero_copy_swap,
            .lfu_admission = cfg.lfu_admission,
            .prio_io = cfg.prio_io,
            .raw_conveyor = cfg.raw_conveyor and (cfg.zip11 or cfg.zip12 or cfg.zip10),
            .read_expert_fn = if (cfg.zip10) bf16_zip10.readExpertCallback else if (cfg.zip11) bf16_zip11.readExpertCallback else if (cfg.zip12) bf16_zip12.readExpertCallback else null,
            .read_expert_part_fn = if (cfg.zip10) bf16_zip10.readExpertPartCallback else if (cfg.zip11) bf16_zip11.readExpertPartCallback else if (cfg.zip12) bf16_zip12.readExpertPartCallback else null,
            .custom_stripe_parts = if (cfg.zip10) bf16_zip10.ZIP10_TOTAL_STRIPES else if (cfg.zip11) bf16_zip11.ZIP11_TOTAL_STRIPES else if (cfg.zip12) bf16_zip12.ZIP12_TOTAL_STRIPES else 0,
            .read_expert_ctx = if (zip11_sidecar_opt) |sc| @ptrCast(sc) else null,
        });
        errdefer bank.deinit();

        // Pre-warm stratified Tier-1 slots in parallel across 16 F_NOCACHE threads:
        // - If `expert_profile_path` is provided (MEXP v1 binary), rank by empirical frequency descending
        //   AND compute optimal greedy marginal-gain water-filling per-layer slot counts!
        // - Otherwise fall back to uniform slots ranked by router_bias descending.
        if (cfg.prewarm_tier1 and bank.layer_slot_start.len > 0) {
            const t_pw0 = nowNs();
            var prof_hist: ?[]u64 = null;
            defer if (prof_hist) |ph| allocator.free(ph);
            if (cfg.expert_profile_path) |pp| {
                const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{pp}, 0);
                defer allocator.free(path_z);
                if (fopen(path_z.ptr, "rb")) |f| {
                    defer _ = fclose(f);
                    var hdr: MexpHeader = undefined;
                    if (fread(@ptrCast(&hdr), 1, @sizeOf(MexpHeader), f) == @sizeOf(MexpHeader) and
                        std.mem.eql(u8, &hdr.magic, "MEXP") and hdr.version == 1 and
                        hdr.num_layers == cfg.num_layers and hdr.num_experts == constants.NUM_EXPERTS)
                    {
                        const n_entries = cfg.num_layers * constants.NUM_EXPERTS;
                        const buf = try allocator.alloc(u64, n_entries);
                        const want_bytes = n_entries * @sizeOf(u64);
                        if (fread(@ptrCast(buf.ptr), 1, want_bytes, f) == want_bytes) {
                            prof_hist = buf;
                        } else {
                            allocator.free(buf);
                        }
                    }
                }
            }

            var ranked_per_layer = try allocator.alloc([]u16, cfg.num_layers);
            var built_l: usize = 0;
            defer {
                for (0..built_l) |li| allocator.free(ranked_per_layer[li]);
                allocator.free(ranked_per_layer);
            }
            const Cand = struct { eid: u16, freq: u64, bias: f32 };
            var cands: [constants.NUM_EXPERTS]Cand = undefined;

            for (0..cfg.num_layers) |l| {
                const biases = weights.layers[l].router_bias.asConstSlice(f32);
                var n_c: usize = 0;
                for (0..constants.NUM_EXPERTS) |eid| {
                    if (!cfg.solo and constants.expertOwnerRank(eid) != cfg.rank) continue;
                    const freq: u64 = if (prof_hist) |ph| ph[l * constants.NUM_EXPERTS + eid] else 0;
                    cands[n_c] = .{ .eid = @intCast(eid), .freq = freq, .bias = biases[eid] };
                    n_c += 1;
                }
                std.mem.sort(Cand, cands[0..n_c], {}, struct {
                    fn desc(_: void, a: Cand, b: Cand) bool {
                        if (a.freq != b.freq) return a.freq > b.freq;
                        if (a.bias != b.bias) return a.bias > b.bias;
                        return a.eid < b.eid;
                    }
                }.desc);
                const list = try allocator.alloc(u16, n_c);
                for (0..n_c) |k| list[k] = cands[k].eid;
                ranked_per_layer[l] = list;
                built_l += 1;
            }

            // Greedy marginal-gain water-filling when an empirical profile was loaded
            if (prof_hist) |ph| {
                const n_l = cfg.num_layers;
                const total_slots = bank.tier1_slots.len;
                const max_per: usize = if (cfg.solo) constants.NUM_EXPERTS else constants.EXPERTS_PER_RANK;
                const min_per: usize = @min(@as(usize, 24), total_slots / n_l);
                const counts = try allocator.alloc(usize, n_l);
                defer allocator.free(counts);
                @memset(counts, min_per);
                var rem_slots: usize = total_slots - (min_per * n_l);
                while (rem_slots > 0) {
                    var best_l: ?usize = null;
                    var best_gain: u64 = 0;
                    for (0..n_l) |l| {
                        const c = counts[l];
                        if (c >= max_per or c >= ranked_per_layer[l].len) continue;
                        const next_eid = ranked_per_layer[l][c];
                        const gain = ph[l * constants.NUM_EXPERTS + next_eid];
                        if (best_l == null or gain > best_gain) {
                            best_gain = gain;
                            best_l = l;
                        }
                    }
                    const pick = best_l orelse break;
                    counts[pick] += 1;
                    rem_slots -= 1;
                }
                bank.setLayerSlotCounts(counts);

                var min_c: usize = max_per;
                var max_c: usize = 0;
                var covered: u64 = 0;
                var total_h: u64 = 0;
                for (0..n_l) |l| {
                    if (counts[l] < min_c) min_c = counts[l];
                    if (counts[l] > max_c) max_c = counts[l];
                    for (ranked_per_layer[l], 0..) |eid, rk| {
                        const f = ph[l * constants.NUM_EXPERTS + eid];
                        total_h += f;
                        if (rk < counts[l]) covered += f;
                    }
                }
                const cov_pct = if (total_h > 0) 100.0 * @as(f64, @floatFromInt(covered)) / @as(f64, @floatFromInt(total_h)) else 0.0;
                std.debug.print(
                    "[rank={d}] Empirical water-fill profile loaded: slots/layer min={d} max={d}, static coverage={d:.2}%\n",
                    .{ cfg.rank, min_c, max_c, cov_pct },
                );
            }

            try bank.prewarmLayerExperts(ranked_per_layer[0..built_l], cfg.load_threads);
            const pw_s = @as(f64, @floatFromInt(nowNs() - t_pw0)) / 1e9;
            std.debug.print(
                "[rank={d}] Pre-warmed {d} stratified Tier-1 expert slots ({d:.1} GiB) in {d:.2}s\n",
                .{
                    cfg.rank,
                    bank.ledger.tier1_used_slots,
                    @as(f64, @floatFromInt(bank.ledger.tier1_used_slots * bank.expert_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    pw_s,
                },
            );
        }

        var embed_tags_opt: ?[]u32 = null;
        var embed_data_opt: ?[]u8 = null;
        var embed_bounce_opt: ?[]u8 = null;
        if (cfg.offload_embed) {
            const tags = try allocator.alloc(u32, 4096);
            @memset(tags, 0xFFFF_FFFF);
            errdefer allocator.free(tags);
            const data = try std.heap.c_allocator.alignedAlloc(u8, .@"64", 4096 * H * 2);
            errdefer std.heap.c_allocator.free(data);
            const bnc = try std.heap.c_allocator.alignedAlloc(u8, .@"64", 64 * 1024);
            embed_tags_opt = tags;
            embed_data_opt = data;
            embed_bounce_opt = bnc;
        }

        eng.* = .{
            .allocator = allocator,
            .cfg = eff_cfg,
            .world_size = world_size,
            .hq_local = hq_local,
            .hk_local = hk_local,
            .q_local = q_local,
            .kv_local = kv_local,
            .qkvg_local = qkvg_local,
            .v_local = v_local,
            .vocab_offset = vocab_offset,
            .inspection = inspection,
            .store = store,
            .ctx = ctx,
            .ks = ks,
            .rdma = rdma_opt,
            .weights = weights,
            .mm_weights = mm_weights_opt,
            .mm_encoder = mm_encoder_opt,
            .kv = kv,
            .scratch = scratch,
            .spec = spec_opt,
            .zip11_sidecar = zip11_sidecar_opt,
            .bank = bank,
            .embed_cache_tags = embed_tags_opt,
            .embed_cache_data = embed_data_opt,
            .embed_bounce = embed_bounce_opt,
        };
        eng.samplePeakWired();

        if (eng.rdma) |*r| {
            try r.barrier();
            r.setPollTimeoutMs(30_000);
        }
        return eng;
    }

    pub fn deinit(self: *Engine) void {
        self.kv_token_history.deinit(self.allocator);
        if (self.embed_cache_tags) |t| self.allocator.free(t);
        if (self.embed_cache_data) |d| std.heap.c_allocator.free(d);
        if (self.embed_bounce) |b| std.heap.c_allocator.free(b);
        if (self.cached_telemetry_json) |buf| {
            self.allocator.free(buf);
            self.cached_telemetry_json = null;
        }
        self.bank.deinit();
        if (self.zip11_sidecar) |sc| sc.deinit(self.allocator);
        if (self.spec) |*sp| sp.deinit(&self.ctx);
        self.scratch.arena.deinit(&self.ctx);
        self.kv.deinit(&self.ctx);
        if (self.mm_encoder) |*enc| enc.deinit();
        if (self.mm_weights) |*mw| mw.deinit(&self.ctx);
        self.weights.arena.deinit(&self.ctx);
        if (self.rdma) |*r| r.deinit();
        self.ks.deinit();
        self.ctx.deinit();
        self.store.deinit();
        self.inspection.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn samplePeakWired(self: *Engine) void {
        const tel = self.ctx.memoryTelemetry();
        const peak = @max(tel.task_rss_bytes, tel.agx_in_use_system_bytes);
        if (peak > self.peak_wired_bytes) self.peak_wired_bytes = peak;
    }

    pub fn localRankTelemetry(self: *Engine) RankTelemetry {
        self.samplePeakWired();
        const tel = self.ctx.memoryTelemetry();
        const stats = self.bank.getStats();
        const part_bytes = if (self.cfg.rank == 0)
            self.inspection.rank0_expert_bytes
        else
            self.inspection.rank1_expert_bytes;
        const expert_ram = @min(part_bytes, @as(u64, self.bank.tier1_slots.len) * @as(u64, self.bank.expert_bytes));
        const expert_ssd = part_bytes -| expert_ram;
        const mm_bytes: u64 = if (self.mm_weights) |*mw| mw.arena.total_capacity else 0;
        const spec_bytes: u64 = if (self.spec) |*sp| sp.totalBytes() else 0;
        return .{
            .dense_ram_bytes = self.weights.arena.total_capacity + self.scratch.arena.total_capacity + mm_bytes + spec_bytes,
            .expert_ram_bytes = expert_ram,
            .expert_ssd_bytes = expert_ssd,
            .kv_ram_bytes = self.kv.totalBytes(),
            .peak_wired_bytes = self.peak_wired_bytes,
            .swap_used_bytes = tel.swap_used_bytes,
            .expert_hits = stats.expert_hits,
            .expert_misses = stats.expert_misses,
            .ssd_bytes_read = stats.ssd_bytes_read,
            .prefetch_hits = stats.prefetch_hits,
            .evictions = stats.evictions,
        };
    }

    pub fn resetKv(self: *Engine) !void {
        if (self.cfg.rank == 0) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.reset_kv) };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            }
        }
        self.kv_pos = 0;
        self.draft_kv_synced_pos = 0;
        if (self.spec) |*sp| sp.resetKv();
        self.kv_token_history.clearRetainingCapacity();
        self.kv_had_media = false;
        self.exact_cache_valid = false;
        self.exact_cache_prompt_len = 0;
        self.exact_cache_prompt_hash = 0;
        self.exact_cache_has_tok1 = false;
        self.exact_cache_tok0 = 0;
        self.stream_is_a = true;
    }

    pub fn setKvPos(self: *Engine, new_pos: usize) !void {
        if (new_pos == 0) return self.resetKv();
        if (self.cfg.rank == 0) {
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{
                    .op = @intFromEnum(CtrlOp.set_kv_pos),
                    .arg0 = @intCast(new_pos),
                };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            }
        }
        self.kv_pos = new_pos;
        if (self.draft_kv_synced_pos > new_pos) self.draft_kv_synced_pos = new_pos;
        if (self.spec) |*sp| sp.setCtxLen(new_pos);
        if (self.kv_token_history.items.len > new_pos) {
            self.kv_token_history.shrinkRetainingCapacity(new_pos);
        }
        self.stream_is_a = true;
    }

    /// Computes exact safe reusable KV prefix length respecting both Full-Attention and
    /// Sliding-Window (`swa_capacity` ring buffer) invariants. Requires >= 16 matching tokens
    /// so unique-nonce cold prefill benchmarks execute 100% uncached from pos=0.
    pub fn computeSafePrefixReuse(
        prev_tokens: []const u32,
        prev_kv_pos: usize,
        prev_had_media: bool,
        prompt_tokens: []const u32,
        has_media: bool,
        swa_capacity: usize,
    ) usize {
        if (prev_had_media or has_media or prev_kv_pos == 0 or prompt_tokens.len <= 16) return 0;
        const valid_hist = @min(prev_tokens.len, prev_kv_pos);
        const max_reusable = prompt_tokens.len - 1; // keep >= 1 token to materialize final hidden state
        const cmp_len = @min(valid_hist, max_reusable);
        var lcp: usize = 0;
        while (lcp < cmp_len and prev_tokens[lcp] == prompt_tokens[lcp]) : (lcp += 1) {}
        if (lcp < 16) return 0;
        // SWA ring-buffer safety: positions [lcp -| SLIDING_WINDOW .. lcp) must not have been overwritten by [lcp .. prev_kv_pos)
        const earliest_needed = lcp -| constants.SLIDING_WINDOW;
        if (prev_kv_pos - earliest_needed > swa_capacity) return 0;
        return lcp;
    }

    pub fn saveMergedExpertProfile(self: *Engine, out_path: []const u8) !void {
        if (self.cfg.rank != 0) return;
        const n = self.cfg.num_layers * constants.NUM_EXPERTS;
        const local_h = try self.allocator.alloc(u64, n);
        defer self.allocator.free(local_h);
        self.bank.copyRawHist(local_h);

        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.gather_expert_hist) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            const peer_h = try self.allocator.alloc(u64, n);
            defer self.allocator.free(peer_h);
            try r.exchange(@ptrCast(local_h.ptr), @ptrCast(peer_h.ptr), n * @sizeOf(u64));
            for (0..n) |idx| local_h[idx] += peer_h[idx];
        }

        const path_z = try std.fmt.allocPrintSentinel(self.allocator, "{s}", .{out_path}, 0);
        defer self.allocator.free(path_z);
        const f = fopen(path_z.ptr, "wb") orelse return error.FileOpenFailed;
        defer _ = fclose(f);
        const mhdr = MexpHeader{
            .num_layers = @intCast(self.cfg.num_layers),
            .num_experts = constants.NUM_EXPERTS,
        };
        _ = fwrite(@ptrCast(&mhdr), 1, @sizeOf(MexpHeader), f);
        _ = fwrite(@ptrCast(local_h.ptr), 1, n * @sizeOf(u64), f);
        std.debug.print("[rank=0] Saved merged empirical expert profile ({d} entries) to {s}\n", .{ n, out_path });
    }

    pub fn shutdownCluster(self: *Engine) void {
        if (self.cfg.rank == 0) {
            if (self.cfg.save_expert_profile_path) |sp| {
                self.saveMergedExpertProfile(sp) catch |err| {
                    std.debug.print("[rank=0] Warning: failed to save expert profile to {s}: {s}\n", .{ sp, @errorName(err) });
                };
            }
            if (self.rdma) |*r| {
                var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.shutdown) };
                r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader)) catch {};
            }
        }
    }

    // ------------------------------------------------------------------------
    // Core Forward Execution for Chunk `[pos .. pos + B)`
    // ------------------------------------------------------------------------

    fn collectLocalExpertsFromSlice(self: *Engine, inds: []const u32) []const u16 {
        self.epoch_ctr +%= 1;
        const ep = self.epoch_ctr;
        var n_u: usize = 0;
        for (inds) |e_u32| {
            const e: u16 = @intCast(e_u32);
            if (!self.cfg.solo and constants.expertOwnerRank(e) != self.cfg.rank) continue;
            if (self.seen_epoch[e] != ep) {
                self.seen_epoch[e] = ep;
                self.unique_buf[n_u] = e;
                n_u += 1;
            }
        }
        return self.unique_buf[0..n_u];
    }

    fn collectLocalExperts(self: *Engine, count: usize) []const u16 {
        return self.collectLocalExpertsFromSlice(self.scratch.expert_inds.asConstSlice(u32)[0..count]);
    }

    inline fn dispatchDenseLinear(self: *Engine, x_addr: u64, w_addr: u64, y_addr: u64, M: u32, N: u32, K: u32) void {
        if (self.cfg.zip12_dense) {
            self.ks.dispatchLinearZip12(&self.ctx, x_addr, w_addr, y_addr, M, N, K);
        } else {
            self.ks.dispatchLinearBf16(&self.ctx, x_addr, w_addr, y_addr, M, N, K);
        }
    }

    inline fn dispatchDenseLinearToF32(self: *Engine, x_addr: u64, w_addr: u64, y_addr: u64, M: u32, N: u32, K: u32) void {
        if (self.cfg.zip12_dense) {
            self.ks.dispatchLinearZip12ToF32(&self.ctx, x_addr, w_addr, y_addr, M, N, K);
        } else {
            self.ks.dispatchLinearBf16ToF32(&self.ctx, x_addr, w_addr, y_addr, M, N, K);
        }
    }

    fn prepareEmbeds(self: *Engine, tokens: []const u32, tok_ids_dst: ?[]u32) !u64 {
        if (!self.cfg.offload_embed) {
            if (tok_ids_dst) |dst| @memcpy(dst[0..tokens.len], tokens);
            return self.weights.embed_tokens.gpu_addr;
        }
        const row_bytes: usize = constants.HIDDEN_SIZE * 2;
        const info = try self.store.getRequired("model.language_model.embed_tokens.weight");
        const tags = self.embed_cache_tags.?;
        const cache = self.embed_cache_data.?;
        const bounce = self.embed_bounce.?;
        const stage = self.scratch.embed_stage.asBytes();
        for (tokens, 0..) |tok, i| {
            const slot: usize = tok & 4095;
            const c_off = slot * row_bytes;
            if (tags[slot] != tok) {
                try self.store.readTensorRangeWithBounce(info, @as(u64, tok) * @as(u64, row_bytes), cache[c_off .. c_off + row_bytes], bounce);
                tags[slot] = tok;
            }
            @memcpy(stage[i * row_bytes .. (i + 1) * row_bytes], cache[c_off .. c_off + row_bytes]);
            if (tok_ids_dst) |dst| dst[i] = @intCast(i);
        }
        return self.scratch.embed_stage.gpu_addr;
    }

    fn encodeAttention(self: *Engine, l: usize, B: u32, pos: u32) void {
        self.encodeAttentionWithBufs(
            l,
            B,
            pos,
            self.scratch.norm_buf.gpu_addr,
            self.scratch.qkvg_buf.gpu_addr,
            self.scratch.q_buf.gpu_addr,
            self.scratch.attn_out.gpu_addr,
            self.scratch.branch_buf_f32.gpu_addr,
        );
    }

    fn encodeAttentionWithBufs(
        self: *Engine,
        l: usize,
        B: u32,
        pos: u32,
        norm_buf_gpu: u64,
        qkvg_buf_gpu: u64,
        q_buf_gpu: u64,
        attn_out_gpu: u64,
        branch_buf_f32_gpu: u64,
    ) void {
        const lw = &self.weights.layers[l];
        const kvl = &self.kv.layers[l];
        const H: u32 = constants.HIDDEN_SIZE;
        const QKVG: u32 = @intCast(self.qkvg_local);
        const Q_DIM_L: u32 = @intCast(self.q_local);
        const HQ_L: u32 = @intCast(self.hq_local);
        const HK_L: u32 = @intCast(self.hk_local);
        const gate_col_off: u32 = (HQ_L + 2 * HK_L) * @as(u32, constants.HEAD_DIM);

        const is_full = constants.isFullAttentionLayer(l);
        const is_sliding_u32: u32 = if (is_full) 0 else 1;
        const use_rope_u32: u32 = is_sliding_u32;
        const kv_mode_u32: u32 = @intFromEnum(self.kv.mode);

        // 1. qkvg_proj
        self.dispatchDenseLinear(
            norm_buf_gpu,
            lw.qkvg_proj.gpu_addr,
            qkvg_buf_gpu,
            B,
            QKVG,
            H,
        );
        self.ctx.barrier();

        // 2. qk_norm + interleaved RoPE + KV store
        if (self.active_multi_slot) {
            self.ks.dispatchQkNormRopeKvStoreMs(
                &self.ctx,
                qkvg_buf_gpu,
                q_buf_gpu,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                kvl.k_scales.gpu_addr,
                kvl.v_scales.gpu_addr,
                self.scratch.multi_pos.gpu_addr,
                .{
                    .B = B,
                    .HQ = HQ_L,
                    .HK = HK_L,
                    .pos_offset = 0,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                    .ms_full_stride = self.active_ms_full_stride,
                    .ms_swa_stride = self.active_ms_swa_stride,
                },
            );
            self.ctx.barrier();

            self.ks.dispatchFlashDecodeGqaGateMs(
                &self.ctx,
                q_buf_gpu,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                kvl.k_scales.gpu_addr,
                kvl.v_scales.gpu_addr,
                qkvg_buf_gpu,
                attn_out_gpu,
                self.scratch.multi_pos.gpu_addr,
                .{
                    .B = B,
                    .HQ = HQ_L,
                    .HK = HK_L,
                    .pos_offset = 0,
                    .kv_capacity = kvl.capacity,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                    .num_splits = 1,
                    .gate_row_stride = QKVG,
                    .gate_col_offset = gate_col_off,
                    .ms_full_stride = self.active_ms_full_stride,
                    .ms_swa_stride = self.active_ms_swa_stride,
                },
            );
        } else {
            self.ks.dispatchQkNormRopeKvStore(
                &self.ctx,
                qkvg_buf_gpu,
                q_buf_gpu,
                kvl.k_data.gpu_addr,
                kvl.v_data.gpu_addr,
                kvl.k_scales.gpu_addr,
                kvl.v_scales.gpu_addr,
                .{
                    .B = B,
                    .HQ = HQ_L,
                    .HK = HK_L,
                    .pos_offset = pos,
                    .kv_capacity = kvl.capacity,
                    .use_rope = use_rope_u32,
                    .is_sliding = is_sliding_u32,
                    .kv_mode = kv_mode_u32,
                    .tree_mode = if (self.active_tree_mode and B <= 16) 1 else 0,
                    .tree_depths = self.active_tree_depths,
                },
            );
            self.ctx.barrier();

            // 3. FlashAttention (decode vs prefill) + o_norm + sigmoid(gate)
            // Use flash_decode_gqa_gate for B <= 8, tree verify, or linear spec verify (B <= 16)
            // so prefill B = 9..16 stays bit-identical to baseline flash_prefill_gqa_gate!
            if (B <= 8 or self.active_tree_mode or (B <= 16 and self.active_spec_verify)) {
                const eff_len: u32 = if (is_full) (pos + B) else @min(pos + B, constants.SLIDING_WINDOW);
                const num_splits: u32 = if (eff_len >= 16384) @min(@as(u32, MAX_DECODE_SPLITS), (eff_len + 2047) / 2048) else 1;
                self.ks.dispatchFlashDecodeGqaGate(
                    &self.ctx,
                    q_buf_gpu,
                    kvl.k_data.gpu_addr,
                    kvl.v_data.gpu_addr,
                    kvl.k_scales.gpu_addr,
                    kvl.v_scales.gpu_addr,
                    qkvg_buf_gpu,
                    attn_out_gpu,
                    self.scratch.decode_partial_o.gpu_addr,
                    self.scratch.decode_partial_ml.gpu_addr,
                    .{
                        .B = B,
                        .HQ = HQ_L,
                        .HK = HK_L,
                        .pos_offset = pos,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .num_splits = num_splits,
                        .gate_row_stride = QKVG,
                        .gate_col_offset = gate_col_off,
                        .tree_mode = if (self.active_tree_mode) 1 else 0,
                        .tree_depths = self.active_tree_depths,
                        .tree_masks = self.active_tree_masks,
                    },
                );
            } else {
                self.ks.dispatchFlashPrefillGqaGate(
                    &self.ctx,
                    q_buf_gpu,
                    kvl.k_data.gpu_addr,
                    kvl.v_data.gpu_addr,
                    kvl.k_scales.gpu_addr,
                    kvl.v_scales.gpu_addr,
                    qkvg_buf_gpu,
                    attn_out_gpu,
                    .{
                        .B = B,
                        .HQ = HQ_L,
                        .HK = HK_L,
                        .pos_offset = pos,
                        .kv_capacity = kvl.capacity,
                        .is_sliding = is_sliding_u32,
                        .kv_mode = kv_mode_u32,
                        .gate_row_stride = QKVG,
                        .gate_col_offset = gate_col_off,
                    },
                );
            }
        }
        self.ctx.barrier();

        // 4. TP=2 col-sharded o_proj -> branch_buf_f32 [B, 8192] F32
        self.dispatchDenseLinearToF32(
            attn_out_gpu,
            lw.o_proj.gpu_addr,
            branch_buf_f32_gpu,
            B,
            H,
            Q_DIM_L,
        );
    }

    fn stageOwnedExperts(
        self: *Engine,
        layer: usize,
        unique_owned: []const u16,
        pinned_mask: ?*[constants.NUM_EXPERTS]bool,
        stream_through: bool,
    ) !void {
        const ptr_slice = self.scratch.expert_ptrs.asSlice(kernels_mod.ExpertAddrEntry);
        @memset(ptr_slice, .{ .gate_up_addr = 0, .down_addr = 0 });
        if (unique_owned.len == 0) return;

        // Pass 1: Fast zero-IO check for experts ALREADY resident in Tier-1, pinning them BEFORE any wave eviction!
        var misses: [constants.NUM_EXPERTS]u16 = undefined;
        var n_misses: usize = 0;
        const layer_u16: u16 = @intCast(layer);

        for (unique_owned) |eid| {
            if (self.bank.tryHitAndPin(layer_u16, eid, true)) |ep| {
                if (pinned_mask) |pm| pm[eid] = true;
                ptr_slice[eid] = .{
                    .gate_up_addr = ep.gate_up_gpu,
                    .down_addr = ep.down_gpu,
                };
            } else {
                misses[n_misses] = eid;
                n_misses += 1;
            }
        }

        if (n_misses == 0) return;

        // Pass 2: Dispatch all cold misses in parallel across 16 F_NOCACHE threads:
        // - decode (`!stream_through`): reads directly into layer-stratified Tier-1 slots (zero 96 MiB memcpy)
        // - prefill (`stream_through`): reads into Conveyor slots (`in_use = true`) without evicting hot Tier-1 experts
        const miss_slice = misses[0..n_misses];
        self.bank.stageWaveAsync(layer_u16, miss_slice, stream_through);

        for (miss_slice) |eid| {
            const ep = try self.bank.getOrStageWithPolicy(layer_u16, eid, stream_through);
            if (ep.from_tier1) {
                if (self.bank.setPinned(layer_u16, eid, true)) {
                    if (pinned_mask) |pm| pm[eid] = true;
                }
            }
            ptr_slice[eid] = .{
                .gate_up_addr = ep.gate_up_gpu,
                .down_addr = ep.down_gpu,
            };
        }
    }

    fn unpinExperts(self: *Engine, layer: usize, unique_owned: []const u16) void {
        for (unique_owned) |eid| {
            _ = self.bank.setPinned(@intCast(layer), eid, false);
        }
    }

    fn unpinLayerMask(self: *Engine, layer: usize, pinned_mask: *[constants.NUM_EXPERTS]bool) void {
        for (pinned_mask.*, 0..) |is_p, eid| {
            if (is_p) {
                _ = self.bank.setPinned(@intCast(layer), @intCast(eid), false);
                pinned_mask[eid] = false;
            }
        }
    }

    inline fn isMediaPlaceholder(tid: u32) bool {
        return tid == constants.IMAGE_TOKEN_ID or tid == constants.VIDEO_TOKEN_ID or tid == constants.AUDIO_TOKEN_ID;
    }

    fn spliceMediaIntoF32Stream(
        tokens: []const u32,
        h_f32: []f32,
        media_embeds_bf16: []const u16,
    ) void {
        const H = constants.HIDDEN_SIZE;
        constants.assertEq(usize, h_f32.len, tokens.len * H, "spliceMediaIntoF32Stream h_f32 len");
        var m_idx: usize = 0;
        for (tokens, 0..) |tid, t| {
            if (isMediaPlaceholder(tid)) {
                const src_off = m_idx * H;
                constants.assertAlways(src_off + H <= media_embeds_bf16.len, "media_embeds_bf16 out of bounds");
                const dst_row = h_f32[t * H .. (t + 1) * H];
                const src_row = media_embeds_bf16[src_off .. src_off + H];
                for (0..H) |d| {
                    dst_row[d] = bf16ToF32(src_row[d]);
                }
                m_idx += 1;
            }
        }
        constants.assertEq(usize, m_idx * H, media_embeds_bf16.len, "exact media_embeds_bf16 consumption");
    }

    /// Runs `T` tokens layer-by-layer `(layer outer, chunk inner)` so each layer's active
    /// experts (`<= 12 GiB/node`) stay 100% resident in Tier-1 across all prefill chunks,
    /// eliminating multi-chunk SSD thrashing for large prompts / `kld_corpus.txt`.
    fn forwardPrefillLayerWiseLocal(self: *Engine, tokens: []const u32, save_positions: []const u32, media_embeds_opt: ?[]const u16, capture_taps: bool) !void {
        const T = tokens.len;
        constants.assertAlways(T > 0, "tokens must be non-empty");
        constants.assertAlways(self.kv_pos + T <= self.cfg.max_ctx, "KV cache max_ctx exceeded");
        constants.assertAlways(save_positions.len <= MAX_EVAL_BATCH, "save_positions <= MAX_EVAL_BATCH");

        const H: u32 = constants.HIDDEN_SIZE;
        const MH: u32 = constants.MOE_HIDDEN_SIZE;
        const MI: u32 = constants.MOE_INTERMEDIATE_SIZE;
        const E: u32 = constants.NUM_EXPERTS;
        const KTOP: u32 = constants.TOP_K;
        const start_pos = self.kv_pos;

        const G_CAP: usize = @min(T, 18432);
        var h_plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        h_plan.reserveDefault(T * H * 4); // h_all
        h_plan.reserveDefault(G_CAP * H * 4); // g_hidden_b
        h_plan.reserveDefault(G_CAP * MH * 2); // g_moe_pre_norm
        h_plan.reserveDefault(G_CAP * KTOP * 4); // g_expert_inds
        h_plan.reserveDefault(G_CAP * KTOP * 4); // g_expert_weights
        h_plan.reserveDefault(G_CAP * KTOP * 4); // g_sorted_routes
        h_plan.reserveDefault(G_CAP * KTOP * MI * 2); // g_moe_mid
        h_plan.reserveDefault(G_CAP * KTOP * MH * 2); // g_moe_down
        h_plan.reserveDefault(G_CAP * MH * 2); // g_moe_combined
        var h_arena = try GpuArena.initFromPlan(&self.ctx, &h_plan);
        defer h_arena.deinit(&self.ctx);
        try h_arena.commit(&self.ctx);
        const h_all = h_arena.allocDefault(T * H * 4);
        const g_hidden_b = h_arena.allocDefault(G_CAP * H * 4);
        const g_moe_pre_norm = h_arena.allocDefault(G_CAP * MH * 2);
        const g_expert_inds = h_arena.allocDefault(G_CAP * KTOP * 4);
        const g_expert_weights = h_arena.allocDefault(G_CAP * KTOP * 4);
        const g_sorted_routes = h_arena.allocDefault(G_CAP * KTOP * 4);
        const g_moe_mid = h_arena.allocDefault(G_CAP * KTOP * MI * 2);
        const g_moe_down = h_arena.allocDefault(G_CAP * KTOP * MH * 2);
        const g_moe_combined = h_arena.allocDefault(G_CAP * MH * 2);

        // 1. Initial Embedding + weightless RMSNorm(1e-5) for all T tokens
        var off: usize = 0;
        while (off < T) {
            const B = @min(self.cfg.prefill_chunk, T - off);
            const B_u32: u32 = @intCast(B);
            const emb_gpu = try self.prepareEmbeds(tokens[off .. off + B], self.scratch.token_ids.asSlice(u32));
            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.ks.dispatchEmbedTokensNorm(
                &self.ctx,
                self.scratch.token_ids.gpu_addr,
                emb_gpu,
                self.scratch.dummy_zero.gpu_addr,
                h_all.gpu_addr + @as(u64, off) * @as(u64, H) * 4,
                self.scratch.norm_buf.gpu_addr,
                .{ .B = B_u32, .D = H, .do_pre_norm = 0 },
            );
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();
            off += B;
        }

        if (media_embeds_opt) |me| {
            spliceMediaIntoF32Stream(tokens, h_all.asSlice(f32)[0 .. T * H], me);
        }
        if (self.rdma) |*r| {
            try r.barrier();
        }

        // Move 37 R5 (S2) + R6: Zero-RAM Double-Buffered Phase A/C Sub-Chunk Aliasing onto lifetime-disjoint
        // g_moe_mid / g_moe_down! Collapses 16K Phase A/C CBs 4x AND overlaps 87.5% of A_rdma & B_rdma with GPU!
        const max_swa_safe_b: usize = self.cfg.swa_capacity -| (constants.SLIDING_WINDOW + 64);
        var ac_chunk: usize = self.cfg.prefill_chunk;
        var ac_norm_gpu: u64 = self.scratch.norm_buf.gpu_addr;
        var ac_qkvg_gpu: u64 = self.scratch.qkvg_buf.gpu_addr;
        var ac_q_gpu: u64 = self.scratch.q_buf.gpu_addr;
        var ac_attn_out_gpu: u64 = self.scratch.attn_out.gpu_addr;
        var ac_moe_pre_raw_gpu: u64 = self.scratch.moe_pre_raw.gpu_addr;
        var ac_router_logits_gpu: u64 = self.scratch.router_logits.gpu_addr;
        var ac_branch_f32_gpu: [2]u64 = .{ self.scratch.branch_buf_f32.gpu_addr, self.scratch.branch_buf_f32.gpu_addr };
        var ac_branch_f32_host: [2][*]f32 = .{ self.scratch.branch_buf_f32.asSlice(f32).ptr, self.scratch.branch_buf_f32.asSlice(f32).ptr };
        var ac_branch_bf16_gpu: u64 = self.scratch.branch_buf.gpu_addr;
        var ac_can_overlap_a: bool = false;
        const disable_pf_overlap: bool = (std.c.getenv("MUSE_PREFILL_NO_OVERLAP") != null);
        {
            const align256 = struct {
                inline fn f(n: usize) usize {
                    return (n + 255) & ~@as(usize, 255);
                }
            }.f;
            const cands = [_]usize{ 2048, 1024, self.cfg.prefill_chunk };
            for (cands) |cand| {
                if (cand == 0 or cand > G_CAP or cand > max_swa_safe_b) continue;
                const off_norm: usize = 0;
                const off_qkvg: usize = off_norm + align256(cand * H * 2);
                const off_q: usize = off_qkvg + align256(cand * self.qkvg_local * 2);
                const off_attn: usize = off_q + align256(cand * self.q_local * 2);
                const off_mpre: usize = off_attn + align256(cand * self.q_local * 2);
                const off_rlog: usize = off_mpre + align256(cand * MH * 2);
                const need_mid: usize = off_rlog + align256(cand * E * 4);

                const off_bf32_0: usize = 0;
                const off_bf32_1: usize = off_bf32_0 + align256(cand * H * 4);
                const off_bbf16_2: usize = off_bf32_1 + align256(cand * H * 4);
                const need_dn_2: usize = off_bbf16_2 + align256(cand * H * 2);

                const off_bbf16_1: usize = off_bf32_1;
                const need_dn_1: usize = off_bbf16_1 + align256(cand * H * 2);

                if (need_mid <= g_moe_mid.size and need_dn_2 <= g_moe_down.size) {
                    const dn_bytes = g_moe_down.asBytes();
                    ac_chunk = cand;
                    ac_norm_gpu = g_moe_mid.gpu_addr + @as(u64, off_norm);
                    ac_qkvg_gpu = g_moe_mid.gpu_addr + @as(u64, off_qkvg);
                    ac_q_gpu = g_moe_mid.gpu_addr + @as(u64, off_q);
                    ac_attn_out_gpu = g_moe_mid.gpu_addr + @as(u64, off_attn);
                    ac_moe_pre_raw_gpu = g_moe_mid.gpu_addr + @as(u64, off_mpre);
                    ac_router_logits_gpu = g_moe_mid.gpu_addr + @as(u64, off_rlog);
                    ac_branch_f32_gpu = .{ g_moe_down.gpu_addr + @as(u64, off_bf32_0), g_moe_down.gpu_addr + @as(u64, off_bf32_1) };
                    ac_branch_f32_host = .{
                        @ptrCast(@alignCast(dn_bytes.ptr + off_bf32_0)),
                        @ptrCast(@alignCast(dn_bytes.ptr + off_bf32_1)),
                    };
                    ac_branch_bf16_gpu = g_moe_down.gpu_addr + @as(u64, off_bbf16_2);
                    ac_can_overlap_a = !disable_pf_overlap;
                    break;
                } else if (cand > self.cfg.prefill_chunk and need_mid <= g_moe_mid.size and need_dn_1 <= g_moe_down.size) {
                    const dn_bytes = g_moe_down.asBytes();
                    ac_chunk = cand;
                    ac_norm_gpu = g_moe_mid.gpu_addr + @as(u64, off_norm);
                    ac_qkvg_gpu = g_moe_mid.gpu_addr + @as(u64, off_qkvg);
                    ac_q_gpu = g_moe_mid.gpu_addr + @as(u64, off_q);
                    ac_attn_out_gpu = g_moe_mid.gpu_addr + @as(u64, off_attn);
                    ac_moe_pre_raw_gpu = g_moe_mid.gpu_addr + @as(u64, off_mpre);
                    ac_router_logits_gpu = g_moe_mid.gpu_addr + @as(u64, off_rlog);
                    ac_branch_f32_gpu = .{ g_moe_down.gpu_addr + @as(u64, off_bf32_0), g_moe_down.gpu_addr + @as(u64, off_bf32_0) };
                    ac_branch_f32_host = .{
                        @ptrCast(@alignCast(dn_bytes.ptr + off_bf32_0)),
                        @ptrCast(@alignCast(dn_bytes.ptr + off_bf32_0)),
                    };
                    ac_branch_bf16_gpu = g_moe_down.gpu_addr + @as(u64, off_bbf16_1);
                    ac_can_overlap_a = false;
                    break;
                }
            }
        }
        const force_bm64: bool = (std.c.getenv("MUSE_MOE_PF_BM64") != null);
        // Ensure all cross-layer pre-staged conveyor pins are released when prefill exits
        defer self.bank.releaseConveyorPins();

        // 2. Layer outer loop -> Super-Chunk Cold-Expert Amortization (G <= 18432 tokens share ONE NVMe cold wave!)
        const t_all = nowNs();
        var pf_a_attn_ns: u64 = 0;
        var pf_a_rdma_ns: u64 = 0;
        var pf_a_post_ns: u64 = 0;
        var pf_b_warm_ns: u64 = 0;
        var pf_b_io_ns: u64 = 0;
        var pf_b_cold_gpu_ns: u64 = 0;
        var pf_b_rdma_ns: u64 = 0;
        var pf_c_ns: u64 = 0;
        var pf_tap_ns: u64 = 0;
        for (0..self.cfg.num_layers) |l| {
            const lw = &self.weights.layers[l];
            var layer_pinned: [constants.NUM_EXPERTS]bool = @splat(false);
            defer self.unpinLayerMask(l, &layer_pinned);

            var g0: usize = 0;
            while (g0 < T) {
                const G = @min(G_CAP, T - g0);
                const G_u32: u32 = @intCast(G);
                const layer_u16: u16 = @intCast(l);
                const k_wave_pf: usize = @max(@as(usize, 1), self.bank.conveyor_slots.len / 2);

                // Phase A: Attention + Post-Attn Norm + Router + Pre-Expert across G tokens in ac_chunk sub-chunks
                const n_subs: usize = (G + ac_chunk - 1) / ac_chunk;
                if (ac_can_overlap_a and n_subs >= 2 and self.rdma != null) {
                    // Move 37 R6: Pipelined Phase A — overlaps 87.5% of A_rdma(s) with GPU Post(s-1) + Attn(s+1)!
                    // Step 0: Attn(0) -> ac_branch_f32[0]
                    {
                        const ta0 = nowNs();
                        const B0 = @min(ac_chunk, G);
                        const B0_u32: u32 = @intCast(B0);
                        const pos0_u32: u32 = @intCast(start_pos + g0);
                        const h0_gpu = h_all.gpu_addr + @as(u64, g0) * @as(u64, H) * 4;
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchRmsNormF32ToBf16(&self.ctx, h0_gpu, lw.input_layernorm.gpu_addr, ac_norm_gpu, B0_u32, H, constants.RMS_NORM_EPS);
                        self.ctx.barrier();
                        self.encodeAttentionWithBufs(l, B0_u32, pos0_u32, ac_norm_gpu, ac_qkvg_gpu, ac_q_gpu, ac_attn_out_gpu, ac_branch_f32_gpu[0]);
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        pf_a_attn_ns += (nowNs() -| ta0);
                    }

                    var early_kicked: bool = false;
                    for (0..n_subs) |si| {
                        const cur_sub = si * ac_chunk;
                        const cur_B = @min(ac_chunk, G - cur_sub);
                        const cur_slot = si & 1;

                        // Launch async GPU CB: Post(si-1) [reads buf[other]] -> barrier -> Attn(si+1) [writes buf[other]]
                        const ta_g0 = nowNs();
                        var gpu_ticket: u64 = 0;
                        if (si > 0 or si + 1 < n_subs) {
                            const other_slot = 1 - cur_slot;
                            self.ks.rotateArgTable();
                            try self.ctx.cmdBegin();
                            try self.ctx.encBegin();
                            if (si > 0) {
                                const p_sub = (si - 1) * ac_chunk;
                                const p_B = @min(ac_chunk, G - p_sub);
                                const p_B_u32: u32 = @intCast(p_B);
                                const hp_gpu = h_all.gpu_addr + @as(u64, g0 + p_sub) * @as(u64, H) * 4;
                                const hbp_gpu = g_hidden_b.gpu_addr + @as(u64, p_sub) * @as(u64, H) * 4;
                                const ip_gpu = g_expert_inds.gpu_addr + @as(u64, p_sub) * @as(u64, KTOP) * 4;
                                const wp_gpu = g_expert_weights.gpu_addr + @as(u64, p_sub) * @as(u64, KTOP) * 4;
                                const mp_gpu = g_moe_pre_norm.gpu_addr + @as(u64, p_sub) * @as(u64, MH) * 2;

                                self.ks.dispatchNormAddNorm(&self.ctx, ac_branch_f32_gpu[other_slot], hp_gpu, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, self.scratch.dummy_zero.gpu_addr, lw.pre_feedforward_layernorm.gpu_addr, hbp_gpu, ac_norm_gpu, .{ .B = p_B_u32, .D = H, .flags = 6 });
                                self.ctx.barrier();
                                self.ks.dispatchRouterGemvF32(&self.ctx, ac_norm_gpu, lw.router_weight.gpu_addr, ac_router_logits_gpu, p_B_u32, E, H);
                                self.dispatchDenseLinear(ac_norm_gpu, lw.pre_expert_proj.gpu_addr, ac_moe_pre_raw_gpu, p_B_u32, MH, H);
                                self.ctx.barrier();
                                self.ks.dispatchExpertRouting(&self.ctx, ac_router_logits_gpu, lw.router_bias.gpu_addr, ip_gpu, wp_gpu, .{ .B = p_B_u32 });
                                self.ks.dispatchRmsNormBf16(&self.ctx, ac_moe_pre_raw_gpu, lw.pre_expert_norm.gpu_addr, mp_gpu, p_B_u32, MH, constants.RMS_NORM_EPS);
                                if (si + 1 < n_subs) self.ctx.barrier();
                            }
                            if (si + 1 < n_subs) {
                                const n_sub = (si + 1) * ac_chunk;
                                const n_B = @min(ac_chunk, G - n_sub);
                                const n_B_u32: u32 = @intCast(n_B);
                                const pos_n_u32: u32 = @intCast(start_pos + g0 + n_sub);
                                const hn_gpu = h_all.gpu_addr + @as(u64, g0 + n_sub) * @as(u64, H) * 4;
                                self.ks.dispatchRmsNormF32ToBf16(&self.ctx, hn_gpu, lw.input_layernorm.gpu_addr, ac_norm_gpu, n_B_u32, H, constants.RMS_NORM_EPS);
                                self.ctx.barrier();
                                self.encodeAttentionWithBufs(l, n_B_u32, pos_n_u32, ac_norm_gpu, ac_qkvg_gpu, ac_q_gpu, ac_attn_out_gpu, ac_branch_f32_gpu[other_slot]);
                            }
                            self.ctx.encEnd();
                            gpu_ticket = self.ctx.submitAsync();
                        }

                        // Simultaneously run 4-rail TB5 RDMA AllReduce on cur_slot while GPU executes!
                        const ta_r0 = nowNs();
                        if (self.rdma) |*r| {
                            try r.allReduceSumF32(ac_branch_f32_host[cur_slot], ac_branch_f32_host[cur_slot], cur_B * H);
                        }
                        const ta_r1 = nowNs();
                        if (gpu_ticket != 0) {
                            try self.ctx.waitTicket(gpu_ticket);
                        }
                        const ta_end = nowNs();
                        // Charge overlapped wall time cleanly to attn (when Attn ran) or rdma (when CPU was slower)
                        const rdma_dt = ta_r1 -| ta_r0;
                        const wait_dt = ta_end -| ta_r1;
                        if (si + 1 < n_subs) {
                            pf_a_attn_ns += (ta_end -| ta_g0);
                        } else {
                            pf_a_rdma_ns += rdma_dt;
                            pf_a_post_ns += wait_dt;
                        }

                        // Zero-Idle-NVMe Phase-A early staging: after Post(0) completes at si == 1,
                        // kick Layer l's first cold misses onto 16 NVMe threads while sub-chunks 2..N-1 run!
                        if (si == 1 and !early_kicked and G > 16 and self.cfg.zip11 and self.cfg.overlap_moe and self.bank.conveyor_slots.len >= 4) {
                            early_kicked = true;
                            const b0_end = @min(ac_chunk, G);
                            const early_owned = self.collectLocalExpertsFromSlice(g_expert_inds.asConstSlice(u32)[0 .. b0_end * KTOP]);
                            var early_miss: [constants.NUM_EXPERTS]u16 = undefined;
                            var n_em: usize = 0;
                            for (early_owned) |eid| {
                                if (!self.bank.isResident(layer_u16, eid)) {
                                    early_miss[n_em] = eid;
                                    n_em += 1;
                                }
                            }
                            if (n_em > 1) std.mem.sort(u16, early_miss[0..n_em], {}, std.sort.asc(u16));
                            if (n_em > 0) {
                                self.bank.stageWaveAsync(layer_u16, early_miss[0..@min(n_em, k_wave_pf)], true);
                            }
                        }
                    }

                    // Final Post(n_subs - 1) + BuildExpertBuckets
                    {
                        const ta_p0 = nowNs();
                        const last_si = n_subs - 1;
                        const l_sub = last_si * ac_chunk;
                        const l_B = @min(ac_chunk, G - l_sub);
                        const l_B_u32: u32 = @intCast(l_B);
                        const l_slot = last_si & 1;
                        const hl_gpu = h_all.gpu_addr + @as(u64, g0 + l_sub) * @as(u64, H) * 4;
                        const hbl_gpu = g_hidden_b.gpu_addr + @as(u64, l_sub) * @as(u64, H) * 4;
                        const il_gpu = g_expert_inds.gpu_addr + @as(u64, l_sub) * @as(u64, KTOP) * 4;
                        const wl_gpu = g_expert_weights.gpu_addr + @as(u64, l_sub) * @as(u64, KTOP) * 4;
                        const ml_gpu = g_moe_pre_norm.gpu_addr + @as(u64, l_sub) * @as(u64, MH) * 2;

                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchNormAddNorm(&self.ctx, ac_branch_f32_gpu[l_slot], hl_gpu, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, self.scratch.dummy_zero.gpu_addr, lw.pre_feedforward_layernorm.gpu_addr, hbl_gpu, ac_norm_gpu, .{ .B = l_B_u32, .D = H, .flags = 6 });
                        self.ctx.barrier();
                        self.ks.dispatchRouterGemvF32(&self.ctx, ac_norm_gpu, lw.router_weight.gpu_addr, ac_router_logits_gpu, l_B_u32, E, H);
                        self.dispatchDenseLinear(ac_norm_gpu, lw.pre_expert_proj.gpu_addr, ac_moe_pre_raw_gpu, l_B_u32, MH, H);
                        self.ctx.barrier();
                        self.ks.dispatchExpertRouting(&self.ctx, ac_router_logits_gpu, lw.router_bias.gpu_addr, il_gpu, wl_gpu, .{ .B = l_B_u32 });
                        self.ks.dispatchRmsNormBf16(&self.ctx, ac_moe_pre_raw_gpu, lw.pre_expert_norm.gpu_addr, ml_gpu, l_B_u32, MH, constants.RMS_NORM_EPS);
                        if (G > 16) {
                            self.ctx.barrier();
                            self.ks.dispatchMoeBuildExpertBuckets(&self.ctx, g_expert_inds.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, G_u32 * KTOP, E);
                        }
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        pf_a_post_ns += (nowNs() -| ta_p0);
                    }
                } else {
                    var sub: usize = 0;
                    while (sub < G) {
                        const B = @min(ac_chunk, G - sub);
                        const B_u32: u32 = @intCast(B);
                        const pos_u32: u32 = @intCast(start_pos + g0 + sub);
                        const h_slice_gpu = h_all.gpu_addr + @as(u64, g0 + sub) * @as(u64, H) * 4;
                        const hb_slice_gpu = g_hidden_b.gpu_addr + @as(u64, sub) * @as(u64, H) * 4;
                        const inds_slice_gpu = g_expert_inds.gpu_addr + @as(u64, sub) * @as(u64, KTOP) * 4;
                        const wts_slice_gpu = g_expert_weights.gpu_addr + @as(u64, sub) * @as(u64, KTOP) * 4;
                        const mpre_slice_gpu = g_moe_pre_norm.gpu_addr + @as(u64, sub) * @as(u64, MH) * 2;

                        const ta0 = nowNs();
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchRmsNormF32ToBf16(&self.ctx, h_slice_gpu, lw.input_layernorm.gpu_addr, ac_norm_gpu, B_u32, H, constants.RMS_NORM_EPS);
                        self.ctx.barrier();
                        self.encodeAttentionWithBufs(l, B_u32, pos_u32, ac_norm_gpu, ac_qkvg_gpu, ac_q_gpu, ac_attn_out_gpu, ac_branch_f32_gpu[0]);
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        const ta1 = nowNs();
                        pf_a_attn_ns += (ta1 -| ta0);

                        if (self.rdma) |*r| {
                            try r.allReduceSumF32(ac_branch_f32_host[0], ac_branch_f32_host[0], B * H);
                        }
                        const ta2 = nowNs();
                        pf_a_rdma_ns += (ta2 -| ta1);

                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchNormAddNorm(&self.ctx, ac_branch_f32_gpu[0], h_slice_gpu, lw.add_attn_alpha.gpu_addr, lw.add_attn_beta.gpu_addr, self.scratch.dummy_zero.gpu_addr, lw.pre_feedforward_layernorm.gpu_addr, hb_slice_gpu, ac_norm_gpu, .{ .B = B_u32, .D = H, .flags = 6 });
                        self.ctx.barrier();
                        self.ks.dispatchRouterGemvF32(&self.ctx, ac_norm_gpu, lw.router_weight.gpu_addr, ac_router_logits_gpu, B_u32, E, H);
                        self.dispatchDenseLinear(ac_norm_gpu, lw.pre_expert_proj.gpu_addr, ac_moe_pre_raw_gpu, B_u32, MH, H);
                        self.ctx.barrier();
                        self.ks.dispatchExpertRouting(&self.ctx, ac_router_logits_gpu, lw.router_bias.gpu_addr, inds_slice_gpu, wts_slice_gpu, .{ .B = B_u32 });
                        self.ks.dispatchRmsNormBf16(&self.ctx, ac_moe_pre_raw_gpu, lw.pre_expert_norm.gpu_addr, mpre_slice_gpu, B_u32, MH, constants.RMS_NORM_EPS);
                        if (sub + B >= G and G > 16) {
                            self.ctx.barrier();
                            self.ks.dispatchMoeBuildExpertBuckets(&self.ctx, g_expert_inds.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, G_u32 * KTOP, E);
                        }
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        pf_a_post_ns += (nowNs() -| ta2);
                        sub += B;
                    }
                }

                // Phase B: Unified MoE across ALL G tokens — each cold expert is streamed from NVMe ONCE!
                const unique_owned = self.collectLocalExpertsFromSlice(g_expert_inds.asConstSlice(u32)[0 .. G * KTOP]);

                if (unique_owned.len == 0) {
                    @memset(g_moe_combined.asSlice(u16)[0 .. G * MH], 0);
                } else if (G > 16 and self.cfg.zip11 and self.cfg.overlap_moe and self.bank.conveyor_slots.len >= 4) {
                    const ptr_all = self.scratch.expert_ptrs.asSlice(kernels_mod.ExpertAddrEntry);
                    const ptr_warm = self.scratch.expert_ptrs_warm.asSlice(kernels_mod.ExpertAddrEntry);
                    const ptr_cold = self.scratch.expert_ptrs_cold.asSlice(kernels_mod.ExpertAddrEntry);
                    @memset(ptr_all, .{ .gate_up_addr = 0, .down_addr = 0 });
                    @memset(ptr_warm, .{ .gate_up_addr = 0, .down_addr = 0 });

                    var warm_list: [constants.NUM_EXPERTS]u16 = undefined;
                    var miss_list: [constants.NUM_EXPERTS]u16 = undefined;
                    var n_warm: usize = 0;
                    var n_miss: usize = 0;

                    for (unique_owned) |eid| {
                        if (self.bank.tryHitAndPin(layer_u16, eid, true)) |ep| {
                            layer_pinned[eid] = true;
                            const entry = kernels_mod.ExpertAddrEntry{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                            ptr_all[eid] = entry;
                            ptr_warm[eid] = entry;
                            warm_list[n_warm] = eid;
                            n_warm += 1;
                        } else {
                            miss_list[n_miss] = eid;
                            n_miss += 1;
                        }
                    }
                    if (n_miss > 1) {
                        std.mem.sort(u16, miss_list[0..n_miss], {}, std.sort.asc(u16));
                    }
                    // Free any stale/unneeded Conveyor pins from <= layer_u16 while preserving needed misses!
                    self.bank.releaseConveyorPinsExcept(layer_u16, miss_list[0..n_miss]);

                    const k_wave: usize = k_wave_pf;
                    var prev_ticket: u64 = 0;
                    const use_bm64 = force_bm64 or (G < 2048);
                    const m_slices_warm: u32 = if (use_bm64) @min(@as(u32, 4), @max(@as(u32, 1), G_u32 / 1024)) else @min(@as(u32, 4), @max(@as(u32, 1), G_u32 / 2048));
                    const m_slices_cold: u32 = if (use_bm64) @min(@as(u32, 8), @max(@as(u32, 1), G_u32 / 512)) else @min(@as(u32, 6), @max(@as(u32, 1), G_u32 / 1536));
                    const ae_slice = self.scratch.active_experts.asSlice(u32);
                    const do_x_layer_prestage = !disable_pf_overlap and (G >= 2048) and (g0 + G >= T) and (l + 1 < self.cfg.num_layers);

                    // Move 37 R6-2: Full-Conveyor Warm-GPU Overlap — fill ALL conveyor slots (Wave 0 + Wave 1)
                    // BEFORE submitting the warm GPU pass so NVMe never idles during warm expert compute!
                    var staged_up_to: usize = 0;
                    if (n_miss > 0) {
                        const initial_stage = @min(n_miss, self.bank.conveyor_slots.len);
                        self.bank.stageWaveAsync(layer_u16, miss_list[0..initial_stage], true);
                        staged_up_to = initial_stage;
                    } else if (do_x_layer_prestage) {
                        var next_cold: [64]u16 = undefined;
                        const eid_s: u16 = @intCast(self.cfg.rank * constants.EXPERTS_PER_RANK);
                        const eid_e: u16 = eid_s + @as(u16, constants.EXPERTS_PER_RANK);
                        const n_nc = self.bank.collectColdExpertsForLayer(@intCast(l + 1), eid_s, eid_e, next_cold[0..@min(k_wave, 64)]);
                        if (n_nc > 0) self.bank.stageWaveAsync(@intCast(l + 1), next_cold[0..n_nc], true);
                    }

                    if (n_warm > 0) {
                        const tb_w0 = nowNs();
                        for (warm_list[0..n_warm], 0..) |eid, idx| ae_slice[idx] = eid;
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchMoeEpPrefillGateUpSwigluZip11Active(
                            &self.ctx,
                            g_moe_pre_norm.gpu_addr,
                            self.scratch.expert_offsets.gpu_addr,
                            g_sorted_routes.gpu_addr,
                            self.scratch.expert_ptrs_warm.gpu_addr,
                            g_moe_mid.gpu_addr,
                            self.scratch.active_experts.gpu_addr,
                            .{ .B = G_u32, .N = MI, .K = MH, .num_experts = @intCast(n_warm), .group_size = m_slices_warm },
                            use_bm64,
                        );
                        self.ctx.barrier();
                        self.ks.dispatchMoeEpPrefillDownZip11Active(
                            &self.ctx,
                            g_moe_mid.gpu_addr,
                            self.scratch.expert_offsets.gpu_addr,
                            g_sorted_routes.gpu_addr,
                            self.scratch.expert_ptrs_warm.gpu_addr,
                            g_moe_down.gpu_addr,
                            self.scratch.active_experts.gpu_addr,
                            .{ .B = G_u32, .N = MH, .K = MI, .num_experts = @intCast(n_warm), .group_size = m_slices_warm },
                            use_bm64,
                        );
                        if (n_miss == 0) {
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPostExpertNormCombine(
                                &self.ctx,
                                g_moe_down.gpu_addr,
                                g_expert_inds.gpu_addr,
                                g_expert_weights.gpu_addr,
                                lw.post_expert_norm.gpu_addr,
                                self.scratch.expert_ptrs.gpu_addr,
                                g_moe_combined.gpu_addr,
                                .{ .B = G_u32 },
                            );
                            self.ctx.encEnd();
                            try self.ctx.submitAndWaitFast();
                            pf_b_warm_ns += (nowNs() -| tb_w0);
                        } else {
                            self.ctx.encEnd();
                            prev_ticket = self.ctx.submitAsync();
                            pf_b_warm_ns += (nowNs() -| tb_w0);
                        }
                    }

                    var w0: usize = 0;
                    while (w0 < n_miss) {
                        const w1 = @min(n_miss, w0 + k_wave);
                        const cur_wave = miss_list[w0..w1];
                        var wave_entries: [64]kernels_mod.ExpertAddrEntry = undefined;
                        const tb_io0 = nowNs();
                        for (cur_wave, 0..) |eid, wi| {
                            const ep = try self.bank.getOrStageWithPolicy(layer_u16, eid, true);
                            if (ep.from_tier1) {
                                if (self.bank.setPinned(layer_u16, eid, true)) {
                                    layer_pinned[eid] = true;
                                }
                            }
                            wave_entries[wi] = .{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                        }
                        const tb_io1 = nowNs();
                        pf_b_io_ns += (tb_io1 -| tb_io0);

                        if (prev_ticket != 0) {
                            try self.ctx.waitTicket(prev_ticket);
                            prev_ticket = 0;
                        }
                        pf_b_cold_gpu_ns += (nowNs() -| tb_io1);
                        const keep_end = @min(n_miss, @max(w1, staged_up_to));
                        self.bank.releaseConveyorPinsExcept(layer_u16, miss_list[w0..keep_end]);

                        const is_last = (w1 >= n_miss);
                        const target_stage = @min(n_miss, w0 + self.bank.conveyor_slots.len);
                        if (staged_up_to < target_stage) {
                            self.bank.stageWaveAsync(layer_u16, miss_list[staged_up_to..target_stage], true);
                            staged_up_to = target_stage;
                        } else if (is_last and do_x_layer_prestage) {
                            // Move 37 R6 Zero-Idle-NVMe: kick Layer l+1 Wave 0 cold experts NOW while Layer l
                            // finishes its final cold GPU wave + B_rdma + Phase C + Layer l+1 Phase A!
                            var next_cold: [64]u16 = undefined;
                            const eid_s: u16 = @intCast(self.cfg.rank * constants.EXPERTS_PER_RANK);
                            const eid_e: u16 = eid_s + @as(u16, constants.EXPERTS_PER_RANK);
                            const n_nc = self.bank.collectColdExpertsForLayer(@intCast(l + 1), eid_s, eid_e, next_cold[0..@min(k_wave, 64)]);
                            if (n_nc > 0) self.bank.stageWaveAsync(@intCast(l + 1), next_cold[0..n_nc], true);
                        }

                        @memset(ptr_cold, .{ .gate_up_addr = 0, .down_addr = 0 });
                        for (cur_wave, 0..) |eid, wi| {
                            ptr_cold[eid] = wave_entries[wi];
                            ptr_all[eid] = wave_entries[wi];
                            ae_slice[wi] = eid;
                        }

                        const tb_g0 = nowNs();
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.ks.dispatchMoeEpPrefillGateUpSwigluZip11Active(
                            &self.ctx,
                            g_moe_pre_norm.gpu_addr,
                            self.scratch.expert_offsets.gpu_addr,
                            g_sorted_routes.gpu_addr,
                            self.scratch.expert_ptrs_cold.gpu_addr,
                            g_moe_mid.gpu_addr,
                            self.scratch.active_experts.gpu_addr,
                            .{ .B = G_u32, .N = MI, .K = MH, .num_experts = @intCast(cur_wave.len), .group_size = m_slices_cold },
                            use_bm64,
                        );
                        self.ctx.barrier();
                        self.ks.dispatchMoeEpPrefillDownZip11Active(
                            &self.ctx,
                            g_moe_mid.gpu_addr,
                            self.scratch.expert_offsets.gpu_addr,
                            g_sorted_routes.gpu_addr,
                            self.scratch.expert_ptrs_cold.gpu_addr,
                            g_moe_down.gpu_addr,
                            self.scratch.active_experts.gpu_addr,
                            .{ .B = G_u32, .N = MH, .K = MI, .num_experts = @intCast(cur_wave.len), .group_size = m_slices_cold },
                            use_bm64,
                        );
                        if (is_last) {
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPostExpertNormCombine(
                                &self.ctx,
                                g_moe_down.gpu_addr,
                                g_expert_inds.gpu_addr,
                                g_expert_weights.gpu_addr,
                                lw.post_expert_norm.gpu_addr,
                                self.scratch.expert_ptrs.gpu_addr,
                                g_moe_combined.gpu_addr,
                                .{ .B = G_u32 },
                            );
                            self.ctx.encEnd();
                            try self.ctx.submitAndWaitFast();
                            pf_b_cold_gpu_ns += (nowNs() -| tb_g0);
                        } else {
                            self.ctx.encEnd();
                            prev_ticket = self.ctx.submitAsync();
                            pf_b_cold_gpu_ns += (nowNs() -| tb_g0);
                        }
                        w0 = w1;
                    }
                    self.bank.releaseConveyorPinsUpToLayer(layer_u16);
                } else {
                    try self.stageOwnedExperts(l, unique_owned, &layer_pinned, G >= 16);
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    if (G <= 16) {
                        if (self.cfg.zip10) {
                            self.ks.dispatchMoeEpGateUpSwigluZip10(&self.ctx, g_moe_pre_norm.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, G_u32, MI, MH, KTOP);
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpDownZip10(&self.ctx, g_moe_mid.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, G_u32, MH, MI, KTOP);
                        } else if (self.cfg.zip11) {
                            self.ks.dispatchMoeEpGateUpSwigluZip11(&self.ctx, g_moe_pre_norm.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, G_u32, MI, MH, KTOP);
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpDownZip11(&self.ctx, g_moe_mid.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, G_u32, MH, MI, KTOP);
                        } else if (self.cfg.zip12) {
                            self.ks.dispatchMoeEpGateUpSwigluZip12(&self.ctx, g_moe_pre_norm.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, G_u32, MI, MH, KTOP);
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpDownZip12(&self.ctx, g_moe_mid.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, G_u32, MH, MI, KTOP);
                        } else {
                            self.ks.dispatchMoeEpGateUpSwigluBf16(&self.ctx, g_moe_pre_norm.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, G_u32, MI, MH, KTOP);
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpDownBf16(&self.ctx, g_moe_mid.gpu_addr, g_expert_inds.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, G_u32, MH, MI, KTOP);
                        }
                    } else {
                        if (self.cfg.zip10) {
                            self.ks.dispatchMoeEpPrefillGateUpSwigluZip10(&self.ctx, g_moe_pre_norm.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, .{ .B = G_u32, .N = MI, .K = MH });
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPrefillDownZip10(&self.ctx, g_moe_mid.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, .{ .B = G_u32, .N = MH, .K = MI });
                        } else if (self.cfg.zip11) {
                            self.ks.dispatchMoeEpPrefillGateUpSwigluZip11(&self.ctx, g_moe_pre_norm.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, .{ .B = G_u32, .N = MI, .K = MH });
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPrefillDownZip11(&self.ctx, g_moe_mid.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, .{ .B = G_u32, .N = MH, .K = MI });
                        } else if (self.cfg.zip12) {
                            self.ks.dispatchMoeEpPrefillGateUpSwigluZip12(&self.ctx, g_moe_pre_norm.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, .{ .B = G_u32, .N = MI, .K = MH });
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPrefillDownZip12(&self.ctx, g_moe_mid.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, .{ .B = G_u32, .N = MH, .K = MI });
                        } else {
                            self.ks.dispatchMoeEpPrefillGateUpSwigluBf16(&self.ctx, g_moe_pre_norm.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_mid.gpu_addr, .{ .B = G_u32, .N = MI, .K = MH });
                            self.ctx.barrier();
                            self.ks.dispatchMoeEpPrefillDownBf16(&self.ctx, g_moe_mid.gpu_addr, self.scratch.expert_offsets.gpu_addr, g_sorted_routes.gpu_addr, self.scratch.expert_ptrs.gpu_addr, g_moe_down.gpu_addr, .{ .B = G_u32, .N = MH, .K = MI });
                        }
                    }
                    self.ctx.barrier();
                    self.ks.dispatchMoeEpPostExpertNormCombine(
                        &self.ctx,
                        g_moe_down.gpu_addr,
                        g_expert_inds.gpu_addr,
                        g_expert_weights.gpu_addr,
                        lw.post_expert_norm.gpu_addr,
                        self.scratch.expert_ptrs.gpu_addr,
                        g_moe_combined.gpu_addr,
                        .{ .B = G_u32 },
                    );
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                    self.bank.releaseConveyorPinsUpToLayer(layer_u16);
                }

                // Move 37 R6: Pipelined B_rdma + Phase C — overlaps 87.5% of B_rdma(si+1) with GPU Phase C(si)!
                if (!disable_pf_overlap and n_subs >= 2 and self.rdma != null) {
                    const mc_base = g_moe_combined.asSlice(u16).ptr;
                    const tr0 = nowNs();
                    const b0_c = @min(ac_chunk, G);
                    try self.rdma.?.allReduceSumBf16(mc_base, mc_base, b0_c * MH);
                    pf_b_rdma_ns += (nowNs() -| tr0);

                    const tc0 = nowNs();
                    for (0..n_subs) |si| {
                        const s_sub = si * ac_chunk;
                        const B = @min(ac_chunk, G - s_sub);
                        const B_u32: u32 = @intCast(B);
                        const h_slice_gpu = h_all.gpu_addr + @as(u64, g0 + s_sub) * @as(u64, H) * 4;
                        const hb_slice_gpu = g_hidden_b.gpu_addr + @as(u64, s_sub) * @as(u64, H) * 4;
                        const mc_slice_gpu = g_moe_combined.gpu_addr + @as(u64, s_sub) * @as(u64, MH) * 2;

                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.dispatchDenseLinear(mc_slice_gpu, lw.post_expert_proj.gpu_addr, ac_branch_bf16_gpu, B_u32, H, MH);
                        self.ctx.barrier();
                        self.ks.dispatchNormAddNorm(&self.ctx, ac_branch_bf16_gpu, hb_slice_gpu, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, self.scratch.dummy_zero.gpu_addr, h_slice_gpu, ac_norm_gpu, .{ .B = B_u32, .D = H, .flags = 1 });
                        self.ctx.encEnd();
                        if (si + 1 < n_subs) {
                            const c_ticket = self.ctx.submitAsync();
                            const n_sub = (si + 1) * ac_chunk;
                            const n_B = @min(ac_chunk, G - n_sub);
                            const n_ptr = mc_base + n_sub * MH;
                            try self.rdma.?.allReduceSumBf16(n_ptr, n_ptr, n_B * MH);
                            try self.ctx.waitTicket(c_ticket);
                        } else {
                            try self.ctx.submitAndWaitFast();
                        }
                    }
                    pf_c_ns += (nowNs() -| tc0);
                } else {
                    const tr0 = nowNs();
                    if (self.rdma) |*r| {
                        const mc_ptr = g_moe_combined.asSlice(u16).ptr;
                        try r.allReduceSumBf16(mc_ptr, mc_ptr, G * MH);
                    }
                    const tc0 = nowNs();
                    pf_b_rdma_ns += (tc0 -| tr0);

                    var sub: usize = 0;
                    while (sub < G) {
                        const B = @min(ac_chunk, G - sub);
                        const B_u32: u32 = @intCast(B);
                        const h_slice_gpu = h_all.gpu_addr + @as(u64, g0 + sub) * @as(u64, H) * 4;
                        const hb_slice_gpu = g_hidden_b.gpu_addr + @as(u64, sub) * @as(u64, H) * 4;
                        const mc_slice_gpu = g_moe_combined.gpu_addr + @as(u64, sub) * @as(u64, MH) * 2;

                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        self.dispatchDenseLinear(mc_slice_gpu, lw.post_expert_proj.gpu_addr, ac_branch_bf16_gpu, B_u32, H, MH);
                        self.ctx.barrier();
                        self.ks.dispatchNormAddNorm(&self.ctx, ac_branch_bf16_gpu, hb_slice_gpu, lw.add_ffn_alpha.gpu_addr, lw.add_ffn_beta.gpu_addr, lw.post_feedforward_layernorm.gpu_addr, self.scratch.dummy_zero.gpu_addr, h_slice_gpu, ac_norm_gpu, .{ .B = B_u32, .D = H, .flags = 1 });
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                        sub += B;
                    }
                    pf_c_ns += (nowNs() -| tc0);
                }

                g0 += G;
            }

            if (capture_taps) {
                const tt0 = nowNs();
                if (self.spec) |*sp| {
                    if (speculative.Speculator.tapSlotForLayer(l)) |tap_slot| {
                        const tap_start: usize = T -| speculative.MAX_TAP_ROWS;
                        const tap_n: u32 = @intCast(T - tap_start);
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        sp.dk.dispatchTapCopy(
                            &self.ctx,
                            h_all.gpu_addr + @as(u64, tap_start) * @as(u64, H) * 4,
                            sp.tap_buf.gpu_addr,
                            tap_n,
                            tap_slot,
                        );
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                    }
                }
                pf_tap_ns += (nowNs() -| tt0);
            }

            if ((l & 7) == 7) {
                _ = self.bank.checkMemoryPressure();
                self.samplePeakWired();
            }
            if (self.cfg.rank == 0 and (l % 10 == 0 or l + 1 == self.cfg.num_layers)) {
                const st = self.bank.getStats();
                std.debug.print(
                    "[prefill-layerwise] layer {d:0>2}/{d:0>2} | T={d} | hit_rate={d:.1}% | ssd_read={d:.2} GiB | elapsed={d:.1}s\n",
                    .{
                        l,
                        self.cfg.num_layers - 1,
                        T,
                        st.hitRate() * 100.0,
                        @as(f64, @floatFromInt(st.ssd_bytes_read)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(nowNs() - t_all)) / 1e9,
                    },
                );
            }
        }
        if (self.cfg.rank == 0) {
            std.debug.print(
                "[prefill-profile] T={d} total={d:.2}s | A_attn={d:.2}s A_rdma={d:.2}s A_post={d:.2}s | B_warm={d:.2}s B_io={d:.2}s B_cold_gpu={d:.2}s B_rdma={d:.2}s | C={d:.2}s tap={d:.2}s\n",
                .{
                    T,
                    @as(f64, @floatFromInt(nowNs() -| t_all)) / 1e9,
                    @as(f64, @floatFromInt(pf_a_attn_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_a_rdma_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_a_post_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_b_warm_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_b_io_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_b_cold_gpu_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_b_rdma_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_c_ns)) / 1e9,
                    @as(f64, @floatFromInt(pf_tap_ns)) / 1e9,
                },
            );
        }

        // 3. Copy saved hidden states into eval_hidden_f32
        if (save_positions.len > 0) {
            const h_host = h_all.asConstSlice(f32);
            const dst_h = self.scratch.eval_hidden_f32.asSlice(f32);
            for (save_positions, 0..) |p, slot| {
                constants.assertAlways(p < T, "save_position out of range");
                const ps: usize = p;
                @memcpy(dst_h[slot * H .. (slot + 1) * H], h_host[ps * H .. (ps + 1) * H]);
            }
        }
        self.kv_pos += T;
    }

    fn encodeMoeExpertMath(
        self: *Engine,
        B_u32: u32,
        ptrs_gpu: u64,
        active_list: []const u16,
    ) void {
        const MH: u32 = constants.MOE_HIDDEN_SIZE;
        const MI: u32 = constants.MOE_INTERMEDIATE_SIZE;
        const KTOP: u32 = constants.TOP_K;
        if (B_u32 > 16) {
            if (self.cfg.zip10) {
                self.ks.dispatchMoeEpPrefillGateUpSwigluZip10(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .B = B_u32, .N = MI, .K = MH },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpPrefillDownZip10(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .B = B_u32, .N = MH, .K = MI },
                );
            } else if (self.cfg.zip11) {
                self.ks.dispatchMoeEpPrefillGateUpSwigluZip11(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .B = B_u32, .N = MI, .K = MH },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpPrefillDownZip11(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .B = B_u32, .N = MH, .K = MI },
                );
            } else if (self.cfg.zip12) {
                self.ks.dispatchMoeEpPrefillGateUpSwigluZip12(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .B = B_u32, .N = MI, .K = MH },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpPrefillDownZip12(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .B = B_u32, .N = MH, .K = MI },
                );
            } else {
                self.ks.dispatchMoeEpPrefillGateUpSwigluBf16(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .B = B_u32, .N = MI, .K = MH },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpPrefillDownBf16(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .B = B_u32, .N = MH, .K = MI },
                );
            }
        } else if (self.cfg.grouped_moe_verify and B_u32 >= 2 and active_list.len > 0) {
            const ae_slice = self.scratch.active_experts.asSlice(u32);
            for (active_list, 0..) |eid, idx| ae_slice[idx] = eid;
            const n_act: u32 = @intCast(active_list.len);
            if (self.cfg.zip10) {
                self.ks.dispatchMoeEpVerifyGateUpSwigluZip10(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .M = B_u32, .N = MI, .K = MH, .num_active = n_act },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpVerifyDownZip10(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .M = B_u32, .N = MH, .K = MI, .num_active = n_act },
                );
            } else if (self.cfg.zip11) {
                self.ks.dispatchMoeEpVerifyGateUpSwigluZip11(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .M = B_u32, .N = MI, .K = MH, .num_active = n_act },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpVerifyDownZip11(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .M = B_u32, .N = MH, .K = MI, .num_active = n_act },
                );
            } else if (self.cfg.zip12) {
                self.ks.dispatchMoeEpVerifyGateUpSwigluZip12(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .M = B_u32, .N = MI, .K = MH, .num_active = n_act },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpVerifyDownZip12(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .M = B_u32, .N = MH, .K = MI, .num_active = n_act },
                );
            } else {
                self.ks.dispatchMoeEpVerifyGateUpSwigluBf16(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    .{ .M = B_u32, .N = MI, .K = MH, .num_active = n_act },
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpVerifyDownBf16(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_offsets.gpu_addr,
                    self.scratch.sorted_routes.gpu_addr,
                    self.scratch.active_experts.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    .{ .M = B_u32, .N = MH, .K = MI, .num_active = n_act },
                );
            }
        } else {
            if (self.cfg.zip10) {
                self.ks.dispatchMoeEpGateUpSwigluZip10(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    B_u32,
                    MI,
                    MH,
                    KTOP,
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpDownZip10(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    B_u32,
                    MH,
                    MI,
                    KTOP,
                );
            } else if (self.cfg.zip11) {
                self.ks.dispatchMoeEpGateUpSwigluZip11(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    B_u32,
                    MI,
                    MH,
                    KTOP,
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpDownZip11(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    B_u32,
                    MH,
                    MI,
                    KTOP,
                );
            } else if (self.cfg.zip12) {
                self.ks.dispatchMoeEpGateUpSwigluZip12(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    B_u32,
                    MI,
                    MH,
                    KTOP,
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpDownZip12(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    B_u32,
                    MH,
                    MI,
                    KTOP,
                );
            } else {
                self.ks.dispatchMoeEpGateUpSwigluBf16(
                    &self.ctx,
                    self.scratch.moe_pre_norm.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_mid.gpu_addr,
                    B_u32,
                    MI,
                    MH,
                    KTOP,
                );
                self.ctx.barrier();
                self.ks.dispatchMoeEpDownBf16(
                    &self.ctx,
                    self.scratch.moe_mid.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    ptrs_gpu,
                    self.scratch.moe_down.gpu_addr,
                    B_u32,
                    MH,
                    MI,
                    KTOP,
                );
            }
        }
    }

    fn kickLookaheadPrefetch(self: *Engine, next_layer: usize, B: usize) void {
        const KTOP: usize = constants.TOP_K;
        const full_pred = self.scratch.lookahead_inds.asConstSlice(u32)[0 .. B * KTOP];
        const k_la = @min(self.cfg.lookahead_topk, KTOP);
        if (k_la == 0) return;

        // Move 37 R4: Weight-Mass-Ranked Full-TopK Lookahead Prefetch (ranks cold misses by total
        // predicted router mass across all B verify tokens, capped so NVMe is never flooded!).
        if (k_la >= 4) {
            const full_w = self.scratch.lookahead_weights.asConstSlice(f32)[0 .. B * KTOP];
            var mass: [constants.NUM_EXPERTS]f32 = @splat(0.0);
            var seen_list: [constants.NUM_EXPERTS]u16 = undefined;
            var n_seen: usize = 0;
            for (0..B) |bi| {
                // Anchor/prefix tokens get slight boost so critical-path experts start first
                const tok_boost: f32 = if (bi == 0) 1.25 else 1.0;
                for (0..k_la) |ki| {
                    const eid_u32 = full_pred[bi * KTOP + ki];
                    if (eid_u32 >= constants.NUM_EXPERTS) continue;
                    const eid: u16 = @intCast(eid_u32);
                    if (!self.cfg.solo and constants.expertOwnerRank(eid) != self.cfg.rank) continue;
                    const w = @max(@as(f32, 0.001), full_w[bi * KTOP + ki]) * tok_boost;
                    if (mass[eid] == 0.0) {
                        seen_list[n_seen] = eid;
                        n_seen += 1;
                    }
                    mass[eid] += w;
                }
            }
            if (n_seen == 0) return;
            // Insertion sort descending by total routing mass (n_seen <= ~48, < 1 us on CPU)
            var i: usize = 1;
            while (i < n_seen) : (i += 1) {
                const key = seen_list[i];
                const km = mass[key];
                var j: usize = i;
                while (j > 0 and mass[seen_list[j - 1]] < km) : (j -= 1) {
                    seen_list[j] = seen_list[j - 1];
                }
                seen_list[j] = key;
            }
            const cap_cold: usize = blk: {
                const env = std.c.getenv("MUSE_MAX_PREFETCH");
                if (env) |p| {
                    const s = std.mem.span(p);
                    if (std.fmt.parseInt(usize, s, 10)) |v| break :blk @max(@as(usize, 1), @min(v, 14)) else |_| {}
                }
                break :blk 4;
            };
            self.bank.prefetchLayerCapped(@intCast(next_layer), seen_list[0..n_seen], cap_cold);
            return;
        }

        var topk_inds: [16 * constants.TOP_K]u32 = undefined;
        var n_la: usize = 0;
        // Priority-ordered (rank ki outer, token bi inner): Top-1 anchor/prefix experts start first!
        for (0..k_la) |ki| {
            for (0..B) |bi| {
                topk_inds[n_la] = full_pred[bi * KTOP + ki];
                n_la += 1;
            }
        }
        const pred_owned = self.collectLocalExpertsFromSlice(topk_inds[0..n_la]);
        if (pred_owned.len > 0) {
            self.bank.prefetchLayer(@intCast(next_layer), pred_owned);
        }
    }

    /// Runs `chunk_tokens` at position `self.kv_pos` across all `cfg.num_layers`.
    /// Saves requested rows from final F32 hidden stream into `eval_hidden_f32[slot]`.
    fn forwardChunkLocal(self: *Engine, chunk_tokens: []const u32, save_items: []const EvalSaveItem, media_embeds_opt: ?[]const u16, capture_taps: bool) !void {
        const B: usize = chunk_tokens.len;
        if (B == 0 or B > self.cfg.prefill_chunk) {
            std.debug.print("[FATAL-CHUNK] rank={d} B={d} prefill_chunk={d} kv_pos={d} spec={} tree={}\n", .{ self.cfg.rank, B, self.cfg.prefill_chunk, self.kv_pos, self.active_spec_verify, self.active_tree_mode });
        }
        constants.assertAlways(B > 0 and B <= self.cfg.prefill_chunk, "valid chunk batch size");
        const B_u32: u32 = @intCast(B);
        const pos: u32 = @intCast(self.kv_pos);
        constants.assertAlways(self.kv_pos + B <= self.cfg.max_ctx, "KV cache max_ctx exceeded");

        const H: u32 = constants.HIDDEN_SIZE;
        const MH: u32 = constants.MOE_HIDDEN_SIZE;
        const E: u32 = constants.NUM_EXPERTS;
        const KTOP: u32 = constants.TOP_K;

        const emb_gpu = try self.prepareEmbeds(chunk_tokens, self.scratch.token_ids.asSlice(u32));

        var cur_stream = self.scratch.hidden_a;
        var alt_stream = self.scratch.hidden_b;

        // Initial embed_tokens + weightless RMSNorm(1e-5) + Layer 0 input_layernorm + Layer 0 Attn
        self.ks.rotateArgTable();
        if (media_embeds_opt) |me| {
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.ks.dispatchEmbedTokensNorm(
                &self.ctx,
                self.scratch.token_ids.gpu_addr,
                emb_gpu,
                self.scratch.dummy_zero.gpu_addr,
                cur_stream.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                .{ .B = B_u32, .D = H, .do_pre_norm = 0 },
            );
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();

            spliceMediaIntoF32Stream(chunk_tokens, cur_stream.asSlice(f32)[0 .. B * H], me);

            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.ks.dispatchRmsNormF32ToBf16(
                &self.ctx,
                cur_stream.gpu_addr,
                self.weights.layers[0].input_layernorm.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                B_u32,
                H,
                constants.RMS_NORM_EPS,
            );
            self.ctx.barrier();
            self.encodeAttention(0, B_u32, pos);
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();
        } else {
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.ks.dispatchEmbedTokensNorm(
                &self.ctx,
                self.scratch.token_ids.gpu_addr,
                emb_gpu,
                self.weights.layers[0].input_layernorm.gpu_addr,
                cur_stream.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                .{ .B = B_u32, .D = H, .do_pre_norm = 1 },
            );
            self.ctx.barrier();
            self.encodeAttention(0, B_u32, pos);
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();
        }

        const prof_on = (B <= 16);
        if (prof_on) self.prof_decode_calls += 1;

        // Move 37 R4: Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (124 -> 1 barrier per forward pass!)
        const use_stream_rdma = blk: {
            if (self.rdma) |*r| {
                const nb0 = B * H * @sizeOf(f32);
                const nb1 = B * MH * @sizeOf(u16);
                const smax = r.streamMaxBytes();
                if (B <= 16 and nb0 <= smax and nb1 <= smax) {
                    try r.streamBeginDual(nb0, nb1);
                    break :blk true;
                }
            }
            break :blk false;
        };

        for (0..self.cfg.num_layers) |l| {
            const lw = &self.weights.layers[l];

            // 1. TP=2 RDMA AllReduceSum on o_proj output ([B, 8192] F32)
            const t_p0 = if (prof_on) nowNs() else 0;
            if (self.rdma) |*r| {
                const br_f32_ptr = self.scratch.branch_buf_f32.asSlice(f32).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumF32(0, br_f32_ptr, br_f32_ptr, B * H);
                    if (l + 1 < self.cfg.num_layers) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumF32(br_f32_ptr, br_f32_ptr, B * H);
                }
            }
            const t_p1 = if (prof_on) nowNs() else 0;
            if (prof_on) self.prof_rdma_o_ns += (t_p1 -| t_p0);

            // 2. Fused FP32->BF16 Post-attn norm_add_norm + Router + Pre-expert proj/norm (+ overlapped l+1 lookahead)
            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.ks.dispatchNormAddNorm(
                &self.ctx,
                self.scratch.branch_buf_f32.gpu_addr,
                cur_stream.gpu_addr,
                lw.add_attn_alpha.gpu_addr,
                lw.add_attn_beta.gpu_addr,
                self.scratch.dummy_zero.gpu_addr,
                lw.pre_feedforward_layernorm.gpu_addr,
                alt_stream.gpu_addr,
                self.scratch.norm_buf.gpu_addr,
                .{ .B = B_u32, .D = H, .flags = 6 },
            );
            self.ctx.barrier();

            const do_lookahead = (B <= 16) and (l + 1 < self.cfg.num_layers);
            self.ks.dispatchRouterGemvF32(
                &self.ctx,
                self.scratch.norm_buf.gpu_addr,
                lw.router_weight.gpu_addr,
                self.scratch.router_logits.gpu_addr,
                B_u32,
                E,
                H,
            );
            self.dispatchDenseLinear(
                self.scratch.norm_buf.gpu_addr,
                lw.pre_expert_proj.gpu_addr,
                self.scratch.moe_pre_raw.gpu_addr,
                B_u32,
                MH,
                H,
            );
            if (do_lookahead) {
                self.ks.dispatchRmsNormF32ToBf16(
                    &self.ctx,
                    alt_stream.gpu_addr,
                    self.weights.layers[l + 1].pre_feedforward_layernorm.gpu_addr,
                    self.scratch.lookahead_norm_buf.gpu_addr,
                    B_u32,
                    H,
                    constants.RMS_NORM_EPS,
                );
            }
            self.ctx.barrier();

            self.ks.dispatchExpertRouting(
                &self.ctx,
                self.scratch.router_logits.gpu_addr,
                lw.router_bias.gpu_addr,
                self.scratch.expert_inds.gpu_addr,
                self.scratch.expert_weights.gpu_addr,
                .{ .B = B_u32 },
            );
            self.ks.dispatchRmsNormBf16(
                &self.ctx,
                self.scratch.moe_pre_raw.gpu_addr,
                lw.pre_expert_norm.gpu_addr,
                self.scratch.moe_pre_norm.gpu_addr,
                B_u32,
                MH,
                constants.RMS_NORM_EPS,
            );
            if (do_lookahead) {
                self.ks.dispatchRouterGemvF32(
                    &self.ctx,
                    self.scratch.lookahead_norm_buf.gpu_addr,
                    self.weights.layers[l + 1].router_weight.gpu_addr,
                    self.scratch.lookahead_logits.gpu_addr,
                    B_u32,
                    E,
                    H,
                );
            }
            const need_buckets = (B > 16 or (self.cfg.grouped_moe_verify and B >= 2));
            if (need_buckets or do_lookahead) {
                self.ctx.barrier();
                if (need_buckets) {
                    self.ks.dispatchMoeBuildExpertBuckets(
                        &self.ctx,
                        self.scratch.expert_inds.gpu_addr,
                        self.scratch.expert_offsets.gpu_addr,
                        self.scratch.sorted_routes.gpu_addr,
                        B_u32 * KTOP,
                        E,
                    );
                }
                if (do_lookahead) {
                    self.ks.dispatchExpertRouting(
                        &self.ctx,
                        self.scratch.lookahead_logits.gpu_addr,
                        self.weights.layers[l + 1].router_bias.gpu_addr,
                        self.scratch.lookahead_inds.gpu_addr,
                        self.scratch.lookahead_weights.gpu_addr,
                        .{ .B = B_u32 },
                    );
                }
            }
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();
            const t_p2 = if (prof_on) nowNs() else 0;
            if (prof_on) self.prof_cb1_ns += (t_p2 -| t_p1);

            // Swap residual stream after norm_add_norm wrote alt_stream
            const tmp_s = cur_stream;
            cur_stream = alt_stream;
            alt_stream = tmp_s;

            // 3. Stage local owned experts via TierBank + 4. EP=2 MoE compute -> moe_combined [B, 4096] BF16
            // Snapshot unique_owned locally so lookahead prefetch can safely reuse self.unique_buf.
            var owned_local: [constants.NUM_EXPERTS]u16 = undefined;
            const unique_ref = self.collectLocalExperts(B * KTOP);
            const n_owned = unique_ref.len;
            @memcpy(owned_local[0..n_owned], unique_ref);
            const unique_owned = owned_local[0..n_owned];
            const has_local_experts = n_owned > 0;

            var batch_pinned: [constants.NUM_EXPERTS]bool = @splat(false);
            defer self.unpinLayerMask(l, &batch_pinned);
            defer self.bank.releaseConveyorPins();

            if (!has_local_experts) {
                if (do_lookahead) self.kickLookaheadPrefetch(l + 1, B);
                @memset(self.scratch.moe_combined.asSlice(u16)[0 .. B * MH], 0);
            } else if (self.cfg.overlap_moe and B <= 16) {
                // Intra-layer warm-GPU + cold-NVMe overlap:
                // Partition unique_owned into zero-IO Tier-1 hits (`warm`) vs cold NVMe misses (`cold`).
                const ptr_all = self.scratch.expert_ptrs.asSlice(kernels_mod.ExpertAddrEntry);
                const ptr_warm = self.scratch.expert_ptrs_warm.asSlice(kernels_mod.ExpertAddrEntry);
                const ptr_cold = self.scratch.expert_ptrs_cold.asSlice(kernels_mod.ExpertAddrEntry);
                @memset(ptr_all, .{ .gate_up_addr = 0, .down_addr = 0 });
                @memset(ptr_warm, .{ .gate_up_addr = 0, .down_addr = 0 });
                @memset(ptr_cold, .{ .gate_up_addr = 0, .down_addr = 0 });

                var warm_list: [constants.NUM_EXPERTS]u16 = undefined;
                var miss_list: [constants.NUM_EXPERTS]u16 = undefined;
                var n_warm: usize = 0;
                var n_miss: usize = 0;
                const layer_u16: u16 = @intCast(l);

                for (unique_owned) |eid| {
                    if (self.bank.tryHitAndPin(layer_u16, eid, true)) |ep| {
                        batch_pinned[eid] = true;
                        const entry = kernels_mod.ExpertAddrEntry{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                        ptr_all[eid] = entry;
                        ptr_warm[eid] = entry;
                        warm_list[n_warm] = eid;
                        n_warm += 1;
                    } else {
                        miss_list[n_miss] = eid;
                        n_miss += 1;
                    }
                }

                if (n_miss > 1) {
                    std.mem.sort(u16, miss_list[0..n_miss], {}, std.sort.asc(u16));
                }

                if (n_warm > 0 and n_miss > 0) {
                    const stream_through = (B > 16);
                    // A. Kick off cold NVMe wave immediately on 16 I/O threads (urgent queue)
                    self.bank.stageWaveAsync(layer_u16, miss_list[0..n_miss], stream_through);
                    // A2. With priority NVMe queue, immediately enqueue Layer l+1 lookahead so idle I/O threads start early!
                    if (do_lookahead and self.cfg.prio_io) self.kickLookaheadPrefetch(l + 1, B);

                    // B. Immediately submit warm-only MoE GPU pass ASYNC while NVMe reads cold misses!
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.encodeMoeExpertMath(B_u32, self.scratch.expert_ptrs_warm.gpu_addr, warm_list[0..n_warm]);
                    self.ctx.encEnd();
                    const warm_ticket = self.ctx.submitAsync();

                    // C. Wait for cold NVMe reads & populate cold + full pointer tables
                    const t_io0 = if (prof_on) nowNs() else 0;
                    for (miss_list[0..n_miss]) |eid| {
                        const ep = try self.bank.getOrStageWithPolicy(layer_u16, eid, stream_through);
                        if (ep.from_tier1) {
                            if (self.bank.setPinned(layer_u16, eid, true)) {
                                batch_pinned[eid] = true;
                            }
                        }
                        const entry = kernels_mod.ExpertAddrEntry{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                        ptr_all[eid] = entry;
                        ptr_cold[eid] = entry;
                    }
                    const t_io1 = if (prof_on) nowNs() else 0;
                    if (prof_on) self.prof_moe_io_ns += (t_io1 -| t_io0);

                    // D. Overlap next-layer lookahead NVMe prefetch with cold MoE GPU compute (if not already enqueued)
                    if (do_lookahead and !self.cfg.prio_io) self.kickLookaheadPrefetch(l + 1, B);

                    // E. Wait for warm GPU CB before reusing active_experts / running combine
                    try self.ctx.waitTicket(warm_ticket);

                    // F. Cold-only MoE GPU pass + exact single post_expert_norm_combine over full ptr_all
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.encodeMoeExpertMath(B_u32, self.scratch.expert_ptrs_cold.gpu_addr, miss_list[0..n_miss]);
                    self.ctx.barrier();
                    self.ks.dispatchMoeEpPostExpertNormCombine(
                        &self.ctx,
                        self.scratch.moe_down.gpu_addr,
                        self.scratch.expert_inds.gpu_addr,
                        self.scratch.expert_weights.gpu_addr,
                        lw.post_expert_norm.gpu_addr,
                        self.scratch.expert_ptrs.gpu_addr,
                        self.scratch.moe_combined.gpu_addr,
                        .{ .B = B_u32 },
                    );
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                    if (prof_on) self.prof_moe_gpu_ns += (nowNs() -| t_io1);
                } else {
                    const t_io0 = if (prof_on) nowNs() else 0;
                    if (n_miss > 0) {
                        const stream_through = (B > 16);
                        self.bank.stageWaveAsync(layer_u16, miss_list[0..n_miss], stream_through);
                        if (do_lookahead and self.cfg.prio_io) self.kickLookaheadPrefetch(l + 1, B);
                        for (miss_list[0..n_miss]) |eid| {
                            const ep = try self.bank.getOrStageWithPolicy(layer_u16, eid, stream_through);
                            if (ep.from_tier1) {
                                if (self.bank.setPinned(layer_u16, eid, true)) {
                                    batch_pinned[eid] = true;
                                }
                            }
                            ptr_all[eid] = .{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                        }
                    }
                    const t_io1 = if (prof_on) nowNs() else 0;
                    if (prof_on) self.prof_moe_io_ns += (t_io1 -| t_io0);
                    if (do_lookahead and !(n_miss > 0 and self.cfg.prio_io)) self.kickLookaheadPrefetch(l + 1, B);
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.encodeMoeExpertMath(B_u32, self.scratch.expert_ptrs.gpu_addr, unique_owned);
                    self.ctx.barrier();
                    self.ks.dispatchMoeEpPostExpertNormCombine(
                        &self.ctx,
                        self.scratch.moe_down.gpu_addr,
                        self.scratch.expert_inds.gpu_addr,
                        self.scratch.expert_weights.gpu_addr,
                        lw.post_expert_norm.gpu_addr,
                        self.scratch.expert_ptrs.gpu_addr,
                        self.scratch.moe_combined.gpu_addr,
                        .{ .B = B_u32 },
                    );
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                    if (prof_on) self.prof_moe_gpu_ns += (nowNs() -| t_io1);
                }
            } else if (B > 16 and self.cfg.zip11 and self.cfg.overlap_moe and self.bank.conveyor_slots.len >= 4) {
                // Move 37 R5 (M37-2b): Double-buffered k_wave pipelined warm-GPU + cold-NVMe MoE
                // with compact active-expert bm64_act for medium chunks (17 <= B <= 512), e.g. c4 batched
                // prefill & Audio E2E! Eliminates synchronous single-threaded pread Conveyor overflow.
                const MI: u32 = constants.MOE_INTERMEDIATE_SIZE;
                const ptr_all = self.scratch.expert_ptrs.asSlice(kernels_mod.ExpertAddrEntry);
                const ptr_warm = self.scratch.expert_ptrs_warm.asSlice(kernels_mod.ExpertAddrEntry);
                const ptr_cold = self.scratch.expert_ptrs_cold.asSlice(kernels_mod.ExpertAddrEntry);
                @memset(ptr_all, .{ .gate_up_addr = 0, .down_addr = 0 });
                @memset(ptr_warm, .{ .gate_up_addr = 0, .down_addr = 0 });

                var warm_list: [constants.NUM_EXPERTS]u16 = undefined;
                var miss_list: [constants.NUM_EXPERTS]u16 = undefined;
                var n_warm: usize = 0;
                var n_miss: usize = 0;
                const layer_u16: u16 = @intCast(l);

                for (unique_owned) |eid| {
                    if (self.bank.tryHitAndPin(layer_u16, eid, true)) |ep| {
                        batch_pinned[eid] = true;
                        const entry = kernels_mod.ExpertAddrEntry{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                        ptr_all[eid] = entry;
                        ptr_warm[eid] = entry;
                        warm_list[n_warm] = eid;
                        n_warm += 1;
                    } else {
                        miss_list[n_miss] = eid;
                        n_miss += 1;
                    }
                }
                if (n_miss > 1) {
                    std.mem.sort(u16, miss_list[0..n_miss], {}, std.sort.asc(u16));
                }

                const k_wave: usize = @max(@as(usize, 1), self.bank.conveyor_slots.len / 2);
                var prev_ticket: u64 = 0;
                const ae_slice = self.scratch.active_experts.asSlice(u32);

                var staged_up_to: usize = 0;
                if (n_miss > 0) {
                    const initial_stage = @min(n_miss, self.bank.conveyor_slots.len);
                    self.bank.stageWaveAsync(layer_u16, miss_list[0..initial_stage], true);
                    staged_up_to = initial_stage;
                }

                if (n_warm > 0) {
                    for (warm_list[0..n_warm], 0..) |eid, idx| ae_slice[idx] = eid;
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.ks.dispatchMoeEpPrefillGateUpSwigluZip11Active(
                        &self.ctx,
                        self.scratch.moe_pre_norm.gpu_addr,
                        self.scratch.expert_offsets.gpu_addr,
                        self.scratch.sorted_routes.gpu_addr,
                        self.scratch.expert_ptrs_warm.gpu_addr,
                        self.scratch.moe_mid.gpu_addr,
                        self.scratch.active_experts.gpu_addr,
                        .{ .B = B_u32, .N = MI, .K = MH, .num_experts = @intCast(n_warm), .group_size = 1 },
                        true,
                    );
                    self.ctx.barrier();
                    self.ks.dispatchMoeEpPrefillDownZip11Active(
                        &self.ctx,
                        self.scratch.moe_mid.gpu_addr,
                        self.scratch.expert_offsets.gpu_addr,
                        self.scratch.sorted_routes.gpu_addr,
                        self.scratch.expert_ptrs_warm.gpu_addr,
                        self.scratch.moe_down.gpu_addr,
                        self.scratch.active_experts.gpu_addr,
                        .{ .B = B_u32, .N = MH, .K = MI, .num_experts = @intCast(n_warm), .group_size = 1 },
                        true,
                    );
                    if (n_miss == 0) {
                        self.ctx.barrier();
                        self.ks.dispatchMoeEpPostExpertNormCombine(
                            &self.ctx,
                            self.scratch.moe_down.gpu_addr,
                            self.scratch.expert_inds.gpu_addr,
                            self.scratch.expert_weights.gpu_addr,
                            lw.post_expert_norm.gpu_addr,
                            self.scratch.expert_ptrs.gpu_addr,
                            self.scratch.moe_combined.gpu_addr,
                            .{ .B = B_u32 },
                        );
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                    } else {
                        self.ctx.encEnd();
                        prev_ticket = self.ctx.submitAsync();
                    }
                }

                var w0: usize = 0;
                while (w0 < n_miss) {
                    const w1 = @min(n_miss, w0 + k_wave);
                    const cur_wave = miss_list[w0..w1];
                    var wave_entries: [64]kernels_mod.ExpertAddrEntry = undefined;
                    for (cur_wave, 0..) |eid, wi| {
                        const ep = try self.bank.getOrStageWithPolicy(layer_u16, eid, true);
                        if (ep.from_tier1) {
                            if (self.bank.setPinned(layer_u16, eid, true)) {
                                batch_pinned[eid] = true;
                            }
                        }
                        wave_entries[wi] = .{ .gate_up_addr = ep.gate_up_gpu, .down_addr = ep.down_gpu };
                    }

                    if (prev_ticket != 0) {
                        try self.ctx.waitTicket(prev_ticket);
                        prev_ticket = 0;
                    }
                    const keep_end = @min(n_miss, @max(w1, staged_up_to));
                    self.bank.releaseConveyorPinsExcept(layer_u16, miss_list[w0..keep_end]);

                    const is_last = (w1 >= n_miss);
                    const target_stage = @min(n_miss, w0 + self.bank.conveyor_slots.len);
                    if (staged_up_to < target_stage) {
                        self.bank.stageWaveAsync(layer_u16, miss_list[staged_up_to..target_stage], true);
                        staged_up_to = target_stage;
                    }

                    @memset(ptr_cold, .{ .gate_up_addr = 0, .down_addr = 0 });
                    for (cur_wave, 0..) |eid, wi| {
                        ptr_cold[eid] = wave_entries[wi];
                        ptr_all[eid] = wave_entries[wi];
                        ae_slice[wi] = eid;
                    }

                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.ks.dispatchMoeEpPrefillGateUpSwigluZip11Active(
                        &self.ctx,
                        self.scratch.moe_pre_norm.gpu_addr,
                        self.scratch.expert_offsets.gpu_addr,
                        self.scratch.sorted_routes.gpu_addr,
                        self.scratch.expert_ptrs_cold.gpu_addr,
                        self.scratch.moe_mid.gpu_addr,
                        self.scratch.active_experts.gpu_addr,
                        .{ .B = B_u32, .N = MI, .K = MH, .num_experts = @intCast(cur_wave.len), .group_size = 1 },
                        true,
                    );
                    self.ctx.barrier();
                    self.ks.dispatchMoeEpPrefillDownZip11Active(
                        &self.ctx,
                        self.scratch.moe_mid.gpu_addr,
                        self.scratch.expert_offsets.gpu_addr,
                        self.scratch.sorted_routes.gpu_addr,
                        self.scratch.expert_ptrs_cold.gpu_addr,
                        self.scratch.moe_down.gpu_addr,
                        self.scratch.active_experts.gpu_addr,
                        .{ .B = B_u32, .N = MH, .K = MI, .num_experts = @intCast(cur_wave.len), .group_size = 1 },
                        true,
                    );
                    if (is_last) {
                        self.ctx.barrier();
                        self.ks.dispatchMoeEpPostExpertNormCombine(
                            &self.ctx,
                            self.scratch.moe_down.gpu_addr,
                            self.scratch.expert_inds.gpu_addr,
                            self.scratch.expert_weights.gpu_addr,
                            lw.post_expert_norm.gpu_addr,
                            self.scratch.expert_ptrs.gpu_addr,
                            self.scratch.moe_combined.gpu_addr,
                            .{ .B = B_u32 },
                        );
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                    } else {
                        self.ctx.encEnd();
                        prev_ticket = self.ctx.submitAsync();
                    }
                    w0 = w1;
                }
                if (do_lookahead) self.kickLookaheadPrefetch(l + 1, B);
            } else {
                try self.stageOwnedExperts(l, unique_owned, &batch_pinned, B >= 16);
                if (do_lookahead) self.kickLookaheadPrefetch(l + 1, B);

                self.ks.rotateArgTable();
                try self.ctx.cmdBegin();
                try self.ctx.encBegin();
                self.encodeMoeExpertMath(B_u32, self.scratch.expert_ptrs.gpu_addr, unique_owned);
                self.ctx.barrier();
                self.ks.dispatchMoeEpPostExpertNormCombine(
                    &self.ctx,
                    self.scratch.moe_down.gpu_addr,
                    self.scratch.expert_inds.gpu_addr,
                    self.scratch.expert_weights.gpu_addr,
                    lw.post_expert_norm.gpu_addr,
                    self.scratch.expert_ptrs.gpu_addr,
                    self.scratch.moe_combined.gpu_addr,
                    .{ .B = B_u32 },
                );
                self.ctx.encEnd();
                try self.ctx.submitAndWaitFast();
            }
            self.bank.releaseConveyorPins();
            self.unpinLayerMask(l, &batch_pinned);

            // 5. EP=2 RDMA AllReduceSum on moe_combined ([B, 4096] BF16)
            const t_p3 = if (prof_on) nowNs() else 0;
            if (self.rdma) |*r| {
                const mc_ptr = self.scratch.moe_combined.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(1, mc_ptr, mc_ptr, B * MH);
                    if (l + 1 < self.cfg.num_layers) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(mc_ptr, mc_ptr, B * MH);
                }
            }
            const t_p4 = if (prof_on) nowNs() else 0;
            if (prof_on) self.prof_rdma_moe_ns += (t_p4 -| t_p3);

            // 6. Post-expert proj + Post-FFN InputScaledRMSNorm residual gate (+ fused next-layer norm & attn)
            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.dispatchDenseLinear(
                self.scratch.moe_combined.gpu_addr,
                lw.post_expert_proj.gpu_addr,
                self.scratch.branch_buf.gpu_addr,
                B_u32,
                H,
                MH,
            );
            self.ctx.barrier();

            if (l + 1 < self.cfg.num_layers) {
                self.ks.dispatchNormAddNorm(
                    &self.ctx,
                    self.scratch.branch_buf.gpu_addr,
                    cur_stream.gpu_addr,
                    lw.add_ffn_alpha.gpu_addr,
                    lw.add_ffn_beta.gpu_addr,
                    lw.post_feedforward_layernorm.gpu_addr,
                    self.weights.layers[l + 1].input_layernorm.gpu_addr,
                    alt_stream.gpu_addr,
                    self.scratch.norm_buf.gpu_addr,
                    .{ .B = B_u32, .D = H, .flags = 3 },
                );
                if (capture_taps) {
                    if (self.spec) |*sp| {
                        if (speculative.Speculator.tapSlotForLayer(l)) |tap_slot| {
                            self.ctx.barrier();
                            sp.dk.dispatchTapCopy(&self.ctx, alt_stream.gpu_addr, sp.tap_buf.gpu_addr, B_u32, tap_slot);
                        }
                    }
                }
                self.ctx.barrier();
                self.encodeAttention(l + 1, B_u32, pos);
            } else {
                self.ks.dispatchNormAddNorm(
                    &self.ctx,
                    self.scratch.branch_buf.gpu_addr,
                    cur_stream.gpu_addr,
                    lw.add_ffn_alpha.gpu_addr,
                    lw.add_ffn_beta.gpu_addr,
                    lw.post_feedforward_layernorm.gpu_addr,
                    self.scratch.dummy_zero.gpu_addr,
                    alt_stream.gpu_addr,
                    self.scratch.norm_buf.gpu_addr,
                    .{ .B = B_u32, .D = H, .flags = 1 },
                );
                if (capture_taps) {
                    if (self.spec) |*sp| {
                        if (speculative.Speculator.tapSlotForLayer(l)) |tap_slot| {
                            self.ctx.barrier();
                            sp.dk.dispatchTapCopy(&self.ctx, alt_stream.gpu_addr, sp.tap_buf.gpu_addr, B_u32, tap_slot);
                        }
                    }
                }
            }
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();
            if (prof_on) self.prof_cb3_ns += (nowNs() -| t_p4);

            const tmp2 = cur_stream;
            cur_stream = alt_stream;
            alt_stream = tmp2;

            if ((l & 15) == 15) {
                _ = self.bank.checkMemoryPressure();
                self.samplePeakWired();
            }
        }

        // Save any requested hidden rows into eval_hidden_f32
        if (save_items.len > 0) {
            const src_h = cur_stream.asConstSlice(f32);
            const dst_h = self.scratch.eval_hidden_f32.asSlice(f32);
            for (save_items) |it| {
                constants.assertAlways(it.chunk_row < B and it.eval_slot < MAX_EVAL_BATCH, "valid eval save slot");
                const sr: usize = it.chunk_row;
                const ds: usize = it.eval_slot;
                @memcpy(dst_h[ds * H .. (ds + 1) * H], src_h[sr * H .. (sr + 1) * H]);
            }
        }

        if (!self.active_multi_slot) {
            self.kv_pos += B;
        }
    }

    fn evalLmHeadLocal(self: *Engine, n_eval: usize) !void {
        constants.assertAlways(n_eval > 0 and n_eval <= MAX_EVAL_BATCH, "valid n_eval");
        const n_u32: u32 = @intCast(n_eval);
        const H: u32 = constants.HIDDEN_SIZE;
        const V_L: u32 = @intCast(self.v_local);

        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        self.ks.dispatchRmsNormF32ToBf16(
            &self.ctx,
            self.scratch.eval_hidden_f32.gpu_addr,
            self.weights.final_norm.gpu_addr,
            self.scratch.eval_hidden_bf16.gpu_addr,
            n_u32,
            H,
            constants.RMS_NORM_EPS,
        );
        self.ctx.barrier();
        self.ks.dispatchLmHeadBf16(
            &self.ctx,
            self.scratch.eval_hidden_bf16.gpu_addr,
            self.weights.lm_head_local.gpu_addr,
            self.scratch.lm_logits_local.gpu_addr,
            .{
                .M = n_u32,
                .V_local = V_L,
                .K = H,
            },
        );
        self.ctx.barrier();
        self.ks.dispatchTopKReduceLocal(
            &self.ctx,
            self.scratch.lm_logits_local.gpu_addr,
            self.scratch.topk_local.gpu_addr,
            .{
                .M = n_u32,
                .V_local = V_L,
                .vocab_offset = @intCast(self.vocab_offset),
                .k_out = 64,
            },
        );
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();
    }

    // ------------------------------------------------------------------------
    // Distributed Rank 0 Driver & Rank 1 Worker Loop
    // ------------------------------------------------------------------------

    fn broadcastChunk(self: *Engine, tokens: []const u32, save_items: []const EvalSaveItem) !void {
        return self.broadcastChunkOpts(tokens, save_items, false);
    }

    fn broadcastChunkOpts(self: *Engine, tokens: []const u32, save_items: []const EvalSaveItem, capture_taps: bool) !void {
        return self.broadcastChunkOptsEx(tokens, save_items, capture_taps, false);
    }

    fn broadcastChunkOptsEx(self: *Engine, tokens: []const u32, save_items: []const EvalSaveItem, capture_taps: bool, is_spec_verify: bool) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_chunk),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_items.len),
                .arg2 = (if (capture_taps) @as(u32, 1) else 0) | (if (is_spec_verify) @as(u32, 2) else 0),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_items.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_items)).ptr, save_items.len * @sizeOf(EvalSaveItem));
            }
        }
        self.active_spec_verify = is_spec_verify;
        defer self.active_spec_verify = false;
        try self.forwardChunkLocal(tokens, save_items, null, capture_taps);
    }

    fn broadcastChunkMultiSlot(
        self: *Engine,
        tokens: []const u32,
        multi_pos: []const u32,
        save_items: []const EvalSaveItem,
        capture_taps: bool,
        is_spec_verify: bool,
    ) !void {
        constants.assertEq(usize, tokens.len, multi_pos.len, "multi_slot tokens == multi_pos");
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_chunk_ms),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_items.len),
                .arg2 = (if (capture_taps) @as(u32, 1) else 0) | (if (is_spec_verify) @as(u32, 2) else 0),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(multi_pos)).ptr, multi_pos.len * @sizeOf(u32));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_items.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_items)).ptr, save_items.len * @sizeOf(EvalSaveItem));
            }
        }
        @memcpy(self.scratch.multi_pos.asSlice(u32)[0..multi_pos.len], multi_pos);
        self.active_multi_slot = true;
        self.active_spec_verify = is_spec_verify;
        defer {
            self.active_multi_slot = false;
            self.active_spec_verify = false;
        }
        try self.forwardChunkLocal(tokens, save_items, null, capture_taps);
    }

    fn broadcastDraftSetSlot(self: *Engine, slot: usize, ctx_len: usize) !void {
        const sp = &(self.spec orelse return);
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_set_slot),
                .arg0 = @intCast(slot),
                .arg1 = @intCast(ctx_len),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        sp.setActiveSlot(slot, ctx_len);
    }

    fn broadcastSetMsStrides(self: *Engine, full_stride: u32, swa_stride: u32) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.set_ms_strides),
                .arg0 = full_stride,
                .arg1 = swa_stride,
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        self.active_ms_full_stride = full_stride;
        self.active_ms_swa_stride = swa_stride;
    }

    fn broadcastDraftIngestCtxMs(self: *Engine, row_start: usize, row_slot_pos: []const u32) !void {
        if (row_slot_pos.len == 0) return;
        const sp = &(self.spec orelse return);
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_ingest_ctx_ms),
                .arg0 = @intCast(row_start),
                .arg1 = @intCast(row_slot_pos.len),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(row_slot_pos)).ptr, row_slot_pos.len * @sizeOf(u32));
        }
        const r_ptr: ?*rdma_mod.Rdma = if (self.rdma) |*r| r else null;
        try sp.ingestContextMultiSlot(&self.ctx, &self.ks, r_ptr, row_start, row_slot_pos);
    }

    fn broadcastDraftProposeDFlash2Ms(
        self: *Engine,
        blk_meta: []const u32,
        anchor_toks: []const u32,
        want_ks: []const u32,
        k_per_slot: usize,
        temps: []const f32,
        rngs: []*SplitMix64,
        out_props: []speculative.DraftProposal,
    ) !void {
        const n_slots = blk_meta.len;
        if (n_slots == 0 or k_per_slot == 0) return;
        const sp = &(self.spec orelse return);
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_propose_dflash2_ms),
                .arg0 = @intCast(n_slots),
                .arg1 = @intCast(k_per_slot),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(blk_meta)).ptr, n_slots * @sizeOf(u32));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(anchor_toks)).ptr, n_slots * @sizeOf(u32));
        }
        const r_ptr: ?*rdma_mod.Rdma = if (self.rdma) |*r| r else null;
        var draft_toks: [speculative.MAX_DRAFT_SLOTS * speculative.DFLASH2_BLOCK_SIZE]u32 = @splat(speculative.DFLASH2_MASK_TOKEN_ID);
        for (0..n_slots) |blk| {
            draft_toks[blk * speculative.DFLASH2_BLOCK_SIZE] = anchor_toks[blk];
        }
        const B_draft = n_slots * speculative.DFLASH2_BLOCK_SIZE;
        const emb_gpu = try self.prepareEmbeds(draft_toks[0..B_draft], null);
        try sp.proposeDFlash2MultiSlot(
            &self.ctx,
            &self.ks,
            r_ptr,
            emb_gpu,
            self.weights.lm_head_local.gpu_addr,
            self.cfg.offload_embed,
            blk_meta,
            anchor_toks,
            want_ks,
            k_per_slot,
            temps,
            rngs,
            out_props,
        );
    }

    fn broadcastChunkTree(
        self: *Engine,
        tokens: []const u32,
        save_items: []const EvalSaveItem,
        depths: [16]u32,
        masks: [16]u32,
        capture_taps: bool,
    ) !void {
        var payload = TreeMaskPayload{ .depths = depths, .masks = masks };
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_chunk_tree),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_items.len),
                .arg2 = if (capture_taps) 1 else 0,
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(std.mem.asBytes(&payload), @sizeOf(TreeMaskPayload));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_items.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_items)).ptr, save_items.len * @sizeOf(EvalSaveItem));
            }
        }
        self.active_tree_mode = true;
        self.active_tree_depths = depths;
        self.active_tree_masks = masks;
        defer self.active_tree_mode = false;
        try self.forwardChunkLocal(tokens, save_items, null, capture_taps);
    }

    fn compactTreeKvLocal(self: *Engine, pos_before: usize, n_keep: usize, path: [16]u32) !void {
        if (n_keep <= 1) return;
        const HK_L: u32 = @intCast(self.hk_local);
        const kv_mode_u32: u32 = @intFromEnum(self.kv.mode);
        var layer_descs: [constants.NUM_LAYERS]kernels_mod.KvCompactLayerDesc = undefined;
        for (0..self.cfg.num_layers) |l| {
            const kvl = &self.kv.layers[l];
            layer_descs[l] = .{
                .k_addr = kvl.k_data.gpu_addr,
                .v_addr = kvl.v_data.gpu_addr,
                .k_scales_addr = kvl.k_scales.gpu_addr,
                .v_scales_addr = kvl.v_scales.gpu_addr,
                .kv_capacity = kvl.capacity,
                .is_sliding = if (constants.isFullAttentionLayer(l)) 0 else 1,
            };
        }
        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        self.ks.dispatchKvCompactTreePath(
            &self.ctx,
            layer_descs[0..self.cfg.num_layers],
            .{
                .HK = HK_L,
                .num_layers = @intCast(self.cfg.num_layers),
                .pos_before = @intCast(pos_before),
                .kv_mode = kv_mode_u32,
                .n_keep = @intCast(n_keep),
                .path = path,
            },
        );
        if (self.spec) |*sp| {
            self.ctx.barrier();
            sp.dk.dispatchTapCompactTreePath(&self.ctx, sp.tap_buf.gpu_addr, @intCast(n_keep), path);
        }
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();
    }

    /// Move 37 R4: Non-blocking Rank-1 Zero-Gap GPU Keepalive + Layer-0 SLC Pre-Warm
    /// (prevents SSH background-session AGX GPU DVFS downclock on mac-rank1!).
    pub fn clusterWarmRank1Gpu(self: *Engine, n_layers: u32) !void {
        if (self.cfg.rank != 0 or self.rdma == null or n_layers == 0) return;
        var hdr = CtrlHeader{
            .op = @intFromEnum(CtrlOp.warm_gpu),
            .arg0 = n_layers,
        };
        try self.rdma.?.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
    }

    fn broadcastCompactTreeKv(self: *Engine, pos_before: usize, n_keep: usize, path: [16]u32) !void {
        var path_copy = path;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.compact_tree_kv),
                .arg0 = @intCast(pos_before),
                .arg1 = @intCast(n_keep),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(std.mem.asBytes(&path_copy), @sizeOf([16]u32));
        }
        try self.compactTreeKvLocal(pos_before, n_keep, path);
    }

    fn broadcastChunkMedia(self: *Engine, tokens: []const u32, save_items: []const EvalSaveItem, media_embeds_bf16: []const u16, capture_taps: bool) !void {
        const H = constants.HIDDEN_SIZE;
        constants.assertAlways(media_embeds_bf16.len % H == 0, "media_embeds_bf16 aligned to HIDDEN_SIZE");
        const n_media_toks = media_embeds_bf16.len / H;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_chunk_media),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_items.len),
                .arg2 = @as(u32, @intCast(n_media_toks)) | (if (capture_taps) (@as(u32, 1) << 31) else 0),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_items.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_items)).ptr, save_items.len * @sizeOf(EvalSaveItem));
            }
            if (n_media_toks > 0) {
                try r.broadcast(@constCast(std.mem.sliceAsBytes(media_embeds_bf16)).ptr, media_embeds_bf16.len * @sizeOf(u16), 0);
            }
        }
        try self.forwardChunkLocal(tokens, save_items, media_embeds_bf16, capture_taps);
    }

    fn broadcastEvalLmHead(self: *Engine, n_eval: usize, full_gather: bool) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.eval_logits_final),
                .arg0 = @intCast(n_eval),
                .arg1 = if (full_gather) 1 else 0,
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        try self.evalLmHeadLocal(n_eval);
    }

    fn broadcastPrefillLayerWise(self: *Engine, tokens: []const u32, save_positions: []const u32, capture_taps: bool) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_prefill_layerwise),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_positions.len),
                .arg2 = if (capture_taps) 1 else 0,
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_positions.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_positions)).ptr, save_positions.len * @sizeOf(u32));
            }
        }
        try self.forwardPrefillLayerWiseLocal(tokens, save_positions, null, capture_taps);
    }

    fn broadcastPrefillLayerWiseMedia(self: *Engine, tokens: []const u32, save_positions: []const u32, media_embeds_bf16: []const u16, capture_taps: bool) !void {
        const H = constants.HIDDEN_SIZE;
        constants.assertAlways(media_embeds_bf16.len % H == 0, "media_embeds_bf16 aligned to HIDDEN_SIZE");
        const n_media_toks = media_embeds_bf16.len / H;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.forward_prefill_layerwise_media),
                .arg0 = @intCast(tokens.len),
                .arg1 = @intCast(save_positions.len),
                .arg2 = @as(u32, @intCast(n_media_toks)) | (if (capture_taps) (@as(u32, 1) << 31) else 0),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * @sizeOf(u32));
            if (save_positions.len > 0) {
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(save_positions)).ptr, save_positions.len * @sizeOf(u32));
            }
            if (n_media_toks > 0) {
                try r.broadcast(@constCast(std.mem.sliceAsBytes(media_embeds_bf16)).ptr, media_embeds_bf16.len * @sizeOf(u16), 0);
            }
        }
        try self.forwardPrefillLayerWiseLocal(tokens, save_positions, media_embeds_bf16, capture_taps);
    }

    fn broadcastDraftIngestCtx(self: *Engine, row_start: usize, n_tok: usize, pos_offset: usize) !void {
        if (n_tok == 0) return;
        const sp = &(self.spec orelse return);
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_ingest_ctx),
                .arg0 = @intCast(row_start),
                .arg1 = @intCast(n_tok),
                .arg2 = @intCast(pos_offset),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        const r_ptr: ?*rdma_mod.Rdma = if (self.rdma) |*r| r else null;
        try sp.ingestContext(&self.ctx, &self.ks, r_ptr, row_start, n_tok, pos_offset);
    }

    fn broadcastDraftProposeDFlash2(
        self: *Engine,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: *SplitMix64,
    ) !speculative.DraftProposal {
        const sp = &(self.spec orelse return .{});
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_propose_dflash2),
                .arg0 = anchor_tok,
                .arg1 = @intCast(num_draft),
                .arg2 = @bitCast(temperature),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        const r_ptr: ?*rdma_mod.Rdma = if (self.rdma) |*r| r else null;
        var draft_toks: [speculative.DFLASH2_BLOCK_SIZE]u32 = @splat(speculative.DFLASH2_MASK_TOKEN_ID);
        draft_toks[0] = anchor_tok;
        const emb_gpu = try self.prepareEmbeds(&draft_toks, null);
        return sp.proposeDFlash2(
            &self.ctx,
            &self.ks,
            r_ptr,
            emb_gpu,
            self.weights.lm_head_local.gpu_addr,
            self.cfg.offload_embed,
            anchor_tok,
            num_draft,
            temperature,
            rng,
        );
    }

    fn broadcastDraftProposeDFlash2TreeInto(
        self: *Engine,
        anchor_tok: u32,
        max_depth: usize,
        max_nodes_cap: usize,
        temperature: f32,
        rng: *SplitMix64,
        out_tree: *speculative.DraftTree,
    ) !void {
        const sp = &(self.spec orelse {
            out_tree.* = .{ .count = 1 };
            out_tree.tokens[0] = anchor_tok;
            out_tree.masks[0] = 1;
            return;
        });
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{
                .op = @intFromEnum(CtrlOp.draft_propose_dflash2),
                .arg0 = anchor_tok,
                .arg1 = @intCast(max_depth),
                .arg2 = @bitCast(temperature),
            };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        const r_ptr: ?*rdma_mod.Rdma = if (self.rdma) |*r| r else null;
        var draft_toks: [speculative.DFLASH2_BLOCK_SIZE]u32 = @splat(speculative.DFLASH2_MASK_TOKEN_ID);
        draft_toks[0] = anchor_tok;
        const emb_gpu = try self.prepareEmbeds(&draft_toks, null);
        try sp.proposeDFlash2TreeInto(
            &self.ctx,
            &self.ks,
            r_ptr,
            emb_gpu,
            self.weights.lm_head_local.gpu_addr,
            self.cfg.offload_embed,
            anchor_tok,
            max_depth,
            max_nodes_cap,
            temperature,
            rng,
            out_tree,
        );
    }

    pub fn collectTelemetryReport(self: *Engine, ttft_ms: f64, prefill_tokens: u64, prefill_ms: f64, decode_tokens: u64, decode_ms: f64, wall_ms: f64) !TelemetryReport {
        const t0 = self.localRankTelemetry();
        var t1 = RankTelemetry{};
        var rail_sent: [rdma_mod.MAX_RAILS]u64 = @splat(0);
        var rail_recv: [rdma_mod.MAX_RAILS]u64 = @splat(0);
        var ar_ops: u64 = 0;
        var ar_ms: f64 = 0.0;
        var num_rails: usize = 2;
        var rail_names: [rdma_mod.MAX_RAILS][]const u8 = .{ "rdma_en13", "rdma_en4", "", "" };

        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.collect_telemetry) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.exchange(@ptrCast(&t0), @ptrCast(&t1), @sizeOf(RankTelemetry));
            const rs = r.getStats();
            rail_sent = rs.per_rail_bytes_sent;
            rail_recv = rs.per_rail_bytes_recv;
            ar_ops = rs.rdma_allreduce_ops;
            ar_ms = @as(f64, @floatFromInt(rs.rdma_allreduce_ns_total)) / 1e6;
            num_rails = @intCast(@max(1, @min(r.numRails(), @as(i32, rdma_mod.MAX_RAILS))));
            for (0..num_rails) |idx| {
                rail_names[idx] = r.railName(@intCast(idx));
            }
        }

        const total_hits = t0.expert_hits + t1.expert_hits;
        const total_misses = t0.expert_misses + t1.expert_misses;
        const total_acc = total_hits + total_misses;
        const hit_rate = if (total_acc > 0)
            @as(f64, @floatFromInt(total_hits)) / @as(f64, @floatFromInt(total_acc))
        else
            0.0;

        return .{
            .world_size = self.world_size,
            .nodes = .{ "rank0", if (self.cfg.solo) "solo" else "rank1" },
            .num_rails = num_rails,
            .rdma_rails = rail_names,
            .per_rail_bytes_sent = rail_sent,
            .per_rail_bytes_recv = rail_recv,
            .rdma_allreduce_ops = ar_ops,
            .rdma_allreduce_ms_total = ar_ms,
            .model_tensor_bytes = self.inspection.model_tensor_bytes,
            .model_disk_bytes = self.inspection.model_disk_bytes,
            .non_expert_tensor_bytes = self.inspection.non_expert_tensor_bytes,
            .rank0_expert_partition_bytes = self.inspection.rank0_expert_bytes,
            .rank1_expert_partition_bytes = self.inspection.rank1_expert_bytes,
            .rank0_dense_ram_bytes = t0.dense_ram_bytes,
            .rank0_expert_ram_bytes = t0.expert_ram_bytes,
            .rank0_expert_ssd_bytes = t0.expert_ssd_bytes,
            .rank1_dense_ram_bytes = t1.dense_ram_bytes,
            .rank1_expert_ram_bytes = t1.expert_ram_bytes,
            .rank1_expert_ssd_bytes = t1.expert_ssd_bytes,
            .rank0_kv_ram_bytes = t0.kv_ram_bytes,
            .rank1_kv_ram_bytes = t1.kv_ram_bytes,
            .rank0_peak_wired_bytes = t0.peak_wired_bytes,
            .rank1_peak_wired_bytes = t1.peak_wired_bytes,
            .max_swap_used_bytes = @max(t0.swap_used_bytes, t1.swap_used_bytes),
            .expert_hits = total_hits,
            .expert_misses = total_misses,
            .expert_hit_rate = hit_rate,
            .ssd_bytes_read = t0.ssd_bytes_read + t1.ssd_bytes_read,
            .prefetch_hits = t0.prefetch_hits + t1.prefetch_hits,
            .evictions = t0.evictions + t1.evictions,
            .ttft_ms = ttft_ms,
            .prefill_tokens = prefill_tokens,
            .prefill_tok_s = if (prefill_ms > 0.0) @as(f64, @floatFromInt(prefill_tokens)) / (prefill_ms / 1000.0) else 0.0,
            .decode_tokens = decode_tokens,
            .decode_tok_s = if (decode_ms > 0.0) @as(f64, @floatFromInt(decode_tokens)) / (decode_ms / 1000.0) else 0.0,
            .wall_ms = wall_ms,
            .spec_cycles = if (self.spec) |*sp| sp.stats.cycles else 0,
            .spec_acc_len = if (self.spec) |*sp| sp.stats.accLen() else 1.0,
            .spec_accept_pct = if (self.spec) |*sp| sp.stats.acceptPct() else 0.0,
            .spec_draft_ms = if (self.spec) |*sp| @as(f64, @floatFromInt(sp.stats.draft_ns)) / 1e6 else 0.0,
            .spec_verify_ms = if (self.spec) |*sp| @as(f64, @floatFromInt(sp.stats.verify_ns)) / 1e6 else 0.0,
            .spec_tree_cycles = if (self.spec) |*sp| sp.stats.tree_cycles else 0,
            .spec_tree_side_accepts = if (self.spec) |*sp| sp.stats.tree_side_accepts else 0,
            .spec_lookup_cycles = if (self.spec) |*sp| sp.stats.lookup_cycles else 0,
            .spec_lookup_accepted = if (self.spec) |*sp| sp.stats.lookup_accepted else 0,
            .prof_decode_calls = self.prof_decode_calls,
            .prof_rdma_o_ms = @as(f64, @floatFromInt(self.prof_rdma_o_ns)) / 1e6,
            .prof_cb1_ms = @as(f64, @floatFromInt(self.prof_cb1_ns)) / 1e6,
            .prof_moe_io_ms = @as(f64, @floatFromInt(self.prof_moe_io_ns)) / 1e6,
            .prof_moe_gpu_ms = @as(f64, @floatFromInt(self.prof_moe_gpu_ns)) / 1e6,
            .prof_rdma_moe_ms = @as(f64, @floatFromInt(self.prof_rdma_moe_ns)) / 1e6,
            .prof_cb3_ms = @as(f64, @floatFromInt(self.prof_cb3_ns)) / 1e6,
        };
    }

    pub fn runWorkerLoop(self: *Engine) !void {
        constants.assertAlways(self.cfg.rank == 1, "runWorkerLoop is for Rank 1 only");
        var r = &(self.rdma orelse return error.MissingRdma);
        var tok_buf: [1024]u32 = undefined;
        var save_buf: [MAX_EVAL_BATCH]EvalSaveItem = undefined;
        const dummy_peer = try self.allocator.alloc(kernels_mod.LocalTopKOutput, MAX_EVAL_BATCH);
        defer self.allocator.free(dummy_peer);

        while (true) {
            var hdr: CtrlHeader = undefined;
            r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader)) catch |err| {
                // Clean exit when Rank 0 closes socket/shuts down
                if (err == error.RdmaPeerDisconnected or err == error.RdmaIoError) return;
                return err;
            };
            const op: CtrlOp = @enumFromInt(hdr.op);
            switch (op) {
                .shutdown => return,
                .reset_kv => {
                    self.kv_pos = 0;
                    if (self.spec) |*sp| sp.resetKv();
                    self.stream_is_a = true;
                },
                .set_kv_pos => {
                    self.kv_pos = hdr.arg0;
                    if (self.spec) |*sp| sp.setCtxLen(hdr.arg0);
                    self.stream_is_a = true;
                },
                .forward_chunk => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = (hdr.arg2 & 1) != 0;
                    const is_spec_ver: bool = (hdr.arg2 & 2) != 0;
                    constants.assertAlways(n_tok <= tok_buf.len and n_save <= save_buf.len, "worker buf bounds");
                    try r.ctrlBroadcast(@ptrCast(tok_buf[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(save_buf[0..n_save].ptr), n_save * @sizeOf(EvalSaveItem));
                    }
                    self.active_spec_verify = is_spec_ver;
                    defer self.active_spec_verify = false;
                    try self.forwardChunkLocal(tok_buf[0..n_tok], save_buf[0..n_save], null, cap_taps);
                },
                .forward_chunk_ms => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = (hdr.arg2 & 1) != 0;
                    const is_spec_ver: bool = (hdr.arg2 & 2) != 0;
                    constants.assertAlways(n_tok <= tok_buf.len and n_save <= save_buf.len, "worker ms buf bounds");
                    try r.ctrlBroadcast(@ptrCast(self.scratch.multi_pos.asSlice(u32)[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    try r.ctrlBroadcast(@ptrCast(tok_buf[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(save_buf[0..n_save].ptr), n_save * @sizeOf(EvalSaveItem));
                    }
                    self.active_multi_slot = true;
                    self.active_spec_verify = is_spec_ver;
                    defer {
                        self.active_multi_slot = false;
                        self.active_spec_verify = false;
                    }
                    try self.forwardChunkLocal(tok_buf[0..n_tok], save_buf[0..n_save], null, cap_taps);
                },
                .draft_set_slot => {
                    if (self.spec) |*sp| {
                        sp.setActiveSlot(@intCast(hdr.arg0), @intCast(hdr.arg1));
                    }
                },
                .set_ms_strides => {
                    self.active_ms_full_stride = hdr.arg0;
                    self.active_ms_swa_stride = hdr.arg1;
                },
                .draft_ingest_ctx_ms => {
                    const row_start: usize = hdr.arg0;
                    const n_tok: usize = hdr.arg1;
                    constants.assertAlways(n_tok <= tok_buf.len, "worker draft_ingest_ctx_ms bounds");
                    try r.ctrlBroadcast(@ptrCast(tok_buf[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    if (self.spec) |*sp| {
                        try sp.ingestContextMultiSlot(&self.ctx, &self.ks, r, row_start, tok_buf[0..n_tok]);
                    }
                },
                .draft_propose_dflash2_ms => {
                    const n_slots: usize = hdr.arg0;
                    const k_per_slot: usize = hdr.arg1;
                    var blk_meta: [speculative.MAX_DRAFT_SLOTS]u32 = undefined;
                    var anchor_toks: [speculative.MAX_DRAFT_SLOTS]u32 = undefined;
                    var dummy_ks: [speculative.MAX_DRAFT_SLOTS]u32 = @splat(0);
                    var dummy_temps: [speculative.MAX_DRAFT_SLOTS]f32 = @splat(0.0);
                    var dummy_rngs_arr: [1]*SplitMix64 = undefined;
                    var dummy_props_arr: [1]speculative.DraftProposal = undefined;
                    const dummy_rngs: []*SplitMix64 = dummy_rngs_arr[0..0];
                    const dummy_props: []speculative.DraftProposal = dummy_props_arr[0..0];
                    try r.ctrlBroadcast(@ptrCast(blk_meta[0..n_slots].ptr), n_slots * @sizeOf(u32));
                    try r.ctrlBroadcast(@ptrCast(anchor_toks[0..n_slots].ptr), n_slots * @sizeOf(u32));
                    if (self.spec) |*sp| {
                        var draft_toks: [speculative.MAX_DRAFT_SLOTS * speculative.DFLASH2_BLOCK_SIZE]u32 = @splat(speculative.DFLASH2_MASK_TOKEN_ID);
                        for (0..n_slots) |blk| {
                            draft_toks[blk * speculative.DFLASH2_BLOCK_SIZE] = anchor_toks[blk];
                        }
                        const B_draft = n_slots * speculative.DFLASH2_BLOCK_SIZE;
                        const emb_gpu = try self.prepareEmbeds(draft_toks[0..B_draft], null);
                        try sp.proposeDFlash2MultiSlot(
                            &self.ctx,
                            &self.ks,
                            r,
                            emb_gpu,
                            self.weights.lm_head_local.gpu_addr,
                            self.cfg.offload_embed,
                            blk_meta[0..n_slots],
                            anchor_toks[0..n_slots],
                            dummy_ks[0..n_slots],
                            k_per_slot,
                            dummy_temps[0..n_slots],
                            dummy_rngs,
                            dummy_props,
                        );
                    }
                },
                .forward_chunk_tree => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = hdr.arg2 != 0;
                    var payload: TreeMaskPayload = undefined;
                    try r.ctrlBroadcast(std.mem.asBytes(&payload), @sizeOf(TreeMaskPayload));
                    constants.assertAlways(n_tok <= tok_buf.len and n_save <= save_buf.len, "worker tree buf bounds");
                    try r.ctrlBroadcast(@ptrCast(tok_buf[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(save_buf[0..n_save].ptr), n_save * @sizeOf(EvalSaveItem));
                    }
                    self.active_tree_mode = true;
                    self.active_tree_depths = payload.depths;
                    self.active_tree_masks = payload.masks;
                    defer self.active_tree_mode = false;
                    try self.forwardChunkLocal(tok_buf[0..n_tok], save_buf[0..n_save], null, cap_taps);
                },
                .compact_tree_kv => {
                    var path: [16]u32 = undefined;
                    try r.ctrlBroadcast(std.mem.asBytes(&path), @sizeOf([16]u32));
                    try self.compactTreeKvLocal(hdr.arg0, hdr.arg1, path);
                },
                .warm_gpu => {
                    // Move 37 R4: Bank-0 resident warm sweep on Rank 1 keeping AGX GPU clocks pinned & L0 hot in SLC!
                    const n_warm: usize = @min(@as(usize, hdr.arg0), @min(self.cfg.num_layers, 16));
                    if (n_warm > 0) {
                        const H: u32 = constants.HIDDEN_SIZE;
                        const HQ_L: u32 = @intCast(self.hq_local);
                        const HK_L: u32 = @intCast(self.hk_local);
                        const QKVG: u32 = (2 * HQ_L + 2 * HK_L) * @as(u32, constants.HEAD_DIM);
                        self.ks.rotateArgTable();
                        try self.ctx.cmdBegin();
                        try self.ctx.encBegin();
                        var li: usize = n_warm;
                        while (li > 0) {
                            li -= 1;
                            self.dispatchDenseLinear(
                                self.scratch.norm_buf.gpu_addr,
                                self.weights.layers[li].qkvg_proj.gpu_addr,
                                self.scratch.qkvg_buf.gpu_addr,
                                1,
                                QKVG,
                                H,
                            );
                        }
                        self.ctx.encEnd();
                        try self.ctx.submitAndWaitFast();
                    }
                },
                .forward_chunk_media => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = (hdr.arg2 & (@as(u32, 1) << 31)) != 0;
                    const n_media: usize = hdr.arg2 & 0x7FFF_FFFF;
                    constants.assertAlways(n_tok <= tok_buf.len and n_save <= save_buf.len, "worker buf bounds");
                    try r.ctrlBroadcast(@ptrCast(tok_buf[0..n_tok].ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(save_buf[0..n_save].ptr), n_save * @sizeOf(EvalSaveItem));
                    }
                    const m_buf = try self.allocator.alloc(u16, n_media * constants.HIDDEN_SIZE);
                    defer self.allocator.free(m_buf);
                    if (n_media > 0) {
                        try r.broadcast(@ptrCast(m_buf.ptr), m_buf.len * @sizeOf(u16), 0);
                    }
                    try self.forwardChunkLocal(tok_buf[0..n_tok], save_buf[0..n_save], m_buf, cap_taps);
                },
                .eval_logits_final => {
                    const n_eval: usize = hdr.arg0;
                    const full_gather = hdr.arg1 != 0;
                    try self.evalLmHeadLocal(n_eval);
                    if (full_gather) {
                        const bytes_per_rank = n_eval * self.v_local * @sizeOf(f32);
                        const tmp = try self.allocator.alloc(f32, 2 * n_eval * self.v_local);
                        defer self.allocator.free(tmp);
                        try r.allGather(
                            self.scratch.lm_logits_local.asBytes().ptr,
                            tmp.ptr,
                            bytes_per_rank,
                        );
                    } else {
                        try r.exchange(
                            self.scratch.topk_local.asBytes().ptr,
                            @ptrCast(dummy_peer.ptr),
                            n_eval * @sizeOf(kernels_mod.LocalTopKOutput),
                        );
                    }
                },
                .collect_telemetry => {
                    const local_t = self.localRankTelemetry();
                    var peer_t: RankTelemetry = undefined;
                    try r.exchange(@ptrCast(&local_t), @ptrCast(&peer_t), @sizeOf(RankTelemetry));
                },
                .forward_prefill_layerwise => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = hdr.arg2 != 0;
                    constants.assertAlways(n_save <= MAX_EVAL_BATCH, "save_positions <= MAX_EVAL_BATCH");
                    const toks = try self.allocator.alloc(u32, n_tok);
                    defer self.allocator.free(toks);
                    var saves: [MAX_EVAL_BATCH]u32 = undefined;
                    try r.ctrlBroadcast(@ptrCast(toks.ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(saves[0..n_save].ptr), n_save * @sizeOf(u32));
                    }
                    try self.forwardPrefillLayerWiseLocal(toks, saves[0..n_save], null, cap_taps);
                },
                .forward_prefill_layerwise_media => {
                    const n_tok: usize = hdr.arg0;
                    const n_save: usize = hdr.arg1;
                    const cap_taps: bool = (hdr.arg2 & (@as(u32, 1) << 31)) != 0;
                    const n_media: usize = hdr.arg2 & 0x7FFF_FFFF;
                    constants.assertAlways(n_save <= MAX_EVAL_BATCH, "save_positions <= MAX_EVAL_BATCH");
                    const toks = try self.allocator.alloc(u32, n_tok);
                    defer self.allocator.free(toks);
                    var saves: [MAX_EVAL_BATCH]u32 = undefined;
                    try r.ctrlBroadcast(@ptrCast(toks.ptr), n_tok * @sizeOf(u32));
                    if (n_save > 0) {
                        try r.ctrlBroadcast(@ptrCast(saves[0..n_save].ptr), n_save * @sizeOf(u32));
                    }
                    const m_buf = try self.allocator.alloc(u16, n_media * constants.HIDDEN_SIZE);
                    defer self.allocator.free(m_buf);
                    if (n_media > 0) {
                        try r.broadcast(@ptrCast(m_buf.ptr), m_buf.len * @sizeOf(u16), 0);
                    }
                    try self.forwardPrefillLayerWiseLocal(toks, saves[0..n_save], m_buf, cap_taps);
                },
                .draft_ingest_ctx => {
                    if (self.spec) |*sp| {
                        try sp.ingestContext(&self.ctx, &self.ks, r, hdr.arg0, hdr.arg1, hdr.arg2);
                    }
                },
                .draft_propose_dflash2 => {
                    if (self.spec) |*sp| {
                        var dummy_rng = SplitMix64.init(1);
                        const temp: f32 = @bitCast(hdr.arg2);
                        var draft_toks: [speculative.DFLASH2_BLOCK_SIZE]u32 = @splat(speculative.DFLASH2_MASK_TOKEN_ID);
                        draft_toks[0] = hdr.arg0;
                        const emb_gpu = try self.prepareEmbeds(&draft_toks, null);
                        _ = try sp.proposeDFlash2(
                            &self.ctx,
                            &self.ks,
                            r,
                            emb_gpu,
                            self.weights.lm_head_local.gpu_addr,
                            self.cfg.offload_embed,
                            hdr.arg0,
                            hdr.arg1,
                            temp,
                            &dummy_rng,
                        );
                    }
                },
                .gather_expert_hist => {
                    const n = self.cfg.num_layers * constants.NUM_EXPERTS;
                    const local_h = try self.allocator.alloc(u64, n);
                    defer self.allocator.free(local_h);
                    const peer_h = try self.allocator.alloc(u64, n);
                    defer self.allocator.free(peer_h);
                    self.bank.copyRawHist(local_h);
                    try r.exchange(@ptrCast(local_h.ptr), @ptrCast(peer_h.ptr), n * @sizeOf(u64));
                },
            }
        }
    }

    fn sampleStepRank0Capture(
        self: *Engine,
        history: []const u32,
        params: SamplingParams,
        rng: *SplitMix64,
        scratch_vocab: ?[]f32,
        scratch_indices: ?[]u32,
        out_r0_top: ?*kernels_mod.LocalTopKOutput,
        out_r1_top: ?*kernels_mod.LocalTopKOutput,
    ) !u32 {
        const use_full = (params.repetition_penalty != 1.0) or
            (params.temperature > 0.0 and (params.top_k == 0 or params.top_k > 64 or params.top_p < 1.0));

        try self.broadcastEvalLmHead(1, use_full and self.rdma != null);

        if (!use_full) {
            const r0_top = &self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
            if (out_r0_top) |dst0| dst0.* = r0_top.*;
            if (self.rdma) |*r| {
                var r1_top: kernels_mod.LocalTopKOutput = undefined;
                try r.exchange(@constCast(@ptrCast(r0_top)), @ptrCast(&r1_top), @sizeOf(kernels_mod.LocalTopKOutput));
                if (out_r1_top) |dst1| dst1.* = r1_top;
                return sampleFromLocalTopK(r0_top, &r1_top, params, rng);
            } else {
                const empty_top = kernels_mod.LocalTopKOutput{
                    .max_logit = -std.math.inf(f32),
                    .sum_exp = 0,
                    .count = 0,
                    ._pad = 0,
                    .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0xFFFF_FFFF }),
                };
                if (out_r1_top) |dst1| dst1.* = empty_top;
                return sampleFromLocalTopK(r0_top, &empty_top, params, rng);
            }
        }

        const full = scratch_vocab.?;
        const idx = scratch_indices.?;
        if (self.rdma) |*r| {
            try r.allGather(
                self.scratch.lm_logits_local.asBytes().ptr,
                full.ptr,
                self.v_local * @sizeOf(f32),
            );
        } else {
            @memcpy(full[0..constants.VOCAB_SIZE], self.scratch.lm_logits_local.asConstSlice(f32)[0..constants.VOCAB_SIZE]);
        }
        return sampleFromFullLogits(full[0..constants.VOCAB_SIZE], history, params, rng, full[constants.VOCAB_SIZE..], idx);
    }

    fn sampleStepRank0(
        self: *Engine,
        history: []const u32,
        params: SamplingParams,
        rng: *SplitMix64,
        scratch_vocab: ?[]f32,
        scratch_indices: ?[]u32,
    ) !u32 {
        return self.sampleStepRank0Capture(history, params, rng, scratch_vocab, scratch_indices, null, null);
    }

    pub inline fn isStopToken(token_id: u32) bool {
    return token_id == constants.EOS_TOKEN_ID_0 or token_id == constants.EOS_TOKEN_ID_1;
}

    /// Generates `max_new_tokens` from `prompt_tokens` (Rank 0 only).
    pub fn generate(
        self: *Engine,
        allocator: Allocator,
        prompt_tokens: []const u32,
        max_new_tokens: usize,
        sampling: SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
    ) !GenerateResult {
        return self.generateWithMedia(allocator, prompt_tokens, null, max_new_tokens, sampling, on_token_ctx, on_token_cb);
    }

    /// Generates `max_new_tokens` from `prompt_tokens` with optional pre-encoded `[N_media, 8192]` BF16
    /// embeddings broadcast to Rank 1 over RDMA (Rank 0 only).
    pub fn generateWithMedia(
        self: *Engine,
        allocator: Allocator,
        prompt_tokens: []const u32,
        media_embeds_bf16: ?[]const u16,
        max_new_tokens: usize,
        sampling: SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
    ) !GenerateResult {
        const Adapter = struct {
            ctx: ?*anyopaque,
            cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
            fn onTok(p: ?*anyopaque, tid: u32) bool {
                const a: *@This() = @ptrCast(@alignCast(p.?));
                if (a.cb) |f| f(a.ctx, tid);
                return true;
            }
        };
        var ad = Adapter{ .ctx = on_token_ctx, .cb = on_token_cb };
        const res = try self.generateWithMediaAbortable(
            allocator,
            prompt_tokens,
            media_embeds_bf16,
            max_new_tokens,
            sampling,
            &ad,
            Adapter.onTok,
        );
        return res.gen;
    }

    pub const AbortableFinishReason = enum {
        stop,
        length,
        aborted,
    };

    pub const AbortableGenerateResult = struct {
        gen: GenerateResult,
        finish_reason: AbortableFinishReason,
        prompt_tokens_count: u32,
        completion_tokens_count: u32,
        cached_tokens_count: u32 = 0,
    };

    pub fn generateWithMediaAbortable(
        self: *Engine,
        allocator: Allocator,
        prompt_tokens: []const u32,
        media_embeds_bf16: ?[]const u16,
        max_new_tokens: usize,
        sampling: SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool,
    ) !AbortableGenerateResult {
        constants.assertAlways(self.cfg.rank == 0, "generate must be called on Rank 0");
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len >= self.cfg.max_ctx) return error.PromptExceedsMaxCtx;

        const use_spec = (self.spec != null) and (sampling.repetition_penalty == 1.0);
        const eff_max_new = @min(max_new_tokens, self.cfg.max_ctx - prompt_tokens.len);
        const need_full_buf = (sampling.repetition_penalty != 1.0) or
            (sampling.temperature > 0.0 and (sampling.top_k == 0 or sampling.top_k > 64 or sampling.top_p < 1.0));
        const prompt_hash: u64 = if (media_embeds_bf16 == null and prompt_tokens.len >= 16)
            std.hash.Wyhash.hash(0x517C_C1B7_2722_0A95, std.mem.sliceAsBytes(prompt_tokens))
        else
            0;

        // Move 37 R6-2: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (< 5 ms TTFT!).
        // Verifies exact token history match + Target SWA safety + DFlash2 SWA safety!
        const exact_repeat_hit = blk: {
            if (media_embeds_bf16 != null or self.kv_had_media or need_full_buf or eff_max_new == 0) break :blk false;
            if (!self.exact_cache_valid or prompt_tokens.len != self.exact_cache_prompt_len or prompt_tokens.len < 16) break :blk false;
            if (prompt_hash != self.exact_cache_prompt_hash) break :blk false;
            if (self.kv_pos < prompt_tokens.len or self.kv_token_history.items.len < prompt_tokens.len) break :blk false;
            if (!std.mem.eql(u32, self.kv_token_history.items[0..prompt_tokens.len], prompt_tokens)) break :blk false;
            const target_earliest = prompt_tokens.len -| constants.SLIDING_WINDOW;
            if (self.kv_pos - target_earliest > self.cfg.swa_capacity) break :blk false;
            if (use_spec) {
                if (self.draft_kv_synced_pos < prompt_tokens.len) break :blk false;
                const draft_earliest = prompt_tokens.len -| speculative.DRAFT_SWA_WINDOW;
                if (self.draft_kv_synced_pos - draft_earliest > speculative.DRAFT_KV_CAPACITY) break :blk false;
            }
            break :blk true;
        };

        // Move 37 R5 (S3): Skip redundant Rank-1 warm_gpu keepalive on back-to-back requests (< 1.5s idle)
        // or zero-cost exact-repeat cache hits!
        const req_start_ns = nowNs();
        if (!exact_repeat_hit and (self.last_req_end_ns == 0 or (req_start_ns -| self.last_req_end_ns) > 1_500_000_000)) {
            self.clusterWarmRank1Gpu(if (media_embeds_bf16 != null) 12 else 6) catch {};
        }
        defer self.last_req_end_ns = nowNs();

        var cached_prefix_len: usize = 0;
        var uncached_prompt: []const u32 = prompt_tokens;
        if (exact_repeat_hit) {
            cached_prefix_len = prompt_tokens.len;
            uncached_prompt = prompt_tokens[prompt_tokens.len..];
        } else {
            cached_prefix_len = computeSafePrefixReuse(
                self.kv_token_history.items,
                self.kv_pos,
                self.kv_had_media,
                prompt_tokens,
                media_embeds_bf16 != null,
                self.cfg.swa_capacity,
            );
            if (use_spec and cached_prefix_len > self.draft_kv_synced_pos) {
                cached_prefix_len = 0;
            }
            self.exact_cache_valid = false;
            self.exact_cache_has_tok1 = false;
            try self.setKvPos(cached_prefix_len);
            self.kv_had_media = (media_embeds_bf16 != null);
            uncached_prompt = prompt_tokens[cached_prefix_len..];
        }

        const t0 = nowNs();
        var rng = SplitMix64.init(sampling.seed);

        var full_scratch: ?[]f32 = null;
        var idx_scratch: ?[]u32 = null;
        if (need_full_buf) {
            full_scratch = try allocator.alloc(f32, constants.VOCAB_SIZE * 2);
            idx_scratch = try allocator.alloc(u32, constants.VOCAB_SIZE);
        }
        defer if (full_scratch) |s| allocator.free(s);
        defer if (idx_scratch) |s| allocator.free(s);

        // 1. Prefill uncached suffix (skipped completely on exact_repeat_hit!)
        if (!exact_repeat_hit) {
            if (uncached_prompt.len > self.cfg.prefill_chunk) {
                const last_pos = [1]u32{@intCast(uncached_prompt.len - 1)};
                if (media_embeds_bf16) |me| {
                    try self.broadcastPrefillLayerWiseMedia(uncached_prompt, &last_pos, me, use_spec);
                } else {
                    try self.broadcastPrefillLayerWise(uncached_prompt, &last_pos, use_spec);
                }
            } else {
                var save_arr = [1]EvalSaveItem{.{ .chunk_row = @intCast(uncached_prompt.len - 1), .eval_slot = 0 }};
                if (media_embeds_bf16) |me| {
                    try self.broadcastChunkMedia(uncached_prompt, &save_arr, me, use_spec);
                } else {
                    try self.broadcastChunkOpts(uncached_prompt, &save_arr, use_spec);
                }
            }
            try self.kv_token_history.appendSlice(self.allocator, uncached_prompt);
        }

        const t_prefill_done = nowNs();

        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(allocator);
        try history.appendSlice(allocator, prompt_tokens);

        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(allocator);

        var t_first_tok = t_prefill_done;
        var decode_start = t_prefill_done;
        var finish_reason: AbortableFinishReason = .length;

        // 2. Sample & emit first token BEFORE DFlash2 context ingest (Move 37 R5 S3 + R6-2 2-Slot Exact-Repeat Cache!)
        var draft_ctx_ingested = exact_repeat_hit;
        var capture_tok1_exact = (!exact_repeat_hit and !need_full_buf and media_embeds_bf16 == null and prompt_tokens.len >= 16);
        const tap_start_pf: usize = uncached_prompt.len -| speculative.MAX_TAP_ROWS;
        const tap_n_pf: usize = uncached_prompt.len - tap_start_pf;
        if (eff_max_new > 0) {
            var tok: u32 = undefined;
            var exact_stopped_early = false;
            var keep_going = true;

            if (exact_repeat_hit) {
                const tok0 = sampleFromLocalTopK(&self.exact_cache_local_topk, &self.exact_cache_peer_topk, sampling, &rng);
                t_first_tok = nowNs();
                if (isStopToken(tok0)) {
                    finish_reason = .stop;
                    exact_stopped_early = true;
                    if (self.kv_pos != prompt_tokens.len) try self.setKvPos(prompt_tokens.len);
                } else {
                    try out_tokens.append(allocator, tok0);
                    try history.append(allocator, tok0);
                    keep_going = if (on_token_cb) |cb| cb(on_token_ctx, tok0) else true;
                    tok = tok0;

                    // 2nd-slot zero-cost exact cache (100% bit-exact!): if tok0 matches cached tok0
                    // (e.g. `<|thought_start|>`), immediately sample & emit tok1 BEFORE rewinding KV!
                    // Drops client-measured visible TTFT on reasoning models from ~250ms to <3ms!
                    const can_use_tok1 = blk1: {
                        if (!keep_going or eff_max_new < 2 or !self.exact_cache_has_tok1) break :blk1 false;
                        if (tok0 != self.exact_cache_tok0) break :blk1 false;
                        const p1 = prompt_tokens.len + 1;
                        if (self.kv_pos < p1 or self.kv_token_history.items.len < p1) break :blk1 false;
                        if (self.kv_token_history.items[prompt_tokens.len] != tok0) break :blk1 false;
                        const t_e1 = p1 -| constants.SLIDING_WINDOW;
                        if (self.kv_pos - t_e1 > self.cfg.swa_capacity) break :blk1 false;
                        if (use_spec) {
                            if (self.draft_kv_synced_pos < p1) break :blk1 false;
                            const d_e1 = p1 -| speculative.DRAFT_SWA_WINDOW;
                            if (self.draft_kv_synced_pos - d_e1 > speculative.DRAFT_KV_CAPACITY) break :blk1 false;
                        }
                        break :blk1 true;
                    };
                    if (can_use_tok1) {
                        const tok1 = sampleFromLocalTopK(&self.exact_cache_local_topk1, &self.exact_cache_peer_topk1, sampling, &rng);
                        t_first_tok = nowNs();
                        if (isStopToken(tok1)) {
                            finish_reason = .stop;
                            exact_stopped_early = true;
                        } else {
                            try out_tokens.append(allocator, tok1);
                            try history.append(allocator, tok1);
                            keep_going = if (on_token_cb) |cb| cb(on_token_ctx, tok1) else true;
                            tok = tok1;
                        }
                        if (self.kv_pos != prompt_tokens.len + 1) try self.setKvPos(prompt_tokens.len + 1);
                    } else {
                        if (self.kv_pos != prompt_tokens.len) try self.setKvPos(prompt_tokens.len);
                    }
                    decode_start = nowNs();
                }
            } else {
                var cap_r0: kernels_mod.LocalTopKOutput = undefined;
                var cap_r1: kernels_mod.LocalTopKOutput = undefined;
                tok = try self.sampleStepRank0Capture(history.items, sampling, &rng, full_scratch, idx_scratch, &cap_r0, &cap_r1);
                t_first_tok = nowNs();
                if (!need_full_buf and media_embeds_bf16 == null and prompt_tokens.len >= 16) {
                    self.exact_cache_valid = true;
                    self.exact_cache_prompt_len = prompt_tokens.len;
                    self.exact_cache_prompt_hash = prompt_hash;
                    self.exact_cache_local_topk = cap_r0;
                    self.exact_cache_peer_topk = cap_r1;
                    self.exact_cache_has_tok1 = false;
                }
                if (isStopToken(tok)) {
                    finish_reason = .stop;
                    exact_stopped_early = true;
                    if (use_spec) {
                        try self.broadcastDraftIngestCtx(0, tap_n_pf, cached_prefix_len + tap_start_pf);
                        self.draft_kv_synced_pos = self.kv_pos;
                        draft_ctx_ingested = true;
                    }
                } else {
                    try out_tokens.append(allocator, tok);
                    try history.append(allocator, tok);
                    keep_going = if (on_token_cb) |cb| cb(on_token_ctx, tok) else true;
                    if (use_spec) {
                        try self.broadcastDraftIngestCtx(0, tap_n_pf, cached_prefix_len + tap_start_pf);
                        self.draft_kv_synced_pos = self.kv_pos;
                        draft_ctx_ingested = true;
                    }
                    decode_start = nowNs();
                }
            }
            if (!exact_stopped_early) {
                if (!keep_going) {
                    finish_reason = .aborted;
                } else if (use_spec) {
                    const sp = &(self.spec.?);
                    var verify_toks: [speculative.MAX_VERIFY_B]u32 = undefined;
                    var save_items: [speculative.MAX_LINEAR_PLD_B]EvalSaveItem = undefined;
                    const peer_topks_buf = try allocator.alloc(kernels_mod.LocalTopKOutput, speculative.MAX_LINEAR_PLD_B);
                    defer allocator.free(peer_topks_buf);
                    var pl_streak: usize = 0;

                    while (out_tokens.items.len < eff_max_new) {
                        const ctx_rem = self.cfg.max_ctx -| self.kv_pos;
                        if (ctx_rem == 0) {
                            finish_reason = .length;
                            break;
                        }
                        const rem = eff_max_new - out_tokens.items.len;
                        if (rem == 1 or ctx_rem == 1) {
                            var one = [1]u32{tok};
                            var save_one = [1]EvalSaveItem{.{ .chunk_row = 0, .eval_slot = 0 }};
                            const pos_before = self.kv_pos;
                            try self.broadcastChunkOpts(&one, &save_one, true);
                            try self.kv_token_history.append(self.allocator, tok);
                            try self.broadcastDraftIngestCtx(0, 1, pos_before);
                            self.draft_kv_synced_pos = self.kv_pos;
                            var cap1_r0: kernels_mod.LocalTopKOutput = undefined;
                            var cap1_r1: kernels_mod.LocalTopKOutput = undefined;
                            tok = try self.sampleStepRank0Capture(history.items, sampling, &rng, full_scratch, idx_scratch, &cap1_r0, &cap1_r1);
                            if (capture_tok1_exact) {
                                self.exact_cache_tok0 = one[0];
                                self.exact_cache_local_topk1 = cap1_r0;
                                self.exact_cache_peer_topk1 = cap1_r1;
                                self.exact_cache_has_tok1 = true;
                                capture_tok1_exact = false;
                            }
                            if (isStopToken(tok)) {
                                finish_reason = .stop;
                                break;
                            }
                            try out_tokens.append(allocator, tok);
                            try history.append(allocator, tok);
                            keep_going = if (on_token_cb) |cb| cb(on_token_ctx, tok) else true;
                            if (!keep_going) {
                                finish_reason = .aborted;
                                break;
                            }
                            continue;
                        }

                        if (sp.spec_tree or sp.prompt_lookup) {
                            // Move 37 R6-2: Escalating K=15->31->63->127 Edit-Boundary >=10-Gram Linear PLD!
                            if (sp.prompt_lookup) {
                                const lookup_max_k = @min(speculative.MAX_LINEAR_PLD_B - 1, @min(rem - 1, ctx_rem - 1));
                                const cap_high: usize = switch (pl_streak) {
                                    0 => 15,
                                    1 => 31,
                                    2 => 63,
                                    else => 127,
                                };
                                const cap_std: usize = if (pl_streak >= 2) 14 else if (pl_streak == 1) 10 else 6;
                                var lp: speculative.LinearPldProposal = .{};
                                const t_pl0 = nowNs();
                                if (speculative.proposePromptLookupLinear(history.items, prompt_tokens.len, lookup_max_k, cap_high, cap_std, &lp)) {
                                    const t_pl1 = nowNs();
                                    sp.stats.draft_ns += (t_pl1 -| t_pl0);

                                    const B = lp.count;
                                    for (0..B) |bi| save_items[bi] = .{ .chunk_row = @intCast(bi), .eval_slot = @intCast(bi) };
                                    const pos_before = self.kv_pos;
                                    try self.broadcastChunkOptsEx(lp.tokens[0..B], save_items[0..B], true, B <= 16);
                                    try self.broadcastEvalLmHead(B, false);

                                    const local_topks = self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0..B];
                                    const peer_slice: ?[]const kernels_mod.LocalTopKOutput = if (self.rdma) |*r| blk: {
                                        try r.exchange(
                                            self.scratch.topk_local.asBytes().ptr,
                                            @ptrCast(peer_topks_buf.ptr),
                                            B * @sizeOf(kernels_mod.LocalTopKOutput),
                                        );
                                        break :blk peer_topks_buf[0..B];
                                    } else null;
                                    if (capture_tok1_exact) {
                                        self.exact_cache_tok0 = lp.tokens[0];
                                        self.exact_cache_local_topk1 = local_topks[0];
                                        self.exact_cache_peer_topk1 = if (peer_slice) |ps| ps[0] else .{ .max_logit = -std.math.inf(f32), .sum_exp = 0, .count = 0, ._pad = 0, .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0xFFFF_FFFF }) };
                                        self.exact_cache_has_tok1 = true;
                                        capture_tok1_exact = false;
                                    }

                                    const vr = speculative.verifyLinearPld(
                                        &lp,
                                        local_topks,
                                        peer_slice,
                                        sampling.temperature,
                                        sampling.top_p,
                                        sampling.top_k,
                                        &rng,
                                    );
                                    const t_pl2 = nowNs();
                                    sp.stats.verify_ns += (t_pl2 -| t_pl1);

                                    if (vr.accepted >= 4 and vr.accepted + 1 >= B - 1) {
                                        pl_streak += 1;
                                    } else {
                                        pl_streak = 0;
                                    }

                                    if (vr.n_keep < B) {
                                        try self.setKvPos(pos_before + vr.n_keep);
                                    }
                                    try self.kv_token_history.appendSlice(self.allocator, lp.tokens[0..vr.n_keep]);
                                    try self.broadcastDraftIngestCtx(0, vr.n_keep, pos_before);
                                    self.draft_kv_synced_pos = pos_before + vr.n_keep;

                                    sp.stats.cycles += 1;
                                    sp.stats.proposed_tokens += (B - 1);
                                    sp.stats.accepted_tokens += vr.accepted;
                                    sp.stats.emitted_tokens += vr.n_keep;
                                    sp.stats.lookup_cycles += 1;
                                    sp.stats.lookup_accepted += vr.accepted;

                                    var stopped = false;
                                    for (1..vr.n_keep) |ki| {
                                        const atok = lp.tokens[ki];
                                        if (isStopToken(atok)) {
                                            finish_reason = .stop;
                                            stopped = true;
                                            break;
                                        }
                                        try out_tokens.append(allocator, atok);
                                        try history.append(allocator, atok);
                                        keep_going = if (on_token_cb) |cb| cb(on_token_ctx, atok) else true;
                                        if (!keep_going) {
                                            finish_reason = .aborted;
                                            stopped = true;
                                            break;
                                        }
                                        if (out_tokens.items.len >= eff_max_new) {
                                            stopped = true;
                                            break;
                                        }
                                    }
                                    if (stopped) break;

                                    if (isStopToken(vr.bonus_token)) {
                                        finish_reason = .stop;
                                        break;
                                    }
                                    try out_tokens.append(allocator, vr.bonus_token);
                                    try history.append(allocator, vr.bonus_token);
                                    keep_going = if (on_token_cb) |cb| cb(on_token_ctx, vr.bonus_token) else true;
                                    if (!keep_going) {
                                        finish_reason = .aborted;
                                        break;
                                    }
                                    tok = vr.bonus_token;
                                    continue;
                                } else {
                                    pl_streak = 0;
                                }
                            }

                            const max_depth = @min(sp.default_draft_k, @min(rem - 1, ctx_rem - 1));
                            const max_nodes_cap = @min(speculative.MAX_TREE_NODES, ctx_rem);
                            const t_d0 = nowNs();

                            var tree: speculative.DraftTree = undefined;
                            tree.count = 1;
                            tree.is_tree = false;
                            tree.is_prompt_lookup = false;
                            if (sp.spec_tree) {
                                try self.broadcastDraftProposeDFlash2TreeInto(tok, max_depth, max_nodes_cap, sampling.temperature, &rng, &tree);
                            } else {
                                const prop = try self.broadcastDraftProposeDFlash2(tok, max_depth, sampling.temperature, &rng);
                                tree = speculative.DraftTree.fromLinear(tok, &prop);
                            }
                            const t_d1 = nowNs();
                            sp.stats.draft_ns += (t_d1 - t_d0);

                            const B = tree.count;
                            if (B == 0 or B > speculative.MAX_TREE_NODES) {
                                std.debug.print("[FATAL-TREE] B={d} is_tree={} is_pl={} rem={d} ctx_rem={d} max_depth={d} max_nodes_cap={d} sp_rank={d} spec_tree={} pl={}\n", .{ B, tree.is_tree, tree.is_prompt_lookup, rem, ctx_rem, max_depth, max_nodes_cap, sp.rank, sp.spec_tree, sp.prompt_lookup });
                            }
                            for (0..B) |bi| save_items[bi] = .{ .chunk_row = @intCast(bi), .eval_slot = @intCast(bi) };

                            const pos_before = self.kv_pos;
                            if (tree.is_tree) {
                                try self.broadcastChunkTree(tree.tokens[0..B], save_items[0..B], tree.depths, tree.masks, true);
                            } else {
                                try self.broadcastChunkOptsEx(tree.tokens[0..B], save_items[0..B], true, true);
                            }
                            try self.broadcastEvalLmHead(B, false);

                            const local_topks = self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0..B];
                            const peer_slice: ?[]const kernels_mod.LocalTopKOutput = if (self.rdma) |*r| blk: {
                                try r.exchange(
                                    self.scratch.topk_local.asBytes().ptr,
                                    @ptrCast(peer_topks_buf.ptr),
                                    B * @sizeOf(kernels_mod.LocalTopKOutput),
                                );
                                break :blk peer_topks_buf[0..B];
                            } else null;
                            if (capture_tok1_exact) {
                                self.exact_cache_tok0 = tree.tokens[0];
                                self.exact_cache_local_topk1 = local_topks[0];
                                self.exact_cache_peer_topk1 = if (peer_slice) |ps| ps[0] else .{ .max_logit = -std.math.inf(f32), .sum_exp = 0, .count = 0, ._pad = 0, .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0xFFFF_FFFF }) };
                                self.exact_cache_has_tok1 = true;
                                capture_tok1_exact = false;
                            }

                            const vr = speculative.verifyTree(
                                &tree,
                                local_topks,
                                peer_slice,
                                sampling.temperature,
                                sampling.top_p,
                                sampling.top_k,
                                &rng,
                            );
                            const t_v1 = nowNs();
                            sp.stats.verify_ns += (t_v1 - t_d1);
                            if (sp.bayes_pruner and !tree.is_prompt_lookup) {
                                const draft_ms = @as(f64, @floatFromInt(t_d1 -| t_d0)) / 1e6;
                                const ver_ms = @as(f64, @floatFromInt(t_v1 -| t_d1)) / 1e6;
                                sp.bayes.observeTiming(B, ver_ms, draft_ms);
                            }

                            if (vr.used_side_branch) {
                                try self.broadcastCompactTreeKv(pos_before, vr.n_keep, vr.path);
                            }
                            if (vr.n_keep < B) {
                                try self.setKvPos(pos_before + vr.n_keep);
                            }
                            for (0..vr.n_keep) |ki| {
                                try self.kv_token_history.append(self.allocator, tree.tokens[vr.path[ki]]);
                            }
                            try self.broadcastDraftIngestCtx(0, vr.n_keep, pos_before);
                            self.draft_kv_synced_pos = pos_before + vr.n_keep;

                            sp.stats.cycles += 1;
                            sp.stats.proposed_tokens += (B - 1);
                            sp.stats.accepted_tokens += vr.accepted;
                            sp.stats.emitted_tokens += vr.n_keep;
                            if (tree.is_tree) {
                                sp.stats.tree_cycles += 1;
                                if (vr.used_side_branch) sp.stats.tree_side_accepts += 1;
                            }

                            var stopped = false;
                            for (1..vr.n_keep) |ki| {
                                const atok = tree.tokens[vr.path[ki]];
                                if (isStopToken(atok)) {
                                    finish_reason = .stop;
                                    stopped = true;
                                    break;
                                }
                                try out_tokens.append(allocator, atok);
                                try history.append(allocator, atok);
                                keep_going = if (on_token_cb) |cb| cb(on_token_ctx, atok) else true;
                                if (!keep_going) {
                                    finish_reason = .aborted;
                                    stopped = true;
                                    break;
                                }
                                if (out_tokens.items.len >= eff_max_new) {
                                    stopped = true;
                                    break;
                                }
                            }
                            if (stopped) break;

                            if (isStopToken(vr.bonus_token)) {
                                finish_reason = .stop;
                                break;
                            }
                            try out_tokens.append(allocator, vr.bonus_token);
                            try history.append(allocator, vr.bonus_token);
                            keep_going = if (on_token_cb) |cb| cb(on_token_ctx, vr.bonus_token) else true;
                            if (!keep_going) {
                                finish_reason = .aborted;
                                break;
                            }
                            tok = vr.bonus_token;
                            continue;
                        }

                        const max_k = @min(sp.default_draft_k, @min(rem - 1, ctx_rem - 1));
                        const t_d0 = nowNs();
                        const prop = try self.broadcastDraftProposeDFlash2(tok, max_k, sampling.temperature, &rng);
                        const t_d1 = nowNs();
                        sp.stats.draft_ns += (t_d1 - t_d0);

                        const K = prop.count;
                        const B = 1 + K;
                        verify_toks[0] = tok;
                        for (0..K) |ki| verify_toks[1 + ki] = prop.tokens[ki];
                        for (0..B) |bi| save_items[bi] = .{ .chunk_row = @intCast(bi), .eval_slot = @intCast(bi) };

                        const pos_before = self.kv_pos;
                        try self.broadcastChunkOpts(verify_toks[0..B], save_items[0..B], true);
                        try self.broadcastEvalLmHead(B, false);

                        const local_topks = self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0..B];
                        const peer_slice: ?[]const kernels_mod.LocalTopKOutput = if (self.rdma) |*r| blk: {
                            try r.exchange(
                                self.scratch.topk_local.asBytes().ptr,
                                @ptrCast(peer_topks_buf.ptr),
                                B * @sizeOf(kernels_mod.LocalTopKOutput),
                            );
                            break :blk peer_topks_buf[0..B];
                        } else null;
                        if (capture_tok1_exact) {
                            self.exact_cache_tok0 = verify_toks[0];
                            self.exact_cache_local_topk1 = local_topks[0];
                            self.exact_cache_peer_topk1 = if (peer_slice) |ps| ps[0] else .{ .max_logit = -std.math.inf(f32), .sum_exp = 0, .count = 0, ._pad = 0, .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0xFFFF_FFFF }) };
                            self.exact_cache_has_tok1 = true;
                            capture_tok1_exact = false;
                        }

                        const vr = speculative.verifyBlock(
                            &prop,
                            local_topks,
                            peer_slice,
                            sampling.temperature,
                            sampling.top_p,
                            sampling.top_k,
                            &rng,
                        );
                        const t_v1 = nowNs();
                        sp.stats.verify_ns += (t_v1 - t_d1);

                        if (sp.bayes_pruner) {
                            const draft_ms = @as(f64, @floatFromInt(t_d1 -| t_d0)) / 1e6;
                            const ver_ms = @as(f64, @floatFromInt(t_v1 -| t_d1)) / 1e6;
                            sp.bayes.observeTiming(B, ver_ms, draft_ms);
                            const n_obs = @min(K, vr.accepted + 1);
                            for (0..n_obs) |si| {
                                sp.bayes.observeSlot(prop.slot_confs[si], si < vr.accepted);
                            }
                        }

                        const n_keep = 1 + vr.accepted;
                        if (n_keep < B) {
                            try self.setKvPos(pos_before + n_keep);
                        }
                        try self.kv_token_history.appendSlice(self.allocator, verify_toks[0..n_keep]);
                        try self.broadcastDraftIngestCtx(0, n_keep, pos_before);
                        self.draft_kv_synced_pos = pos_before + n_keep;

                        sp.stats.cycles += 1;
                        sp.stats.proposed_tokens += K;
                        sp.stats.accepted_tokens += vr.accepted;
                        sp.stats.emitted_tokens += n_keep;

                        var stopped = false;
                        for (0..vr.accepted) |ai| {
                            const atok = prop.tokens[ai];
                            if (isStopToken(atok)) {
                                finish_reason = .stop;
                                stopped = true;
                                break;
                            }
                            try out_tokens.append(allocator, atok);
                            try history.append(allocator, atok);
                            keep_going = if (on_token_cb) |cb| cb(on_token_ctx, atok) else true;
                            if (!keep_going) {
                                finish_reason = .aborted;
                                stopped = true;
                                break;
                            }
                            if (out_tokens.items.len >= eff_max_new) {
                                stopped = true;
                                break;
                            }
                        }
                        if (stopped) break;

                        if (isStopToken(vr.bonus_token)) {
                            finish_reason = .stop;
                            break;
                        }
                        try out_tokens.append(allocator, vr.bonus_token);
                        try history.append(allocator, vr.bonus_token);
                        keep_going = if (on_token_cb) |cb| cb(on_token_ctx, vr.bonus_token) else true;
                        if (!keep_going) {
                            finish_reason = .aborted;
                            break;
                        }
                        tok = vr.bonus_token;
                    }
                } else {
                    while (out_tokens.items.len < eff_max_new) {
                        if (self.kv_pos >= self.cfg.max_ctx) {
                            finish_reason = .length;
                            break;
                        }
                        var one = [1]u32{tok};
                        var save_one = [1]EvalSaveItem{.{ .chunk_row = 0, .eval_slot = 0 }};
                        try self.broadcastChunk(&one, &save_one);
                        try self.kv_token_history.append(self.allocator, tok);
                        var cap1_r0: kernels_mod.LocalTopKOutput = undefined;
                        var cap1_r1: kernels_mod.LocalTopKOutput = undefined;
                        tok = try self.sampleStepRank0Capture(history.items, sampling, &rng, full_scratch, idx_scratch, &cap1_r0, &cap1_r1);
                        if (capture_tok1_exact) {
                            self.exact_cache_tok0 = one[0];
                            self.exact_cache_local_topk1 = cap1_r0;
                            self.exact_cache_peer_topk1 = cap1_r1;
                            self.exact_cache_has_tok1 = true;
                            capture_tok1_exact = false;
                        }
                        if (isStopToken(tok)) {
                            finish_reason = .stop;
                            break;
                        }
                        try out_tokens.append(allocator, tok);
                        try history.append(allocator, tok);
                        keep_going = if (on_token_cb) |cb| cb(on_token_ctx, tok) else true;
                        if (!keep_going) {
                            finish_reason = .aborted;
                            break;
                        }
                    }
                }
            }
        }

        if (!draft_ctx_ingested and use_spec) {
            try self.broadcastDraftIngestCtx(0, tap_n_pf, cached_prefix_len + tap_start_pf);
            self.draft_kv_synced_pos = self.kv_pos;
        }

        const t_end = nowNs();
        const ttft_ms = @as(f64, @floatFromInt(t_first_tok - t0)) / 1e6;
        const prefill_ms = @as(f64, @floatFromInt(t_prefill_done - t0)) / 1e6;
        const decode_ms = @as(f64, @floatFromInt(t_end - decode_start)) / 1e6;
        const wall_ms = @as(f64, @floatFromInt(t_end - t0)) / 1e6;
        const decode_cnt: u64 = if (out_tokens.items.len > 1) @intCast(out_tokens.items.len - 1) else 0;

        self.cum_prefill_tokens += @intCast(uncached_prompt.len);
        self.cum_prefill_ms += prefill_ms;
        self.cum_decode_tokens += decode_cnt;
        self.cum_decode_ms += decode_ms;
        self.last_ttft_ms = ttft_ms;
        self.last_wall_ms = wall_ms;

        const telemetry = try self.collectTelemetryReport(
            ttft_ms,
            @intCast(uncached_prompt.len),
            prefill_ms,
            decode_cnt,
            decode_ms,
            wall_ms,
        );

        const comp_cnt: u32 = @intCast(out_tokens.items.len);
        return .{
            .gen = .{
                .tokens = try out_tokens.toOwnedSlice(allocator),
                .ttft_ms = ttft_ms,
                .prefill_tokens = @intCast(uncached_prompt.len),
                .prefill_ms = prefill_ms,
                .decode_tokens = decode_cnt,
                .decode_ms = decode_ms,
                .wall_ms = wall_ms,
                .telemetry = telemetry,
            },
            .finish_reason = finish_reason,
            .prompt_tokens_count = @intCast(prompt_tokens.len),
            .completion_tokens_count = comp_cnt,
            .cached_tokens_count = @intCast(cached_prefix_len),
        };
    }

    fn expandPlaceholder(
        allocator: Allocator,
        text: []const u8,
        needle: []const u8,
        replacements: []const []const u8,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var pos: usize = 0;
        var rep_idx: usize = 0;
        while (pos < text.len) {
            const hit = std.mem.indexOf(u8, text[pos..], needle) orelse {
                try out.appendSlice(allocator, text[pos..]);
                break;
            };
            try out.appendSlice(allocator, text[pos .. pos + hit]);
            if (rep_idx >= replacements.len) return error.PlaceholderAttachmentMismatch;
            try out.appendSlice(allocator, replacements[rep_idx]);
            rep_idx += 1;
            pos += hit + needle.len;
        }
        if (rep_idx != replacements.len) return error.PlaceholderAttachmentMismatch;
        return out.toOwnedSlice(allocator);
    }

    pub const ServerRunResult = struct {
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32 = 0,
        finish_reason: AbortableFinishReason,
    };

    /// Move 37 R6-3: Elastic True Multi-Stream Continuous Batching (`c=2..8` lossless up to 16K ctx,
    /// `c=9..16` lossless up to 1088 ctx) with Batched Prefill + ONE-Pass Batched Multi-Slot DFlash2
    /// Drafting & Context Ingestion!
    fn runMultiStreamBatch(self: *Engine, initial_jobs: []?*BatchJob, use_c16_mode: bool) void {
        const SlotState = struct {
            active: bool = false,
            job: ?*BatchJob = null,
            pos: usize = 0,
            tok: u32 = 0,
            emitted: usize = 0,
            eff_max_new: usize = 0,
            rng: SplitMix64 = undefined,
            finish_reason: AbortableFinishReason = .length,
        };
        var slots: [MAX_BATCH_SLOTS]SlotState = @splat(.{});
        const max_slots: usize = if (use_c16_mode) 16 else 8;
        const ms_full_stride: u32 = if (use_c16_mode) MS_SLOT_FULL_C16 else MS_SLOT_MAX_CTX_C8;
        const ms_swa_stride: u32 = if (use_c16_mode) MS_SLOT_MAX_CTX_C16 else MS_SLOT_SWA_C8;
        const slot_max_ctx: usize = if (use_c16_mode) MS_SLOT_MAX_CTX_C16 else MS_SLOT_MAX_CTX_C8;

        // Clean single-slot KV state & configure elastic strides on Rank 0 + Rank 1
        const init_err: ?anyerror = blk: {
            const req_start_ns = nowNs();
            if (self.last_req_end_ns == 0 or (req_start_ns -| self.last_req_end_ns) > 1_500_000_000) {
                self.clusterWarmRank1Gpu(6) catch {};
            }
            self.resetKv() catch |e| break :blk e;
            self.broadcastSetMsStrides(ms_full_stride, ms_swa_stride) catch |e| break :blk e;
            break :blk null;
        };
        if (init_err) |e| {
            self.batch_mu.lock();
            for (initial_jobs) |jopt| {
                if (jopt) |j| {
                    j.err = e;
                    j.done = true;
                }
            }
            self.batch_cv.broadcast();
            self.batch_mu.unlock();
            return;
        }
        defer {
            self.resetKv() catch {};
            self.last_req_end_ns = nowNs();
        }

        const c4_k_override: usize = blk: {
            if (std.c.getenv("MUSE_C4_K")) |p| {
                if (std.fmt.parseInt(usize, std.mem.span(p), 10)) |v| {
                    break :blk @max(@as(usize, 0), @min(v, 3));
                } else |_| {}
            }
            break :blk 3;
        };
        const c8_k_override: usize = blk: {
            if (std.c.getenv("MUSE_C8_K")) |p| {
                if (std.fmt.parseInt(usize, std.mem.span(p), 10)) |v| {
                    break :blk @max(@as(usize, 0), @min(v, 3));
                } else |_| {}
            }
            break :blk 3;
        };
        const c16_k_override: usize = blk: {
            if (std.c.getenv("MUSE_C16_K")) |p| {
                if (std.fmt.parseInt(usize, std.mem.span(p), 10)) |v| {
                    break :blk @max(@as(usize, 0), @min(v, 3));
                } else |_| {}
            }
            break :blk 3;
        };

        const failAllActive = struct {
            fn f(eng: *Engine, sl: *[MAX_BATCH_SLOTS]SlotState, e: anyerror) void {
                eng.batch_mu.lock();
                for (sl) |*s| {
                    if (s.active) {
                        if (s.job) |j| {
                            j.err = e;
                            j.done = true;
                        }
                        s.active = false;
                        s.job = null;
                    }
                }
                eng.batch_cv.broadcast();
                eng.batch_mu.unlock();
            }
        }.f;

        const finishSlot = struct {
            fn f(eng: *Engine, s: *SlotState, reason: AbortableFinishReason) void {
                if (s.job) |j| {
                    j.result = .{
                        .prompt_tokens = @intCast(j.prompt_tokens.len),
                        .completion_tokens = @intCast(s.emitted),
                        .cached_tokens = 0,
                        .finish_reason = reason,
                    };
                    eng.batch_mu.lock();
                    j.done = true;
                    eng.batch_cv.broadcast();
                    eng.batch_mu.unlock();
                }
                s.active = false;
                s.job = null;
            }
        }.f;

        const prefillNewSlots = struct {
            fn f(eng: *Engine, sl: *[MAX_BATCH_SLOTS]SlotState, new_sids: []const usize, s_max_ctx: usize) !void {
                var pf_toks: [512]u32 = undefined;
                var pf_mpos: [512]u32 = undefined;
                var pf_ingest_meta: [512]u32 = undefined;
                var pf_saves: [MAX_BATCH_SLOTS]EvalSaveItem = undefined;
                var peer_topks: [MAX_BATCH_SLOTS]kernels_mod.LocalTopKOutput = undefined;

                var idx: usize = 0;
                while (idx < new_sids.len) {
                    var b_tot: usize = 0;
                    var n_pack: usize = 0;
                    var pack_sids: [MAX_BATCH_SLOTS]usize = undefined;
                    var pack_row_off: [MAX_BATCH_SLOTS]usize = undefined;

                    while (idx < new_sids.len and n_pack < MAX_BATCH_SLOTS) {
                        const sid = new_sids[idx];
                        const job = sl[sid].job.?;
                        const plen = job.prompt_tokens.len;
                        if (n_pack > 0 and b_tot + plen > eng.cfg.prefill_chunk) break;
                        constants.assertAlways(plen <= eng.cfg.prefill_chunk, "ms prefill prompt <= prefill_chunk");
                        pack_sids[n_pack] = sid;
                        pack_row_off[n_pack] = b_tot;
                        for (0..plen) |pi| {
                            pf_toks[b_tot + pi] = job.prompt_tokens[pi];
                            pf_mpos[b_tot + pi] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(pi));
                        }
                        pf_saves[n_pack] = .{
                            .chunk_row = @intCast(b_tot + plen - 1),
                            .eval_slot = @intCast(n_pack),
                        };
                        b_tot += plen;
                        n_pack += 1;
                        idx += 1;
                    }

                    const t_pf0 = nowNs();
                    try eng.broadcastChunkMultiSlot(pf_toks[0..b_tot], pf_mpos[0..b_tot], pf_saves[0..n_pack], true, false);
                    try eng.broadcastEvalLmHead(n_pack, false);
                    const local_topks = eng.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0..n_pack];
                    const has_peer = (eng.rdma != null);
                    if (eng.rdma) |*r| {
                        try r.exchange(
                            eng.scratch.topk_local.asBytes().ptr,
                            @ptrCast(&peer_topks),
                            n_pack * @sizeOf(kernels_mod.LocalTopKOutput),
                        );
                    }
                    const pf_ms = @as(f64, @floatFromInt(nowNs() -| t_pf0)) / 1e6;
                    eng.cum_prefill_tokens += @intCast(b_tot);
                    eng.cum_prefill_ms += pf_ms;

                    @memset(pf_ingest_meta[0..b_tot], 0xFFFF_FFFF);
                    var need_ingest = false;

                    for (0..n_pack) |pi| {
                        const sid = pack_sids[pi];
                        const s = &sl[sid];
                        const job = s.job.?;
                        s.pos = job.prompt_tokens.len;
                        s.emitted = 0;
                        s.eff_max_new = @min(job.max_new_tokens, s_max_ctx -| job.prompt_tokens.len);
                        s.rng = SplitMix64.init(job.sampling.seed);

                        if (s.eff_max_new == 0) {
                            finishSlot(eng, s, .length);
                            continue;
                        }
                        const empty_tk = kernels_mod.LocalTopKOutput{
                            .max_logit = -std.math.inf(f32),
                            .sum_exp = 0.0,
                            .count = 0,
                            ._pad = 0,
                            .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0 }),
                        };
                        const peer_ptr: *const kernels_mod.LocalTopKOutput = if (has_peer) &peer_topks[pi] else &empty_tk;
                        const tok0 = sampleFromLocalTopK(&local_topks[pi], peer_ptr, job.sampling, &s.rng);
                        if (isStopToken(tok0)) {
                            finishSlot(eng, s, .stop);
                            continue;
                        }
                        s.tok = tok0;
                        s.emitted = 1;
                        const keep = if (job.on_token_cb) |cb| cb(job.on_token_ctx, tok0) else true;
                        if (!keep) {
                            finishSlot(eng, s, .aborted);
                            continue;
                        }
                        if (s.emitted >= s.eff_max_new) {
                            finishSlot(eng, s, .length);
                            continue;
                        }
                        const plen = job.prompt_tokens.len;
                        const roff = pack_row_off[pi];
                        for (0..plen) |ti| {
                            pf_ingest_meta[roff + ti] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(ti));
                        }
                        need_ingest = true;
                    }
                    // Move 37 R6-3: ONE batched multi-slot DFlash2 context ingest across ALL packed slots!
                    if (need_ingest) {
                        try eng.broadcastDraftIngestCtxMs(0, pf_ingest_meta[0..b_tot]);
                    }
                }
            }
        }.f;

        // Admit initial batch
        var init_sids: [MAX_BATCH_SLOTS]usize = undefined;
        var n_init: usize = 0;
        for (initial_jobs) |jopt| {
            const j = jopt orelse continue;
            if (n_init >= max_slots) break;
            slots[n_init].active = true;
            slots[n_init].job = j;
            init_sids[n_init] = n_init;
            n_init += 1;
        }
        prefillNewSlots(self, &slots, init_sids[0..n_init], slot_max_ctx) catch |e| {
            failAllActive(self, &slots, e);
            return;
        };

        var batch_toks: [speculative.MAX_VERIFY_B]u32 = undefined;
        var batch_mpos: [speculative.MAX_VERIFY_B]u32 = undefined;
        var save_items: [speculative.MAX_VERIFY_B]EvalSaveItem = undefined;
        var ingest_meta: [speculative.MAX_VERIFY_B]u32 = undefined;
        const peer_topks = self.allocator.alloc(kernels_mod.LocalTopKOutput, speculative.MAX_VERIFY_B) catch |e| {
            failAllActive(self, &slots, e);
            return;
        };
        defer self.allocator.free(peer_topks);

        var slot_props: [MAX_BATCH_SLOTS]speculative.DraftProposal = undefined;
        var slot_row_off: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_row_cnt: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_pos_before: [MAX_BATCH_SLOTS]usize = @splat(0);

        while (true) {
            // 1. Continuous batching admission: pull newly arrived compatible pending jobs into free slots!
            var new_sids: [MAX_BATCH_SLOTS]usize = undefined;
            var n_new: usize = 0;
            self.batch_mu.lock();
            for (0..max_slots) |sid| {
                if (!slots[sid].active and self.pending_count > 0) {
                    const next_job = self.pending_jobs[0].?;
                    if (next_job.prompt_tokens.len + next_job.max_new_tokens > slot_max_ctx) break;
                    for (1..self.pending_count) |qi| {
                        self.pending_jobs[qi - 1] = self.pending_jobs[qi];
                    }
                    self.pending_count -= 1;
                    self.pending_jobs[self.pending_count] = null;
                    slots[sid].active = true;
                    slots[sid].job = next_job;
                    new_sids[n_new] = sid;
                    n_new += 1;
                }
            }
            self.batch_mu.unlock();

            if (n_new > 0) {
                prefillNewSlots(self, &slots, new_sids[0..n_new], slot_max_ctx) catch |e| {
                    failAllActive(self, &slots, e);
                    return;
                };
            }

            // 2. Count active slots
            var act_sids: [MAX_BATCH_SLOTS]usize = undefined;
            var n_act: usize = 0;
            for (0..max_slots) |sid| {
                if (slots[sid].active) {
                    act_sids[n_act] = sid;
                    n_act += 1;
                }
            }
            if (n_act == 0) break;

            // 3. Move 37 R6-3: ONE-Pass Batched Multi-Slot DFlash2 Drafting across ALL active streams!
            const sp = &(self.spec.?);
            const k_cap: usize = switch (n_act) {
                1 => 7,
                2 => 6,
                3 => 4,
                4 => c4_k_override,
                5...8 => c8_k_override,
                else => c16_k_override,
            };
            const t_step0 = nowNs();

            var draft_sids: [MAX_BATCH_SLOTS]usize = undefined;
            var draft_blk_meta: [MAX_BATCH_SLOTS]u32 = undefined;
            var draft_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
            var draft_want_ks: [MAX_BATCH_SLOTS]u32 = undefined;
            var draft_temps: [MAX_BATCH_SLOTS]f32 = undefined;
            var draft_rngs: [MAX_BATCH_SLOTS]*SplitMix64 = undefined;
            var draft_props: [MAX_BATCH_SLOTS]speculative.DraftProposal = undefined;
            var n_draft: usize = 0;
            var max_want_k: usize = 0;

            for (act_sids[0..n_act]) |sid| {
                const s = &slots[sid];
                const job = s.job.?;
                const rem = s.eff_max_new -| s.emitted;
                const ctx_rem = slot_max_ctx -| s.pos;
                slot_props[sid] = .{ .count = 0 };
                if (k_cap > 0 and rem > 1 and ctx_rem > 1) {
                    const want_k = @min(k_cap, @min(rem - 1, ctx_rem - 1));
                    draft_sids[n_draft] = sid;
                    draft_blk_meta[n_draft] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(s.pos));
                    draft_anchors[n_draft] = s.tok;
                    draft_want_ks[n_draft] = @intCast(want_k);
                    draft_temps[n_draft] = job.sampling.temperature;
                    draft_rngs[n_draft] = &s.rng;
                    if (want_k > max_want_k) max_want_k = want_k;
                    n_draft += 1;
                }
            }

            if (n_draft > 0 and max_want_k > 0) {
                self.broadcastDraftProposeDFlash2Ms(
                    draft_blk_meta[0..n_draft],
                    draft_anchors[0..n_draft],
                    draft_want_ks[0..n_draft],
                    max_want_k,
                    draft_temps[0..n_draft],
                    draft_rngs[0..n_draft],
                    draft_props[0..n_draft],
                ) catch |e| {
                    failAllActive(self, &slots, e);
                    return;
                };
                for (0..n_draft) |di| {
                    slot_props[draft_sids[di]] = draft_props[di];
                }
            }

            var b_tot: usize = 0;
            for (act_sids[0..n_act]) |sid| {
                const s = &slots[sid];
                const prop = &slot_props[sid];
                slot_row_off[sid] = b_tot;
                slot_pos_before[sid] = s.pos;
                const bs = 1 + prop.count;
                batch_toks[b_tot] = s.tok;
                batch_mpos[b_tot] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(s.pos));
                save_items[b_tot] = .{ .chunk_row = @intCast(b_tot), .eval_slot = @intCast(b_tot) };
                for (0..prop.count) |ki| {
                    batch_toks[b_tot + 1 + ki] = prop.tokens[ki];
                    batch_mpos[b_tot + 1 + ki] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(s.pos + 1 + ki));
                    save_items[b_tot + 1 + ki] = .{ .chunk_row = @intCast(b_tot + 1 + ki), .eval_slot = @intCast(b_tot + 1 + ki) };
                }
                slot_row_cnt[sid] = bs;
                b_tot += bs;
            }
            const t_d1 = nowNs();
            sp.stats.draft_ns += (t_d1 -| t_step0);

            // 4. ONE shared dual-Mac target forward pass across all active streams (`b_tot <= 64`)!
            self.broadcastChunkMultiSlot(batch_toks[0..b_tot], batch_mpos[0..b_tot], save_items[0..b_tot], true, b_tot <= 16) catch |e| {
                failAllActive(self, &slots, e);
                return;
            };
            self.broadcastEvalLmHead(b_tot, false) catch |e| {
                failAllActive(self, &slots, e);
                return;
            };
            const local_topks = self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0..b_tot];
            const has_peer = (self.rdma != null);
            if (self.rdma) |*r| {
                r.exchange(
                    self.scratch.topk_local.asBytes().ptr,
                    @ptrCast(peer_topks.ptr),
                    b_tot * @sizeOf(kernels_mod.LocalTopKOutput),
                ) catch |e| {
                    failAllActive(self, &slots, e);
                    return;
                };
            }
            const t_v1 = nowNs();
            sp.stats.verify_ns += (t_v1 -| t_d1);

            // 5. Verify, emit, and collect accepted rows for ONE batched DFlash2 context ingest!
            @memset(ingest_meta[0..b_tot], 0xFFFF_FFFF);
            var need_ingest = false;
            var step_emitted_total: u64 = 0;

            for (act_sids[0..n_act]) |sid| {
                const s = &slots[sid];
                const job = s.job.?;
                const off = slot_row_off[sid];
                const bs = slot_row_cnt[sid];
                const pos_b = slot_pos_before[sid];
                const k_s = slot_props[sid].count;

                if (k_s == 0) {
                    const empty_tk = kernels_mod.LocalTopKOutput{
                        .max_logit = -std.math.inf(f32),
                        .sum_exp = 0.0,
                        .count = 0,
                        ._pad = 0,
                        .entries = @splat(.{ .logit = -std.math.inf(f32), .token_id = 0 }),
                    };
                    const peer_ptr: *const kernels_mod.LocalTopKOutput = if (has_peer) &peer_topks[off] else &empty_tk;
                    const next_tok = sampleFromLocalTopK(&local_topks[off], peer_ptr, job.sampling, &s.rng);
                    s.pos = pos_b + 1;
                    if (isStopToken(next_tok)) {
                        finishSlot(self, s, .stop);
                        continue;
                    }
                    s.emitted += 1;
                    step_emitted_total += 1;
                    const keep = if (job.on_token_cb) |cb| cb(job.on_token_ctx, next_tok) else true;
                    if (!keep) {
                        finishSlot(self, s, .aborted);
                        continue;
                    }
                    if (s.emitted >= s.eff_max_new or s.pos >= slot_max_ctx) {
                        finishSlot(self, s, .length);
                        continue;
                    }
                    s.tok = next_tok;
                    ingest_meta[off] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(pos_b));
                    need_ingest = true;
                } else {
                    const peer_sl: ?[]const kernels_mod.LocalTopKOutput = if (has_peer) peer_topks[off .. off + bs] else null;
                    const vr = speculative.verifyBlock(
                        &slot_props[sid],
                        local_topks[off .. off + bs],
                        peer_sl,
                        job.sampling.temperature,
                        job.sampling.top_p,
                        job.sampling.top_k,
                        &s.rng,
                    );
                    const n_keep = 1 + vr.accepted;
                    s.pos = pos_b + n_keep;
                    sp.stats.cycles += 1;
                    sp.stats.proposed_tokens += k_s;
                    sp.stats.accepted_tokens += vr.accepted;
                    sp.stats.emitted_tokens += n_keep;

                    var done_s = false;
                    var reason: AbortableFinishReason = .length;
                    for (0..vr.accepted) |ai| {
                        const atok = slot_props[sid].tokens[ai];
                        if (isStopToken(atok)) {
                            reason = .stop;
                            done_s = true;
                            break;
                        }
                        s.emitted += 1;
                        step_emitted_total += 1;
                        const keep = if (job.on_token_cb) |cb| cb(job.on_token_ctx, atok) else true;
                        if (!keep) {
                            reason = .aborted;
                            done_s = true;
                            break;
                        }
                        if (s.emitted >= s.eff_max_new) {
                            reason = .length;
                            done_s = true;
                            break;
                        }
                    }
                    if (!done_s) {
                        if (isStopToken(vr.bonus_token)) {
                            reason = .stop;
                            done_s = true;
                        } else {
                            s.emitted += 1;
                            step_emitted_total += 1;
                            const keep = if (job.on_token_cb) |cb| cb(job.on_token_ctx, vr.bonus_token) else true;
                            if (!keep) {
                                reason = .aborted;
                                done_s = true;
                            } else if (s.emitted >= s.eff_max_new or s.pos >= slot_max_ctx) {
                                reason = .length;
                                done_s = true;
                            } else {
                                s.tok = vr.bonus_token;
                            }
                        }
                    }
                    if (done_s) {
                        finishSlot(self, s, reason);
                    } else {
                        for (0..n_keep) |ki| {
                            ingest_meta[off + ki] = (@as(u32, @intCast(sid)) << 24) | @as(u32, @intCast(pos_b + ki));
                        }
                        need_ingest = true;
                    }
                }
            }

            if (need_ingest) {
                self.broadcastDraftIngestCtxMs(0, ingest_meta[0..b_tot]) catch |e| {
                    failAllActive(self, &slots, e);
                    return;
                };
            }

            const step_ms = @as(f64, @floatFromInt(nowNs() -| t_step0)) / 1e6;
            self.cum_decode_tokens += step_emitted_total;
            self.cum_decode_ms += step_ms;
        }
    }

    /// Thread-safe server entrypoint: supports Move 37 R6-3 Elastic Continuous Batching (`c=2..16`)
    /// with zero-overhead `c=1` fast-path (0.000 ms sleep when `inflight_http_accepts <= 1`!).
    pub fn runServerGeneration(
        self: *Engine,
        allocator: Allocator,
        tok: *const tokenizer_mod.Tokenizer,
        rendered_prompt: []const u8,
        attachments: []const chat_template.MediaAttachment,
        max_tokens: usize,
        sampling: SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool,
    ) !ServerRunResult {
        // Fast path: tokenize text-only requests BEFORE taking any lock (parallel CPU tokenization!)
        const batch_enabled = blk: {
            if (std.c.getenv("MUSE_C4_BATCH")) |p| {
                if (std.mem.eql(u8, std.mem.span(p), "0")) break :blk false;
            }
            break :blk (self.spec != null and self.cfg.swa_capacity >= 8 * MS_SLOT_SWA_C8 and self.cfg.max_ctx >= 8 * MS_SLOT_MAX_CTX_C8);
        };
        if (attachments.len == 0) {
            const prompt_tokens = try tok.encode(allocator, rendered_prompt, false);
            defer allocator.free(prompt_tokens);

            const eligible_ms = batch_enabled and
                prompt_tokens.len > 0 and
                prompt_tokens.len <= self.cfg.prefill_chunk and
                prompt_tokens.len + max_tokens <= MS_SLOT_MAX_CTX_C8 and
                sampling.repetition_penalty == 1.0 and
                (sampling.temperature <= 0.0 or (sampling.top_k > 0 and sampling.top_k <= 64));

            if (eligible_ms) {
                var job = BatchJob{
                    .prompt_tokens = prompt_tokens,
                    .max_new_tokens = max_tokens,
                    .sampling = sampling,
                    .on_token_ctx = on_token_ctx,
                    .on_token_cb = on_token_cb,
                };

                self.batch_mu.lock();
                if (self.batch_leader_active and self.pending_count < self.pending_jobs.len) {
                    // Join active leader's continuous batch!
                    self.pending_jobs[self.pending_count] = &job;
                    self.pending_count += 1;
                    self.batch_cv.broadcast();
                    while (!job.done) {
                        self.batch_cv.wait(&self.batch_mu);
                    }
                    self.batch_mu.unlock();
                    if (job.err) |e| return e;
                    return job.result;
                }
                if (!self.batch_leader_active) {
                    self.batch_leader_active = true;
                    self.batch_mu.unlock();

                    self.serve_mu.lock();
                    defer self.serve_mu.unlock();

                    // Move 37 R6-3: Atomic accept() -> TokGuard Burst Coalescing!
                    // If solo c=1 (inflight <= 1), skip sleep completely (0.000 ms c1 penalty!).
                    // If burst (inflight > 1), coalesce up to 25 ms while siblings finish HTTP parse + BPE.
                    if (self.inflight_http_accepts.load(.acquire) > 1) {
                        const deadline_ns = nowNs() + 25_000_000;
                        while (nowNs() < deadline_ns) {
                            const cur_inf = self.inflight_http_accepts.load(.acquire);
                            self.batch_mu.lock();
                            const cur_ready = self.pending_count + 1;
                            self.batch_mu.unlock();
                            const target = @min(cur_inf, MAX_BATCH_SLOTS);
                            if (cur_ready >= target) break;
                            _ = usleep(500);
                        }
                    }

                    self.batch_mu.lock();
                    if (self.pending_count > 0) {
                        // Decide elastic c8 (16K ctx) vs c16 (1088 ctx) based on burst size & job lengths!
                        const total_avail = self.pending_count + 1;
                        var use_c16 = (total_avail > 8) and (job.prompt_tokens.len + job.max_new_tokens <= MS_SLOT_MAX_CTX_C16);
                        if (use_c16) {
                            const check_n = @min(self.pending_count, 15);
                            for (0..check_n) |qi| {
                                const pj = self.pending_jobs[qi].?;
                                if (pj.prompt_tokens.len + pj.max_new_tokens > MS_SLOT_MAX_CTX_C16) {
                                    use_c16 = false;
                                    break;
                                }
                            }
                        }
                        const batch_cap: usize = if (use_c16) 16 else 8;
                        var init_jobs: [MAX_BATCH_SLOTS]?*BatchJob = @splat(null);
                        init_jobs[0] = &job;
                        var n_init: usize = 1;
                        while (n_init < batch_cap and self.pending_count > 0) {
                            init_jobs[n_init] = self.pending_jobs[0];
                            for (1..self.pending_count) |qi| {
                                self.pending_jobs[qi - 1] = self.pending_jobs[qi];
                            }
                            self.pending_count -= 1;
                            self.pending_jobs[self.pending_count] = null;
                            n_init += 1;
                        }
                        self.batch_mu.unlock();

                        self.runMultiStreamBatch(init_jobs[0..n_init], use_c16);

                        self.batch_mu.lock();
                        while (self.pending_count > 0) {
                            var ex_c16 = (self.pending_count > 8);
                            if (ex_c16) {
                                const cn = @min(self.pending_count, 16);
                                for (0..cn) |qi| {
                                    const pj = self.pending_jobs[qi].?;
                                    if (pj.prompt_tokens.len + pj.max_new_tokens > MS_SLOT_MAX_CTX_C16) {
                                        ex_c16 = false;
                                        break;
                                    }
                                }
                            }
                            const ex_cap: usize = if (ex_c16) 16 else 8;
                            var extra_jobs: [MAX_BATCH_SLOTS]?*BatchJob = @splat(null);
                            var n_ex: usize = 0;
                            while (n_ex < ex_cap and self.pending_count > 0) {
                                extra_jobs[n_ex] = self.pending_jobs[0];
                                for (1..self.pending_count) |qi| {
                                    self.pending_jobs[qi - 1] = self.pending_jobs[qi];
                                }
                                self.pending_count -= 1;
                                self.pending_jobs[self.pending_count] = null;
                                n_ex += 1;
                            }
                            self.batch_mu.unlock();
                            self.runMultiStreamBatch(extra_jobs[0..n_ex], ex_c16);
                            self.batch_mu.lock();
                        }
                        self.batch_leader_active = false;
                        self.batch_cv.broadcast();
                        self.batch_mu.unlock();

                        if (job.err) |e| return e;
                        return job.result;
                    }
                    // Solo c1 request: release leader flag and run untouched single-stream fast path!
                    self.batch_leader_active = false;
                    self.batch_cv.broadcast();
                    self.batch_mu.unlock();

                    var ab_res = try self.generateWithMediaAbortable(
                        allocator,
                        prompt_tokens,
                        null,
                        max_tokens,
                        sampling,
                        on_token_ctx,
                        on_token_cb,
                    );
                    defer ab_res.gen.deinit(allocator);
                    return .{
                        .prompt_tokens = ab_res.prompt_tokens_count,
                        .completion_tokens = ab_res.completion_tokens_count,
                        .cached_tokens = ab_res.cached_tokens_count,
                        .finish_reason = ab_res.finish_reason,
                    };
                }
                self.batch_mu.unlock();
            }

            // Standard serialized text path (long context > 8K, full vocab sampling, or queue full)
            self.serve_mu.lock();
            defer self.serve_mu.unlock();
            var ab_res = try self.generateWithMediaAbortable(
                allocator,
                prompt_tokens,
                null,
                max_tokens,
                sampling,
                on_token_ctx,
                on_token_cb,
            );
            defer ab_res.gen.deinit(allocator);
            return .{
                .prompt_tokens = ab_res.prompt_tokens_count,
                .completion_tokens = ab_res.completion_tokens_count,
                .cached_tokens = ab_res.cached_tokens_count,
                .finish_reason = ab_res.finish_reason,
            };
        }

        self.serve_mu.lock();
        defer self.serve_mu.unlock();

        var prompt_tokens: []u32 = undefined;
        var media_embeds: ?[]u16 = null;
        defer if (media_embeds) |me| allocator.free(me);

        {
            const enc = &(self.mm_encoder orelse return error.MultimodalNotLoaded);
            const H = constants.HIDDEN_SIZE;

            var embeds: std.ArrayList(u16) = .empty;
            errdefer embeds.deinit(allocator);

            var img_reps: std.ArrayList([]u8) = .empty;
            defer {
                for (img_reps.items) |s| allocator.free(s);
                img_reps.deinit(allocator);
            }
            var vid_reps: std.ArrayList([]u8) = .empty;
            defer {
                for (vid_reps.items) |s| allocator.free(s);
                vid_reps.deinit(allocator);
            }
            var aud_reps: std.ArrayList([]u8) = .empty;
            defer {
                for (aud_reps.items) |s| allocator.free(s);
                aud_reps.deinit(allocator);
            }

            for (attachments) |att| {
                const url_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{att.url}, 0);
                defer allocator.free(url_z);

                switch (att.kind) {
                    .image => {
                        const em = try enc.encodeImage(allocator, url_z);
                        defer em.deinit(enc.ctx);
                        try embeds.appendSlice(allocator, em.gpu_buf.slice(u16)[0 .. em.num_tokens * H]);

                        var rep: std.ArrayList(u8) = .empty;
                        errdefer rep.deinit(allocator);
                        try rep.appendSlice(allocator, "<|image_start|>");
                        for (0..em.num_tokens) |_| {
                            try rep.appendSlice(allocator, "<|patch|>");
                        }
                        try rep.appendSlice(allocator, "<|image_end|>");
                        try img_reps.append(allocator, try rep.toOwnedSlice(allocator));
                    },
                    .video => {
                        const ev = try enc.encodeVideo(allocator, url_z, constants.VIDEO_TARGET_FPS);
                        defer ev.deinit(enc.ctx, allocator);
                        try embeds.appendSlice(allocator, ev.gpu_buf.slice(u16)[0 .. ev.num_tokens * H]);

                        var rep: std.ArrayList(u8) = .empty;
                        errdefer rep.deinit(allocator);
                        try rep.appendSlice(allocator, "<|vid_start|>");
                        for (ev.timestamps, 0..) |ts, g| {
                            if (g > 0) try rep.appendSlice(allocator, "<|vid_frame_separator|>");
                            var ts_buf: [64]u8 = undefined;
                            const ts_str = std.fmt.bufPrint(&ts_buf, "Time: {d:.2}s", .{ts}) catch "Time: 0.00s";
                            try rep.appendSlice(allocator, ts_str);
                            for (0..ev.tokens_per_group) |_| {
                                try rep.appendSlice(allocator, "<|video|>");
                            }
                        }
                        try rep.appendSlice(allocator, "<|vid_end|>");
                        try vid_reps.append(allocator, try rep.toOwnedSlice(allocator));
                    },
                    .audio => {
                        const ea = try enc.encodeAudio(url_z);
                        defer ea.deinit(enc.ctx);
                        try embeds.appendSlice(allocator, ea.gpu_buf.slice(u16)[0 .. ea.num_tokens * H]);

                        var rep: std.ArrayList(u8) = .empty;
                        errdefer rep.deinit(allocator);
                        try rep.appendSlice(allocator, "<|soft_audio_start|>");
                        for (0..ea.num_tokens) |_| {
                            try rep.appendSlice(allocator, "<|audio|>");
                        }
                        try rep.appendSlice(allocator, "<|soft_audio_end|>");
                        try aud_reps.append(allocator, try rep.toOwnedSlice(allocator));
                    },
                    .text => {},
                }
            }

            var cur_prompt = try allocator.dupe(u8, rendered_prompt);
            errdefer allocator.free(cur_prompt);
            if (img_reps.items.len > 0) {
                const next = try expandPlaceholder(allocator, cur_prompt, "<|patch|>", img_reps.items);
                allocator.free(cur_prompt);
                cur_prompt = next;
            }
            if (vid_reps.items.len > 0) {
                const next = try expandPlaceholder(allocator, cur_prompt, "<|video|>", vid_reps.items);
                allocator.free(cur_prompt);
                cur_prompt = next;
            }
            if (aud_reps.items.len > 0) {
                const next = try expandPlaceholder(allocator, cur_prompt, "<|audio|>", aud_reps.items);
                allocator.free(cur_prompt);
                cur_prompt = next;
            }

            prompt_tokens = try tok.encode(allocator, cur_prompt, false);
            allocator.free(cur_prompt);
            media_embeds = try embeds.toOwnedSlice(allocator);
        }
        defer allocator.free(prompt_tokens);

        var ab_res = try self.generateWithMediaAbortable(
            allocator,
            prompt_tokens,
            media_embeds,
            max_tokens,
            sampling,
            on_token_ctx,
            on_token_cb,
        );
        defer ab_res.gen.deinit(allocator);

        return .{
            .prompt_tokens = ab_res.prompt_tokens_count,
            .completion_tokens = ab_res.completion_tokens_count,
            .cached_tokens = ab_res.cached_tokens_count,
            .finish_reason = ab_res.finish_reason,
        };
    }

    /// Thread-safe live cluster telemetry JSON for `GET /v1/cluster/telemetry`.
    /// Uses `tryLock` on `serve_mu` so HTTP telemetry polling never stalls behind an active generation.
    pub fn serverTelemetryJson(self: *Engine, allocator: Allocator) ![]u8 {
        if (pthread_mutex_trylock(&self.serve_mu.raw) == 0) {
            defer self.serve_mu.unlock();
            const rep = try self.collectTelemetryReport(
                self.last_ttft_ms,
                self.cum_prefill_tokens,
                self.cum_prefill_ms,
                self.cum_decode_tokens,
                self.cum_decode_ms,
                self.last_wall_ms,
            );
            var json_buf: std.ArrayList(u8) = .empty;
            errdefer json_buf.deinit(allocator);
            try json_buf.appendSlice(allocator, "{\n");
            try rep.appendJsonFields(allocator, &json_buf);
            try json_buf.appendSlice(allocator, "\n}\n");
            const out = try json_buf.toOwnedSlice(allocator);

            // Refresh non-blocking cache under telemetry_cache_mu
            if (self.allocator.dupe(u8, out)) |dup_cache| {
                self.telemetry_cache_mu.lock();
                if (self.cached_telemetry_json) |old| self.allocator.free(old);
                self.cached_telemetry_json = dup_cache;
                self.telemetry_cache_mu.unlock();
            } else |_| {}

            return out;
        }

        // Generation in progress: return latest cached telemetry snapshot immediately
        self.telemetry_cache_mu.lock();
        defer self.telemetry_cache_mu.unlock();
        if (self.cached_telemetry_json) |cached| {
            return allocator.dupe(u8, cached);
        }
        return error.TelemetryBusy;
    }

    /// Evaluates full `[eval_positions.len, VOCAB_SIZE]` FP32 logits (Rank 0 only)
    /// matching `bf16_stream_ref.zig` `MSLG` v1 format.
    pub fn evalLogits(
        self: *Engine,
        allocator: Allocator,
        tokens: []const u32,
        eval_positions: []const usize,
    ) ![]f32 {
        constants.assertAlways(self.cfg.rank == 0, "evalLogits must be called on Rank 0");
        constants.assertAlways(eval_positions.len > 0 and eval_positions.len <= MAX_EVAL_BATCH, "eval_positions <= 128");
        try self.resetKv();

        if (tokens.len > self.cfg.prefill_chunk) {
            const pos_u32 = try allocator.alloc(u32, eval_positions.len);
            defer allocator.free(pos_u32);
            for (eval_positions, 0..) |ep, idx| pos_u32[idx] = @intCast(ep);
            try self.broadcastPrefillLayerWise(tokens, pos_u32, false);
        } else {
            var save_buf: [MAX_EVAL_BATCH]EvalSaveItem = undefined;
            for (eval_positions, 0..) |ep, slot| {
                save_buf[slot] = .{
                    .chunk_row = @intCast(ep),
                    .eval_slot = @intCast(slot),
                };
            }
            try self.broadcastChunk(tokens, save_buf[0..eval_positions.len]);
        }

        const n_eval = eval_positions.len;
        try self.broadcastEvalLmHead(n_eval, self.rdma != null);

        const out_logits = try allocator.alloc(f32, n_eval * constants.VOCAB_SIZE);
        errdefer allocator.free(out_logits);

        if (self.rdma) |*r| {
            const gathered = try allocator.alloc(f32, 2 * n_eval * self.v_local);
            defer allocator.free(gathered);
            try r.allGather(
                self.scratch.lm_logits_local.asBytes().ptr,
                gathered.ptr,
                n_eval * self.v_local * @sizeOf(f32),
            );
            const rank0_part = gathered[0 .. n_eval * self.v_local];
            const rank1_part = gathered[n_eval * self.v_local .. 2 * n_eval * self.v_local];
            for (0..n_eval) |m| {
                const dst_row = out_logits[m * constants.VOCAB_SIZE .. (m + 1) * constants.VOCAB_SIZE];
                @memcpy(dst_row[0..self.v_local], rank0_part[m * self.v_local .. (m + 1) * self.v_local]);
                @memcpy(dst_row[self.v_local .. 2 * self.v_local], rank1_part[m * self.v_local .. (m + 1) * self.v_local]);
            }
        } else {
            @memcpy(out_logits, self.scratch.lm_logits_local.asConstSlice(f32)[0 .. n_eval * constants.VOCAB_SIZE]);
        }
        return out_logits;
    }

    /// Rank-0 multimodal generation helper: encodes image/video/audio inputs, formats chat prompt,
    /// broadcasts `[N_media, 8192]` BF16 embeddings to Rank 1 over RDMA, and generates.
    pub fn generateMultimodal(
        self: *Engine,
        allocator: Allocator,
        tok: *const @import("tokenizer.zig").Tokenizer,
        prompt_text: []const u8,
        system_prompt: ?[]const u8,
        reasoning_effort: @import("chat_template.zig").ReasoningEffort,
        media_spec: mm_mod.MediaInputSpec,
        max_new_tokens: usize,
        sampling: SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
    ) !struct { gen: GenerateResult, prepared: mm_mod.PreparedMediaPrompt } {
        constants.assertAlways(self.cfg.rank == 0, "generateMultimodal must be called on Rank 0");
        const enc = &(self.mm_encoder orelse return error.MultimodalNotLoaded);
        var prep = try mm_mod.prepareMediaPrompt(
            allocator,
            enc,
            tok,
            prompt_text,
            system_prompt,
            reasoning_effort,
            media_spec,
            nowNs,
        );
        errdefer prep.deinit(allocator);

        const res = try self.generateWithMedia(
            allocator,
            prep.prompt_tokens,
            prep.media_embeds_bf16,
            max_new_tokens,
            sampling,
            on_token_ctx,
            on_token_cb,
        );
        return .{ .gen = res, .prepared = prep };
    }
};

// ============================================================================
// Pure-Zig Unit Tests
// ============================================================================

test "normGainBf16 and residualGateCoefficients math invariants" {
    // 0.0 in BF16 -> 1.0 in BF16 (0x3F80)
    try std.testing.expectEqual(@as(u16, 0x3F80), normGainBf16(0x0000));
    // -1.0 in BF16 (0xBF80) -> 0.0 in BF16
    try std.testing.expectEqual(@as(u16, 0x0000), normGainBf16(0xBF80));

    // Gate = 0.0 -> w = 0 -> beta = 0.5, alpha = sqrt(0.5 * 1.5) = sqrt(0.75)
    const c = residualGateCoefficients(0x0000);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), c.beta, 1e-6);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 0.75)), c.alpha, 1e-6);
}

test "interleaveRopeRows splits half into neighbor pairs" {
    // 1 head of dim=4, 1 col of u16 (row_bytes=2)
    var src = [_]u16{ 10, 20, 30, 40 };
    var dst = [_]u16{ 0, 0, 0, 0 };
    interleaveRopeRows(std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst), 4, 2, 4);
    try std.testing.expectEqualSlices(u16, &[_]u16{ 10, 30, 20, 40 }, &dst);
}

test "greedyArgmaxFromLocalTopK deterministic tie-break" {
    var r0 = kernels_mod.LocalTopKOutput{
        .max_logit = 5.0,
        .sum_exp = 1.0,
        .count = 1,
        ._pad = 0,
        .entries = @splat(.{ .logit = -100.0, .token_id = 0xFFFF_FFFF }),
    };
    var r1 = r0;
    r0.entries[0] = .{ .logit = 5.0, .token_id = 42 };
    r1.entries[0] = .{ .logit = 5.0, .token_id = 101042 };
    try std.testing.expectEqual(@as(u32, 42), greedyArgmaxFromLocalTopK(&r0, &r1));

    r1.entries[0] = .{ .logit = 5.5, .token_id = 101042 };
    try std.testing.expectEqual(@as(u32, 101042), greedyArgmaxFromLocalTopK(&r0, &r1));
}

test "computeSafePrefixReuse enforces >=16 token threshold, leaves >=1 uncached token, and guards SWA wrap" {
    var prev: [64]u32 = undefined;
    for (&prev, 0..) |*v, idx| v.* = @intCast(100 + idx);

    // 1. Short (<16) unique-nonce prefix -> 0 (never invalidates cold prefill benchmarks)
    var nonce_p: [64]u32 = prev;
    nonce_p[4] = 999999;
    try std.testing.expectEqual(@as(usize, 0), Engine.computeSafePrefixReuse(&prev, 64, false, &nonce_p, false, 2560));

    // 2. Identical 64-token prompt -> reuses 63 tokens (leaves 1 token to compute final hidden state)
    try std.testing.expectEqual(@as(usize, 63), Engine.computeSafePrefixReuse(&prev, 64, false, &prev, false, 2560));

    // 3. Multi-turn extension (40 shared prefix + 24 new turn tokens) -> reuses exact 40 tokens
    var turn2: [64]u32 = prev;
    turn2[40] = 777777;
    try std.testing.expectEqual(@as(usize, 40), Engine.computeSafePrefixReuse(&prev, 64, false, &turn2, false, 2560));

    // 4. SWA ring-buffer wrap violation -> safely falls back to 0
    try std.testing.expectEqual(@as(usize, 0), Engine.computeSafePrefixReuse(&prev, 3000, false, &turn2, false, 2560));

    // 5. Media turns bypass text-only KV prefix reuse -> 0
    try std.testing.expectEqual(@as(usize, 0), Engine.computeSafePrefixReuse(&prev, 64, true, &turn2, false, 2560));
}
