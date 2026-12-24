// Exact architectural, cluster, and byte-reconciliation constants for
// Muse-Spark-Open-816B-A42B (native BF16, dual M5 Ultra Mac Studios over TB5 RDMA).

const std = @import("std");

pub const MODEL_NAME = "Muse-Spark-Open-816B-A42B";
pub const DEFAULT_MODEL_DIR = "models/Muse-Spark-Open-816B-A42B";
pub const SHARED_MODEL_DIR = "/opt/models/Muse-Spark-Open-816B-A42B";
pub const TOPS_MODEL_DIR = "./models/Muse-Spark-Open-816B-A42B";
pub const CLUSTER_CONFIG_TOML = "cluster.toml";

// Default port allocation
pub const DEFAULT_HTTP_PORT: u16 = 8196;
pub const DEFAULT_RDMA_PORT: u16 = 52670;

// Cluster & Memory Ledger Caps
pub const NODE_PHYSICAL_RAM_BYTES: u64 = 512 * 1024 * 1024 * 1024; // 512 GiB
pub const POOLED_RAM_BYTES: u64 = 1024 * 1024 * 1024 * 1024; // 1,024 GiB (1 TiB)
pub const NODE_RAM_BUDGET_BYTES: usize = 440 * 1024 * 1024 * 1024; // <= 440 GiB/node
pub const METAL_SLAB_LIMIT_BYTES: usize = 360 * 1024 * 1024 * 1024; // <= 360 GiB Metal limit
pub const SLAB_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB storageModeShared slabs
pub const PAGE_SIZE_BYTES: usize = 16 * 1024; // Apple Silicon 16 KiB page

// Tiered Expert Bank & Conveyor geometry (BF16)
pub const EXPERT_GATE_UP_BYTES: usize = 8192 * 4096 * 2; // 64 MiB (67,108,864 B)
pub const EXPERT_DOWN_BYTES: usize = 4096 * 4096 * 2; // 32 MiB (33,554,432 B)
pub const EXPERT_TOTAL_BYTES: usize = EXPERT_GATE_UP_BYTES + EXPERT_DOWN_BYTES; // 96 MiB (100,663,296 B)
pub const DEFAULT_CONVEYOR_SLOTS: usize = 32; // 32 x 96 MiB = 3.0 GiB/node
pub const DEFAULT_SAFETY_MARGIN_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB inside 440 GiB cap

// Exact Safetensors Byte Reconciliation (SPEC §3.1)
pub const EXPECTED_MODEL_TENSOR_BYTES: u64 = 1_644_333_137_920;
pub const EXPECTED_MODEL_DISK_BYTES: u64 = 1_644_333_393_864;
pub const EXPECTED_NUM_SHARDS: usize = 65;
pub const EXPECTED_NUM_TENSORS: usize = 2000;
pub const EXPECTED_NON_EXPERT_BYTES: u64 = 46_605_303_808;
pub const EXPECTED_RANK0_EXPERT_BYTES: u64 = 798_863_917_056;
pub const EXPECTED_RANK1_EXPERT_BYTES: u64 = 798_863_917_056;

// Language backbone (text_config)
pub const HIDDEN_SIZE: usize = 8192;
pub const NUM_LAYERS: usize = 62;
pub const VOCAB_SIZE: usize = 202048;
pub const NUM_Q_HEADS: usize = 128;
pub const NUM_KV_HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const Q_DIM: usize = NUM_Q_HEADS * HEAD_DIM; // 8192
pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 1024
pub const QKVG_DIM: usize = 2 * Q_DIM + 2 * KV_DIM; // 18432
pub const SLIDING_WINDOW: usize = 2048;
pub const MAX_POSITION_EMBEDDINGS: usize = 1_048_576;

pub const ROPE_THETA: f32 = 500_000.0;
pub const QK_SCALE_FACTOR: f32 = 5.4730064863875;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
pub const RESIDUAL_GATE_TEMP: f32 = 0.3;
pub const RESIDUAL_GATE_EPS: f32 = 1e-3;
pub const OUTPUT_MULTIPLIER: f32 = 0.17677669529663687;
pub const FINAL_LOGIT_SOFTCAP: f32 = 20.0;
pub const ROUTER_SCORE_EPS: f32 = 1e-15;
pub const ROUTED_SCALING_FACTOR: f32 = 1.0;

// MoE geometry (EP=2: Rank 0 owns 0..127, Rank 1 owns 128..255)
pub const MOE_HIDDEN_SIZE: usize = 4096;
pub const MOE_INTERMEDIATE_SIZE: usize = 4096;
pub const NUM_EXPERTS: usize = 256;
pub const EXPERTS_PER_RANK: usize = 128;
pub const TOP_K: usize = 8;

// Special token IDs
pub const BOS_TOKEN_ID: u32 = 200000;
pub const EOS_TOKEN_ID_0: u32 = 200001; // <|end_of_text|>
pub const EOM_TOKEN_ID: u32 = 200007; // <|eom|> (does NOT stop generation)
pub const EOS_TOKEN_ID_1: u32 = 200008; // <|eot|>
pub const PAD_TOKEN_ID: u32 = 200018;
pub const AUDIO_TOKEN_ID: u32 = 200038; // <|audio|>
pub const VIDEO_TOKEN_ID: u32 = 200091; // <|video|>
pub const IMAGE_TOKEN_ID: u32 = 200092; // <|patch|>

// Vision tower (BF16, Rank 0)
pub const VISION_LAYERS: usize = 50;
pub const VISION_HIDDEN: usize = 1536;
pub const VISION_INTERMEDIATE: usize = 8960;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 96;
pub const VISION_PATCH_SIZE: usize = 14;
pub const VISION_TEMPORAL_PATCH: usize = 2;
pub const VISION_MERGE_SIZE: usize = 2;
pub const VISION_POS_GRID: usize = 32;
pub const VISION_LN_EPS: f32 = 1e-5;
pub const VISION_ROPE_THETA: f32 = 10_000.0;
pub const VISION_OUT_HIDDEN: usize = 6144;
pub const VISION_ADAPTER_HIDDEN: usize = 4096;
pub const MAX_IMAGE_TOKENS: usize = 4096;
pub const MAX_VIDEO_FRAME_TOKENS: usize = 256;
pub const MAX_VIDEO_FRAMES: usize = 600;
pub const VIDEO_TARGET_FPS: f64 = 2.0;

// Audio tower (BF16, Rank 0)
pub const AUDIO_STAGES: usize = 4;
pub const AUDIO_PATCH_SIZES = [4]usize{ 16, 6, 5, 4 };
pub const AUDIO_HIDDEN_SIZES = [4]usize{ 256, 512, 1024, 2048 };
pub const AUDIO_DEPTHS = [4]usize{ 2, 2, 2, 2 };
pub const AUDIO_CONV_KERNEL: usize = 7;
pub const AUDIO_SAMPLE_RATE: usize = 24_000;
pub const AUDIO_SAMPLES_PER_TOKEN: usize = 1920;
pub const AUDIO_RMS_EPS: f32 = 1e-6;

/// Conflict GPU inference process names checked across both Macs
pub const CONFLICT_PROCESSES = [_][]const u8{
    "mlx-serve",
    "mlx_vlm",
    "muse-spark-metal",
    "ergo-metal",
    "omlx",
    "llama-server",
    "vllm",
};

/// Returns true iff layer `l` (0..61) is a full-attention (NoPE) layer.
pub inline fn isFullAttentionLayer(l: usize) bool {
    return (l % 4 == 1) or (l == NUM_LAYERS - 1);
}

/// Returns true iff vision layer `l` (0..49) uses full attention.
pub inline fn isVisionFullAttentionLayer(l: usize) bool {
    return ((l + 1) % 4 == 0) or (l == VISION_LAYERS - 1);
}

pub inline fn expertOwnerRank(expert_id: usize) u32 {
    return if (expert_id < EXPERTS_PER_RANK) 0 else 1;
}

// ============================================================================
// Release-active TigerStyle assertions & POSIX synchronization primitives
// ============================================================================

pub inline fn assertAlways(ok: bool, comptime msg: []const u8) void {
    if (!ok) {
        std.debug.panic("INVARIANT FAILED: {s}", .{msg});
    }
}

pub inline fn assertEq(comptime T: type, a: T, b: T, comptime msg: []const u8) void {
    if (a != b) {
        std.debug.panic("INVARIANT FAILED ({s}): expected {}, got {}", .{ msg, b, a });
    }
}

pub inline fn alignUp(val: usize, alignment: usize) usize {
    assertAlways(alignment != 0 and (alignment & (alignment - 1)) == 0, "power-of-2 alignment");
    return (val + alignment - 1) & ~(alignment - 1);
}

pub inline fn alignUpU64(val: u64, alignment: u64) u64 {
    assertAlways(alignment != 0 and (alignment & (alignment - 1)) == 0, "power-of-2 alignment");
    return (val + alignment - 1) & ~(alignment - 1);
}

pub const SyncMutex = struct {
    raw: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    pub inline fn lock(self: *SyncMutex) void {
        _ = std.c.pthread_mutex_lock(&self.raw);
    }

    pub inline fn unlock(self: *SyncMutex) void {
        _ = std.c.pthread_mutex_unlock(&self.raw);
    }
};

pub const SyncCond = struct {
    raw: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,

    pub inline fn wait(self: *SyncCond, mu: *SyncMutex) void {
        _ = std.c.pthread_cond_wait(&self.raw, &mu.raw);
    }

    pub inline fn signal(self: *SyncCond) void {
        _ = std.c.pthread_cond_signal(&self.raw);
    }

    pub inline fn broadcast(self: *SyncCond) void {
        _ = std.c.pthread_cond_broadcast(&self.raw);
    }
};

test "constants and byte reconciliation" {
    try std.testing.expectEqual(
        EXPECTED_MODEL_TENSOR_BYTES,
        EXPECTED_NON_EXPERT_BYTES + EXPECTED_RANK0_EXPERT_BYTES + EXPECTED_RANK1_EXPERT_BYTES,
    );
    var full_cnt: usize = 0;
    for (0..NUM_LAYERS) |l| {
        if (isFullAttentionLayer(l)) full_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 16), full_cnt);
    try std.testing.expectEqual(@as(usize, 96 * 1024 * 1024), EXPERT_TOTAL_BYTES);
    try std.testing.expectEqual(@as(u64, 62 * 128 * EXPERT_TOTAL_BYTES), EXPECTED_RANK0_EXPERT_BYTES);
    try std.testing.expectEqual(@as(usize, 512), alignUp(257, 256));
}
