const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const arena_mod = @import("arena.zig");
const kernels = @import("kernels.zig");

const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;

pub const LOCAL_KV_HEADS: usize = constants.NUM_KV_HEADS / 2; // 8 per TP=2 rank

pub const KvLayerSlice = struct {
    k_data: GpuSlice = GpuSlice.empty,
    v_data: GpuSlice = GpuSlice.empty,
    k_scales: GpuSlice = GpuSlice.empty,
    v_scales: GpuSlice = GpuSlice.empty,
    capacity: u32 = 0,
    is_full: bool = false,
};

pub const KvCache = struct {
    arena: GpuArena,
    mode: kernels.KvMode,
    max_ctx: usize,
    swa_capacity: usize,
    num_layers: usize,
    layers: [constants.NUM_LAYERS]KvLayerSlice = @splat(.{}),

    pub fn elemBytesPerHeadSlot(mode: kernels.KvMode) usize {
        return switch (mode) {
            .bf16 => constants.HEAD_DIM * 2, // 128 B
            .fp8 => constants.HEAD_DIM, // 64 B
            .q4 => constants.HEAD_DIM / 2, // 32 B
        };
    }

    pub fn buildPlan(
        mode: kernels.KvMode,
        max_ctx: usize,
        swa_capacity: usize,
        num_layers: usize,
    ) BudgetPlan {
        constants.assertAlways(max_ctx > 0 and max_ctx <= constants.MAX_POSITION_EMBEDDINGS, "valid max_ctx");
        constants.assertAlways(swa_capacity >= constants.SLIDING_WINDOW, "swa_capacity >= SLIDING_WINDOW");
        constants.assertAlways(num_layers > 0 and num_layers <= constants.NUM_LAYERS, "valid num_layers");

        const head_bytes = elemBytesPerHeadSlot(mode);
        const need_scales = (mode == .q4);

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        for (0..num_layers) |l| {
            const is_full = constants.isFullAttentionLayer(l);
            const slots: usize = if (is_full)
                LOCAL_KV_HEADS * max_ctx
            else
                LOCAL_KV_HEADS * swa_capacity;
            plan.reserveDefault(slots * head_bytes); // K
            plan.reserveDefault(slots * head_bytes); // V
            if (need_scales) {
                plan.reserveDefault(slots * 4); // K half2 scales
                plan.reserveDefault(slots * 4); // V half2 scales
            }
        }
        return plan;
    }

    pub fn init(
        ctx: *metal.Context,
        mode: kernels.KvMode,
        max_ctx: usize,
        swa_capacity: usize,
        num_layers: usize,
        gpu_first_touch: bool,
    ) !KvCache {
        const plan = buildPlan(mode, max_ctx, swa_capacity, num_layers);
        const head_bytes = elemBytesPerHeadSlot(mode);
        const need_scales = (mode == .q4);

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);
        try arena.commit(ctx);
        if (gpu_first_touch) {
            try arena.firstTouchStriped(ctx);
        }

        var kv = KvCache{
            .arena = arena,
            .mode = mode,
            .max_ctx = max_ctx,
            .swa_capacity = swa_capacity,
            .num_layers = num_layers,
        };

        for (0..num_layers) |l| {
            const is_full = constants.isFullAttentionLayer(l);
            const slots: usize = if (is_full)
                LOCAL_KV_HEADS * max_ctx
            else
                LOCAL_KV_HEADS * swa_capacity;
            const cap_u32: u32 = if (is_full) @intCast(max_ctx) else @intCast(swa_capacity);
            kv.layers[l] = .{
                .k_data = kv.arena.allocDefault(slots * head_bytes),
                .v_data = kv.arena.allocDefault(slots * head_bytes),
                .k_scales = if (need_scales) kv.arena.allocDefault(slots * 4) else GpuSlice.empty,
                .v_scales = if (need_scales) kv.arena.allocDefault(slots * 4) else GpuSlice.empty,
                .capacity = cap_u32,
                .is_full = is_full,
            };
        }
        return kv;
    }

    pub fn deinit(self: *KvCache, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
    }

    pub fn totalBytes(self: *const KvCache) usize {
        return self.arena.total_capacity;
    }
};

test "KvCache plan byte calculation for 16 full + 46 SWA layers" {
    const plan = KvCache.buildPlan(.bf16, 32768, 2560, constants.NUM_LAYERS);
    // 16 full layers: 16 * 2 * 8 * 32768 * 128 = 1,073,741,824 B (1.0 GiB)
    // 46 SWA layers: 46 * 2 * 8 * 2560 * 128 = 241,172,480 B (~230 MiB)
    try std.testing.expectEqual(@as(usize, 1_073_741_824 + 241_172_480), plan.payload_bytes);
    try std.testing.expect(plan.num_slabs == 1);
}
