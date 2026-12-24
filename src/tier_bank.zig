const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const safetensors = @import("safetensors.zig");

const Allocator = std.mem.Allocator;

pub const ExpertKey = struct {
    layer: u16,
    expert: u16,

    pub inline fn flatIndex(self: ExpertKey) usize {
        return @as(usize, self.layer) * constants.NUM_EXPERTS + @as(usize, self.expert);
    }

    pub inline fn flatIndexWithStride(self: ExpertKey, num_experts: usize) usize {
        return @as(usize, self.layer) * num_experts + @as(usize, self.expert);
    }
};

pub const ExpertPtrs = struct {
    gate_up_host: [*]u8,
    gate_up_gpu: u64,
    down_host: [*]u8,
    down_gpu: u64,
    gate_up_bytes: usize,
    down_bytes: usize,
    from_tier1: bool,
    from_conveyor: bool,
};

pub const MemoryLedger = struct {
    node_budget_bytes: usize,
    tier0_bytes: usize,
    kv_bytes: usize,
    conveyor_bytes: usize,
    safety_margin_bytes: usize,
    tier1_budget_bytes: usize,
    tier1_allocated_bytes: usize = 0,
    tier1_used_slots: usize = 0,
    tier1_total_slots: usize = 0,
    tier2_cold_bytes: usize = 0,

    pub fn compute(
        node_budget_bytes: usize,
        tier0_bytes: usize,
        kv_bytes: usize,
        conveyor_slots: usize,
        expert_bytes: usize,
        safety_margin_bytes: usize,
    ) !MemoryLedger {
        const capped_budget = @min(node_budget_bytes, constants.NODE_RAM_BUDGET_BYTES);
        const conveyor_bytes = conveyor_slots * expert_bytes;
        const fixed = tier0_bytes + kv_bytes + conveyor_bytes + safety_margin_bytes;
        if (fixed > capped_budget) {
            return error.MemoryBudgetExceeded;
        }
        const avail = capped_budget - fixed;
        const tier1_budget = @min(avail, constants.METAL_SLAB_LIMIT_BYTES);
        return .{
            .node_budget_bytes = capped_budget,
            .tier0_bytes = tier0_bytes,
            .kv_bytes = kv_bytes,
            .conveyor_bytes = conveyor_bytes,
            .safety_margin_bytes = safety_margin_bytes,
            .tier1_budget_bytes = tier1_budget,
        };
    }
};

pub const BankStats = struct {
    expert_hits: u64 = 0,
    expert_misses: u64 = 0,
    prefetch_hits: u64 = 0,
    evictions: u64 = 0,
    ssd_bytes_read: u64 = 0,
    pressure_shrinks: u64 = 0,

    pub fn hitRate(self: BankStats) f64 {
        const total = self.expert_hits + self.expert_misses;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.expert_hits)) / @as(f64, @floatFromInt(total));
    }
};

pub const PressureStatus = struct {
    under_pressure: bool,
    rss_bytes: u64,
    agx_in_use_bytes: u64,
    swap_used_bytes: u64,
    effective_slot_cap: usize,
};

const Tier1Slot = struct {
    occupied: bool = false,
    loading: bool = false,
    load_failed: bool = false,
    pinned: bool = false,
    pending_parts: u8 = 0,
    key: ExpertKey = .{ .layer = 0, .expert = 0 },
    access_count: u64 = 0,
    last_tick: u64 = 0,
    host_ptr: [*]u8 = undefined,
    gpu_addr: u64 = 0,
};

const ConveyorState = enum(u8) {
    free = 0,
    loading = 1,
    ready = 2,
    failed = 3,
};

const ConveyorSlot = struct {
    state: ConveyorState = .free,
    in_use: bool = false,
    consumed_once: bool = false,
    part_failed: bool = false,
    pending_parts: u8 = 0,
    key: ExpertKey = .{ .layer = 0, .expert = 0 },
    last_tick: u64 = 0,
    host_ptr: [*]u8 = undefined,
    gpu_addr: u64 = 0,
};

const PrefetchTarget = enum(u8) {
    conveyor = 0,
    tier1 = 1,
};

const PrefetchTask = struct {
    key: ExpertKey,
    target: PrefetchTarget = .conveyor,
    part_idx: u8 = 0,
    num_parts: u8 = 1,
    slot_idx: usize,
};

const MAX_PREFETCH_QUEUE: usize = 4096;
const SUB_EXPERT_STRIPE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB sub-expert NVMe stripe slice

pub const CustomExpertReaderFn = *const fn (
    ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!void;

pub const CustomExpertPartReaderFn = *const fn (
    ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    part_idx: u8,
    num_parts: u8,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!usize;

pub const TierBankConfig = struct {
    rank: u32 = 0,
    num_layers: usize = constants.NUM_LAYERS,
    num_experts: usize = constants.NUM_EXPERTS,
    experts_per_rank: usize = constants.EXPERTS_PER_RANK,
    tier1_budget_bytes: usize = 0, // 0 => computed from ledger (use explicit small value in tests)
    slab_bytes: usize = constants.SLAB_BYTES,
    conveyor_slots: usize = constants.DEFAULT_CONVEYOR_SLOTS,
    expert_gate_up_bytes: usize = constants.EXPERT_GATE_UP_BYTES,
    expert_down_bytes: usize = constants.EXPERT_DOWN_BYTES,
    num_storage_threads: usize = 4,
    node_budget_bytes: usize = constants.NODE_RAM_BUDGET_BYTES,
    tier0_bytes: usize = 0,
    kv_bytes: usize = 0,
    safety_margin_bytes: usize = constants.DEFAULT_SAFETY_MARGIN_BYTES,
    gpu_first_touch: bool = true,
    stratify_by_layer: bool = true,
    zero_copy_conveyor_swap: bool = false,
    lfu_admission: bool = false,
    prio_io: bool = false,
    raw_conveyor: bool = false,
    read_expert_fn: ?CustomExpertReaderFn = null,
    read_expert_part_fn: ?CustomExpertPartReaderFn = null,
    custom_stripe_parts: u8 = 0,
    read_expert_ctx: ?*const anyopaque = null,
};

pub const TierBank = struct {
    allocator: Allocator,
    metal_ctx: *metal.Context,
    store: ?*const safetensors.SafetensorsStore,
    cfg: TierBankConfig,
    expert_bytes: usize,
    ledger: MemoryLedger,

    // Tier-1 16 GiB storageModeShared slabs
    slabs: std.ArrayList(metal.Buffer) = .empty,
    tier1_slots: []Tier1Slot = &.{},
    effective_slot_cap: usize = 0,
    // Optional per-layer slot bounds [layer_slot_start[l] .. layer_slot_end[l]) preventing cross-layer thrashing
    layer_slot_start: []usize = &.{},
    layer_slot_end: []usize = &.{},
    // Flat O(1) lookup table: [num_layers * num_experts] -> Tier1 slot index or -1
    expert_to_slot: []i32 = &.{},
    // Empirical activation histogram: [num_layers * num_experts] -> aged (for LFU) & un-aged (for profile export)
    expert_hist: []u64 = &.{},
    raw_hist: []u64 = &.{},

    // Bounded Conveyor staging ring
    conveyor_buf: ?metal.Buffer = null,
    conveyor_slots: []ConveyorSlot = &.{},

    // Synchronization & statistics
    mu: constants.SyncMutex = .{},
    cond: constants.SyncCond = .{},
    clock: u64 = 0,
    aging_counter: u64 = 0,
    stats: BankStats = .{},

    // Storage thread pool: urgent queue (stageWaveAsync) + speculative prefetch queue (prefetchLayer)
    threads: std.ArrayList(std.Thread) = .empty,
    queue: [MAX_PREFETCH_QUEUE]PrefetchTask = undefined,
    q_head: usize = 0,
    q_tail: usize = 0,
    q_count: usize = 0,
    pq_queue: [MAX_PREFETCH_QUEUE]PrefetchTask = undefined,
    pq_head: usize = 0,
    pq_tail: usize = 0,
    pq_count: usize = 0,
    stopping: bool = false,

    pub fn init(
        allocator: Allocator,
        metal_ctx: *metal.Context,
        store: ?*const safetensors.SafetensorsStore,
        cfg: TierBankConfig,
    ) !*TierBank {
        const exp_bytes = cfg.expert_gate_up_bytes + cfg.expert_down_bytes;
        const conv_exp_bytes = if (cfg.raw_conveyor) constants.EXPERT_TOTAL_BYTES else exp_bytes;
        constants.assertAlways(exp_bytes > 0, "expert_bytes must be > 0");
        const capped_node = @min(cfg.node_budget_bytes, constants.NODE_RAM_BUDGET_BYTES);

        var ledger = try MemoryLedger.compute(
            capped_node,
            cfg.tier0_bytes,
            cfg.kv_bytes,
            cfg.conveyor_slots,
            conv_exp_bytes,
            cfg.safety_margin_bytes,
        );
        if (cfg.tier1_budget_bytes > 0) {
            const fixed_bytes = cfg.tier0_bytes + cfg.kv_bytes + (cfg.conveyor_slots * conv_exp_bytes) + cfg.safety_margin_bytes;
            const avail = capped_node -| fixed_bytes;
            ledger.tier1_budget_bytes = @min(cfg.tier1_budget_bytes, avail);
        }

        const bank = try allocator.create(TierBank);
        bank.* = TierBank{
            .allocator = allocator,
            .metal_ctx = metal_ctx,
            .store = store,
            .cfg = cfg,
            .expert_bytes = exp_bytes,
            .ledger = ledger,
        };
        errdefer bank.deinit();

        // Allocate flat O(1) lookup map & empirical activation histogram
        const map_len = cfg.num_layers * cfg.num_experts;
        bank.expert_to_slot = try allocator.alloc(i32, map_len);
        @memset(bank.expert_to_slot, -1);
        bank.expert_hist = try allocator.alloc(u64, map_len);
        @memset(bank.expert_hist, 0);
        bank.raw_hist = try allocator.alloc(u64, map_len);
        @memset(bank.raw_hist, 0);

        // Allocate Tier-1 slabs (up to 16 GiB each, total <= 360 GiB)
        const slab_cap = @max(exp_bytes, @min(cfg.slab_bytes, constants.SLAB_BYTES));
        const slots_per_slab_max = slab_cap / exp_bytes;
        const max_slab_bytes = slots_per_slab_max * exp_bytes;

        var rem = ledger.tier1_budget_bytes;
        var total_slots: usize = 0;
        var slab_idx: usize = 0;

        var temp_slots: std.ArrayList(Tier1Slot) = .empty;
        defer temp_slots.deinit(allocator);

        while (rem >= exp_bytes) {
            const want = @min(rem, max_slab_bytes);
            const n_in_slab = want / exp_bytes;
            if (n_in_slab == 0) break;
            const alloc_bytes = constants.alignUp(n_in_slab * exp_bytes, constants.PAGE_SIZE_BYTES);

            const buf = try metal_ctx.allocBuf(alloc_bytes);
            try bank.slabs.append(allocator, buf);
            try metal_ctx.commitResidency();

            if (cfg.gpu_first_touch) {
                try metal_ctx.firstTouchStriped(buf, 0x3F803F803F803F80 ^ @as(u64, slab_idx));
            }

            const base_h = buf.contents();
            const base_g = buf.gpuAddr();
            for (0..n_in_slab) |i| {
                const off = i * exp_bytes;
                try temp_slots.append(allocator, .{
                    .host_ptr = base_h + off,
                    .gpu_addr = base_g + @as(u64, off),
                });
            }
            bank.ledger.tier1_allocated_bytes += alloc_bytes;
            total_slots += n_in_slab;
            rem -= n_in_slab * exp_bytes;
            slab_idx += 1;
        }

        bank.tier1_slots = try temp_slots.toOwnedSlice(allocator);
        bank.effective_slot_cap = bank.tier1_slots.len;
        bank.ledger.tier1_total_slots = bank.tier1_slots.len;

        // Partition Tier-1 slots across layers when >= 1 slot per layer is available
        if (cfg.stratify_by_layer and cfg.num_layers > 0 and bank.tier1_slots.len >= cfg.num_layers) {
            bank.layer_slot_start = try allocator.alloc(usize, cfg.num_layers);
            bank.layer_slot_end = try allocator.alloc(usize, cfg.num_layers);
            const base_per = bank.tier1_slots.len / cfg.num_layers;
            const extra = bank.tier1_slots.len % cfg.num_layers;
            var cur: usize = 0;
            for (0..cfg.num_layers) |l| {
                const cnt = base_per + @as(usize, if (l < extra) 1 else 0);
                bank.layer_slot_start[l] = cur;
                bank.layer_slot_end[l] = cur + cnt;
                cur += cnt;
            }
            constants.assertEq(usize, cur, bank.tier1_slots.len, "layer_slot partition sum");
        }

        const rank_total_experts: u64 = @as(u64, cfg.num_layers) * @as(u64, cfg.experts_per_rank) * @as(u64, exp_bytes);
        const resident_cap: u64 = @as(u64, bank.tier1_slots.len) * @as(u64, exp_bytes);
        bank.ledger.tier2_cold_bytes = rank_total_experts -| resident_cap;

        // Allocate bounded Conveyor MTLBuffer
        if (cfg.conveyor_slots > 0) {
            const conv_bytes = constants.alignUp(cfg.conveyor_slots * conv_exp_bytes, constants.PAGE_SIZE_BYTES);
            const cbuf = try metal_ctx.allocBuf(conv_bytes);
            bank.conveyor_buf = cbuf;
            try metal_ctx.commitResidency();
            if (cfg.gpu_first_touch) {
                try metal_ctx.firstTouchStriped(cbuf, 0xDEAD_BEEF_CAFE_BABE);
            }

            bank.conveyor_slots = try allocator.alloc(ConveyorSlot, cfg.conveyor_slots);
            const ch = cbuf.contents();
            const cg = cbuf.gpuAddr();
            for (0..cfg.conveyor_slots) |i| {
                const off = i * conv_exp_bytes;
                bank.conveyor_slots[i] = .{
                    .host_ptr = ch + off,
                    .gpu_addr = cg + @as(u64, off),
                };
            }
        }

        // Start Storage Thread Pool if num_storage_threads > 0 and (conveyor_slots > 0 or tier1_slots.len > 0)
        if (cfg.num_storage_threads > 0 and (cfg.conveyor_slots > 0 or bank.tier1_slots.len > 0)) {
            try bank.startStorageThreads();
        }

        return bank;
    }

    pub fn startStorageThreads(self: *TierBank) !void {
        if (self.threads.items.len > 0) return;
        const n = self.cfg.num_storage_threads;
        for (0..n) |_| {
            const th = try std.Thread.spawn(.{}, storageWorkerMain, .{self});
            try self.threads.append(self.allocator, th);
        }
    }

    pub fn deinit(self: *TierBank) void {
        if (self.threads.items.len > 0) {
            self.mu.lock();
            self.stopping = true;
            self.cond.broadcast();
            self.mu.unlock();
            for (self.threads.items) |th| {
                th.join();
            }
            self.threads.deinit(self.allocator);
        }

        if (self.conveyor_buf) |cb| {
            self.metal_ctx.freeBuf(cb);
            self.conveyor_buf = null;
        }
        if (self.conveyor_slots.len > 0) {
            self.allocator.free(self.conveyor_slots);
            self.conveyor_slots = &.{};
        }
        for (self.slabs.items) |sb| {
            self.metal_ctx.freeBuf(sb);
        }
        self.slabs.deinit(self.allocator);
        if (self.layer_slot_start.len > 0) {
            self.allocator.free(self.layer_slot_start);
            self.layer_slot_start = &.{};
        }
        if (self.layer_slot_end.len > 0) {
            self.allocator.free(self.layer_slot_end);
            self.layer_slot_end = &.{};
        }
        if (self.tier1_slots.len > 0) {
            self.allocator.free(self.tier1_slots);
            self.tier1_slots = &.{};
        }
        if (self.expert_to_slot.len > 0) {
            self.allocator.free(self.expert_to_slot);
            self.expert_to_slot = &.{};
        }
        if (self.expert_hist.len > 0) {
            self.allocator.free(self.expert_hist);
            self.expert_hist = &.{};
        }
        if (self.raw_hist.len > 0) {
            self.allocator.free(self.raw_hist);
            self.raw_hist = &.{};
        }
        self.allocator.destroy(self);
    }

    /// Re-partitions stratified Tier-1 slots with non-uniform per-layer counts (sum must equal `tier1_slots.len`).
    /// Must be called BEFORE `prewarmLayerExperts`.
    pub fn setLayerSlotCounts(self: *TierBank, counts: []const usize) void {
        if (self.layer_slot_start.len == 0 or counts.len != self.layer_slot_start.len) return;
        var cur: usize = 0;
        for (counts, 0..) |cnt, l| {
            self.layer_slot_start[l] = cur;
            self.layer_slot_end[l] = cur + cnt;
            cur += cnt;
        }
        constants.assertEq(usize, cur, self.tier1_slots.len, "non-uniform layer_slot partition sum");
    }

    pub fn copyRawHist(self: *TierBank, dst: []u64) void {
        self.mu.lock();
        defer self.mu.unlock();
        const n = @min(dst.len, self.raw_hist.len);
        @memcpy(dst[0..n], self.raw_hist[0..n]);
    }

    fn makeExpertPtrs(self: *const TierBank, host_ptr: [*]u8, gpu_addr: u64, from_tier1: bool, from_conv: bool) ExpertPtrs {
        if (!from_tier1 and self.cfg.raw_conveyor) {
            return .{
                .gate_up_host = host_ptr,
                .gate_up_gpu = gpu_addr | 1,
                .down_host = host_ptr + constants.EXPERT_GATE_UP_BYTES,
                .down_gpu = (gpu_addr + @as(u64, constants.EXPERT_GATE_UP_BYTES)) | 1,
                .gate_up_bytes = constants.EXPERT_GATE_UP_BYTES,
                .down_bytes = constants.EXPERT_DOWN_BYTES,
                .from_tier1 = false,
                .from_conveyor = from_conv,
            };
        }
        return .{
            .gate_up_host = host_ptr,
            .gate_up_gpu = gpu_addr,
            .down_host = host_ptr + self.cfg.expert_gate_up_bytes,
            .down_gpu = gpu_addr + @as(u64, self.cfg.expert_gate_up_bytes),
            .gate_up_bytes = self.cfg.expert_gate_up_bytes,
            .down_bytes = self.cfg.expert_down_bytes,
            .from_tier1 = from_tier1,
            .from_conveyor = from_conv,
        };
    }

    inline fn flatIndexKey(self: *const TierBank, key: ExpertKey) usize {
        return key.flatIndexWithStride(self.cfg.num_experts);
    }

    fn readExpertFromStore(self: *const TierBank, key: ExpertKey, dst_host: [*]u8, bounce: []u8) !void {
        const store = self.store orelse {
            // Synthetic zero-init when running memory/eviction unit tests without an open SafetensorsStore
            @memset(dst_host[0..self.expert_bytes], 0);
            return;
        };

        if (self.cfg.read_expert_fn) |custom_fn| {
            return custom_fn(self.cfg.read_expert_ctx, store, key.layer, key.expert, dst_host, bounce);
        }

        var name_buf: [128]u8 = undefined;
        const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{key.layer}) catch unreachable;
        const gu_info = try store.getRequired(gu_name);
        const gu_off = @as(u64, key.expert) * @as(u64, self.cfg.expert_gate_up_bytes);
        try store.readTensorRangeWithBounce(gu_info, gu_off, dst_host[0..self.cfg.expert_gate_up_bytes], bounce);

        const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{key.layer}) catch unreachable;
        const dn_info = try store.getRequired(dn_name);
        const dn_off = @as(u64, key.expert) * @as(u64, self.cfg.expert_down_bytes);
        try store.readTensorRangeWithBounce(dn_info, dn_off, dst_host[self.cfg.expert_gate_up_bytes..self.expert_bytes], bounce);
    }

    inline fn expertStripeParts(self: *const TierBank) u8 {
        if (self.store != null and self.cfg.read_expert_part_fn != null and self.cfg.custom_stripe_parts >= 2 and self.cfg.custom_stripe_parts <= 32) {
            return self.cfg.custom_stripe_parts;
        }
        if (self.store != null and self.cfg.read_expert_fn == null and
            self.cfg.expert_gate_up_bytes >= SUB_EXPERT_STRIPE_BYTES and
            self.cfg.expert_down_bytes >= SUB_EXPERT_STRIPE_BYTES and
            (self.cfg.expert_gate_up_bytes % SUB_EXPERT_STRIPE_BYTES == 0) and
            (self.cfg.expert_down_bytes % SUB_EXPERT_STRIPE_BYTES == 0))
        {
            const total_parts = (self.cfg.expert_gate_up_bytes + self.cfg.expert_down_bytes) / SUB_EXPERT_STRIPE_BYTES;
            if (total_parts >= 1 and total_parts <= 32) return @intCast(total_parts);
        }
        return 1;
    }

    fn readExpertPartFromStore(
        self: *const TierBank,
        key: ExpertKey,
        part_idx: u8,
        num_parts: u8,
        dst_host: [*]u8,
        bounce: []u8,
    ) !usize {
        if (num_parts <= 1) {
            try self.readExpertFromStore(key, dst_host, bounce);
            return self.expert_bytes;
        }
        const store = self.store orelse {
            try self.readExpertFromStore(key, dst_host, bounce);
            return self.expert_bytes;
        };
        if (self.cfg.read_expert_part_fn) |part_fn| {
            return part_fn(self.cfg.read_expert_ctx, store, key.layer, key.expert, part_idx, num_parts, dst_host, bounce);
        }

        const gu_parts: usize = self.cfg.expert_gate_up_bytes / SUB_EXPERT_STRIPE_BYTES;
        var name_buf: [128]u8 = undefined;
        if (part_idx < gu_parts) {
            const p: usize = part_idx;
            const dst_off = p * SUB_EXPERT_STRIPE_BYTES;
            const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{key.layer}) catch unreachable;
            const gu_info = try store.getRequired(gu_name);
            const gu_off = @as(u64, key.expert) * @as(u64, self.cfg.expert_gate_up_bytes) + @as(u64, dst_off);
            try store.readTensorRangeWithBounce(gu_info, gu_off, dst_host[dst_off .. dst_off + SUB_EXPERT_STRIPE_BYTES], bounce);
            return SUB_EXPERT_STRIPE_BYTES;
        } else {
            const dp: usize = @as(usize, part_idx) - gu_parts;
            const local_off = dp * SUB_EXPERT_STRIPE_BYTES;
            const dst_off = self.cfg.expert_gate_up_bytes + local_off;
            const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{key.layer}) catch unreachable;
            const dn_info = try store.getRequired(dn_name);
            const dn_off = @as(u64, key.expert) * @as(u64, self.cfg.expert_down_bytes) + @as(u64, local_off);
            try store.readTensorRangeWithBounce(dn_info, dn_off, dst_host[dst_off .. dst_off + SUB_EXPERT_STRIPE_BYTES], bounce);
            return SUB_EXPERT_STRIPE_BYTES;
        }
    }

    fn readRawExpertFromStore(self: *const TierBank, key: ExpertKey, dst_host: [*]u8, bounce: []u8) !void {
        const store = self.store orelse {
            @memset(dst_host[0..constants.EXPERT_TOTAL_BYTES], 0);
            return;
        };
        var name_buf: [128]u8 = undefined;
        const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{key.layer}) catch unreachable;
        const gu_info = try store.getRequired(gu_name);
        const gu_off = @as(u64, key.expert) * @as(u64, constants.EXPERT_GATE_UP_BYTES);
        try store.readTensorRangeWithBounce(gu_info, gu_off, dst_host[0..constants.EXPERT_GATE_UP_BYTES], bounce);

        const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{key.layer}) catch unreachable;
        const dn_info = try store.getRequired(dn_name);
        const dn_off = @as(u64, key.expert) * @as(u64, constants.EXPERT_DOWN_BYTES);
        try store.readTensorRangeWithBounce(dn_info, dn_off, dst_host[constants.EXPERT_GATE_UP_BYTES..constants.EXPERT_TOTAL_BYTES], bounce);
    }

    fn readRawExpertPartFromStore(self: *const TierBank, key: ExpertKey, part_idx: u8, dst_host: [*]u8, bounce: []u8) !usize {
        const store = self.store orelse return 0;
        const gu_parts: usize = constants.EXPERT_GATE_UP_BYTES / SUB_EXPERT_STRIPE_BYTES; // 4
        var name_buf: [128]u8 = undefined;
        if (part_idx < gu_parts) {
            const p: usize = part_idx;
            const dst_off = p * SUB_EXPERT_STRIPE_BYTES;
            const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{key.layer}) catch unreachable;
            const gu_info = try store.getRequired(gu_name);
            const gu_off = @as(u64, key.expert) * @as(u64, constants.EXPERT_GATE_UP_BYTES) + @as(u64, dst_off);
            try store.readTensorRangeWithBounce(gu_info, gu_off, dst_host[dst_off .. dst_off + SUB_EXPERT_STRIPE_BYTES], bounce);
            return SUB_EXPERT_STRIPE_BYTES;
        } else {
            const dp: usize = @as(usize, part_idx) - gu_parts;
            const local_off = dp * SUB_EXPERT_STRIPE_BYTES;
            const dst_off = constants.EXPERT_GATE_UP_BYTES + local_off;
            const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{key.layer}) catch unreachable;
            const dn_info = try store.getRequired(dn_name);
            const dn_off = @as(u64, key.expert) * @as(u64, constants.EXPERT_DOWN_BYTES) + @as(u64, local_off);
            try store.readTensorRangeWithBounce(dn_info, dn_off, dst_host[dst_off .. dst_off + SUB_EXPERT_STRIPE_BYTES], bounce);
            return SUB_EXPERT_STRIPE_BYTES;
        }
    }

    fn storageWorkerMain(self: *TierBank) void {
        metal.setQosInteractive();
        const bounce = safetensors.getOrAllocThreadBounceBuf() orelse return;
        defer safetensors.freeThreadBounceBuf();

        while (true) {
            self.mu.lock();
            while (self.q_count == 0 and self.pq_count == 0 and !self.stopping) {
                self.cond.wait(&self.mu);
            }
            if (self.stopping and self.q_count == 0 and self.pq_count == 0) {
                self.mu.unlock();
                return;
            }
            var task: PrefetchTask = undefined;
            if (self.q_count > 0) {
                task = self.queue[self.q_head];
                self.q_head = (self.q_head + 1) % MAX_PREFETCH_QUEUE;
                self.q_count -= 1;
            } else {
                task = self.pq_queue[self.pq_head];
                self.pq_head = (self.pq_head + 1) % MAX_PREFETCH_QUEUE;
                self.pq_count -= 1;
            }
            const dst_host = switch (task.target) {
                .conveyor => self.conveyor_slots[task.slot_idx].host_ptr,
                .tier1 => self.tier1_slots[task.slot_idx].host_ptr,
            };
            self.mu.unlock();

            const bytes_read_opt: ?usize = if (task.target == .conveyor and self.cfg.raw_conveyor)
                (self.readRawExpertPartFromStore(task.key, task.part_idx, dst_host, bounce) catch null)
            else
                (self.readExpertPartFromStore(
                    task.key,
                    task.part_idx,
                    task.num_parts,
                    dst_host,
                    bounce,
                ) catch null);

            self.mu.lock();
            switch (task.target) {
                .conveyor => {
                    const cs = &self.conveyor_slots[task.slot_idx];
                    if (bytes_read_opt) |br| {
                        self.stats.ssd_bytes_read += br;
                    } else {
                        cs.part_failed = true;
                    }
                    if (cs.pending_parts > 0) cs.pending_parts -= 1;
                    if (cs.pending_parts == 0) {
                        cs.state = if (cs.part_failed) .failed else .ready;
                        self.cond.broadcast();
                    }
                },
                .tier1 => {
                    const sl = &self.tier1_slots[task.slot_idx];
                    if (bytes_read_opt) |br| {
                        self.stats.ssd_bytes_read += br;
                    } else {
                        sl.load_failed = true;
                    }
                    if (sl.pending_parts > 0) sl.pending_parts -= 1;
                    if (sl.pending_parts == 0) {
                        sl.loading = false;
                        if (sl.load_failed) {
                            sl.occupied = false;
                            sl.pinned = false;
                            const flat = self.flatIndexKey(task.key);
                            if (self.expert_to_slot[flat] == @as(i32, @intCast(task.slot_idx))) {
                                self.expert_to_slot[flat] = -1;
                            }
                            self.ledger.tier1_used_slots -|= 1;
                        }
                        self.cond.broadcast();
                    }
                },
            }
            self.mu.unlock();
        }
    }

    const PrewarmJob = struct {
        layer: u16,
        expert: u16,
        slot_idx: usize,
    };

    const PrewarmShared = struct {
        bank: *TierBank,
        jobs: []const PrewarmJob,
        next: std.atomic.Value(usize),
        has_err: std.atomic.Value(bool),
    };

    fn prewarmWorker(shared: *PrewarmShared) void {
        metal.setQosInteractive();
        const bounce = safetensors.getOrAllocThreadBounceBuf() orelse {
            shared.has_err.store(true, .release);
            return;
        };
        defer safetensors.freeThreadBounceBuf();

        while (!shared.has_err.load(.acquire)) {
            const idx = shared.next.fetchAdd(1, .acq_rel);
            if (idx >= shared.jobs.len) break;
            const job = shared.jobs[idx];
            const dst = shared.bank.tier1_slots[job.slot_idx].host_ptr;
            shared.bank.readExpertFromStore(.{ .layer = job.layer, .expert = job.expert }, dst, bounce) catch |err| {
                std.debug.print("[tier_bank] prewarm failed rank={d} L{d} E{d}: {s}\n", .{ shared.bank.cfg.rank, job.layer, job.expert, @errorName(err) });
                shared.has_err.store(true, .release);
                return;
            };
        }
    }

    /// Pre-warms stratified Tier-1 slots across all layers in parallel using `F_NOCACHE` threads
    /// so cold-start prefill & decode begin with maximum RAM residency (~50%+ of all experts) and
    /// zero cross-layer eviction thrashing.
    pub fn prewarmLayerExperts(
        self: *TierBank,
        ranked_experts_per_layer: []const []const u16,
        num_threads: usize,
    ) !void {
        if (self.store == null or self.layer_slot_start.len == 0) return;
        const n_layers = @min(self.layer_slot_start.len, ranked_experts_per_layer.len);
        var jobs: std.ArrayList(PrewarmJob) = .empty;
        defer jobs.deinit(self.allocator);

        self.mu.lock();
        for (0..n_layers) |l| {
            const s0 = self.layer_slot_start[l];
            const s1 = @min(self.layer_slot_end[l], self.effective_slot_cap);
            if (s1 <= s0) continue;
            const ranked = ranked_experts_per_layer[l];
            const take = @min(s1 - s0, ranked.len);
            for (0..take) |k| {
                const slot_idx = s0 + k;
                const eid = ranked[k];
                const key = ExpertKey{ .layer = @intCast(l), .expert = eid };
                const flat = self.flatIndexKey(key);
                if (self.expert_to_slot[flat] >= 0) continue;
                self.clock += 1;
                self.tier1_slots[slot_idx].occupied = true;
                self.tier1_slots[slot_idx].loading = false;
                self.tier1_slots[slot_idx].load_failed = false;
                self.tier1_slots[slot_idx].pinned = false;
                self.tier1_slots[slot_idx].key = key;
                self.tier1_slots[slot_idx].access_count = 2;
                self.tier1_slots[slot_idx].last_tick = self.clock;
                if (flat < self.expert_hist.len) self.expert_hist[flat] = 2;
                self.expert_to_slot[flat] = @intCast(slot_idx);
                self.ledger.tier1_used_slots += 1;
                try jobs.append(self.allocator, .{
                    .layer = @intCast(l),
                    .expert = eid,
                    .slot_idx = slot_idx,
                });
            }
        }
        self.mu.unlock();

        if (jobs.items.len == 0) return;

        var shared = PrewarmShared{
            .bank = self,
            .jobs = jobs.items,
            .next = std.atomic.Value(usize).init(0),
            .has_err = std.atomic.Value(bool).init(false),
        };
        const n_th = @max(@as(usize, 1), @min(@max(num_threads, 24), 28));
        const workers = try self.allocator.alloc(std.Thread, n_th);
        defer self.allocator.free(workers);
        for (0..n_th) |t| {
            workers[t] = try std.Thread.spawn(.{}, prewarmWorker, .{&shared});
        }
        for (workers) |w| w.join();
        if (shared.has_err.load(.acquire)) {
            return error.Tier1PrewarmFailed;
        }
    }

    /// Picks a Tier-1 slot for insertion within `layer`'s stratified partition (or global pool if unstratified).
    /// Must be called with `self.mu` held.
    fn selectTier1SlotForLayerLocked(self: *TierBank, layer: u16) ?usize {
        const cap = @min(self.effective_slot_cap, self.tier1_slots.len);
        if (cap == 0) return null;

        var range_start: usize = 0;
        var range_end: usize = cap;
        if (self.layer_slot_end.len > layer) {
            const s0 = self.layer_slot_start[layer];
            const s1 = @min(self.layer_slot_end[layer], cap);
            if (s1 > s0) {
                range_start = s0;
                range_end = s1;
            } else {
                return null;
            }
        }

        for (range_start..range_end) |i| {
            if (!self.tier1_slots[i].occupied) return i;
        }

        // LFU with LRU tie-break among unpinned, non-loading slots inside this layer's partition
        var best_idx: ?usize = null;
        var best_freq: u64 = std.math.maxInt(u64);
        var best_tick: u64 = std.math.maxInt(u64);

        for (range_start..range_end) |i| {
            const sl = &self.tier1_slots[i];
            if (sl.pinned or sl.loading) continue;
            if (sl.access_count < best_freq or (sl.access_count == best_freq and sl.last_tick < best_tick)) {
                best_freq = sl.access_count;
                best_tick = sl.last_tick;
                best_idx = i;
            }
        }
        return best_idx;
    }

    /// Global fallback across all Tier-1 slots when a single layer's stratified partition AND all
    /// Conveyor slots are simultaneously pinned in-use during a wide cold prefill chunk.
    /// Must be called with `self.mu` held.
    fn selectAnyTier1SlotGlobalLocked(self: *TierBank) ?usize {
        const cap = @min(self.effective_slot_cap, self.tier1_slots.len);
        if (cap == 0) return null;

        for (0..cap) |i| {
            if (!self.tier1_slots[i].occupied) return i;
        }

        var best_idx: ?usize = null;
        var best_freq: u64 = std.math.maxInt(u64);
        var best_tick: u64 = std.math.maxInt(u64);
        for (0..cap) |i| {
            const sl = &self.tier1_slots[i];
            if (sl.pinned or sl.loading) continue;
            if (sl.access_count < best_freq or (sl.access_count == best_freq and sl.last_tick < best_tick)) {
                best_freq = sl.access_count;
                best_tick = sl.last_tick;
                best_idx = i;
            }
        }
        return best_idx;
    }

    /// Evicts slot `idx` from Tier-1. Must be called with `self.mu` held.
    fn evictTier1SlotLocked(self: *TierBank, idx: usize) void {
        const sl = &self.tier1_slots[idx];
        if (!sl.occupied) return;
        const flat = self.flatIndexKey(sl.key);
        if (self.expert_to_slot[flat] == @as(i32, @intCast(idx))) {
            self.expert_to_slot[flat] = -1;
        }
        sl.occupied = false;
        sl.loading = false;
        sl.load_failed = false;
        sl.pinned = false;
        sl.access_count = 0;
        sl.last_tick = 0;
        self.ledger.tier1_used_slots -|= 1;
        self.stats.evictions += 1;
    }

    /// Pins or unpins a resident expert in Tier-1 so LFU/LRU eviction never evicts it.
    pub fn setPinned(self: *TierBank, layer: u16, expert_id: u16, pinned: bool) bool {
        const key = ExpertKey{ .layer = layer, .expert = expert_id };
        self.mu.lock();
        defer self.mu.unlock();
        const slot_i = self.expert_to_slot[self.flatIndexKey(key)];
        if (slot_i < 0) return false;
        self.tier1_slots[@intCast(slot_i)].pinned = pinned;
        return true;
    }

    /// Releases `in_use` pins on all Conveyor slots after a layer's MoE kernel completes.
    pub fn releaseConveyorPins(self: *TierBank) void {
        if (self.conveyor_slots.len == 0) return;
        self.mu.lock();
        for (self.conveyor_slots) |*cs| {
            cs.in_use = false;
        }
        self.mu.unlock();
    }

    /// Releases `in_use` pins on Conveyor slots for `layer` (and any older layers `< layer`),
    /// EXCEPT those holding `(layer, eid)` in `keep_experts`. Preserves pre-staged `layer + 1` slots!
    pub fn releaseConveyorPinsExcept(self: *TierBank, layer: u16, keep_experts: []const u16) void {
        if (self.conveyor_slots.len == 0) return;
        self.mu.lock();
        for (self.conveyor_slots) |*cs| {
            if (!cs.in_use) continue;
            if (cs.key.layer > layer) continue; // preserve cross-layer pre-staged slots for layer + 1!
            var keep = false;
            if (cs.key.layer == layer) {
                for (keep_experts) |eid| {
                    if (cs.key.expert == eid) {
                        keep = true;
                        break;
                    }
                }
            }
            if (!keep) cs.in_use = false;
        }
        self.mu.unlock();
    }

    /// Releases `in_use` pins on Conveyor slots belonging to `<= layer`, preserving pre-staged `layer + 1` slots!
    pub fn releaseConveyorPinsUpToLayer(self: *TierBank, layer: u16) void {
        if (self.conveyor_slots.len == 0) return;
        self.mu.lock();
        for (self.conveyor_slots) |*cs| {
            if (cs.in_use and cs.key.layer <= layer) {
                cs.in_use = false;
            }
        }
        self.mu.unlock();
    }

    /// Non-blocking resident check (Tier-1 slot occupied & ready).
    pub fn isResident(self: *TierBank, layer: u16, expert_id: u16) bool {
        const key = ExpertKey{ .layer = layer, .expert = expert_id };
        const flat = self.flatIndexKey(key);
        self.mu.lock();
        defer self.mu.unlock();
        return self.expert_to_slot[flat] >= 0;
    }

    /// Collects up to `out.len` non-Tier-1 local cold expert IDs for `layer` in ascending LBA order
    /// (for Move 37 R6 Zero-Idle-NVMe cross-layer prefill pre-staging).
    pub fn collectColdExpertsForLayer(self: *TierBank, layer: u16, eid_start: u16, eid_end: u16, out: []u16) usize {
        if (out.len == 0) return 0;
        self.mu.lock();
        defer self.mu.unlock();
        var n: usize = 0;
        var eid: u16 = eid_start;
        while (eid < eid_end and n < out.len) : (eid += 1) {
            const key = ExpertKey{ .layer = layer, .expert = eid };
            const flat = self.flatIndexKey(key);
            if (self.expert_to_slot[flat] < 0 and self.findConveyorSlotLocked(key) == null) {
                out[n] = eid;
                n += 1;
            }
        }
        return n;
    }

    /// Finds an available Conveyor slot (free, or oldest non-in_use ready/failed slot). Must hold `self.mu`.
    fn allocConveyorSlotLocked(self: *TierBank) ?usize {
        if (self.conveyor_slots.len == 0) return null;
        for (self.conveyor_slots, 0..) |cs, i| {
            if (cs.state == .free and !cs.in_use) return i;
        }
        var best_idx: ?usize = null;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.conveyor_slots, 0..) |cs, i| {
            if (!cs.in_use and (cs.state == .ready or cs.state == .failed)) {
                if (cs.last_tick < best_tick) {
                    best_tick = cs.last_tick;
                    best_idx = i;
                }
            }
        }
        return best_idx;
    }

    fn findConveyorSlotLocked(self: *const TierBank, key: ExpertKey) ?usize {
        for (self.conveyor_slots, 0..) |cs, i| {
            if (cs.state != .free and cs.key.layer == key.layer and cs.key.expert == key.expert) {
                return i;
            }
        }
        return null;
    }

    /// Asynchronously enqueues `F_NOCACHE` `pread`s on the Storage Thread Pool into Conveyor slots
    /// (safe for speculative cross-layer lookahead because it never evicts Tier-1 until accessed).
    /// When priority I/O (`prio_io`) is enabled, cancels any unstarted stale speculative stripes
    /// from earlier layers still lingering in `pq_queue` (e.g., when a layer had 0 misses and
    /// skipped `stageWaveAsync`) so NVMe bandwidth and Conveyor slots focus strictly on `layer`.
    pub fn prefetchLayer(self: *TierBank, layer: u16, predicted_experts: []const u16) void {
        self.prefetchLayerCapped(layer, predicted_experts, self.conveyor_slots.len);
    }

    pub fn prefetchLayerCapped(self: *TierBank, layer: u16, predicted_experts: []const u16, max_new_cold: usize) void {
        if (self.conveyor_slots.len == 0 or max_new_cold == 0) return;
        self.mu.lock();
        defer self.mu.unlock();
        if (self.threads.items.len == 0) return;

        const n_parts = self.expertStripeParts();
        const use_pq = self.cfg.prio_io;
        if (use_pq and self.pq_count > 0) {
            const n_old = self.pq_count;
            for (0..n_old) |_| {
                const task = self.pq_queue[self.pq_head];
                self.pq_head = (self.pq_head + 1) % MAX_PREFETCH_QUEUE;
                self.pq_count -= 1;
                if (task.key.layer == layer) {
                    self.pq_queue[self.pq_tail] = task;
                    self.pq_tail = (self.pq_tail + 1) % MAX_PREFETCH_QUEUE;
                    self.pq_count += 1;
                } else if (task.target == .conveyor and task.slot_idx < self.conveyor_slots.len) {
                    const cs = &self.conveyor_slots[task.slot_idx];
                    cs.part_failed = true;
                    if (cs.pending_parts > 0) cs.pending_parts -= 1;
                    if (cs.pending_parts == 0) {
                        cs.state = .free;
                        cs.in_use = false;
                        self.cond.broadcast();
                    }
                }
            }
        }
        var enqueued_any = false;
        var enqueued_cold: usize = 0;
        for (predicted_experts) |eid| {
            if (enqueued_cold >= max_new_cold) break;
            const key = ExpertKey{ .layer = layer, .expert = eid };
            if (self.expert_to_slot[self.flatIndexKey(key)] >= 0) continue;
            if (self.findConveyorSlotLocked(key) != null) continue;
            if (use_pq) {
                if (self.pq_count + @as(usize, n_parts) > MAX_PREFETCH_QUEUE) break;
            } else {
                if (self.q_count + @as(usize, n_parts) > MAX_PREFETCH_QUEUE) break;
            }
            const c_idx = self.allocConveyorSlotLocked() orelse break;

            self.clock += 1;
            self.conveyor_slots[c_idx].state = .loading;
            self.conveyor_slots[c_idx].in_use = false;
            self.conveyor_slots[c_idx].consumed_once = false;
            self.conveyor_slots[c_idx].part_failed = false;
            self.conveyor_slots[c_idx].pending_parts = n_parts;
            self.conveyor_slots[c_idx].key = key;
            self.conveyor_slots[c_idx].last_tick = self.clock;

            for (0..n_parts) |p_idx| {
                const task = PrefetchTask{
                    .key = key,
                    .target = .conveyor,
                    .part_idx = @intCast(p_idx),
                    .num_parts = n_parts,
                    .slot_idx = c_idx,
                };
                if (use_pq) {
                    self.pq_queue[self.pq_tail] = task;
                    self.pq_tail = (self.pq_tail + 1) % MAX_PREFETCH_QUEUE;
                    self.pq_count += 1;
                } else {
                    self.queue[self.q_tail] = task;
                    self.q_tail = (self.q_tail + 1) % MAX_PREFETCH_QUEUE;
                    self.q_count += 1;
                }
            }
            enqueued_any = true;
            enqueued_cold += 1;
        }
        if (enqueued_any) self.cond.broadcast();
    }

    /// Records an empirical access for `flat` and periodically ages counts (`>> 1` every 65536 accesses)
    /// so LFU admission adapts smoothly across domain shifts while blocking 1-hit wonders.
    /// Must be called with `self.mu` held.
    fn recordExpertAccessLocked(self: *TierBank, flat: usize) u64 {
        var h: u64 = 1;
        if (flat < self.raw_hist.len) {
            self.raw_hist[flat] += 1;
        }
        if (flat < self.expert_hist.len) {
            self.expert_hist[flat] += 1;
            h = self.expert_hist[flat];
        }
        if (self.cfg.lfu_admission) {
            self.aging_counter += 1;
            if ((self.aging_counter & 0xFFFF) == 0) {
                for (self.expert_hist) |*v| v.* >>= 1;
                for (self.tier1_slots) |*sl| {
                    if (sl.occupied and sl.access_count > 1) {
                        sl.access_count >>= 1;
                    }
                }
                if (flat < self.expert_hist.len) h = @max(@as(u64, 1), self.expert_hist[flat]);
            }
        }
        return h;
    }

    /// Promotes matching in-queue prefetch stripes to the urgent queue and cancels all unstarted
    /// mispredicted/stale prefetch stripes so NVMe bandwidth is never wasted on wrong lookahead.
    /// Must be called with `self.mu` held.
    fn cancelOrPromotePrefetchesLocked(self: *TierBank, layer: u16, needed_experts: []const u16) bool {
        if (!self.cfg.prio_io or self.pq_count == 0) return false;
        var needed_mask: [constants.NUM_EXPERTS]bool = @splat(false);
        for (needed_experts) |eid| {
            if (eid < needed_mask.len) needed_mask[eid] = true;
        }
        const n = self.pq_count;
        var promoted_any = false;
        for (0..n) |_| {
            const task = self.pq_queue[self.pq_head];
            self.pq_head = (self.pq_head + 1) % MAX_PREFETCH_QUEUE;
            self.pq_count -= 1;

            const is_needed = (task.key.layer == layer) and (task.key.expert < needed_mask.len) and needed_mask[task.key.expert];
            if (is_needed and self.q_count < MAX_PREFETCH_QUEUE) {
                self.queue[self.q_tail] = task;
                self.q_tail = (self.q_tail + 1) % MAX_PREFETCH_QUEUE;
                self.q_count += 1;
                promoted_any = true;
            } else {
                // Cancel unstarted speculative stripe cleanly
                if (task.target == .conveyor and task.slot_idx < self.conveyor_slots.len) {
                    const cs = &self.conveyor_slots[task.slot_idx];
                    cs.part_failed = true;
                    if (cs.pending_parts > 0) cs.pending_parts -= 1;
                    if (cs.pending_parts == 0) {
                        cs.state = .free;
                        cs.in_use = false;
                        self.cond.broadcast();
                    }
                }
            }
        }
        return promoted_any;
    }

    /// Dispatches parallel async NVMe `pread`s for KNOWN needed experts in the current layer:
    /// - When `!stream_through` (decode / small batch): reserves Tier-1 slots inside `layer` and stripes
    ///   16 MiB sub-expert chunks DIRECTLY into `tier1_slots[t_idx].host_ptr` across all 16 threads
    ///   (unless `lfu_admission` rejects a cold 1-hit wonder from evicting a hotter Tier-1 expert,
    ///   in which case it streams through Conveyor with zero eviction!).
    /// - When `stream_through` (large prefill): leaves Tier-1 untouched for hits and stripes cold misses
    ///   into `conveyor_slots` (`in_use = true`) so prefill never evicts hot decode experts!
    pub fn stageWaveAsync(self: *TierBank, layer: u16, needed_experts: []const u16, stream_through: bool) void {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.threads.items.len == 0) return;

        const n_parts = self.expertStripeParts();
        var enqueued_any = self.cancelOrPromotePrefetchesLocked(layer, needed_experts);
        for (needed_experts) |eid| {
            const key = ExpertKey{ .layer = layer, .expert = eid };
            const flat = self.flatIndexKey(key);
            if (self.expert_to_slot[flat] >= 0) continue;
            if (self.findConveyorSlotLocked(key) != null) continue;
            if (self.q_count + @as(usize, n_parts) > MAX_PREFETCH_QUEUE) break;

            const hist_cnt = if (!stream_through) self.recordExpertAccessLocked(flat) else 1;
            if (!stream_through) {
                if (self.selectTier1SlotForLayerLocked(layer)) |t_idx| {
                    const victim_hot = self.cfg.lfu_admission and
                        self.tier1_slots[t_idx].occupied and
                        hist_cnt < self.tier1_slots[t_idx].access_count;
                    if (!victim_hot) {
                        if (self.tier1_slots[t_idx].occupied) {
                            self.evictTier1SlotLocked(t_idx);
                        }
                        self.clock += 1;
                        self.stats.expert_misses += 1;
                        self.tier1_slots[t_idx].occupied = true;
                        self.tier1_slots[t_idx].loading = true;
                        self.tier1_slots[t_idx].load_failed = false;
                        self.tier1_slots[t_idx].pinned = true;
                        self.tier1_slots[t_idx].pending_parts = n_parts;
                        self.tier1_slots[t_idx].key = key;
                        self.tier1_slots[t_idx].access_count = 0; // first getOrStage sets access_count without double-counting hit
                        self.tier1_slots[t_idx].last_tick = self.clock;
                        self.expert_to_slot[flat] = @intCast(t_idx);
                        self.ledger.tier1_used_slots += 1;

                        for (0..n_parts) |p_idx| {
                            self.queue[self.q_tail] = .{
                                .key = key,
                                .target = .tier1,
                                .part_idx = @intCast(p_idx),
                                .num_parts = n_parts,
                                .slot_idx = t_idx,
                            };
                            self.q_tail = (self.q_tail + 1) % MAX_PREFETCH_QUEUE;
                            self.q_count += 1;
                        }
                        enqueued_any = true;
                        continue;
                    }
                }
            }

            if (self.allocConveyorSlotLocked()) |c_idx| {
                self.clock += 1;
                self.conveyor_slots[c_idx].state = .loading;
                self.conveyor_slots[c_idx].in_use = stream_through or self.cfg.lfu_admission;
                self.conveyor_slots[c_idx].consumed_once = false;
                self.conveyor_slots[c_idx].part_failed = false;
                self.conveyor_slots[c_idx].pending_parts = n_parts;
                self.conveyor_slots[c_idx].key = key;
                self.conveyor_slots[c_idx].last_tick = self.clock;

                for (0..n_parts) |p_idx| {
                    self.queue[self.q_tail] = .{
                        .key = key,
                        .target = .conveyor,
                        .part_idx = @intCast(p_idx),
                        .num_parts = n_parts,
                        .slot_idx = c_idx,
                    };
                    self.q_tail = (self.q_tail + 1) % MAX_PREFETCH_QUEUE;
                    self.q_count += 1;
                }
                enqueued_any = true;
            }
        }
        if (enqueued_any) self.cond.broadcast();
    }

    /// Fast non-blocking resident hit check (Tier-1 hit, or already-ready Conveyor prefetch hit when
    /// `zero_copy_conveyor_swap` is enabled), optionally pinning the slot before any wave eviction.
    pub fn tryHitAndPin(self: *TierBank, layer: u16, expert_id: u16, pin: bool) ?ExpertPtrs {
        const key = ExpertKey{ .layer = layer, .expert = expert_id };
        const flat = self.flatIndexKey(key);
        self.mu.lock();
        defer self.mu.unlock();
        const existing = self.expert_to_slot[flat];
        if (existing >= 0) {
            const t_idx: usize = @intCast(existing);
            const sl = &self.tier1_slots[t_idx];
            if (sl.occupied and !sl.loading and !sl.load_failed and
                sl.key.layer == key.layer and sl.key.expert == key.expert)
            {
                self.clock += 1;
                sl.access_count += 1;
                sl.last_tick = self.clock;
                if (pin) sl.pinned = true;
                self.stats.expert_hits += 1;
                _ = self.recordExpertAccessLocked(flat);
                return self.makeExpertPtrs(sl.host_ptr, sl.gpu_addr, true, false);
            }
        }
        if (self.cfg.zero_copy_conveyor_swap or self.cfg.raw_conveyor) {
            if (self.findConveyorSlotLocked(key)) |c_idx| {
                const cs = &self.conveyor_slots[c_idx];
                if (cs.state == .ready and !cs.in_use) {
                    const hist_cnt = self.recordExpertAccessLocked(flat);
                    self.clock += 1;
                    self.stats.prefetch_hits += 1;
                    self.stats.expert_hits += 1;
                    if (!self.cfg.raw_conveyor) {
                        if (self.selectTier1SlotForLayerLocked(layer)) |t_idx| {
                            const victim_hot = self.cfg.lfu_admission and
                                self.tier1_slots[t_idx].occupied and
                                hist_cnt < self.tier1_slots[t_idx].access_count;
                            if (!victim_hot) {
                                if (self.tier1_slots[t_idx].occupied) {
                                    self.evictTier1SlotLocked(t_idx);
                                }
                                const dst_sl = &self.tier1_slots[t_idx];
                                std.mem.swap([*]u8, &dst_sl.host_ptr, &cs.host_ptr);
                                std.mem.swap(u64, &dst_sl.gpu_addr, &cs.gpu_addr);
                                dst_sl.occupied = true;
                                dst_sl.loading = false;
                                dst_sl.load_failed = false;
                                dst_sl.pinned = pin;
                                dst_sl.key = key;
                                dst_sl.access_count = if (self.cfg.lfu_admission) hist_cnt else 1;
                                dst_sl.last_tick = self.clock;
                                self.expert_to_slot[flat] = @intCast(t_idx);
                                self.ledger.tier1_used_slots += 1;
                                cs.in_use = false;
                                cs.state = .free;
                                self.cond.broadcast();
                                return self.makeExpertPtrs(dst_sl.host_ptr, dst_sl.gpu_addr, true, true);
                            }
                        }
                    }
                    // Keep in Conveyor without evicting hotter Tier-1 resident (or raw-BF16 Conveyor stream)
                    cs.in_use = true;
                    cs.consumed_once = true;
                    cs.last_tick = self.clock;
                    return self.makeExpertPtrs(cs.host_ptr, cs.gpu_addr, false, true);
                }
            }
        }
        return null;
    }

    /// Resolves `(layer, expert_id)` from Tier-1 Bank, landed Conveyor slot, or synchronous `F_NOCACHE` read.
    pub fn getOrStage(self: *TierBank, layer: u16, expert_id: u16) !ExpertPtrs {
        return self.getOrStageWithPolicy(layer, expert_id, false);
    }

    pub fn getOrStageWithPolicy(self: *TierBank, layer: u16, expert_id: u16, stream_through: bool) !ExpertPtrs {
        const key = ExpertKey{ .layer = layer, .expert = expert_id };
        const flat = self.flatIndexKey(key);

        self.mu.lock();
        self.clock += 1;
        const now_tick = self.clock;

        // 1. Tier-1 Resident Hit (or direct-to-Tier1 async load in progress)
        const existing = self.expert_to_slot[flat];
        if (existing >= 0) {
            const t_idx: usize = @intCast(existing);
            while (self.tier1_slots[t_idx].loading) {
                self.cond.wait(&self.mu);
            }
            if (self.tier1_slots[t_idx].occupied and !self.tier1_slots[t_idx].load_failed and
                self.tier1_slots[t_idx].key.layer == key.layer and self.tier1_slots[t_idx].key.expert == key.expert)
            {
                const sl = &self.tier1_slots[t_idx];
                if (sl.access_count == 0) {
                    // Completed direct-to-Tier1 async stageWaveAsync load (miss already counted at enqueue)
                    sl.access_count = if (self.cfg.lfu_admission and flat < self.expert_hist.len)
                        @max(@as(u64, 1), self.expert_hist[flat])
                    else
                        1;
                    sl.pinned = false;
                } else {
                    self.stats.expert_hits += 1;
                    sl.access_count += 1;
                }
                sl.last_tick = now_tick;
                const ptrs = self.makeExpertPtrs(sl.host_ptr, sl.gpu_addr, true, false);
                self.mu.unlock();
                return ptrs;
            }
        }

        // 2. Check Conveyor (already prefetched or stream-through in-flight)
        if (self.findConveyorSlotLocked(key)) |c_idx| {
            while (self.conveyor_slots[c_idx].state == .loading) {
                self.cond.wait(&self.mu);
            }
            if (self.conveyor_slots[c_idx].state == .ready) {
                const cs = &self.conveyor_slots[c_idx];
                if (stream_through or (self.cfg.lfu_admission and cs.in_use)) {
                    // Prefill or LFU-rejected stream-through: execute directly from Conveyor GPU address without evicting Tier-1!
                    if (!cs.consumed_once) {
                        cs.consumed_once = true;
                        self.stats.expert_misses += 1;
                    } else {
                        self.stats.expert_hits += 1;
                    }
                    cs.in_use = true;
                    cs.last_tick = now_tick;
                    const ptrs = self.makeExpertPtrs(cs.host_ptr, cs.gpu_addr, false, true);
                    self.mu.unlock();
                    return ptrs;
                }

                self.stats.prefetch_hits += 1;
                self.stats.expert_hits += 1;
                const hist_cnt = self.recordExpertAccessLocked(flat);
                if (self.cfg.raw_conveyor) {
                    cs.in_use = true;
                    cs.consumed_once = true;
                    cs.last_tick = now_tick;
                    const ptrs = self.makeExpertPtrs(cs.host_ptr, cs.gpu_addr, false, true);
                    self.mu.unlock();
                    return ptrs;
                }
                if (self.selectTier1SlotForLayerLocked(layer)) |t_idx| {
                    const victim_hot = self.cfg.lfu_admission and
                        self.tier1_slots[t_idx].occupied and
                        hist_cnt < self.tier1_slots[t_idx].access_count;
                    if (victim_hot) {
                        cs.in_use = true;
                        cs.consumed_once = true;
                        cs.last_tick = now_tick;
                        const ptrs = self.makeExpertPtrs(cs.host_ptr, cs.gpu_addr, false, true);
                        self.mu.unlock();
                        return ptrs;
                    }
                    if (self.tier1_slots[t_idx].occupied) {
                        self.evictTier1SlotLocked(t_idx);
                    }
                    if (self.cfg.zero_copy_conveyor_swap and !cs.in_use) {
                        // O(1) 5ns zero-copy pointer swap (both buffers are equal-size storageModeShared in residency set)
                        const dst_sl = &self.tier1_slots[t_idx];
                        std.mem.swap([*]u8, &dst_sl.host_ptr, &cs.host_ptr);
                        std.mem.swap(u64, &dst_sl.gpu_addr, &cs.gpu_addr);
                        dst_sl.occupied = true;
                        dst_sl.loading = false;
                        dst_sl.load_failed = false;
                        dst_sl.pinned = false;
                        dst_sl.key = key;
                        dst_sl.access_count = if (self.cfg.lfu_admission) hist_cnt else 1;
                        dst_sl.last_tick = now_tick;
                        self.expert_to_slot[flat] = @intCast(t_idx);
                        self.ledger.tier1_used_slots += 1;
                        cs.in_use = false;
                        cs.state = .free;
                        self.cond.broadcast();
                        const ptrs = self.makeExpertPtrs(dst_sl.host_ptr, dst_sl.gpu_addr, true, true);
                        self.mu.unlock();
                        return ptrs;
                    }
                    // Reserve both slots and unlock `self.mu` during 96 MiB memcpy so storage threads never stall!
                    self.tier1_slots[t_idx].occupied = true;
                    self.tier1_slots[t_idx].loading = true;
                    self.tier1_slots[t_idx].pinned = true;
                    self.tier1_slots[t_idx].key = key;
                    self.conveyor_slots[c_idx].in_use = true;
                    const dst_ptr = self.tier1_slots[t_idx].host_ptr;
                    const dst_gpu = self.tier1_slots[t_idx].gpu_addr;
                    const src_ptr = self.conveyor_slots[c_idx].host_ptr;
                    self.mu.unlock();

                    @memcpy(dst_ptr[0..self.expert_bytes], src_ptr[0..self.expert_bytes]);

                    self.mu.lock();
                    const dst_sl = &self.tier1_slots[t_idx];
                    dst_sl.loading = false;
                    dst_sl.pinned = false;
                    dst_sl.access_count = 1;
                    dst_sl.last_tick = now_tick;
                    self.expert_to_slot[flat] = @intCast(t_idx);
                    self.ledger.tier1_used_slots += 1;
                    self.conveyor_slots[c_idx].in_use = false;
                    self.conveyor_slots[c_idx].state = .free;
                    self.cond.broadcast();
                    const ptrs = self.makeExpertPtrs(dst_ptr, dst_gpu, true, true);
                    self.mu.unlock();
                    return ptrs;
                } else {
                    cs.in_use = true;
                    cs.last_tick = now_tick;
                    const ptrs = self.makeExpertPtrs(cs.host_ptr, cs.gpu_addr, false, true);
                    self.mu.unlock();
                    return ptrs;
                }
            }
            self.conveyor_slots[c_idx].in_use = false;
            self.conveyor_slots[c_idx].state = .free;
        }

        // 3. Cache & Conveyor Miss -> synchronous F_NOCACHE pread
        self.stats.expert_misses += 1;
        const target_tier1 = if (stream_through) null else self.selectTier1SlotForLayerLocked(layer);
        var staging_conv: ?usize = null;
        var dst_host: [*]u8 = undefined;
        var dst_gpu: u64 = 0;

        if (target_tier1) |t_idx| {
            if (self.tier1_slots[t_idx].occupied) {
                self.evictTier1SlotLocked(t_idx);
            }
            self.tier1_slots[t_idx].occupied = true;
            self.tier1_slots[t_idx].loading = true;
            self.tier1_slots[t_idx].pinned = true;
            self.tier1_slots[t_idx].key = key;
            dst_host = self.tier1_slots[t_idx].host_ptr;
            dst_gpu = self.tier1_slots[t_idx].gpu_addr;
        } else if (self.allocConveyorSlotLocked()) |c_idx| {
            staging_conv = c_idx;
            self.conveyor_slots[c_idx].state = .loading;
            self.conveyor_slots[c_idx].in_use = true;
            self.conveyor_slots[c_idx].consumed_once = true;
            self.conveyor_slots[c_idx].key = key;
            dst_host = self.conveyor_slots[c_idx].host_ptr;
            dst_gpu = self.conveyor_slots[c_idx].gpu_addr;
        } else if (self.selectTier1SlotForLayerLocked(layer) orelse self.selectAnyTier1SlotGlobalLocked()) |fallback_t| {
            // Fallback if all conveyor slots are pinned in-use during stream_through
            if (self.tier1_slots[fallback_t].occupied) {
                self.evictTier1SlotLocked(fallback_t);
            }
            self.tier1_slots[fallback_t].occupied = true;
            self.tier1_slots[fallback_t].loading = true;
            self.tier1_slots[fallback_t].pinned = true;
            self.tier1_slots[fallback_t].key = key;
            dst_host = self.tier1_slots[fallback_t].host_ptr;
            dst_gpu = self.tier1_slots[fallback_t].gpu_addr;
            self.mu.unlock();

            const bounce_fb = safetensors.getOrAllocThreadBounceBuf() orelse return error.OutOfMemory;
            self.readExpertFromStore(key, dst_host, bounce_fb) catch |err| {
                self.mu.lock();
                self.tier1_slots[fallback_t].occupied = false;
                self.tier1_slots[fallback_t].loading = false;
                self.tier1_slots[fallback_t].pinned = false;
                self.cond.broadcast();
                self.mu.unlock();
                return err;
            };
            self.mu.lock();
            self.stats.ssd_bytes_read += self.expert_bytes;
            const sl = &self.tier1_slots[fallback_t];
            sl.loading = false;
            sl.pinned = false;
            sl.access_count = 1;
            sl.last_tick = now_tick;
            self.expert_to_slot[flat] = @intCast(fallback_t);
            self.ledger.tier1_used_slots += 1;
            self.cond.broadcast();
            const ptrs = self.makeExpertPtrs(sl.host_ptr, sl.gpu_addr, true, false);
            self.mu.unlock();
            return ptrs;
        } else {
            self.mu.unlock();
            return error.NoAvailableStagingSlot;
        }
        self.mu.unlock();

        const bounce = safetensors.getOrAllocThreadBounceBuf() orelse return error.OutOfMemory;
        const read_res = if (staging_conv != null and self.cfg.raw_conveyor)
            self.readRawExpertFromStore(key, dst_host, bounce)
        else
            self.readExpertFromStore(key, dst_host, bounce);
        read_res catch |err| {
            self.mu.lock();
            if (target_tier1) |t_idx| {
                self.tier1_slots[t_idx].occupied = false;
                self.tier1_slots[t_idx].loading = false;
                self.tier1_slots[t_idx].pinned = false;
            }
            if (staging_conv) |c_idx| {
                self.conveyor_slots[c_idx].in_use = false;
                self.conveyor_slots[c_idx].state = .free;
            }
            self.cond.broadcast();
            self.mu.unlock();
            return err;
        };

        self.mu.lock();
        self.stats.ssd_bytes_read += self.expert_bytes;
        if (target_tier1) |t_idx| {
            const sl = &self.tier1_slots[t_idx];
            sl.loading = false;
            sl.pinned = false;
            sl.access_count = 1;
            sl.last_tick = now_tick;
            self.expert_to_slot[flat] = @intCast(t_idx);
            self.ledger.tier1_used_slots += 1;
            self.cond.broadcast();
            const ptrs = self.makeExpertPtrs(sl.host_ptr, sl.gpu_addr, true, false);
            self.mu.unlock();
            return ptrs;
        } else {
            const c_idx = staging_conv.?;
            self.conveyor_slots[c_idx].state = .ready;
            self.conveyor_slots[c_idx].last_tick = now_tick;
            self.cond.broadcast();
            const ptrs = self.makeExpertPtrs(dst_host, dst_gpu, false, true);
            self.mu.unlock();
            return ptrs;
        }
    }

    /// Samples OS memory telemetry (`vm_stat` + `AGXAccelerator` + `ps rss` + `vm.swapusage`)
    /// and shrinks Tier-1 Bank cache if footprint approaches `440 GiB` or swap rises.
    pub fn checkMemoryPressure(self: *TierBank) PressureStatus {
        const tel = self.metal_ctx.memoryTelemetry();
        const peak_proc = @max(tel.task_rss_bytes, tel.agx_in_use_system_bytes);
        const soft_limit: u64 = self.ledger.node_budget_bytes -| (4 * 1024 * 1024 * 1024);
        const under_pressure = (peak_proc > soft_limit and self.ledger.node_budget_bytes > 8 * 1024 * 1024 * 1024) or
            (tel.swap_used_bytes > 512 * 1024 * 1024);

        self.mu.lock();
        defer self.mu.unlock();
        if (under_pressure and self.effective_slot_cap > 1) {
            const new_cap = @max(@as(usize, 1), (self.effective_slot_cap * 9) / 10);
            var i: usize = new_cap;
            while (i < self.effective_slot_cap) : (i += 1) {
                if (self.tier1_slots[i].occupied and !self.tier1_slots[i].pinned and !self.tier1_slots[i].loading) {
                    self.evictTier1SlotLocked(i);
                }
            }
            self.effective_slot_cap = new_cap;
            self.stats.pressure_shrinks += 1;
        }
        return .{
            .under_pressure = under_pressure,
            .rss_bytes = tel.task_rss_bytes,
            .agx_in_use_bytes = tel.agx_in_use_system_bytes,
            .swap_used_bytes = tel.swap_used_bytes,
            .effective_slot_cap = self.effective_slot_cap,
        };
    }

    pub fn getStats(self: *TierBank) BankStats {
        self.mu.lock();
        defer self.mu.unlock();
        return self.stats;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "MemoryLedger 440 GiB and 360 GiB Metal slab cap math" {
    // Typical Rank 0 Muse-Spark-Open-816B-A42B configuration
    const l0 = try MemoryLedger.compute(
        constants.NODE_RAM_BUDGET_BYTES, // 440 GiB
        30 * 1024 * 1024 * 1024, // 30 GiB tier0
        16 * 1024 * 1024 * 1024, // 16 GiB KV
        32, // 32 conveyor slots = 3 GiB
        constants.EXPERT_TOTAL_BYTES, // 96 MiB
        constants.DEFAULT_SAFETY_MARGIN_BYTES, // 16 GiB
    );
    try std.testing.expectEqual(constants.NODE_RAM_BUDGET_BYTES, l0.node_budget_bytes);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024 * 1024), l0.conveyor_bytes);
    // 440 - 30 - 16 - 3 - 16 = 375 GiB -> clamped to 360 GiB Metal limit!
    try std.testing.expectEqual(constants.METAL_SLAB_LIMIT_BYTES, l0.tier1_budget_bytes);

    // Budget overflow must return MemoryBudgetExceeded
    try std.testing.expectError(error.MemoryBudgetExceeded, MemoryLedger.compute(
        64 * 1024 * 1024,
        40 * 1024 * 1024,
        30 * 1024 * 1024,
        0,
        constants.EXPERT_TOTAL_BYTES,
        0,
    ));
}

test "TierBank LFU/LRU eviction, pinning, and Conveyor prefetch" {
    const allocator = std.heap.c_allocator;
    var ctx = try metal.Context.init(null);
    defer ctx.deinit();

    // Small 1 MiB expert unit-test configuration (3 Tier-1 slots + 2 Conveyor slots)
    const gate_up_sz: usize = 512 * 1024;
    const down_sz: usize = 512 * 1024;
    const exp_sz: usize = gate_up_sz + down_sz;

    const bank = try TierBank.init(allocator, &ctx, null, .{
        .rank = 0,
        .tier1_budget_bytes = 3 * exp_sz,
        .slab_bytes = 16 * 1024 * 1024,
        .conveyor_slots = 2,
        .expert_gate_up_bytes = gate_up_sz,
        .expert_down_bytes = down_sz,
        .num_storage_threads = 1,
        .safety_margin_bytes = 0,
        .gpu_first_touch = false,
    });
    defer bank.deinit();

    try std.testing.expectEqual(@as(usize, 3), bank.tier1_slots.len);

    // Populate 3 experts (fills Tier-1)
    _ = try bank.getOrStage(0, 0);
    _ = try bank.getOrStage(0, 1);
    _ = try bank.getOrStage(0, 2);

    // Hit expert 0 twice (freq=3), pin expert 1 (freq=1, pinned!) -> expert 2 (freq=1, unpinned) must be evicted
    _ = try bank.getOrStage(0, 0);
    _ = try bank.getOrStage(0, 0);
    try std.testing.expect(bank.setPinned(0, 1, true));

    // Insert expert 3 -> must evict expert 2!
    _ = try bank.getOrStage(0, 3);

    const stats1 = bank.getStats();
    try std.testing.expectEqual(@as(u64, 1), stats1.evictions);
    try std.testing.expectEqual(@as(u64, 2), stats1.expert_hits);
    try std.testing.expectEqual(@as(u64, 4), stats1.expert_misses);

    // Expert 1 (pinned) must still hit; expert 2 (evicted) must miss!
    const p1 = try bank.getOrStage(0, 1);
    try std.testing.expect(p1.from_tier1);
    _ = try bank.getOrStage(0, 2);
    try std.testing.expectEqual(@as(u64, 5), bank.getStats().expert_misses);

    // Prefetch layer 1 experts asynchronously into Conveyor, then fetch
    bank.prefetchLayer(1, &.{ 10, 11 });
    const p10 = try bank.getOrStage(1, 10);
    try std.testing.expect(p10.from_tier1);
    const pressure = bank.checkMemoryPressure();
    try std.testing.expect(pressure.rss_bytes > 0);
}

test "TierBank layer-stratified isolation and prefill stream-through non-eviction" {
    const allocator = std.heap.c_allocator;
    var ctx = try metal.Context.init(null);
    defer ctx.deinit();

    const gate_up_sz: usize = 256 * 1024;
    const down_sz: usize = 256 * 1024;
    const exp_sz: usize = gate_up_sz + down_sz;

    // 4 layers x 2 slots/layer = 8 Tier-1 slots + 4 Conveyor slots
    const bank = try TierBank.init(allocator, &ctx, null, .{
        .rank = 0,
        .num_layers = 4,
        .num_experts = 16,
        .experts_per_rank = 8,
        .tier1_budget_bytes = 8 * exp_sz,
        .slab_bytes = 16 * 1024 * 1024,
        .conveyor_slots = 4,
        .expert_gate_up_bytes = gate_up_sz,
        .expert_down_bytes = down_sz,
        .num_storage_threads = 2,
        .safety_margin_bytes = 0,
        .gpu_first_touch = false,
        .stratify_by_layer = true,
    });
    defer bank.deinit();

    try std.testing.expectEqual(@as(usize, 4), bank.layer_slot_start.len);
    try std.testing.expectEqual(@as(usize, 2), bank.layer_slot_end[0] - bank.layer_slot_start[0]);

    // Direct-to-Tier1 async stage on Layer 0 (experts 0, 1)
    bank.stageWaveAsync(0, &.{ 0, 1 }, false);
    const l0_e0 = try bank.getOrStageWithPolicy(0, 0, false);
    const l0_e1 = try bank.getOrStageWithPolicy(0, 1, false);
    try std.testing.expect(l0_e0.from_tier1 and l0_e1.from_tier1);

    // Thrash Layer 3 with 6 different decode misses -> MUST NEVER evict Layer 0!
    for (0..6) |k| {
        _ = try bank.getOrStageWithPolicy(3, @intCast(k), false);
    }
    try std.testing.expect(bank.tryHitAndPin(0, 0, false) != null);
    try std.testing.expect(bank.tryHitAndPin(0, 1, false) != null);

    // Prefill stream-through on Layer 0 (cold experts 2, 3, 4) -> executes from Conveyor without evicting Layer 0's (0, 1)!
    bank.stageWaveAsync(0, &.{ 2, 3, 4 }, true);
    const st2 = try bank.getOrStageWithPolicy(0, 2, true);
    const st3 = try bank.getOrStageWithPolicy(0, 3, true);
    const st4 = try bank.getOrStageWithPolicy(0, 4, true);
    try std.testing.expect(st2.from_conveyor and !st2.from_tier1);
    try std.testing.expect(st3.from_conveyor and !st3.from_tier1);
    try std.testing.expect(st4.from_conveyor and !st4.from_tier1);
    bank.releaseConveyorPins();

    // Layer 0 hot decode experts (0, 1) are STILL 100% resident in Tier-1!
    try std.testing.expect(bank.tryHitAndPin(0, 0, true) != null);
    try std.testing.expect(bank.tryHitAndPin(0, 1, true) != null);

    // Overflowing BOTH Layer 0's 2 pinned Tier-1 slots AND all 4 Conveyor slots (5 cold misses: 2,3,4,5,6)
    // must spill cleanly into an unpinned global Tier-1 slot instead of failing with NoAvailableStagingSlot!
    bank.stageWaveAsync(0, &.{ 2, 3, 4, 5, 6 }, true);
    for ([_]u16{ 2, 3, 4, 5, 6 }) |eid| {
        const ep = try bank.getOrStageWithPolicy(0, eid, true);
        try std.testing.expect(ep.gate_up_gpu != 0);
    }
    bank.releaseConveyorPins();
    _ = bank.setPinned(0, 0, false);
    _ = bank.setPinned(0, 1, false);
    try std.testing.expect(bank.tryHitAndPin(0, 0, false) != null);
    try std.testing.expect(bank.tryHitAndPin(0, 1, false) != null);
}
