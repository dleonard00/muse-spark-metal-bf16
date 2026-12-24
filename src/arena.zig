const std = @import("std");
const metal = @import("metal.zig");
const constants = @import("constants.zig");

/// Default per-slab cap: 16 GiB storageModeShared slabs (<= 360 GiB total Metal slab cap).
pub const DEFAULT_SLAB_BYTES: usize = constants.SLAB_BYTES;

/// Default GPU buffer alignment (256 bytes, optimal for Metal 4 argument table addresses).
pub const DEFAULT_ALIGN: usize = 256;

/// Apple Silicon unified-memory VM page size (16 KiB).
pub const PAGE_ALIGN: usize = constants.PAGE_SIZE_BYTES;

/// Fixed upper bound on slabs per arena (32 * 16 GiB = 512 GiB).
pub const MAX_SLABS: usize = 32;

/// Contiguous view into a shared Metal slab with both CPU pointer and GPU address.
pub const GpuSlice = struct {
    host_ptr: [*]u8,
    gpu_addr: u64,
    size: usize,

    pub const empty: GpuSlice = .{
        .host_ptr = @ptrFromInt(DEFAULT_ALIGN),
        .gpu_addr = 0,
        .size = 0,
    };

    pub inline fn isEmpty(self: GpuSlice) bool {
        return self.size == 0;
    }

    pub inline fn asBytes(self: GpuSlice) []u8 {
        if (self.size == 0) return &.{};
        return self.host_ptr[0..self.size];
    }

    pub inline fn asConstBytes(self: GpuSlice) []const u8 {
        if (self.size == 0) return &.{};
        return self.host_ptr[0..self.size];
    }

    pub inline fn asSlice(self: GpuSlice, comptime T: type) []T {
        if (self.size == 0) return &.{};
        constants.assertAlways(self.size % @sizeOf(T) == 0, "GpuSlice.asSlice size must be multiple of element size");
        constants.assertAlways(@intFromPtr(self.host_ptr) % @alignOf(T) == 0, "GpuSlice.asSlice host_ptr misaligned");
        const typed: [*]T = @ptrCast(@alignCast(self.host_ptr));
        return typed[0 .. self.size / @sizeOf(T)];
    }

    pub inline fn asConstSlice(self: GpuSlice, comptime T: type) []const T {
        if (self.size == 0) return &.{};
        constants.assertAlways(self.size % @sizeOf(T) == 0, "GpuSlice.asConstSlice size must be multiple of element size");
        constants.assertAlways(@intFromPtr(self.host_ptr) % @alignOf(T) == 0, "GpuSlice.asConstSlice host_ptr misaligned");
        const typed: [*]const T = @ptrCast(@alignCast(self.host_ptr));
        return typed[0 .. self.size / @sizeOf(T)];
    }

    pub inline fn subslice(self: GpuSlice, byte_offset: usize, byte_len: usize) GpuSlice {
        constants.assertAlways(byte_offset <= self.size and byte_len <= self.size - byte_offset, "GpuSlice.subslice out of bounds");
        if (byte_len == 0) return GpuSlice.empty;
        return .{
            .host_ptr = self.host_ptr + byte_offset,
            .gpu_addr = self.gpu_addr + @as(u64, byte_offset),
            .size = byte_len,
        };
    }
};

/// Pure-CPU dry-run planner that simulates GpuArena slab splitting and alignment.
pub const BudgetPlan = struct {
    slab_used: [MAX_SLABS]usize = @splat(0),
    num_slabs: usize = 0,
    max_slab_bytes: usize = DEFAULT_SLAB_BYTES,
    payload_bytes: usize = 0,
    alloc_count: usize = 0,

    pub fn init(max_slab_bytes: usize) BudgetPlan {
        const cap = if (max_slab_bytes == 0) DEFAULT_SLAB_BYTES else max_slab_bytes;
        constants.assertAlways(cap >= PAGE_ALIGN, "max_slab_bytes must be >= 16 KiB");
        constants.assertAlways((cap & (PAGE_ALIGN - 1)) == 0, "max_slab_bytes must be 16 KiB page-aligned");
        return .{ .max_slab_bytes = cap };
    }

    pub fn reserve(self: *BudgetPlan, bytes: usize, alignment: usize) void {
        if (bytes == 0) return;
        const al = if (alignment == 0) DEFAULT_ALIGN else alignment;
        constants.assertAlways(al != 0 and (al & (al - 1)) == 0, "BudgetPlan alignment must be power of 2");
        constants.assertAlways(al <= PAGE_ALIGN, "BudgetPlan alignment must be <= 16 KiB");
        constants.assertAlways(bytes <= self.max_slab_bytes, "Single allocation exceeds max_slab_bytes");

        if (self.num_slabs == 0) {
            self.num_slabs = 1;
            self.slab_used[0] = 0;
        }

        var cur = self.num_slabs - 1;
        var off = constants.alignUp(self.slab_used[cur], al);
        if (off + bytes > self.max_slab_bytes) {
            constants.assertAlways(self.num_slabs < MAX_SLABS, "BudgetPlan exceeded MAX_SLABS");
            cur = self.num_slabs;
            self.num_slabs += 1;
            self.slab_used[cur] = 0;
            off = 0;
        }

        self.slab_used[cur] = off + bytes;
        self.payload_bytes += bytes;
        self.alloc_count += 1;
    }

    pub fn reserveDefault(self: *BudgetPlan, bytes: usize) void {
        self.reserve(bytes, DEFAULT_ALIGN);
    }

    pub fn slabCapacity(self: *const BudgetPlan, idx: usize) usize {
        constants.assertAlways(idx < self.num_slabs, "BudgetPlan.slabCapacity index out of bounds");
        const raw = self.slab_used[idx];
        if (raw == 0) return PAGE_ALIGN;
        const rounded = constants.alignUp(raw, PAGE_ALIGN);
        return @min(rounded, self.max_slab_bytes);
    }

    pub fn totalSlabBytes(self: *const BudgetPlan) usize {
        var total: usize = 0;
        for (0..self.num_slabs) |i| {
            total += self.slabCapacity(i);
        }
        return total;
    }
};

pub const Slab = struct {
    buf: metal.Buffer,
    base_host: [*]u8,
    base_gpu: u64,
    capacity: usize,
    used: usize,
};

/// Unified-memory Metal bump arena managing 1..N `storageModeShared` slabs
/// (16 GiB slabs, <= 360 GiB total Metal limit).
pub const GpuArena = struct {
    slabs: [MAX_SLABS]Slab = undefined,
    num_slabs: usize = 0,
    cur_slab: usize = 0,
    max_slab_bytes: usize = DEFAULT_SLAB_BYTES,
    total_capacity: usize = 0,
    total_used: usize = 0,
    alloc_count: usize = 0,
    committed: bool = false,

    pub fn initFromPlan(ctx: *metal.Context, plan: *const BudgetPlan) !GpuArena {
        if (plan.totalSlabBytes() > constants.METAL_SLAB_LIMIT_BYTES) {
            return error.MetalSlabLimitExceeded;
        }
        var arena = GpuArena{
            .max_slab_bytes = plan.max_slab_bytes,
        };
        errdefer arena.deinit(ctx);

        for (0..plan.num_slabs) |i| {
            const cap = plan.slabCapacity(i);
            constants.assertAlways(cap > 0 and cap <= plan.max_slab_bytes, "Invalid planned slab capacity");
            const buf = try ctx.allocBuf(cap);
            const host = buf.contents();
            const gpu = buf.gpuAddr();
            constants.assertAlways((@intFromPtr(host) & (DEFAULT_ALIGN - 1)) == 0, "Metal slab host_ptr not 256B aligned");
            constants.assertAlways((gpu & (DEFAULT_ALIGN - 1)) == 0, "Metal slab gpu_addr not 256B aligned");

            arena.slabs[arena.num_slabs] = .{
                .buf = buf,
                .base_host = host,
                .base_gpu = gpu,
                .capacity = cap,
                .used = 0,
            };
            arena.num_slabs += 1;
            arena.total_capacity += cap;
        }
        return arena;
    }

    pub fn init(ctx: *metal.Context, total_bytes: usize, max_slab_bytes: usize) !GpuArena {
        const cap = if (max_slab_bytes == 0) DEFAULT_SLAB_BYTES else max_slab_bytes;
        constants.assertAlways(cap >= PAGE_ALIGN and (cap & (PAGE_ALIGN - 1)) == 0, "max_slab_bytes must be 16 KiB aligned");

        var plan = BudgetPlan.init(cap);
        var rem = total_bytes;
        while (rem > 0) {
            const chunk = @min(rem, cap);
            constants.assertAlways(plan.num_slabs < MAX_SLABS, "GpuArena.init exceeded MAX_SLABS");
            plan.slab_used[plan.num_slabs] = chunk;
            plan.num_slabs += 1;
            rem -= chunk;
        }
        return initFromPlan(ctx, &plan);
    }

    pub fn deinit(self: *GpuArena, ctx: *metal.Context) void {
        const had_slabs = self.num_slabs > 0;
        for (0..self.num_slabs) |i| {
            ctx.freeBuf(self.slabs[i].buf);
        }
        if (had_slabs) {
            // Immediately commit residency removal so freed temporary slabs do not
            // remain retained by Metal 4.1's MTLResidencySet while idle.
            ctx.commitResidency() catch {};
        }
        self.num_slabs = 0;
        self.cur_slab = 0;
        self.total_capacity = 0;
        self.total_used = 0;
        self.alloc_count = 0;
        self.committed = false;
    }

    /// Runs GPU-striped first-touch across all slabs so unified-memory pages distribute
    /// evenly across M5 Ultra memory controllers before CPU writes / F_NOCACHE pread.
    pub fn firstTouchStriped(self: *GpuArena, ctx: *metal.Context) !void {
        for (0..self.num_slabs) |i| {
            try ctx.firstTouchStriped(self.slabs[i].buf, 0x3F803F803F803F80 ^ @as(u64, i));
        }
    }

    pub fn alloc(self: *GpuArena, bytes: usize, alignment: usize) GpuSlice {
        if (bytes == 0) return GpuSlice.empty;

        const al = if (alignment == 0) DEFAULT_ALIGN else alignment;
        constants.assertAlways(al != 0 and (al & (al - 1)) == 0, "GpuArena.alloc alignment must be power of 2");
        constants.assertAlways(al <= PAGE_ALIGN, "GpuArena.alloc alignment must be <= 16 KiB");
        constants.assertAlways(self.num_slabs > 0, "GpuArena.alloc called on empty arena");

        while (true) {
            constants.assertAlways(self.cur_slab < self.num_slabs, "GpuArena exhausted all pre-allocated slabs");
            const slab = &self.slabs[self.cur_slab];
            const off = constants.alignUp(slab.used, al);
            if (off + bytes <= slab.capacity) {
                const host = slab.base_host + off;
                const gpu = slab.base_gpu + @as(u64, off);
                constants.assertAlways((@intFromPtr(host) & (al - 1)) == 0, "GpuArena host_ptr alignment violated");
                constants.assertAlways((gpu & (al - 1)) == 0, "GpuArena gpu_addr alignment violated");

                slab.used = off + bytes;
                self.total_used += bytes;
                self.alloc_count += 1;
                return .{
                    .host_ptr = host,
                    .gpu_addr = gpu,
                    .size = bytes,
                };
            }
            self.cur_slab += 1;
        }
    }

    pub fn allocDefault(self: *GpuArena, bytes: usize) GpuSlice {
        return self.alloc(bytes, DEFAULT_ALIGN);
    }

    pub fn commit(self: *GpuArena, ctx: *metal.Context) !void {
        try ctx.commitResidency();
        self.committed = true;
    }

    pub fn reset(self: *GpuArena) void {
        for (0..self.num_slabs) |i| {
            self.slabs[i].used = 0;
        }
        self.cur_slab = 0;
        self.total_used = 0;
        self.alloc_count = 0;
    }
};

test "BudgetPlan multi-slab splitting and alignment" {
    const cap: usize = 64 * 1024;
    var plan = BudgetPlan.init(cap);

    plan.reserve(300, 256);
    try std.testing.expectEqual(@as(usize, 1), plan.num_slabs);
    try std.testing.expectEqual(@as(usize, 300), plan.slab_used[0]);

    plan.reserve(100, 256);
    try std.testing.expectEqual(@as(usize, 512 + 100), plan.slab_used[0]);

    plan.reserve(64 * 1024, 256);
    try std.testing.expectEqual(@as(usize, 2), plan.num_slabs);
    try std.testing.expectEqual(@as(usize, 64 * 1024), plan.slab_used[1]);
    try std.testing.expectEqual(@as(usize, 16 * 1024), plan.slabCapacity(0));
    try std.testing.expectEqual(@as(usize, 64 * 1024), plan.slabCapacity(1));
    try std.testing.expectEqual(@as(usize, 80 * 1024), plan.totalSlabBytes());
}

test "GpuSlice subslice and typed views" {
    var backing: [512]u8 align(256) = @splat(0);
    const s = GpuSlice{
        .host_ptr = &backing,
        .gpu_addr = 0x1000_0000,
        .size = 512,
    };
    const f32s = s.asSlice(f32);
    try std.testing.expectEqual(@as(usize, 128), f32s.len);
    f32s[64] = 3.25;

    const sub = s.subslice(256, 256);
    try std.testing.expectEqual(@as(u64, 0x1000_0100), sub.gpu_addr);
    try std.testing.expectEqual(@as(f32, 3.25), sub.asConstSlice(f32)[0]);
    try std.testing.expect(GpuSlice.empty.isEmpty());
}
