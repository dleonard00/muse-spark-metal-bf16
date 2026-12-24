const std = @import("std");

pub const RdmaContext = opaque {};

pub const RDMA_OK: i32 = 0;
pub const RDMA_ERR_INVALID: i32 = -1;
pub const RDMA_ERR_TIMEOUT: i32 = -2;
pub const RDMA_ERR_WC: i32 = -3;
pub const RDMA_ERR_PEER_DISCONNECTED: i32 = -4;
pub const RDMA_ERR_IO: i32 = -5;

pub const RdmaDeviceInfo = extern struct {
    name: [64]u8,
    ipv4: [32]u8,
    node_guid: u64,
    port_state: u32,
    active_mtu: u32,
    sgid_index: i32,
    has_ipv4_gid: u8,
    is_active: u8,

    pub fn nameSlice(self: *const RdmaDeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }

    pub fn ipv4Slice(self: *const RdmaDeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.ipv4, 0);
    }
};

pub const MAX_RAILS: usize = 4;

pub const RdmaStats = extern struct {
    per_rail_bytes_sent: [MAX_RAILS]u64,
    per_rail_bytes_recv: [MAX_RAILS]u64,
    rdma_allreduce_ops: u64,
    rdma_allreduce_ns_total: u64,
    rdma_barrier_ops: u64,
    timeouts: u64,

    pub fn allreduceMsTotal(self: RdmaStats) f64 {
        return @as(f64, @floatFromInt(self.rdma_allreduce_ns_total)) / 1_000_000.0;
    }
};

pub const RdmaError = error{
    RdmaInitFailed,
    RdmaTimeout,
    RdmaPeerDisconnected,
    RdmaWorkCompletionError,
    RdmaIoError,
    RdmaInvalidArgs,
};

pub const PeerDeadCb = *const fn (user_arg: ?*anyopaque) callconv(.c) void;

extern "c" fn rdma_discover_devices(out_devs: [*]RdmaDeviceInfo, max_devs: i32) i32;
extern "c" fn rdma_init(
    rank_id: i32,
    world_size: i32,
    bind_or_peer_ip: [*:0]const u8,
    port: u16,
    dev0: ?[*:0]const u8,
    dev1: ?[*:0]const u8,
) ?*RdmaContext;
extern "c" fn rdma_destroy(ctx: *RdmaContext) void;
extern "c" fn rdma_rank(ctx: *const RdmaContext) i32;
extern "c" fn rdma_num_rails(ctx: *const RdmaContext) i32;
extern "c" fn rdma_rail_name(ctx: *const RdmaContext, rail_idx: i32) [*:0]const u8;
extern "c" fn rdma_set_poll_timeout_ms(ctx: *RdmaContext, timeout_ms: u32) void;
extern "c" fn rdma_is_peer_alive(ctx: *const RdmaContext) i32;
extern "c" fn rdma_set_peer_dead_cb(ctx: *RdmaContext, cb: ?PeerDeadCb, user_arg: ?*anyopaque) void;
extern "c" fn rdma_get_stats(ctx: *const RdmaContext, out_stats: *RdmaStats) void;
extern "c" fn rdma_reset_stats(ctx: *RdmaContext) void;
extern "c" fn rdma_send_buf(ctx: *RdmaContext) ?*anyopaque;
extern "c" fn rdma_recv_buf(ctx: *RdmaContext) ?*anyopaque;
extern "c" fn rdma_slot_bytes(ctx: *const RdmaContext) usize;
extern "c" fn rdma_stream_max_bytes(ctx: *const RdmaContext) usize;
extern "c" fn rdma_stream_begin_dual(ctx: *RdmaContext, nbytes0: usize, nbytes1: usize) i32;
extern "c" fn rdma_stream_repost_recv(ctx: *RdmaContext, slot: i32) i32;
extern "c" fn rdma_stream_allreduce_sum_f32(ctx: *RdmaContext, slot: i32, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) i32;
extern "c" fn rdma_stream_allreduce_sum_bf16(ctx: *RdmaContext, slot: i32, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) i32;
extern "c" fn rdma_barrier(ctx: *RdmaContext) i32;
extern "c" fn rdma_exchange(ctx: *RdmaContext, send_ptr: *const anyopaque, recv_ptr: *anyopaque, nbytes: usize) i32;
extern "c" fn rdma_allreduce_sum_bf16(ctx: *RdmaContext, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) i32;
extern "c" fn rdma_allreduce_sum_f32(ctx: *RdmaContext, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) i32;
extern "c" fn rdma_allgather(ctx: *RdmaContext, in_ptr: *const anyopaque, out_ptr: *anyopaque, bytes_per_rank: usize) i32;
extern "c" fn rdma_allgather_interleave_bf16(ctx: *RdmaContext, in_ptr: [*]const u16, out_ptr: [*]u16, num_rows: usize, half_cols: usize) i32;
extern "c" fn rdma_broadcast(ctx: *RdmaContext, buf_ptr: *anyopaque, nbytes: usize, root_rank: i32) i32;
extern "c" fn rdma_ctrl_broadcast(ctx: *RdmaContext, buf_ptr: *anyopaque, nbytes: usize) i32;

fn mapRc(rc: i32) RdmaError!void {
    return switch (rc) {
        RDMA_OK => {},
        RDMA_ERR_TIMEOUT => error.RdmaTimeout,
        RDMA_ERR_PEER_DISCONNECTED => error.RdmaPeerDisconnected,
        RDMA_ERR_WC => error.RdmaWorkCompletionError,
        RDMA_ERR_INVALID => error.RdmaInvalidArgs,
        else => error.RdmaIoError,
    };
}

pub fn discoverDevices(buf: []RdmaDeviceInfo) ![]RdmaDeviceInfo {
    const n = rdma_discover_devices(buf.ptr, @intCast(buf.len));
    if (n < 0) return error.RdmaIoError;
    return buf[0..@intCast(n)];
}

pub const Rdma = struct {
    ptr: *RdmaContext,

    pub fn init(
        rank_id: i32,
        world_size: i32,
        ip: [:0]const u8,
        port: u16,
        dev0: ?[:0]const u8,
        dev1: ?[:0]const u8,
    ) !Rdma {
        const d0_ptr: ?[*:0]const u8 = if (dev0) |d| d.ptr else null;
        const d1_ptr: ?[*:0]const u8 = if (dev1) |d| d.ptr else null;
        const p = rdma_init(rank_id, world_size, ip.ptr, port, d0_ptr, d1_ptr) orelse return error.RdmaInitFailed;
        return .{ .ptr = p };
    }

    pub fn deinit(self: *Rdma) void {
        rdma_destroy(self.ptr);
    }

    pub fn getRank(self: *const Rdma) i32 {
        return rdma_rank(self.ptr);
    }

    pub fn numRails(self: *const Rdma) i32 {
        return rdma_num_rails(self.ptr);
    }

    pub fn railName(self: *const Rdma, idx: i32) []const u8 {
        return std.mem.span(rdma_rail_name(self.ptr, idx));
    }

    pub fn setPollTimeoutMs(self: *Rdma, timeout_ms: u32) void {
        rdma_set_poll_timeout_ms(self.ptr, timeout_ms);
    }

    pub fn isPeerAlive(self: *const Rdma) bool {
        return rdma_is_peer_alive(self.ptr) != 0;
    }

    pub fn setPeerDeadCb(self: *Rdma, cb: ?PeerDeadCb, user_arg: ?*anyopaque) void {
        rdma_set_peer_dead_cb(self.ptr, cb, user_arg);
    }

    pub fn getStats(self: *const Rdma) RdmaStats {
        var st: RdmaStats = undefined;
        rdma_get_stats(self.ptr, &st);
        return st;
    }

    pub fn resetStats(self: *Rdma) void {
        rdma_reset_stats(self.ptr);
    }

    pub fn sendBufPtr(self: *Rdma) *anyopaque {
        return rdma_send_buf(self.ptr).?;
    }

    pub fn recvBufPtr(self: *Rdma) *anyopaque {
        return rdma_recv_buf(self.ptr).?;
    }

    pub fn slotBytes(self: *const Rdma) usize {
        return rdma_slot_bytes(self.ptr);
    }

    pub fn streamMaxBytes(self: *const Rdma) usize {
        return rdma_stream_max_bytes(self.ptr);
    }

    pub fn streamBeginDual(self: *Rdma, nbytes0: usize, nbytes1: usize) RdmaError!void {
        try mapRc(rdma_stream_begin_dual(self.ptr, nbytes0, nbytes1));
    }

    pub fn streamRepostRecv(self: *Rdma, slot: i32) RdmaError!void {
        try mapRc(rdma_stream_repost_recv(self.ptr, slot));
    }

    pub fn streamAllReduceSumF32(self: *Rdma, slot: i32, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) RdmaError!void {
        try mapRc(rdma_stream_allreduce_sum_f32(self.ptr, slot, in_ptr, out_ptr, count));
    }

    pub fn streamAllReduceSumBf16(self: *Rdma, slot: i32, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) RdmaError!void {
        try mapRc(rdma_stream_allreduce_sum_bf16(self.ptr, slot, in_ptr, out_ptr, count));
    }

    pub fn barrier(self: *Rdma) RdmaError!void {
        try mapRc(rdma_barrier(self.ptr));
    }

    pub fn exchange(self: *Rdma, send_ptr: *const anyopaque, recv_ptr: *anyopaque, nbytes: usize) RdmaError!void {
        try mapRc(rdma_exchange(self.ptr, send_ptr, recv_ptr, nbytes));
    }

    pub fn allReduceSumBf16(self: *Rdma, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) RdmaError!void {
        try mapRc(rdma_allreduce_sum_bf16(self.ptr, in_ptr, out_ptr, count));
    }

    pub fn allReduceSumF32(self: *Rdma, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) RdmaError!void {
        try mapRc(rdma_allreduce_sum_f32(self.ptr, in_ptr, out_ptr, count));
    }

    pub fn allGather(self: *Rdma, in_ptr: *const anyopaque, out_ptr: *anyopaque, bytes_per_rank: usize) RdmaError!void {
        try mapRc(rdma_allgather(self.ptr, in_ptr, out_ptr, bytes_per_rank));
    }

    pub fn allGatherInterleaveBf16(self: *Rdma, in_ptr: [*]const u16, out_ptr: [*]u16, num_rows: usize, half_cols: usize) RdmaError!void {
        try mapRc(rdma_allgather_interleave_bf16(self.ptr, in_ptr, out_ptr, num_rows, half_cols));
    }

    pub fn broadcast(self: *Rdma, buf_ptr: *anyopaque, nbytes: usize, root_rank: i32) RdmaError!void {
        try mapRc(rdma_broadcast(self.ptr, buf_ptr, nbytes, root_rank));
    }

    pub fn ctrlBroadcast(self: *Rdma, buf_ptr: *anyopaque, nbytes: usize) RdmaError!void {
        try mapRc(rdma_ctrl_broadcast(self.ptr, buf_ptr, nbytes));
    }
};

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "rdma_discover_devices queries local librdma.dylib cleanly" {
    var devs: [16]RdmaDeviceInfo = undefined;
    const found = try discoverDevices(&devs);
    // On Mac Studio with rdma_ctl enabled, we expect >= 0 devices and valid names
    for (found) |d| {
        try std.testing.expect(d.nameSlice().len > 0);
    }
}

test "rdma_init rank 0 accept times out cleanly without hanging when no peer connects" {
    var devs: [16]RdmaDeviceInfo = undefined;
    const found = try discoverDevices(&devs);
    var active_cnt: usize = 0;
    for (found) |d| {
        if (d.is_active != 0 and d.has_ipv4_gid != 0) active_cnt += 1;
    }
    if (active_cnt == 0) return;

    _ = setenv("RDMA_BOOTSTRAP_TIMEOUT_MS", "250", 1);
    defer _ = unsetenv("RDMA_BOOTSTRAP_TIMEOUT_MS");

    var ts0: std.c.timespec = undefined;
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
    const res = Rdma.init(0, 2, "127.0.0.1", 52699, "auto", "auto");
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);

    try std.testing.expectError(error.RdmaInitFailed, res);
    const elapsed_ms: i64 = (ts1.sec - ts0.sec) * 1000 + @divTrunc(ts1.nsec - ts0.nsec, 1_000_000);
    // Must time out promptly (~250ms) and well under 5 seconds (proving no indefinite accept() hang).
    try std.testing.expect(elapsed_ms >= 200 and elapsed_ms < 5000);
}
