const std = @import("std");

pub const MMContext = opaque {};
pub const MMBuffer = opaque {};
pub const MMPipeline = opaque {};
pub const MMArgTable = opaque {};

pub const MMDeviceInfo = extern struct {
    device_name: [128]u8,
    memory_size: u64,
    max_recommended_working_set_size: u64,
    max_buffer_length: u64,
    supports_metal4: u32,
    has_unified_memory: u32,

    pub fn nameSlice(self: *const MMDeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.device_name, 0);
    }
};

pub const MMCommitTiming = extern struct {
    gpu_start_ns: u64,
    gpu_end_ns: u64,
    wall_ns: u64,
    status: i32,
};

pub const MMMemoryTelemetry = extern struct {
    phys_mem_bytes: u64,
    recommended_max_working_set_bytes: u64,
    metal_allocated_bytes: u64,
    agx_alloc_system_bytes: u64,
    agx_in_use_system_bytes: u64,
    task_rss_bytes: u64,
    vm_free_bytes: u64,
    vm_active_bytes: u64,
    vm_inactive_bytes: u64,
    vm_wired_bytes: u64,
    vm_compressed_bytes: u64,
    swap_used_bytes: u64,
    swap_total_bytes: u64,
};

extern "c" fn mm_init(metallib_path: ?[*:0]const u8) ?*MMContext;
extern "c" fn mm_destroy(ctx: *MMContext) void;
extern "c" fn mm_get_device_info(ctx: ?*MMContext, out_info: *MMDeviceInfo) void;
extern "c" fn mm_get_memory_telemetry(ctx: ?*MMContext, out_tel: *MMMemoryTelemetry) void;
extern "c" fn mm_buf_alloc(ctx: *MMContext, size: usize) ?*MMBuffer;
extern "c" fn mm_buf_wrap_nocopy(ctx: *MMContext, aligned_ptr: *anyopaque, size: usize) ?*MMBuffer;
extern "c" fn mm_buf_free(ctx: *MMContext, buf: *MMBuffer) void;
extern "c" fn mm_buf_contents(buf: *const MMBuffer) ?*anyopaque;
extern "c" fn mm_buf_gpu_addr(buf: *const MMBuffer) u64;
extern "c" fn mm_buf_size(buf: *const MMBuffer) usize;
extern "c" fn mm_gpu_first_touch_striped(ctx: *MMContext, buf: *MMBuffer, seed: u64) i32;
extern "c" fn mm_residency_commit(ctx: *MMContext) i32;
extern "c" fn mm_residency_release(ctx: *MMContext) void;
extern "c" fn mm_pipeline_create(ctx: *MMContext, fn_name: [*:0]const u8) ?*MMPipeline;
extern "c" fn mm_pipeline_destroy(pipe: *MMPipeline) void;
extern "c" fn mm_pipeline_max_threads(pipe: *const MMPipeline) u32;
extern "c" fn mm_pipeline_simd_width(pipe: *const MMPipeline) u32;
extern "c" fn mm_argtable_create(ctx: *MMContext, max_buffers: u32) ?*MMArgTable;
extern "c" fn mm_argtable_destroy(at: *MMArgTable) void;
extern "c" fn mm_argtable_set_addr(at: *MMArgTable, index: u32, gpu_addr: u64) void;
extern "c" fn mm_push_constants(ctx: *MMContext, data: *const anyopaque, size: usize) u64;
extern "c" fn mm_cmd_begin(ctx: *MMContext) i32;
extern "c" fn mm_enc_begin(ctx: *MMContext) i32;
extern "c" fn mm_enc_set_pipeline(ctx: *MMContext, pipe: *MMPipeline) void;
extern "c" fn mm_enc_set_argtable(ctx: *MMContext, at: *MMArgTable) void;
extern "c" fn mm_enc_set_tg_mem(ctx: *MMContext, bytes: usize, index: u32) void;
extern "c" fn mm_enc_barrier(ctx: *MMContext) void;
extern "c" fn mm_enc_dispatch_tg(ctx: *MMContext, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void;
extern "c" fn mm_enc_dispatch_tg_indirect(ctx: *MMContext, indirect_gpu_addr: u64, tx: u32, ty: u32, tz: u32) void;
extern "c" fn mm_enc_dispatch_threads(ctx: *MMContext, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void;
extern "c" fn mm_enc_copy_buf(ctx: *MMContext, src: *MMBuffer, src_off: usize, dst: *MMBuffer, dst_off: usize, size: usize) void;
extern "c" fn mm_enc_end(ctx: *MMContext) void;
extern "c" fn mm_cmd_submit_and_wait(ctx: *MMContext, timing: ?*MMCommitTiming) i32;
extern "c" fn mm_cmd_submit_async(ctx: *MMContext) u64;
extern "c" fn mm_cmd_wait_ticket(ctx: *MMContext, ticket: u64) i32;
extern "c" fn mm_set_qos_interactive() void;

pub fn setQosInteractive() void {
    mm_set_qos_interactive();
}

pub fn sampleSystemMemory() MMMemoryTelemetry {
    var tel: MMMemoryTelemetry = undefined;
    mm_get_memory_telemetry(null, &tel);
    return tel;
}

pub const Context = struct {
    ptr: *MMContext,

    pub fn init(metallib_path: ?[:0]const u8) !Context {
        const p_arg: ?[*:0]const u8 = if (metallib_path) |p| p.ptr else null;
        const p = mm_init(p_arg) orelse return error.MetalInitFailed;
        return .{ .ptr = p };
    }

    pub fn deinit(self: *Context) void {
        mm_destroy(self.ptr);
    }

    pub fn deviceInfo(self: *const Context) MMDeviceInfo {
        var info: MMDeviceInfo = undefined;
        mm_get_device_info(self.ptr, &info);
        return info;
    }

    pub fn memoryTelemetry(self: *const Context) MMMemoryTelemetry {
        var tel: MMMemoryTelemetry = undefined;
        mm_get_memory_telemetry(self.ptr, &tel);
        return tel;
    }

    pub fn allocBuf(self: *Context, size: usize) !Buffer {
        const p = mm_buf_alloc(self.ptr, size) orelse return error.MetalAllocFailed;
        return .{ .ptr = p };
    }

    pub fn wrapNoCopy(self: *Context, aligned_ptr: *anyopaque, size: usize) !Buffer {
        const p = mm_buf_wrap_nocopy(self.ptr, aligned_ptr, size) orelse return error.MetalWrapFailed;
        return .{ .ptr = p };
    }

    pub fn freeBuf(self: *Context, buf: Buffer) void {
        mm_buf_free(self.ptr, buf.ptr);
    }

    pub fn firstTouchStriped(self: *Context, buf: Buffer, seed: u64) !void {
        if (mm_gpu_first_touch_striped(self.ptr, buf.ptr, seed) != 0) return error.MetalFirstTouchFailed;
    }

    pub fn commitResidency(self: *Context) !void {
        if (mm_residency_commit(self.ptr) != 0) return error.MetalResidencyFailed;
    }

    pub fn releaseResidency(self: *Context) void {
        mm_residency_release(self.ptr);
    }

    pub fn pipeline(self: *Context, name: [:0]const u8) !Pipeline {
        const p = mm_pipeline_create(self.ptr, name.ptr) orelse return error.MetalPipelineFailed;
        return .{ .ptr = p };
    }

    pub fn argTable(self: *Context, max_buffers: u32) !ArgTable {
        const p = mm_argtable_create(self.ptr, max_buffers) orelse return error.MetalArgTableFailed;
        return .{ .ptr = p };
    }

    pub fn pushConstants(self: *Context, comptime T: type, val: *const T) u64 {
        return mm_push_constants(self.ptr, @ptrCast(val), @sizeOf(T));
    }

    pub fn pushConstantsBytes(self: *Context, bytes: []const u8) u64 {
        return mm_push_constants(self.ptr, @ptrCast(bytes.ptr), bytes.len);
    }

    pub fn cmdBegin(self: *Context) !void {
        if (mm_cmd_begin(self.ptr) != 0) return error.MetalCmdBeginFailed;
    }

    pub fn encBegin(self: *Context) !void {
        if (mm_enc_begin(self.ptr) != 0) return error.MetalEncBeginFailed;
    }

    pub fn setPipeline(self: *Context, p: Pipeline) void {
        mm_enc_set_pipeline(self.ptr, p.ptr);
    }

    pub fn setArgTable(self: *Context, at: ArgTable) void {
        mm_enc_set_argtable(self.ptr, at.ptr);
    }

    pub fn setTgMem(self: *Context, bytes: usize, idx: u32) void {
        mm_enc_set_tg_mem(self.ptr, bytes, idx);
    }

    pub fn barrier(self: *Context) void {
        mm_enc_barrier(self.ptr);
    }

    pub fn dispatchTg(self: *Context, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void {
        mm_enc_dispatch_tg(self.ptr, gx, gy, gz, tx, ty, tz);
    }

    pub fn dispatchTgIndirect(self: *Context, indirect_gpu_addr: u64, tx: u32, ty: u32, tz: u32) void {
        mm_enc_dispatch_tg_indirect(self.ptr, indirect_gpu_addr, tx, ty, tz);
    }

    pub fn dispatchThreads(self: *Context, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void {
        mm_enc_dispatch_threads(self.ptr, gx, gy, gz, tx, ty, tz);
    }

    pub fn copyBuf(self: *Context, src: Buffer, src_off: usize, dst: Buffer, dst_off: usize, size: usize) void {
        mm_enc_copy_buf(self.ptr, src.ptr, src_off, dst.ptr, dst_off, size);
    }

    pub fn encEnd(self: *Context) void {
        mm_enc_end(self.ptr);
    }

    pub fn submitAndWait(self: *Context) !MMCommitTiming {
        var timing: MMCommitTiming = undefined;
        if (mm_cmd_submit_and_wait(self.ptr, &timing) != 0) return error.MetalCommitFailed;
        return timing;
    }

    pub fn submitAndWaitFast(self: *Context) !void {
        if (mm_cmd_submit_and_wait(self.ptr, null) != 0) return error.MetalCommitFailed;
    }

    pub fn submitAsync(self: *Context) u64 {
        return mm_cmd_submit_async(self.ptr);
    }

    pub fn waitTicket(self: *Context, ticket: u64) !void {
        if (mm_cmd_wait_ticket(self.ptr, ticket) != 0) return error.MetalWaitFailed;
    }
};

pub const Buffer = struct {
    ptr: *MMBuffer,

    pub fn contents(self: Buffer) [*]u8 {
        return @ptrCast(mm_buf_contents(self.ptr).?);
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const bytes = mm_buf_size(self.ptr);
        const raw: [*]T = @ptrCast(@alignCast(mm_buf_contents(self.ptr).?));
        return raw[0 .. bytes / @sizeOf(T)];
    }

    pub fn gpuAddr(self: Buffer) u64 {
        return mm_buf_gpu_addr(self.ptr);
    }

    pub fn size(self: Buffer) usize {
        return mm_buf_size(self.ptr);
    }
};

pub const Pipeline = struct {
    ptr: *MMPipeline,

    pub fn deinit(self: Pipeline) void {
        mm_pipeline_destroy(self.ptr);
    }

    pub fn maxThreads(self: Pipeline) u32 {
        return mm_pipeline_max_threads(self.ptr);
    }

    pub fn simdWidth(self: Pipeline) u32 {
        return mm_pipeline_simd_width(self.ptr);
    }
};

pub const ArgTable = struct {
    ptr: *MMArgTable,

    pub fn deinit(self: ArgTable) void {
        mm_argtable_destroy(self.ptr);
    }

    pub fn setAddr(self: ArgTable, index: u32, addr: u64) void {
        mm_argtable_set_addr(self.ptr, index, addr);
    }
};

test "metal telemetry and device info" {
    var ctx = try Context.init(null);
    defer ctx.deinit();
    const info = ctx.deviceInfo();
    try std.testing.expect(info.memory_size > 0);
    try std.testing.expect(info.supports_metal4 == 1);
    const tel = ctx.memoryTelemetry();
    try std.testing.expect(tel.phys_mem_bytes == info.memory_size);
    try std.testing.expect(tel.task_rss_bytes > 0);
}
