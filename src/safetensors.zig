const std = @import("std");
const constants = @import("constants.zig");

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, nbyte: usize, offset: i64) isize;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn posix_memalign(memptr: *?*anyopaque, alignment: usize, size: usize) c_int;
extern "c" fn free(ptr: ?*anyopaque) void;
extern "c" fn __error() *c_int;

const O_RDONLY: c_int = 0;
const F_RDAHEAD: c_int = 45; // macOS Darwin: disable kernel speculative read-ahead
const F_NOCACHE: c_int = 48; // macOS Darwin: bypass UBC file cache
const SEEK_END: c_int = 2;
const EINTR: c_int = 4;

const PAGE_SIZE: usize = constants.PAGE_SIZE_BYTES; // 16 KiB on Apple Silicon
const MAX_PREAD_CHUNK: usize = 256 * 1024 * 1024;
const DEFAULT_BOUNCE_BYTES: usize = 8 * 1024 * 1024; // 8 MiB (16 KiB aligned; maximizes APFS F_NOCACHE NVMe BW)
const DIRECT_ROW_PREAD_MIN_BYTES: usize = 64 * 1024;

pub const MAX_DIMS: usize = 8;

pub const DType = enum {
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F64,
    BOOL,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "BF16")) return .BF16;
        if (std.mem.eql(u8, s, "F32")) return .F32;
        if (std.mem.eql(u8, s, "F16")) return .F16;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .F8_E4M3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .F8_E5M2;
        if (std.mem.eql(u8, s, "U8")) return .U8;
        if (std.mem.eql(u8, s, "I8")) return .I8;
        if (std.mem.eql(u8, s, "U16")) return .U16;
        if (std.mem.eql(u8, s, "I16")) return .I16;
        if (std.mem.eql(u8, s, "U32")) return .U32;
        if (std.mem.eql(u8, s, "I32")) return .I32;
        if (std.mem.eql(u8, s, "U64")) return .U64;
        if (std.mem.eql(u8, s, "I64")) return .I64;
        if (std.mem.eql(u8, s, "F64")) return .F64;
        if (std.mem.eql(u8, s, "BOOL")) return .BOOL;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .F8_E4M3, .F8_E5M2, .U8, .I8, .BOOL => 1,
            .F16, .BF16, .U16, .I16 => 2,
            .F32, .U32, .I32 => 4,
            .F64, .U64, .I64 => 8,
        };
    }

    pub fn name(self: DType) []const u8 {
        return @tagName(self);
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    dtype: DType,
    ndim: u8,
    shape: [MAX_DIMS]usize = @splat(0),
    data_start: u64,
    data_end: u64,
    shard_idx: u32,

    pub inline fn shapeSlice(self: *const TensorInfo) []const usize {
        return self.shape[0..self.ndim];
    }

    pub inline fn nbytes(self: *const TensorInfo) usize {
        return @intCast(self.data_end - self.data_start);
    }

    pub fn numel(self: *const TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }

    pub fn rowStrideBytes(self: *const TensorInfo) usize {
        constants.assertAlways(self.ndim >= 1 and self.shape[0] > 0, "TensorInfo.rowStrideBytes requires ndim >= 1");
        const total = self.nbytes();
        constants.assertAlways(total % self.shape[0] == 0, "TensorInfo nbytes not divisible by shape[0]");
        return total / self.shape[0];
    }
};

pub const ShardFile = struct {
    fd: c_int,
    path: [:0]u8,
    data_base_offset: u64,
    file_size: u64,
    header_buf: []u8,

    pub fn deinit(self: *ShardFile, allocator: std.mem.Allocator) void {
        if (self.fd >= 0) {
            _ = close(self.fd);
            self.fd = -1;
        }
        allocator.free(self.header_buf);
        allocator.free(self.path);
    }
};

/// Thread-local 16 KiB-aligned bounce buffer for `F_NOCACHE` + `F_RDAHEAD=0` direct NVMe `pread`.
/// Guarantees every unaligned tensor offset/length is read via 16 KiB-aligned file offsets into
/// regular page-aligned CPU memory before `@memcpy` into Metal `storageModeShared` buffers.
threadlocal var tls_bounce_buf: ?[]u8 = null;
threadlocal var tls_bounce_owned: ?[*]u8 = null;

pub fn setThreadBounceBuf(buf: ?[]u8) void {
    tls_bounce_buf = buf;
}

pub fn getOrAllocThreadBounceBuf() ?[]u8 {
    if (tls_bounce_buf) |b| {
        if (b.len >= PAGE_SIZE and (@intFromPtr(b.ptr) & (PAGE_SIZE - 1)) == 0) return b;
    }
    var raw: ?*anyopaque = null;
    if (posix_memalign(&raw, PAGE_SIZE, DEFAULT_BOUNCE_BYTES) == 0) {
        if (raw) |ptr| {
            const p: [*]u8 = @ptrCast(ptr);
            tls_bounce_owned = p;
            const s = p[0..DEFAULT_BOUNCE_BYTES];
            tls_bounce_buf = s;
            return s;
        }
    }
    return null;
}

pub fn freeThreadBounceBuf() void {
    if (tls_bounce_owned) |p| {
        free(@ptrCast(p));
        tls_bounce_owned = null;
        tls_bounce_buf = null;
    }
}

fn slicesOverlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a0 = @intFromPtr(a.ptr);
    const a1 = a0 + a.len;
    const b0 = @intFromPtr(b.ptr);
    const b1 = b0 + b.len;
    return a0 < b1 and b0 < a1;
}

/// 16 KiB-aligned, `F_NOCACHE`-safe, EINTR-safe, thread-safe `pread` reading exactly `dst.len`
/// bytes starting at `file_offset`.
pub fn preadAll(fd: c_int, dst: []u8, file_offset: u64) !void {
    if (dst.len == 0) return;

    const dst_aligned = (@intFromPtr(dst.ptr) & (PAGE_SIZE - 1)) == 0;
    const off_aligned = (file_offset & (PAGE_SIZE - 1)) == 0;
    const len_aligned = (dst.len & (PAGE_SIZE - 1)) == 0;

    // If caller didn't supply a bounce buffer and read is unaligned or small, use TLS 16 KiB bounce buffer.
    if (!(dst_aligned and off_aligned and len_aligned)) {
        if (getOrAllocThreadBounceBuf()) |bounce| {
            if (!slicesOverlap(dst, bounce) and bounce.len >= 2 * PAGE_SIZE) {
                var done: usize = 0;
                while (done < dst.len) {
                    const cur_off = file_offset + done;
                    const aligned_off = cur_off & ~@as(u64, PAGE_SIZE - 1);
                    const head_skip: usize = @intCast(cur_off - aligned_off);
                    const rem = dst.len - done;
                    const max_copy = bounce.len - head_skip;
                    const copy_len = @min(rem, max_copy);
                    const need_bytes = head_skip + copy_len;
                    const aligned_want = constants.alignUp(need_bytes, PAGE_SIZE);
                    const io_want = @min(aligned_want, bounce.len);

                    var got_total: usize = 0;
                    while (got_total < need_bytes) {
                        const rc = pread(fd, bounce.ptr + got_total, io_want - got_total, @intCast(aligned_off + got_total));
                        if (rc < 0) {
                            if (__error().* == EINTR) continue;
                            return error.IoReadFailed;
                        }
                        if (rc == 0) break;
                        got_total += @intCast(rc);
                        // For F_NOCACHE aligned read, one pread returns either full io_want or up to EOF.
                        if (got_total >= need_bytes) break;
                    }
                    if (got_total < need_bytes) return error.UnexpectedEof;
                    @memcpy(dst[done .. done + copy_len], bounce[head_skip .. head_skip + copy_len]);
                    done += copy_len;
                }
                return;
            }
        }
    }

    // Fast path: aligned direct pread (or fallback if posix_memalign unavailable)
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(dst.len - done, MAX_PREAD_CHUNK);
        const off: i64 = @intCast(file_offset + done);
        const rc = pread(fd, dst.ptr + done, want, off);
        if (rc < 0) {
            if (__error().* == EINTR) continue;
            return error.IoReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

/// Reads an arbitrary range via an explicit caller-provided 16 KiB-aligned bounce buffer
/// (preferred for Storage Thread Pool workers DMAing into Metal shared buffers).
pub fn preadWithBounce(fd: c_int, dst: []u8, file_offset: u64, bounce: []u8) !void {
    constants.assertAlways(bounce.len >= 2 * PAGE_SIZE, "bounce buffer must be >= 32 KiB");
    constants.assertAlways((@intFromPtr(bounce.ptr) & (PAGE_SIZE - 1)) == 0, "bounce buffer must be 16 KiB aligned");
    const prev = tls_bounce_buf;
    tls_bounce_buf = bounce;
    defer tls_bounce_buf = prev;
    try preadAll(fd, dst, file_offset);
}

fn readWholeFile(allocator: std.mem.Allocator, path_z: [*:0]const u8) ![]u8 {
    const fd = open(path_z, O_RDONLY);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);

    const end_off = lseek(fd, 0, SEEK_END);
    if (end_off < 0) return error.IoReadFailed;
    const size: usize = @intCast(end_off);

    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    try preadAll(fd, buf, 0);
    return buf;
}

pub const SafetensorsStore = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(ShardFile) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .{},
    owned_keys: std.ArrayList([]u8) = .empty,

    pub fn openDir(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsStore {
        const idx_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors.index.json", .{dir_path}, 0);
        defer allocator.free(idx_path);

        if (readWholeFile(allocator, idx_path.ptr)) |idx_bytes| {
            defer allocator.free(idx_bytes);
            return openFromIndexBytes(allocator, dir_path, idx_bytes);
        } else |err| switch (err) {
            error.FileNotFound => {
                const single_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0);
                defer allocator.free(single_path);
                return openSingleFile(allocator, single_path);
            },
            else => return err,
        }
    }

    pub fn openSingleFile(allocator: std.mem.Allocator, file_path: []const u8) !SafetensorsStore {
        var store = SafetensorsStore{ .allocator = allocator };
        errdefer store.deinit();

        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{file_path}, 0);
        errdefer allocator.free(path_z);

        try store.addShard(path_z);
        return store;
    }

    fn openFromIndexBytes(allocator: std.mem.Allocator, dir_path: []const u8, idx_bytes: []const u8) !SafetensorsStore {
        var store = SafetensorsStore{ .allocator = allocator };
        errdefer store.deinit();

        var seen = std.StringHashMapUnmanaged(void){};
        defer seen.deinit(allocator);

        var shard_names: std.ArrayList([]const u8) = .empty;
        defer shard_names.deinit(allocator);

        var allocated_tmp: std.ArrayList([]u8) = .empty;
        defer {
            for (allocated_tmp.items) |s| allocator.free(s);
            allocated_tmp.deinit(allocator);
        }

        var scanner = std.json.Scanner.initCompleteInput(allocator, idx_bytes);
        defer scanner.deinit();

        if ((try scanner.next()) != .object_begin) return error.InvalidIndexJson;
        var found_weight_map = false;
        var expected_keys: usize = 0;

        while (true) {
            const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (tok) {
                .object_end => break,
                .string, .allocated_string => |key| {
                    defer if (tok == .allocated_string) allocator.free(key);
                    if (std.mem.eql(u8, key, "weight_map")) {
                        found_weight_map = true;
                        if ((try scanner.next()) != .object_begin) return error.InvalidIndexJson;
                        while (true) {
                            const ktok = try scanner.nextAlloc(allocator, .alloc_if_needed);
                            switch (ktok) {
                                .object_end => break,
                                .string, .allocated_string => |tname| {
                                    defer if (ktok == .allocated_string) allocator.free(tname);
                                    expected_keys += 1;
                                    const vtok = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                    const fname: []const u8 = switch (vtok) {
                                        .string => |s| s,
                                        .allocated_string => |s| blk: {
                                            try allocated_tmp.append(allocator, s);
                                            break :blk s;
                                        },
                                        else => return error.InvalidIndexJson,
                                    };
                                    const gop = try seen.getOrPut(allocator, fname);
                                    if (!gop.found_existing) {
                                        try shard_names.append(allocator, fname);
                                    }
                                },
                                else => return error.InvalidIndexJson,
                            }
                        }
                    } else {
                        try scanner.skipValue();
                    }
                },
                else => return error.InvalidIndexJson,
            }
        }

        if (!found_weight_map or shard_names.items.len == 0) return error.InvalidIndexJson;

        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);

        try store.shards.ensureTotalCapacity(allocator, shard_names.items.len);
        try store.tensors.ensureTotalCapacity(allocator, @intCast(expected_keys));

        for (shard_names.items) |fname| {
            const full_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, fname }, 0);
            errdefer allocator.free(full_path);
            try store.addShard(full_path);
        }

        constants.assertEq(usize, store.tensors.count(), expected_keys, "SafetensorsStore tensor count matches weight_map");
        return store;
    }

    pub fn addShard(self: *SafetensorsStore, owned_path_z: [:0]u8) !void {
        const fd = open(owned_path_z.ptr, O_RDONLY);
        if (fd < 0) {
            self.allocator.free(owned_path_z);
            return error.FileNotFound;
        }
        errdefer _ = close(fd);

        // Bypass macOS Unified Buffer Cache + disable speculative read-ahead.
        _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));
        _ = fcntl(fd, F_RDAHEAD, @as(c_int, 0));

        const end_off = lseek(fd, 0, SEEK_END);
        if (end_off < 8) {
            self.allocator.free(owned_path_z);
            return error.InvalidSafetensorsHeader;
        }
        const file_size: u64 = @intCast(end_off);

        var len_bytes: [8]u8 = undefined;
        try preadAll(fd, &len_bytes, 0);
        const header_len: u64 = std.mem.readInt(u64, &len_bytes, .little);
        if (header_len == 0 or header_len > 128 * 1024 * 1024 or 8 + header_len > file_size) {
            self.allocator.free(owned_path_z);
            return error.InvalidSafetensorsHeader;
        }

        const header_buf = try self.allocator.alloc(u8, @intCast(header_len));
        errdefer self.allocator.free(header_buf);
        try preadAll(fd, header_buf, 8);

        const shard_idx: u32 = @intCast(self.shards.items.len);
        const data_base_offset: u64 = 8 + header_len;
        const data_section_len: u64 = file_size - data_base_offset;

        try self.shards.append(self.allocator, .{
            .fd = fd,
            .path = owned_path_z,
            .data_base_offset = data_base_offset,
            .file_size = file_size,
            .header_buf = header_buf,
        });

        try self.parseShardHeader(shard_idx, header_buf, data_section_len);
    }

    fn parseShardHeader(self: *SafetensorsStore, shard_idx: u32, header_buf: []const u8, data_section_len: u64) !void {
        var scanner = std.json.Scanner.initCompleteInput(self.allocator, header_buf);
        defer scanner.deinit();

        if ((try scanner.next()) != .object_begin) return error.InvalidSafetensorsHeader;

        while (true) {
            const key_tok = try scanner.nextAlloc(self.allocator, .alloc_if_needed);
            const tensor_name: []const u8 = switch (key_tok) {
                .object_end => break,
                .string => |s| s,
                .allocated_string => |s| blk: {
                    try self.owned_keys.append(self.allocator, s);
                    break :blk s;
                },
                else => return error.InvalidSafetensorsHeader,
            };

            if (std.mem.eql(u8, tensor_name, "__metadata__")) {
                try scanner.skipValue();
                continue;
            }

            if ((try scanner.next()) != .object_begin) return error.InvalidSafetensorsHeader;

            var dtype_opt: ?DType = null;
            var shape: [MAX_DIMS]usize = @splat(0);
            var ndim: u8 = 0;
            var has_shape = false;
            var data_start: u64 = 0;
            var data_end: u64 = 0;
            var has_offsets = false;

            while (true) {
                const field_tok = try scanner.nextAlloc(self.allocator, .alloc_if_needed);
                const field: []const u8 = switch (field_tok) {
                    .object_end => break,
                    .string, .allocated_string => |s| s,
                    else => return error.InvalidSafetensorsHeader,
                };
                defer if (field_tok == .allocated_string) self.allocator.free(field);

                if (std.mem.eql(u8, field, "dtype")) {
                    const dt_tok = try scanner.nextAlloc(self.allocator, .alloc_if_needed);
                    const dt_str = switch (dt_tok) {
                        .string, .allocated_string => |s| s,
                        else => return error.InvalidSafetensorsHeader,
                    };
                    defer if (dt_tok == .allocated_string) self.allocator.free(dt_str);
                    dtype_opt = try DType.fromStr(dt_str);
                } else if (std.mem.eql(u8, field, "shape")) {
                    if ((try scanner.next()) != .array_begin) return error.InvalidSafetensorsHeader;
                    ndim = 0;
                    while (true) {
                        const elem_tok = try scanner.next();
                        switch (elem_tok) {
                            .array_end => break,
                            .number => |num_str| {
                                if (ndim >= MAX_DIMS) return error.TooManyDimensions;
                                shape[ndim] = try std.fmt.parseInt(usize, num_str, 10);
                                ndim += 1;
                            },
                            else => return error.InvalidSafetensorsHeader,
                        }
                    }
                    has_shape = true;
                } else if (std.mem.eql(u8, field, "data_offsets")) {
                    if ((try scanner.next()) != .array_begin) return error.InvalidSafetensorsHeader;
                    const t0 = try scanner.next();
                    const t1 = try scanner.next();
                    const tend = try scanner.next();
                    if (t0 != .number or t1 != .number or tend != .array_end) return error.InvalidSafetensorsHeader;
                    data_start = try std.fmt.parseInt(u64, t0.number, 10);
                    data_end = try std.fmt.parseInt(u64, t1.number, 10);
                    has_offsets = true;
                } else {
                    try scanner.skipValue();
                }
            }

            const dtype = dtype_opt orelse return error.InvalidSafetensorsHeader;
            if (!has_shape or !has_offsets) return error.InvalidSafetensorsHeader;
            if (data_end < data_start or data_end > data_section_len) return error.InvalidSafetensorsOffsets;

            var info = TensorInfo{
                .name = tensor_name,
                .dtype = dtype,
                .ndim = ndim,
                .shape = shape,
                .data_start = data_start,
                .data_end = data_end,
                .shard_idx = shard_idx,
            };

            const expected_bytes: u64 = @as(u64, info.numel()) * @as(u64, dtype.byteSize());
            if (data_end - data_start != expected_bytes) {
                return error.TensorByteLengthMismatch;
            }

            try self.tensors.put(self.allocator, info.name, info);
        }
    }

    pub fn deinit(self: *SafetensorsStore) void {
        for (self.shards.items) |*s| {
            s.deinit(self.allocator);
        }
        self.shards.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        for (self.owned_keys.items) |k| {
            self.allocator.free(k);
        }
        self.owned_keys.deinit(self.allocator);
    }

    pub inline fn tensorCount(self: *const SafetensorsStore) usize {
        return self.tensors.count();
    }

    pub inline fn shardCount(self: *const SafetensorsStore) usize {
        return self.shards.items.len;
    }

    pub inline fn get(self: *const SafetensorsStore, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn getRequired(self: *const SafetensorsStore, name: []const u8) !TensorInfo {
        return self.tensors.get(name) orelse {
            std.debug.print("[safetensors] Missing tensor: {s}\n", .{name});
            return error.TensorNotFound;
        };
    }

    pub fn readTensorRange(self: *const SafetensorsStore, info: TensorInfo, byte_offset: u64, dst: []u8) !void {
        const total: u64 = info.data_end - info.data_start;
        constants.assertAlways(byte_offset <= total and @as(u64, dst.len) <= total - byte_offset, "readTensorRange out of bounds");
        if (dst.len == 0) return;
        const shard = &self.shards.items[info.shard_idx];
        const file_off = shard.data_base_offset + info.data_start + byte_offset;
        try preadAll(shard.fd, dst, file_off);
    }

    pub fn readTensorRangeWithBounce(self: *const SafetensorsStore, info: TensorInfo, byte_offset: u64, dst: []u8, bounce: []u8) !void {
        const total: u64 = info.data_end - info.data_start;
        constants.assertAlways(byte_offset <= total and @as(u64, dst.len) <= total - byte_offset, "readTensorRange out of bounds");
        if (dst.len == 0) return;
        const shard = &self.shards.items[info.shard_idx];
        const file_off = shard.data_base_offset + info.data_start + byte_offset;
        try preadWithBounce(shard.fd, dst, file_off, bounce);
    }

    /// Reads a contiguous span across adjacent tensors inside a single shard using `F_NOCACHE` `pread`.
    pub fn readShardSpanWithBounce(self: *const SafetensorsStore, shard_idx: u16, data_start: u64, dst: []u8, bounce: []u8) !void {
        if (dst.len == 0) return;
        constants.assertAlways(shard_idx < self.shards.items.len, "readShardSpanWithBounce invalid shard_idx");
        const shard = &self.shards.items[shard_idx];
        const file_off = shard.data_base_offset + data_start;
        constants.assertAlways(file_off + @as(u64, dst.len) <= shard.file_size, "readShardSpanWithBounce exceeds shard file_size");
        try preadWithBounce(shard.fd, dst, file_off, bounce);
    }

    pub fn readTensorFull(self: *const SafetensorsStore, info: TensorInfo, dst: []u8) !void {
        constants.assertEq(usize, dst.len, info.nbytes(), "readTensorFull dst length mismatch");
        try self.readTensorRange(info, 0, dst);
    }

    pub fn readRows(self: *const SafetensorsStore, info: TensorInfo, start_row: usize, num_rows: usize, dst: []u8) !void {
        constants.assertAlways(info.ndim >= 1, "readRows requires ndim >= 1");
        constants.assertAlways(start_row + num_rows <= info.shape[0], "readRows range out of bounds");
        const row_bytes = info.rowStrideBytes();
        constants.assertEq(usize, dst.len, num_rows * row_bytes, "readRows dst length mismatch");
        try self.readTensorRange(info, @as(u64, start_row) * @as(u64, row_bytes), dst);
    }

    pub fn readStrided2D(
        self: *const SafetensorsStore,
        info: TensorInfo,
        base_byte_offset: u64,
        num_rows: usize,
        row_stride_bytes: usize,
        col_byte_offset: usize,
        col_byte_len: usize,
        dst: []u8,
        scratch: []u8,
    ) !void {
        constants.assertAlways(col_byte_offset + col_byte_len <= row_stride_bytes, "readStrided2D column range out of bounds");
        constants.assertEq(usize, dst.len, num_rows * col_byte_len, "readStrided2D dst length mismatch");
        if (num_rows == 0 or col_byte_len == 0) return;

        if (col_byte_offset == 0 and col_byte_len == row_stride_bytes) {
            try self.readTensorRange(info, base_byte_offset, dst);
            return;
        }

        if (col_byte_len >= DIRECT_ROW_PREAD_MIN_BYTES or scratch.len < row_stride_bytes) {
            for (0..num_rows) |r| {
                const src_off = base_byte_offset + @as(u64, r) * @as(u64, row_stride_bytes) + @as(u64, col_byte_offset);
                const dst_slice = dst[r * col_byte_len .. (r + 1) * col_byte_len];
                try self.readTensorRange(info, src_off, dst_slice);
            }
            return;
        }

        const rows_per_chunk = @max(@as(usize, 1), scratch.len / row_stride_bytes);
        var r: usize = 0;
        while (r < num_rows) {
            const batch = @min(rows_per_chunk, num_rows - r);
            const chunk_bytes = batch * row_stride_bytes;
            const src_off = base_byte_offset + @as(u64, r) * @as(u64, row_stride_bytes);
            try self.readTensorRange(info, src_off, scratch[0..chunk_bytes]);

            for (0..batch) |i| {
                const src_row = scratch[i * row_stride_bytes + col_byte_offset .. i * row_stride_bytes + col_byte_offset + col_byte_len];
                const dst_row = dst[(r + i) * col_byte_len .. (r + i + 1) * col_byte_len];
                @memcpy(dst_row, src_row);
            }
            r += batch;
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

const FILE = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
extern "c" fn fclose(stream: *FILE) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn rmdir(path: [*:0]const u8) c_int;

fn writeTestFile(path_z: [*:0]const u8, bytes: []const u8) !void {
    const f = fopen(path_z, "wb") orelse return error.TestWriteFailed;
    defer _ = fclose(f);
    if (bytes.len > 0) {
        const written = fwrite(bytes.ptr, 1, bytes.len, f);
        if (written != bytes.len) return error.TestWriteFailed;
    }
}

fn buildTestSafetensors(allocator: std.mem.Allocator, header_json: []const u8, payload: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, 8 + header_json.len + payload.len);
    std.mem.writeInt(u64, out[0..8], header_json.len, .little);
    @memcpy(out[8 .. 8 + header_json.len], header_json);
    @memcpy(out[8 + header_json.len ..], payload);
    return out;
}

test "single-file safetensors parse + unaligned F_NOCACHE pread + readRows + readStrided2D" {
    const allocator = std.heap.c_allocator;

    var payload: [76]u8 = undefined;
    for (0..16) |i| {
        const val: f32 = @floatFromInt(i + 1);
        const bits: u32 = @bitCast(val);
        std.mem.writeInt(u32, payload[i * 4 ..][0..4], bits, .little);
    }
    for (0..6) |i| {
        const val: u16 = @intCast(0x3F80 + i);
        std.mem.writeInt(u16, payload[64 + i * 2 ..][0..2], val, .little);
    }

    const header =
        \\{"__metadata__":{"format":"pt","nested":{"a":1}},"a":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]},"b":{"dtype":"BF16","shape":[2,3],"data_offsets":[64,76]}}
    ;
    const blob = try buildTestSafetensors(allocator, header, &payload);
    defer allocator.free(blob);

    const path = "/tmp/magnitude_rdma_test_single.safetensors";
    try writeTestFile(path, blob);
    defer _ = unlink(path);

    var store = try SafetensorsStore.openSingleFile(allocator, path);
    defer store.deinit();
    defer freeThreadBounceBuf();

    try std.testing.expectEqual(@as(usize, 1), store.shardCount());
    try std.testing.expectEqual(@as(usize, 2), store.tensorCount());

    const ta = try store.getRequired("a");
    try std.testing.expectEqual(DType.F32, ta.dtype);
    try std.testing.expectEqual(@as(u8, 2), ta.ndim);
    try std.testing.expectEqualSlices(usize, &.{ 4, 4 }, ta.shapeSlice());
    try std.testing.expectEqual(@as(usize, 64), ta.nbytes());

    var rows_buf: [32]u8 align(4) = undefined;
    try store.readRows(ta, 2, 2, &rows_buf);
    const rows_f32: []const f32 = @ptrCast(@alignCast(&rows_buf));
    try std.testing.expectEqual(@as(f32, 9.0), rows_f32[0]);
    try std.testing.expectEqual(@as(f32, 16.0), rows_f32[7]);

    var col_buf: [32]u8 align(4) = undefined;
    var scratch: [128]u8 = undefined;
    try store.readStrided2D(ta, 0, 4, 16, 8, 8, &col_buf, &scratch);
    const cols_f32: []const f32 = @ptrCast(@alignCast(&col_buf));
    try std.testing.expectEqualSlices(f32, &.{ 3, 4, 7, 8, 11, 12, 15, 16 }, cols_f32);

    const tb = try store.getRequired("b");
    var b_sub: [4]u8 = undefined;
    try store.readTensorRange(tb, 4, &b_sub);
    try std.testing.expectEqual(@as(u16, 0x3F82), std.mem.readInt(u16, b_sub[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x3F83), std.mem.readInt(u16, b_sub[2..4], .little));
}

test "unaligned multi-page F_NOCACHE pread boundary" {
    const allocator = std.heap.c_allocator;
    const total_len: usize = 40000; // spans > 2 x 16 KiB pages with unaligned offset
    const payload = try allocator.alloc(u8, total_len);
    defer allocator.free(payload);
    for (0..total_len) |i| {
        payload[i] = @truncate(i * 17 + 3);
    }

    const header = "{\"big\":{\"dtype\":\"U8\",\"shape\":[40000],\"data_offsets\":[0,40000]}}";
    const blob = try buildTestSafetensors(allocator, header, payload);
    defer allocator.free(blob);

    const path = "/tmp/magnitude_rdma_test_unaligned.safetensors";
    try writeTestFile(path, blob);
    defer _ = unlink(path);

    var store = try SafetensorsStore.openSingleFile(allocator, path);
    defer store.deinit();
    defer freeThreadBounceBuf();

    const t = try store.getRequired("big");
    var dst: [17321]u8 = undefined;
    try store.readTensorRange(t, 12345, &dst);
    try std.testing.expectEqualSlices(u8, payload[12345 .. 12345 + 17321], &dst);
}

test "sharded safetensors index directory parsing" {
    const allocator = std.heap.c_allocator;
    const dir = "/tmp/magnitude_rdma_test_sharded";
    _ = mkdir(dir, 0o755);
    defer _ = rmdir(dir);

    const s1_path = "/tmp/magnitude_rdma_test_sharded/model-00001-of-00002.safetensors";
    const s2_path = "/tmp/magnitude_rdma_test_sharded/model-00002-of-00002.safetensors";
    const idx_path = "/tmp/magnitude_rdma_test_sharded/model.safetensors.index.json";
    defer {
        _ = unlink(s1_path);
        _ = unlink(s2_path);
        _ = unlink(idx_path);
    }

    const p1 = [_]u8{ 10, 20, 30, 40 };
    const p2 = [_]u8{ 0x38, 0x3C, 0x40, 0x44 };
    const b1 = try buildTestSafetensors(allocator, "{\"w0\":{\"dtype\":\"U8\",\"shape\":[2,2],\"data_offsets\":[0,4]}}", &p1);
    defer allocator.free(b1);
    const b2 = try buildTestSafetensors(allocator, "{\"w1\":{\"dtype\":\"F8_E4M3\",\"shape\":[4],\"data_offsets\":[0,4]}}", &p2);
    defer allocator.free(b2);

    const idx_json =
        \\{"metadata":{"total_size":8},"weight_map":{"w0":"model-00001-of-00002.safetensors","w1":"model-00002-of-00002.safetensors"}}
    ;
    try writeTestFile(s1_path, b1);
    try writeTestFile(s2_path, b2);
    try writeTestFile(idx_path, idx_json);

    var store = try SafetensorsStore.openDir(allocator, dir);
    defer store.deinit();

    try std.testing.expectEqual(@as(usize, 2), store.shardCount());
    try std.testing.expectEqual(@as(usize, 2), store.tensorCount());

    var out1: [4]u8 = undefined;
    var out2: [4]u8 = undefined;
    try store.readTensorFull(try store.getRequired("w0"), &out1);
    try store.readTensorFull(try store.getRequired("w1"), &out2);
    try std.testing.expectEqualSlices(u8, &p1, &out1);
    try std.testing.expectEqualSlices(u8, &p2, &out2);
}
