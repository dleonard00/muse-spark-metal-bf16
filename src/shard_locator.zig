const std = @import("std");
const constants = @import("constants.zig");
const safetensors = @import("safetensors.zig");
const model_registry = @import("model_registry.zig");

const Allocator = std.mem.Allocator;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;

const DIR = opaque {};
const Dirent = extern struct {
    d_ino: u64,
    d_seekoff: u64,
    d_reclen: u16,
    d_namlen: u16,
    d_type: u8,
    d_name: [1024]u8,
};
extern "c" fn opendir(name: [*:0]const u8) ?*DIR;
extern "c" fn readdir(dirp: *DIR) ?*Dirent;
extern "c" fn closedir(dirp: *DIR) c_int;

pub const ShardStatus = enum {
    valid,
    missing,
    incomplete,
    corrupt_header,
    size_mismatch,
};

pub const ShardReport = struct {
    filename: []u8,
    status: ShardStatus,
    disk_bytes: u64 = 0,
    expected_bytes: u64 = 0,
    header_bytes: u64 = 0,
    tensor_bytes: u64 = 0,
    max_data_end: u64 = 0,
    tensor_count: usize = 0,
};

pub const ModelInspection = struct {
    model_dir: []u8,
    family: model_registry.ModelFamily = .muse_spark,
    index_found: bool = false,
    expected_shards: usize = 0,
    valid_shards: usize = 0,
    missing_shards: usize = 0,
    incomplete_shards: usize = 0,
    ignored_temp_files: usize = 0,
    total_tensors: usize = 0,
    model_tensor_bytes: u64 = 0,
    model_disk_bytes: u64 = 0,
    bf16_tensor_bytes: u64 = 0,
    f32_tensor_bytes: u64 = 0,
    u8_tensor_bytes: u64 = 0,
    non_expert_tensor_bytes: u64 = 0,
    rank0_expert_bytes: u64 = 0,
    rank1_expert_bytes: u64 = 0,
    matches_muse_spark_816b_bf16: bool = false,
    matches_kimi_k31_pro: bool = false,
    shards: std.ArrayList(ShardReport) = .empty,

    pub fn deinit(self: *ModelInspection, allocator: Allocator) void {
        allocator.free(self.model_dir);
        for (self.shards.items) |s| {
            allocator.free(s.filename);
        }
        self.shards.deinit(allocator);
    }

    pub fn isComplete(self: *const ModelInspection) bool {
        return self.index_found and
            self.expected_shards > 0 and
            self.valid_shards == self.expected_shards and
            self.missing_shards == 0 and
            self.incomplete_shards == 0;
    }
};

pub fn isTempOrPartialFilename(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".tmp") or
        std.mem.endsWith(u8, name, ".tbpart") or
        std.mem.indexOf(u8, name, ".tbpart.") != null or
        std.mem.indexOf(u8, name, ".tmp.") != null;
}

/// Resolves the first existing model directory across explicit argument or standard cluster paths.
pub fn resolveModelDir(allocator: Allocator, explicit_opt: ?[]const u8) ![]u8 {
    return model_registry.resolveClusterModelDir(allocator, explicit_opt);
}

fn readSmallFile(allocator: Allocator, path_z: [*:0]const u8) ![]u8 {
    const fd = open(path_z, O_RDONLY);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);

    const end_off = lseek(fd, 0, SEEK_END);
    if (end_off < 0) return error.IoReadFailed;
    const size: usize = @intCast(end_off);
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    try safetensors.preadAll(fd, buf, 0);
    return buf;
}

fn scanTempFilesInDir(dir_path_z: [*:0]const u8) usize {
    const d = opendir(dir_path_z) orelse return 0;
    defer _ = closedir(d);
    var count: usize = 0;
    while (readdir(d)) |ent| {
        const name = ent.d_name[0..ent.d_namlen];
        if (isTempOrPartialFilename(name)) {
            count += 1;
        }
    }
    return count;
}

fn validateSingleShard(
    allocator: Allocator,
    dir_path: []const u8,
    fname: []const u8,
    rep: *ShardReport,
    insp: *ModelInspection,
) !void {
    const full_z = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, fname }, 0);
    defer allocator.free(full_z);

    const fd = open(full_z.ptr, O_RDONLY);
    if (fd < 0) {
        rep.status = .missing;
        return;
    }
    defer _ = close(fd);

    const end_off = lseek(fd, 0, SEEK_END);
    if (end_off < 8) {
        rep.status = .incomplete;
        if (end_off > 0) rep.disk_bytes = @intCast(end_off);
        return;
    }
    const file_size: u64 = @intCast(end_off);
    rep.disk_bytes = file_size;

    var len_bytes: [8]u8 = undefined;
    safetensors.preadAll(fd, &len_bytes, 0) catch {
        rep.status = .corrupt_header;
        return;
    };
    const header_len: u64 = std.mem.readInt(u64, &len_bytes, .little);
    if (header_len == 0 or header_len > 128 * 1024 * 1024) {
        rep.status = .corrupt_header;
        return;
    }
    if (8 + header_len > file_size) {
        rep.status = .incomplete;
        return;
    }
    rep.header_bytes = 8 + header_len;

    const header_buf = try allocator.alloc(u8, @intCast(header_len));
    defer allocator.free(header_buf);
    safetensors.preadAll(fd, header_buf, 8) catch {
        rep.status = .corrupt_header;
        return;
    };

    var scanner = std.json.Scanner.initCompleteInput(allocator, header_buf);
    defer scanner.deinit();

    if ((scanner.next() catch {
        rep.status = .corrupt_header;
        return;
    }) != .object_begin) {
        rep.status = .corrupt_header;
        return;
    }

    var max_data_end: u64 = 0;
    var sum_tensor_bytes: u64 = 0;
    var bf16_b: u64 = 0;
    var f32_b: u64 = 0;
    var u8_b: u64 = 0;
    var non_exp_b: u64 = 0;
    var r0_exp_b: u64 = 0;
    var r1_exp_b: u64 = 0;
    var tcount: usize = 0;

    while (true) {
        const key_tok = scanner.nextAlloc(allocator, .alloc_if_needed) catch {
            rep.status = .corrupt_header;
            return;
        };
        const tname: []const u8 = switch (key_tok) {
            .object_end => break,
            .string, .allocated_string => |s| s,
            else => {
                rep.status = .corrupt_header;
                return;
            },
        };
        defer if (key_tok == .allocated_string) allocator.free(tname);

        if (std.mem.eql(u8, tname, "__metadata__")) {
            scanner.skipValue() catch {
                rep.status = .corrupt_header;
                return;
            };
            continue;
        }

        if ((scanner.next() catch {
            rep.status = .corrupt_header;
            return;
        }) != .object_begin) {
            rep.status = .corrupt_header;
            return;
        }

        var dtype_opt: ?safetensors.DType = null;
        var numel: u64 = 1;
        var has_shape = false;
        var data_start: u64 = 0;
        var data_end: u64 = 0;
        var has_offsets = false;

        while (true) {
            const ftok = scanner.nextAlloc(allocator, .alloc_if_needed) catch {
                rep.status = .corrupt_header;
                return;
            };
            const field: []const u8 = switch (ftok) {
                .object_end => break,
                .string, .allocated_string => |s| s,
                else => {
                    rep.status = .corrupt_header;
                    return;
                },
            };
            defer if (ftok == .allocated_string) allocator.free(field);

            if (std.mem.eql(u8, field, "dtype")) {
                const dtok = scanner.nextAlloc(allocator, .alloc_if_needed) catch {
                    rep.status = .corrupt_header;
                    return;
                };
                const ds = switch (dtok) {
                    .string, .allocated_string => |s| s,
                    else => {
                        rep.status = .corrupt_header;
                        return;
                    },
                };
                defer if (dtok == .allocated_string) allocator.free(ds);
                dtype_opt = safetensors.DType.fromStr(ds) catch {
                    rep.status = .corrupt_header;
                    return;
                };
            } else if (std.mem.eql(u8, field, "shape")) {
                if ((scanner.next() catch {
                    rep.status = .corrupt_header;
                    return;
                }) != .array_begin) {
                    rep.status = .corrupt_header;
                    return;
                }
                numel = 1;
                while (true) {
                    const etok = scanner.next() catch {
                        rep.status = .corrupt_header;
                        return;
                    };
                    switch (etok) {
                        .array_end => break,
                        .number => |ns| {
                            const d = std.fmt.parseInt(u64, ns, 10) catch {
                                rep.status = .corrupt_header;
                                return;
                            };
                            numel *= d;
                        },
                        else => {
                            rep.status = .corrupt_header;
                            return;
                        },
                    }
                }
                has_shape = true;
            } else if (std.mem.eql(u8, field, "data_offsets")) {
                if ((scanner.next() catch {
                    rep.status = .corrupt_header;
                    return;
                }) != .array_begin) {
                    rep.status = .corrupt_header;
                    return;
                }
                const t0 = scanner.next() catch {
                    rep.status = .corrupt_header;
                    return;
                };
                const t1 = scanner.next() catch {
                    rep.status = .corrupt_header;
                    return;
                };
                const te = scanner.next() catch {
                    rep.status = .corrupt_header;
                    return;
                };
                if (t0 != .number or t1 != .number or te != .array_end) {
                    rep.status = .corrupt_header;
                    return;
                }
                data_start = std.fmt.parseInt(u64, t0.number, 10) catch {
                    rep.status = .corrupt_header;
                    return;
                };
                data_end = std.fmt.parseInt(u64, t1.number, 10) catch {
                    rep.status = .corrupt_header;
                    return;
                };
                has_offsets = true;
            } else {
                scanner.skipValue() catch {
                    rep.status = .corrupt_header;
                    return;
                };
            }
        }

        const dtype = dtype_opt orelse {
            rep.status = .corrupt_header;
            return;
        };
        if (!has_shape or !has_offsets or data_end < data_start) {
            rep.status = .corrupt_header;
            return;
        }
        const nbytes = data_end - data_start;
        if (nbytes != numel * @as(u64, dtype.byteSize())) {
            rep.status = .corrupt_header;
            return;
        }
        if (data_end > max_data_end) max_data_end = data_end;
        sum_tensor_bytes += nbytes;
        tcount += 1;

        if (dtype == .BF16) bf16_b += nbytes else if (dtype == .F32) f32_b += nbytes else if (dtype == .U8) u8_b += nbytes;

        const is_muse_routed_expert = std.mem.indexOf(u8, tname, ".mlp.experts.gate_up_proj") != null or
            std.mem.indexOf(u8, tname, ".mlp.experts.down_proj") != null;
        if (is_muse_routed_expert) {
            r0_exp_b += nbytes / 2;
            r1_exp_b += nbytes / 2;
        } else if (std.mem.indexOf(u8, tname, ".block_sparse_moe.experts.")) |epos| {
            const after = tname[epos + ".block_sparse_moe.experts.".len ..];
            const dot = std.mem.indexOfScalar(u8, after, '.') orelse after.len;
            const eid = std.fmt.parseInt(u32, after[0..dot], 10) catch 0;
            if (eid < 448) {
                r0_exp_b += nbytes;
            } else {
                r1_exp_b += nbytes;
            }
        } else {
            non_exp_b += nbytes;
        }
    }

    rep.max_data_end = max_data_end;
    rep.expected_bytes = 8 + header_len + max_data_end;
    rep.tensor_bytes = sum_tensor_bytes;
    rep.tensor_count = tcount;

    if (file_size < rep.expected_bytes) {
        rep.status = .incomplete;
        return;
    }
    if (file_size != rep.expected_bytes) {
        rep.status = .size_mismatch;
        return;
    }

    rep.status = .valid;
    insp.total_tensors += tcount;
    insp.model_tensor_bytes += sum_tensor_bytes;
    insp.model_disk_bytes += file_size;
    insp.bf16_tensor_bytes += bf16_b;
    insp.f32_tensor_bytes += f32_b;
    insp.u8_tensor_bytes += u8_b;
    insp.non_expert_tensor_bytes += non_exp_b;
    insp.rank0_expert_bytes += r0_exp_b;
    insp.rank1_expert_bytes += r1_exp_b;
}

pub fn inspectModelDir(allocator: Allocator, dir_path: []const u8) !ModelInspection {
    var insp = ModelInspection{
        .model_dir = try allocator.dupe(u8, dir_path),
        .family = model_registry.detectModelFamily(allocator, dir_path),
    };
    errdefer insp.deinit(allocator);

    const dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{dir_path}, 0);
    defer allocator.free(dir_z);
    insp.ignored_temp_files = scanTempFilesInDir(dir_z.ptr);

    const idx_z = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors.index.json", .{dir_path}, 0);
    defer allocator.free(idx_z);

    const idx_bytes = readSmallFile(allocator, idx_z.ptr) catch |err| switch (err) {
        error.FileNotFound => return insp,
        else => return err,
    };
    defer allocator.free(idx_bytes);
    insp.index_found = true;

    var seen = std.StringHashMapUnmanaged(void){};
    defer seen.deinit(allocator);

    var shard_names: std.ArrayList([]const u8) = .empty;
    defer shard_names.deinit(allocator);

    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |s| allocator.free(s);
        owned_names.deinit(allocator);
    }

    var scanner = std.json.Scanner.initCompleteInput(allocator, idx_bytes);
    defer scanner.deinit();

    if ((try scanner.next()) != .object_begin) return error.InvalidIndexJson;
    while (true) {
        const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
        switch (tok) {
            .object_end => break,
            .string, .allocated_string => |key| {
                defer if (tok == .allocated_string) allocator.free(key);
                if (std.mem.eql(u8, key, "weight_map")) {
                    if ((try scanner.next()) != .object_begin) return error.InvalidIndexJson;
                    while (true) {
                        const ktok = try scanner.nextAlloc(allocator, .alloc_if_needed);
                        switch (ktok) {
                            .object_end => break,
                            .string, .allocated_string => |tname| {
                                defer if (ktok == .allocated_string) allocator.free(tname);
                                const vtok = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                const fname: []const u8 = switch (vtok) {
                                    .string => |s| s,
                                    .allocated_string => |s| blk: {
                                        try owned_names.append(allocator, s);
                                        break :blk s;
                                    },
                                    else => return error.InvalidIndexJson,
                                };
                                // Explicitly ignore any .tmp / .tbpart references
                                if (isTempOrPartialFilename(fname)) continue;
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

    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    insp.expected_shards = shard_names.items.len;
    try insp.shards.ensureTotalCapacity(allocator, shard_names.items.len);

    for (shard_names.items) |fname| {
        var rep = ShardReport{
            .filename = try allocator.dupe(u8, fname),
            .status = .missing,
        };
        try validateSingleShard(allocator, dir_path, fname, &rep, &insp);
        switch (rep.status) {
            .valid => insp.valid_shards += 1,
            .missing => insp.missing_shards += 1,
            .incomplete, .corrupt_header, .size_mismatch => insp.incomplete_shards += 1,
        }
        insp.shards.appendAssumeCapacity(rep);
    }

    insp.matches_muse_spark_816b_bf16 = insp.isComplete() and
        insp.expected_shards == constants.EXPECTED_NUM_SHARDS and
        insp.total_tensors == constants.EXPECTED_NUM_TENSORS and
        insp.model_tensor_bytes == constants.EXPECTED_MODEL_TENSOR_BYTES and
        insp.non_expert_tensor_bytes == constants.EXPECTED_NON_EXPERT_BYTES and
        insp.rank0_expert_bytes == constants.EXPECTED_RANK0_EXPERT_BYTES and
        insp.rank1_expert_bytes == constants.EXPECTED_RANK1_EXPERT_BYTES;

    insp.matches_kimi_k31_pro = insp.isComplete() and
        insp.expected_shards == model_registry.KIMI_EXPECTED_NUM_SHARDS and
        insp.total_tensors == model_registry.KIMI_EXPECTED_NUM_TENSORS and
        insp.model_tensor_bytes == model_registry.KIMI_EXPECTED_MODEL_TENSOR_BYTES and
        insp.non_expert_tensor_bytes == model_registry.KIMI_EXPECTED_NON_EXPERT_BYTES and
        insp.rank0_expert_bytes == model_registry.KIMI_EXPECTED_RANK0_EXPERT_BYTES and
        insp.rank1_expert_bytes == model_registry.KIMI_EXPECTED_RANK1_EXPERT_BYTES;

    return insp;
}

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

fn writeFile(path_z: [*:0]const u8, bytes: []const u8) !void {
    const f = fopen(path_z, "wb") orelse return error.TestWriteFailed;
    defer _ = fclose(f);
    if (bytes.len > 0) {
        if (fwrite(bytes.ptr, 1, bytes.len, f) != bytes.len) return error.TestWriteFailed;
    }
}

test "shard_locator validates exact stat.size vs data_end and ignores .tbpart/.tmp" {
    const allocator = std.heap.c_allocator;
    const dir = "/tmp/magnitude_rdma_locator_test";
    _ = mkdir(dir, 0o755);
    defer _ = rmdir(dir);

    const s1 = "/tmp/magnitude_rdma_locator_test/model-00001-of-00002.safetensors";
    const s2 = "/tmp/magnitude_rdma_locator_test/model-00002-of-00002.safetensors";
    const s2_tbpart = "/tmp/magnitude_rdma_locator_test/model-00002-of-00002.safetensors.tbpart";
    const s1_tmp = "/tmp/magnitude_rdma_locator_test/model-00001-of-00002.safetensors.tmp";
    const idx = "/tmp/magnitude_rdma_locator_test/model.safetensors.index.json";
    defer {
        _ = unlink(s1);
        _ = unlink(s2);
        _ = unlink(s2_tbpart);
        _ = unlink(s1_tmp);
        _ = unlink(idx);
    }

    const h1 = "{\"model.language_model.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    var b1: [8 + h1.len + 8]u8 = undefined;
    std.mem.writeInt(u64, b1[0..8], h1.len, .little);
    @memcpy(b1[8 .. 8 + h1.len], h1);
    @memset(b1[8 + h1.len ..], 0x3F);
    try writeFile(s1, &b1);

    // Shard 2 truncated by 2 bytes -> must report incomplete
    const h2 = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    var b2: [8 + h2.len + 14]u8 = undefined;
    std.mem.writeInt(u64, b2[0..8], h2.len, .little);
    @memcpy(b2[8 .. 8 + h2.len], h2);
    @memset(b2[8 + h2.len ..], 0);
    try writeFile(s2, &b2);

    try writeFile(s2_tbpart, "partial");
    try writeFile(s1_tmp, "temp");
    try writeFile(idx, "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.down_proj\":\"model-00001-of-00002.safetensors\",\"w\":\"model-00002-of-00002.safetensors\"}}");

    var insp = try inspectModelDir(allocator, dir);
    defer insp.deinit(allocator);

    try std.testing.expect(insp.index_found);
    try std.testing.expectEqual(@as(usize, 2), insp.expected_shards);
    try std.testing.expectEqual(@as(usize, 1), insp.valid_shards);
    try std.testing.expectEqual(@as(usize, 1), insp.incomplete_shards);
    try std.testing.expectEqual(@as(usize, 2), insp.ignored_temp_files);
    try std.testing.expect(!insp.isComplete());
    try std.testing.expectEqual(@as(u64, 4), insp.rank0_expert_bytes);
    try std.testing.expectEqual(@as(u64, 4), insp.rank1_expert_bytes);
}
