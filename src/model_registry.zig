const std = @import("std");
const constants = @import("constants.zig");
const safetensors = @import("safetensors.zig");

const Allocator = std.mem.Allocator;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;

pub const ModelFamily = enum {
    muse_spark,
    kimi_k31,

    pub fn idString(self: ModelFamily) []const u8 {
        return switch (self) {
            .muse_spark => "muse_spark",
            .kimi_k31 => "kimi_k31",
        };
    }

    pub fn defaultModelName(self: ModelFamily) []const u8 {
        return switch (self) {
            .muse_spark => constants.MODEL_NAME,
            .kimi_k31 => KIMI_MODEL_NAME,
        };
    }

    pub fn precisionString(self: ModelFamily) []const u8 {
        return switch (self) {
            .muse_spark => "bfloat16",
            .kimi_k31 => "mxfp4_bf16",
        };
    }

    pub fn inputModalitiesJson(self: ModelFamily) []const u8 {
        return switch (self) {
            .muse_spark => "[\"text\",\"image\",\"audio\",\"video\"]",
            .kimi_k31 => "[\"text\",\"image\"]",
        };
    }
};

pub const KIMI_MODEL_NAME: []const u8 = "Kimi-K3.1-Pro";
pub const KIMI_SHARED_MODEL_DIR: []const u8 = "/opt/models/Kimi-K3.1-Pro";
pub const KIMI_DEFAULT_MODEL_DIR: []const u8 = "models/Kimi-K3.1-Pro";
pub const KIMI_TOPS_MODEL_DIR: []const u8 = "./models/Kimi-K3.1-Pro";

pub const KIMI_EXPECTED_NUM_SHARDS: usize = 96;
pub const KIMI_EXPECTED_NUM_TENSORS: usize = 497_340;
pub const KIMI_EXPECTED_MODEL_TENSOR_BYTES: u64 = 1_561_217_377_280;
pub const KIMI_EXPECTED_NON_EXPERT_BYTES: u64 = 114_761_311_232;
pub const KIMI_EXPECTED_RANK0_EXPERT_BYTES: u64 = 723_228_033_024;
pub const KIMI_EXPECTED_RANK1_EXPERT_BYTES: u64 = 723_228_033_024;

fn dirHasConfigOrIndex(allocator: Allocator, dir: []const u8) bool {
    const probes = [_][]const u8{ "model.safetensors.index.json", "config.json", "model.safetensors" };
    for (probes) |fname| {
        const p_z = std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, fname }, 0) catch continue;
        defer allocator.free(p_z);
        const fd = open(p_z.ptr, O_RDONLY);
        if (fd >= 0) {
            _ = close(fd);
            return true;
        }
    }
    return false;
}

/// Resolves an explicit model path or short name across Rank 0 and Rank 1,
/// checking the explicit path first and falling back to common local model roots.
pub fn resolveClusterModelDir(allocator: Allocator, explicit_opt: ?[]const u8) ![]u8 {
    if (explicit_opt) |raw| {
        const trimmed = std.mem.trimEnd(u8, raw, "/");
        if (trimmed.len == 0) return allocator.dupe(u8, raw);

        if (dirHasConfigOrIndex(allocator, trimmed)) {
            return allocator.dupe(u8, trimmed);
        }

        const base = if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |sl| trimmed[sl + 1 ..] else trimmed;
        if (base.len > 0) {
            const roots = [_][]const u8{
                "models",
                "/opt/models",
                "./models",
            };
            for (roots) |root| {
                const cand = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, base });
                if (dirHasConfigOrIndex(allocator, cand)) {
                    return cand;
                }
                allocator.free(cand);
            }
        }
        return allocator.dupe(u8, trimmed);
    }

    const defaults = [_][]const u8{
        constants.SHARED_MODEL_DIR,
        constants.DEFAULT_MODEL_DIR,
        constants.TOPS_MODEL_DIR,
    };
    for (defaults) |cand| {
        if (dirHasConfigOrIndex(allocator, cand)) {
            return allocator.dupe(u8, cand);
        }
    }
    return allocator.dupe(u8, constants.DEFAULT_MODEL_DIR);
}

/// Detects the model family from `<model_dir>/config.json` (falling back to directory name heuristic).
pub fn detectModelFamily(allocator: Allocator, model_dir: []const u8) ModelFamily {
    const cfg_z = std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{model_dir}, 0) catch {
        return heuristicFromPath(model_dir);
    };
    defer allocator.free(cfg_z);

    const fd = open(cfg_z.ptr, O_RDONLY);
    if (fd < 0) return heuristicFromPath(model_dir);
    defer _ = close(fd);

    const end_off = lseek(fd, 0, SEEK_END);
    if (end_off <= 0 or end_off > 16 * 1024 * 1024) return heuristicFromPath(model_dir);
    const sz: usize = @intCast(end_off);
    const buf = allocator.alloc(u8, sz) catch return heuristicFromPath(model_dir);
    defer allocator.free(buf);
    safetensors.preadAll(fd, buf, 0) catch return heuristicFromPath(model_dir);

    return detectModelFamilyFromConfigBytes(allocator, buf) orelse heuristicFromPath(model_dir);
}

pub fn detectModelFamilyFromConfigBytes(allocator: Allocator, cfg_bytes: []const u8) ?ModelFamily {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;

    if (root.get("model_type")) |mt| {
        if (mt == .string) {
            if (std.mem.eql(u8, mt.string, "kimi_k31") or
                std.mem.eql(u8, mt.string, "kimi_k3") or
                std.mem.eql(u8, mt.string, "kimi_linear"))
            {
                return .kimi_k31;
            }
            if (std.mem.eql(u8, mt.string, "muse_spark")) {
                return .muse_spark;
            }
        }
    }
    if (root.get("architectures")) |archs| {
        if (archs == .array) {
            for (archs.array.items) |a| {
                if (a == .string) {
                    if (std.mem.indexOf(u8, a.string, "Kimi") != null) return .kimi_k31;
                    if (std.mem.indexOf(u8, a.string, "MuseSpark") != null) return .muse_spark;
                }
            }
        }
    }
    return null;
}

fn heuristicFromPath(model_dir: []const u8) ModelFamily {
    if (std.mem.indexOf(u8, model_dir, "Kimi") != null or std.mem.indexOf(u8, model_dir, "kimi") != null) {
        return .kimi_k31;
    }
    return .muse_spark;
}

test "model_registry detects muse_spark and kimi_k31 from config.json bytes" {
    const allocator = std.testing.allocator;
    const kimi_json = "{\"model_type\":\"kimi_k31\",\"architectures\":[\"KimiK31ForConditionalGeneration\"]}";
    const muse_json = "{\"model_type\":\"muse_spark\",\"architectures\":[\"MuseSparkForConditionalGeneration\"]}";
    try std.testing.expectEqual(ModelFamily.kimi_k31, detectModelFamilyFromConfigBytes(allocator, kimi_json).?);
    try std.testing.expectEqual(ModelFamily.muse_spark, detectModelFamilyFromConfigBytes(allocator, muse_json).?);
}
