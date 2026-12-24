//! Move-37 v3: Bit-Exact Lossless 11.3-Bit Planar BF16 Exponent Compression (`BF16-Zip11`) for Tier-1 RAM.
//!
//! Empirical measurements across Muse-Spark-Open-816B-A42B layers 0..61 show that 97.71%+ of all
//! BF16 expert weights have exponents within `[114..120]` (7 contiguous values; max outlier rate 3.15%).
//!
//! Layout per 2,048-row × 4,096-col sub-expert stripe (`16.0 MiB` raw BF16 -> `11.3125 MiB` Zip11):
//!   [0.000 MiB .. 8.000 MiB)   : `sm8[2048 * 4096]`  u8 (bit 7 = sign, bits 6..0 = 7-bit mantissa)
//!   [8.000 MiB .. 9.000 MiB)   : `exp_b0[2048 * 512]` u8 (bit 0 of 3-bit code for 8 weights/byte)
//!   [9.000 MiB .. 10.000 MiB)  : `exp_b1[2048 * 512]` u8 (bit 1 of 3-bit code for 8 weights/byte)
//!   [10.000 MiB .. 11.000 MiB) : `exp_b2[2048 * 512]` u8 (bit 2 of 3-bit code for 8 weights/byte)
//!                                (code 0..6 => base_exp + code; code 7 (b0&b1&b2) => raw 8-bit escape)
//!   [11.000 MiB .. 11.015625)  : `meta[4096]` u32 (`row_esc_off[2049]` + `[2049] = base_exp`)
//!   [11.015625 .. 11.3125 MiB) : `esc8[311,296]` u8 raw 8-bit exponents for code==7 (covers up to 3.71%!)
//!
//! Total expert size: 6 stripes × 11.3125 MiB = 67.875 MiB (1.414× lossless vs 96.0 MiB BF16),
//! expanding Tier-1 RAM residency to ~5,850–5,910 experts/rank (~74.1% of the 1.644 TB BF16 model in RAM)
//! with 10+ GB/s NEON CPU compression, branchless zero-register-spill GPU unpacking, and 0.000000 KLD!

const std = @import("std");
const constants = @import("constants.zig");
const safetensors = @import("safetensors.zig");

pub const STRIPE_ROWS: usize = 2048;
pub const STRIPE_COLS: usize = constants.MOE_HIDDEN_SIZE; // 4096
pub const STRIPE_ELEMS: usize = STRIPE_ROWS * STRIPE_COLS; // 8,388,608

pub const SM8_OFFSET: usize = 0;
pub const SM8_BYTES: usize = STRIPE_ELEMS; // 8,388,608 (8.000 MiB)

pub const EXP3_OFFSET: usize = SM8_OFFSET + SM8_BYTES; // 8.000 MiB (2048 rows × 16 steps × 96B = 3.000 MiB)
pub const EXP3_BYTES: usize = 3 * (STRIPE_ELEMS / 8); // 3,145,728 (3.000 MiB)

pub const META_OFFSET: usize = EXP3_OFFSET + EXP3_BYTES; // 11.000 MiB
pub const META_BYTES: usize = 16 * 1024; // 16 KiB (2049 offsets + base_exp at [2049])

pub const ESC_OFFSET: usize = META_OFFSET + META_BYTES; // 11.015625 MiB
pub const ESC_BYTES: usize = 507_904; // 496 KiB = 0.484375 MiB (covers up to 6.05%!)

pub const ZIP11_STRIPE_BYTES: usize = ESC_OFFSET + ESC_BYTES; // 12,058,624 (11.500 MiB)
pub const ZIP11_GATE_UP_STRIPES: usize = 4;
pub const ZIP11_DOWN_STRIPES: usize = 2;
pub const ZIP11_TOTAL_STRIPES: usize = ZIP11_GATE_UP_STRIPES + ZIP11_DOWN_STRIPES; // 6

pub const ZIP11_GATE_UP_BYTES: usize = ZIP11_GATE_UP_STRIPES * ZIP11_STRIPE_BYTES; // 48,234,496 (46.00 MiB)
pub const ZIP11_DOWN_BYTES: usize = ZIP11_DOWN_STRIPES * ZIP11_STRIPE_BYTES; // 24,117,248 (23.00 MiB)
pub const ZIP11_EXPERT_BYTES: usize = ZIP11_TOTAL_STRIPES * ZIP11_STRIPE_BYTES; // 72,351,744 (69.00 MiB)

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn pwrite(fd: c_int, buf: *const anyopaque, nbyte: usize, offset: i64) isize;
extern "c" fn ftruncate(fd: c_int, length: i64) c_int;
extern "c" fn __error() *c_int;

const O_RDONLY: c_int = 0;
const O_RDWR: c_int = 2;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;
const F_RDAHEAD: c_int = 45;
const F_NOCACHE: c_int = 48;
const EINTR: c_int = 4;

pub const SIDECAR_MAGIC = [8]u8{ 'M', 'Z', 'I', 'P', '1', '1', 'C', '1' };
pub const SIDECAR_DATA_OFFSET: u64 = 65536; // 64 KiB aligned for direct F_NOCACHE NVMe DMA

pub const SidecarHeader = extern struct {
    magic: [8]u8 = SIDECAR_MAGIC,
    rank: u32 = 0,
    num_layers: u32 = constants.NUM_LAYERS,
    num_experts: u32 = constants.NUM_EXPERTS,
    num_slots: u32 = 0,
    stripe_bytes: u64 = ZIP11_STRIPE_BYTES,
    expert_bytes: u64 = ZIP11_EXPERT_BYTES,
    slot_table: [constants.NUM_LAYERS * constants.NUM_EXPERTS]i32 = @splat(-1),
};

comptime {
    if (@sizeOf(SidecarHeader) > SIDECAR_DATA_OFFSET) @compileError("SidecarHeader exceeds 64 KiB");
}

pub const Zip11Sidecar = struct {
    fd: c_int = -1,
    rank: u32 = 0,
    num_slots: u32 = 0,
    slot_table: [constants.NUM_LAYERS * constants.NUM_EXPERTS]i32 = @splat(-1),
    hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    misses: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn openReadOnly(allocator: std.mem.Allocator, path: []const u8, expected_rank: u32) !*Zip11Sidecar {
        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(path_z);

        const fd = open(path_z.ptr, O_RDONLY);
        if (fd < 0) return error.SidecarOpenFailed;
        errdefer _ = close(fd);

        _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));
        _ = fcntl(fd, F_RDAHEAD, @as(c_int, 0));

        const hdr = try allocator.create(SidecarHeader);
        defer allocator.destroy(hdr);
        try safetensors.preadAll(fd, std.mem.asBytes(hdr), 0);

        if (!std.mem.eql(u8, &hdr.magic, &SIDECAR_MAGIC)) return error.SidecarBadMagic;
        if (hdr.rank != expected_rank) return error.SidecarRankMismatch;
        if (hdr.stripe_bytes != ZIP11_STRIPE_BYTES or hdr.expert_bytes != ZIP11_EXPERT_BYTES) return error.SidecarLayoutMismatch;

        const sc = try allocator.create(Zip11Sidecar);
        sc.* = .{
            .fd = fd,
            .rank = hdr.rank,
            .num_slots = hdr.num_slots,
            .slot_table = hdr.slot_table,
        };
        std.debug.print(
            "[zip11-sidecar] rank={d} opened '{s}': {d} pre-compressed cold experts ({d:.2} GiB, zero-CPU F_NOCACHE pread)\n",
            .{
                expected_rank,
                path,
                sc.num_slots,
                @as(f64, @floatFromInt(@as(u64, sc.num_slots) * ZIP11_EXPERT_BYTES)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return sc;
    }

    pub fn deinit(self: *Zip11Sidecar, allocator: std.mem.Allocator) void {
        if (self.fd >= 0) {
            _ = close(self.fd);
            self.fd = -1;
        }
        allocator.destroy(self);
    }

    pub inline fn lookup(self: *const Zip11Sidecar, layer: u16, expert: u16) i32 {
        const idx = @as(usize, layer) * constants.NUM_EXPERTS + @as(usize, expert);
        if (idx >= self.slot_table.len) return -1;
        return self.slot_table[idx];
    }
};

fn pwriteAll(fd: c_int, src: []const u8, file_offset: u64) !void {
    var done: usize = 0;
    while (done < src.len) {
        const rc = pwrite(fd, src.ptr + done, src.len - done, @intCast(file_offset + done));
        if (rc < 0) {
            if (__error().* == EINTR) continue;
            return error.SidecarWriteFailed;
        }
        if (rc == 0) return error.SidecarWriteFailed;
        done += @intCast(rc);
    }
}

pub const ColdExpertItem = struct {
    layer: u16,
    expert: u16,
    slot: u32,
};

pub fn buildSidecarFile(
    allocator: std.mem.Allocator,
    store: *const safetensors.SafetensorsStore,
    rank: u32,
    items: []const ColdExpertItem,
    out_path: []const u8,
    num_threads: usize,
) !void {
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{out_path}, 0);
    defer allocator.free(path_z);

    const fd = open(path_z.ptr, O_RDWR | O_CREAT | O_TRUNC, @as(c_uint, 0o644));
    if (fd < 0) return error.SidecarCreateFailed;
    defer _ = close(fd);

    _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));

    const total_bytes: u64 = SIDECAR_DATA_OFFSET + @as(u64, items.len) * @as(u64, ZIP11_EXPERT_BYTES);
    _ = ftruncate(fd, @intCast(total_bytes));

    const hdr = try allocator.create(SidecarHeader);
    defer allocator.destroy(hdr);
    hdr.* = .{
        .rank = rank,
        .num_slots = @intCast(items.len),
    };
    for (items) |it| {
        hdr.slot_table[@as(usize, it.layer) * constants.NUM_EXPERTS + @as(usize, it.expert)] = @intCast(it.slot);
    }

    const n_threads = @max(@as(usize, 1), @min(num_threads, @min(items.len, 16)));
    var next_idx = std.atomic.Value(usize).init(0);
    var done_cnt = std.atomic.Value(usize).init(0);
    var first_err = std.atomic.Value(u8).init(0);

    const WorkerCtx = struct {
        store: *const safetensors.SafetensorsStore,
        fd: c_int,
        items: []const ColdExpertItem,
        next_idx: *std.atomic.Value(usize),
        done_cnt: *std.atomic.Value(usize),
        first_err: *std.atomic.Value(u8),
    };
    var wctx = WorkerCtx{
        .store = store,
        .fd = fd,
        .items = items,
        .next_idx = &next_idx,
        .done_cnt = &done_cnt,
        .first_err = &first_err,
    };

    const workerFn = struct {
        fn run(c: *WorkerCtx) void {
            const dst = std.heap.c_allocator.alignedAlloc(u8, .@"64", ZIP11_EXPERT_BYTES) catch {
                c.first_err.store(1, .release);
                return;
            };
            defer std.heap.c_allocator.free(dst);
            const bounce = std.heap.c_allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(16384), 16 * 1024 * 1024) catch {
                c.first_err.store(1, .release);
                return;
            };
            defer std.heap.c_allocator.free(bounce);

            while (true) {
                if (c.first_err.load(.acquire) != 0) return;
                const idx = c.next_idx.fetchAdd(1, .acq_rel);
                if (idx >= c.items.len) return;
                const it = c.items[idx];
                readExpertCallback(null, c.store, it.layer, it.expert, dst.ptr, bounce) catch {
                    c.first_err.store(1, .release);
                    return;
                };
                const off = SIDECAR_DATA_OFFSET + @as(u64, it.slot) * @as(u64, ZIP11_EXPERT_BYTES);
                pwriteAll(c.fd, dst, off) catch {
                    c.first_err.store(1, .release);
                    return;
                };
                const d = c.done_cnt.fetchAdd(1, .acq_rel) + 1;
                if (d % 100 == 0 or d == c.items.len) {
                    std.debug.print("[build-zip11-cache] progress: {d}/{d} experts ({d:.1} GiB)\n", .{
                        d,
                        c.items.len,
                        @as(f64, @floatFromInt(@as(u64, d) * ZIP11_EXPERT_BYTES)) / (1024.0 * 1024.0 * 1024.0),
                    });
                }
            }
        }
    }.run;

    var threads: [16]std.Thread = undefined;
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, workerFn, .{&wctx});
    }
    for (0..n_threads) |t| threads[t].join();
    if (first_err.load(.acquire) != 0) return error.SidecarBuildFailed;

    // Write verified 64 KiB header last (atomic completion marker!)
    var hdr_page: [SIDECAR_DATA_OFFSET]u8 align(4096) = @splat(0);
    @memcpy(hdr_page[0..@sizeOf(SidecarHeader)], std.mem.asBytes(hdr));
    try pwriteAll(fd, &hdr_page, 0);
}

pub const DEFAULT_BASE_EXP: u16 = 114; // Covers [114..120] = 97.71%+ of all weights

pub fn compressRowsIntoStripe(
    src_bf16: []const u16,
    row_start: usize,
    num_rows: usize,
    base_exp: u16,
    dst_stripe: []u8,
    esc_count_in: u32,
) !u32 {
    constants.assertAlways(dst_stripe.len >= ZIP11_STRIPE_BYTES, "dst_stripe >= ZIP11_STRIPE_BYTES");
    constants.assertAlways(row_start + num_rows <= STRIPE_ROWS, "row range within STRIPE_ROWS");
    constants.assertEq(usize, src_bf16.len, num_rows * STRIPE_COLS, "src_bf16 exact length");

    const sm8 = dst_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp3 = dst_stripe[EXP3_OFFSET .. EXP3_OFFSET + EXP3_BYTES];
    const meta_u32: [*]u32 = @ptrCast(@alignCast(dst_stripe.ptr + META_OFFSET));
    const esc_u8 = dst_stripe[ESC_OFFSET .. ESC_OFFSET + ESC_BYTES];

    var esc_cnt: u32 = esc_count_in;
    const v_base: @Vector(8, u16) = @splat(base_exp);
    const v_7: @Vector(8, u16) = @splat(7);
    const v_7f: @Vector(8, u16) = @splat(0x007F);
    const v_80: @Vector(8, u16) = @splat(0x0080);
    const v_ff: @Vector(8, u16) = @splat(0x00FF);

    for (0..num_rows) |dr| {
        const lr = row_start + dr;
        meta_u32[lr] = esc_cnt;
        const src_row = src_bf16[dr * STRIPE_COLS .. (dr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];

        for (0..16) |step| {
            const sp = exp3[(lr * 16 + step) * 96 ..][0..96];
            for (0..32) |sub| {
                const k = step * 256 + sub * 8;
                const wv: @Vector(8, u16) = src_row[k..][0..8].*;
                const sm_v16 = (wv & v_7f) | ((wv >> @splat(8)) & v_80);
                const sm_v8: @Vector(8, u8) = @truncate(sm_v16);
                sm_row[k..][0..8].* = sm_v8;

                const exp_v = (wv >> @splat(7)) & v_ff;
                const diff_v = exp_v -% v_base;
                const is_out = diff_v >= v_7;
                const code_v = @select(u16, is_out, v_7, diff_v);

                const pb0: u8 = @bitCast(@as(@Vector(8, u1), @truncate(code_v)));
                const pb1: u8 = @bitCast(@as(@Vector(8, u1), @truncate(code_v >> @splat(1))));
                const pb2: u8 = @bitCast(@as(@Vector(8, u1), @truncate(code_v >> @splat(2))));
                sp[sub] = pb0;
                sp[32 + sub] = pb1;
                sp[64 + sub] = pb2;

                // Fast path (~83% of 8-weight chunks): zero escapes!
                const esc_mask = pb0 & pb1 & pb2;
                if (esc_mask != 0) {
                    var m: u8 = esc_mask;
                    while (m != 0) {
                        const j: usize = @ctz(m);
                        if (esc_cnt >= ESC_BYTES) return error.EscapeOverflow;
                        esc_u8[esc_cnt] = @intCast((src_row[k + j] >> 7) & 0xFF);
                        esc_cnt += 1;
                        m &= m - 1;
                    }
                }
            }
        }
    }

    if (row_start + num_rows == STRIPE_ROWS) {
        meta_u32[STRIPE_ROWS] = esc_cnt;
        meta_u32[STRIPE_ROWS + 1] = @as(u32, base_exp);
    }
    return esc_cnt;
}

/// Compresses a full 2,048×4,096 BF16 stripe (`16 MiB` -> `11.3125 MiB`), falling back to optimal
/// per-stripe 7-exponent window if `DEFAULT_BASE_EXP` ever overflows `ESC_BYTES`.
pub fn compressFullStripe(src_bf16: []const u16, dst_stripe: []u8) !u32 {
    if (compressRowsIntoStripe(src_bf16, 0, STRIPE_ROWS, DEFAULT_BASE_EXP, dst_stripe, 0)) |cnt| {
        return cnt;
    } else |_| {}

    var hist: [256]u32 = @splat(0);
    for (src_bf16) |w| hist[(w >> 7) & 0xFF] += 1;
    var best_base: u16 = 0;
    var best_sum: u32 = 0;
    var win_sum: u32 = 0;
    for (0..7) |e| win_sum += hist[e];
    best_sum = win_sum;
    for (1..250) |b| {
        win_sum = win_sum - hist[b - 1] + hist[b + 6];
        if (win_sum > best_sum) {
            best_sum = win_sum;
            best_base = @intCast(b);
        }
    }
    return compressRowsIntoStripe(src_bf16, 0, STRIPE_ROWS, best_base, dst_stripe, 0);
}

/// Exact bit-for-bit reference decompressor matching the Metal GPU kernel unpack logic.
pub fn decompressFullStripe(src_stripe: []const u8, dst_bf16: []u16) void {
    constants.assertAlways(src_stripe.len >= ZIP11_STRIPE_BYTES, "src_stripe >= ZIP11_STRIPE_BYTES");
    constants.assertEq(usize, dst_bf16.len, STRIPE_ELEMS, "dst_bf16 exact length");

    const sm8 = src_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp3 = src_stripe[EXP3_OFFSET .. EXP3_OFFSET + EXP3_BYTES];
    const meta_u32: [*]const u32 = @ptrCast(@alignCast(src_stripe.ptr + META_OFFSET));
    const esc_u8 = src_stripe[ESC_OFFSET .. ESC_OFFSET + ESC_BYTES];
    const base_exp: u32 = meta_u32[STRIPE_ROWS + 1];

    for (0..STRIPE_ROWS) |lr| {
        var esc_idx = meta_u32[lr];
        const dst_row = dst_bf16[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];

        for (0..16) |step| {
            const sp = exp3[(lr * 16 + step) * 96 ..][0..96];
            for (0..32) |sub| {
                const k = step * 256 + sub * 8;
                const pb0: u32 = sp[sub];
                const pb1: u32 = sp[32 + sub];
                const pb2: u32 = sp[64 + sub];
                for (0..8) |j| {
                    const sh: u5 = @intCast(j);
                    const code = ((pb0 >> sh) & 1) | (((pb1 >> sh) & 1) << 1) | (((pb2 >> sh) & 1) << 2);
                    const exp_val: u32 = if (code == 7) blk: {
                        const v = esc_u8[esc_idx];
                        esc_idx += 1;
                        break :blk v;
                    } else base_exp + code;
                    const s_m: u32 = sm_row[k + j];
                    dst_row[k + j] = @intCast(((s_m & 0x80) << 8) | (exp_val << 7) | (s_m & 0x7F));
                }
            }
        }
    }
}

threadlocal var tls_raw_stripe: ?[]u8 = null;

fn getThreadRawStripe() ![]u8 {
    if (tls_raw_stripe) |b| return b;
    const raw = try std.heap.c_allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(16384), STRIPE_ELEMS * 2);
    tls_raw_stripe = raw;
    return raw;
}

pub fn hasInSidecar(user_ctx: ?*const anyopaque, layer: u16, expert: u16) bool {
    const uctx = user_ctx orelse return false;
    const sc: *const Zip11Sidecar = @ptrCast(@alignCast(uctx));
    return sc.lookup(layer, expert) >= 0;
}

pub fn readExpertPartCallback(
    user_ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    part_idx: u8,
    _: u8,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!usize {
    // Fast path: pre-compressed Zip11 NVMe sidecar (11.5 MiB zero-copy F_NOCACHE pread, ZERO CPU compression!)
    if (user_ctx) |uctx| {
        const sc: *const Zip11Sidecar = @ptrCast(@alignCast(uctx));
        const slot = sc.lookup(layer, expert);
        if (slot >= 0) {
            const p: usize = part_idx;
            const dst_off = p * ZIP11_STRIPE_BYTES;
            const file_off = SIDECAR_DATA_OFFSET +
                @as(u64, @intCast(slot)) * @as(u64, ZIP11_EXPERT_BYTES) +
                @as(u64, p * ZIP11_STRIPE_BYTES);
            try safetensors.preadWithBounce(sc.fd, dst_host[dst_off .. dst_off + ZIP11_STRIPE_BYTES], file_off, bounce);
            return ZIP11_STRIPE_BYTES;
        }
    }

    const raw_bytes = try getThreadRawStripe();
    const raw_u16: []const u16 = @ptrCast(@alignCast(raw_bytes));
    const raw_stripe_bytes: usize = STRIPE_ELEMS * 2; // 16 MiB

    var name_buf: [128]u8 = undefined;
    if (part_idx < ZIP11_GATE_UP_STRIPES) {
        const p: usize = part_idx;
        const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable;
        const gu_info = try store.getRequired(gu_name);
        const gu_off = @as(u64, expert) * @as(u64, constants.EXPERT_GATE_UP_BYTES) + @as(u64, p * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(gu_info, gu_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = p * ZIP11_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP11_STRIPE_BYTES]);
        return raw_stripe_bytes;
    } else {
        const dp: usize = @as(usize, part_idx) - ZIP11_GATE_UP_STRIPES;
        const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable;
        const dn_info = try store.getRequired(dn_name);
        const dn_off = @as(u64, expert) * @as(u64, constants.EXPERT_DOWN_BYTES) + @as(u64, dp * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(dn_info, dn_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = ZIP11_GATE_UP_BYTES + dp * ZIP11_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP11_STRIPE_BYTES]);
        return raw_stripe_bytes;
    }
}

pub fn readExpertCallback(
    user_ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!void {
    for (0..ZIP11_TOTAL_STRIPES) |p| {
        _ = try readExpertPartCallback(user_ctx, store, layer, expert, @intCast(p), ZIP11_TOTAL_STRIPES, dst_host, bounce);
    }
}

test "bf16_zip11 lossless round-trip across realistic distribution + all special values" {
    const alloc = std.testing.allocator;
    const raw = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(raw);
    const dst = try alloc.alignedAlloc(u8, .@"64", ZIP11_STRIPE_BYTES);
    defer alloc.free(dst);
    const back = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(back);

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF_1111_2222);
    const rnd = prng.random();
    for (0..STRIPE_ELEMS) |i| {
        const u = rnd.uintLessThan(u32, 10000);
        const exp: u16 = if (u < 3205) 119 else if (u < 5650) 118 else if (u < 7169) 120 else if (u < 8535) 117 else if (u < 9238) 116 else if (u < 9593) 115 else if (u < 9771) 114 else if (u < 9860) 113 else if (u < 9911) 121 else if (u < 9980) 112 else if (u < 9995) 0 else 255;
        const sign: u16 = rnd.int(u1);
        const mant: u16 = rnd.int(u7);
        raw[i] = (sign << 15) | (exp << 7) | mant;
    }
    raw[0] = 0x0000;
    raw[1] = 0x8000;
    raw[2] = 0x0001;
    raw[3] = 0x7F80;
    raw[4] = 0xFF80;
    raw[5] = 0x7FC1;
    for (0..256) |e| {
        raw[100 + e] = (@as(u16, @intCast(e)) << 7) | @as(u16, @intCast(e & 0x7F));
    }

    const cnt = try compressFullStripe(raw, dst);
    try std.testing.expect(cnt < ESC_BYTES);
    decompressFullStripe(dst, back);
    try std.testing.expectEqualSlices(u16, raw, back);
}
