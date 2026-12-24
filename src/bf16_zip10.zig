//! Move-37 v2: Bit-Exact Lossless 10.9-Bit BF16 Exponent Compression (`BF16-Zip10`) for Tier-1 RAM.
//!
//! Empirical measurements across Muse-Spark-Open-816B-A42B layers 0..61 show H(exp) = 2.55 bits/weight:
//!   top-3 exps {119, 118, 120} = 71.69%  -> 2-bit primary code (0..2)
//!   next-3     {117, 116, 115} = 24.24%  -> 2-bit secondary code (0..2)
//!   next-3     {114, 113, 121} =  3.18%  -> 2-bit tertiary code (0..2)
//!   remaining  (all other 247) =  0.89%  -> raw 8-bit exponent escape
//!
//! Layout per 2,048-row × 4,096-col sub-expert stripe (`16.0 MiB` raw BF16 -> `10.9375 MiB` Zip10):
//!   [0 .. 8.000 MiB)              : `sm8[2048 * 4096]`  (bit 7 = sign, bits 6..0 = 7-bit mantissa)
//!   [8.000 MiB .. 10.000 MiB)     : `exp2[2048 * 512]`  u16 (8 × 2-bit primary codes; 0..2 => lut[0..2], 3 => sec2)
//!   [10.000 MiB .. 10.03125 MiB)  : `meta[8192]` u32:
//!       [0..2049)    = row_sec_off[2049]  (2-bit element index into POOL+0)
//!       [2050..4099) = row_ter_off[2049]  (2-bit element index into POOL+ter_byte_off)
//!       [4100..6149) = row_esc_off[2049]  (byte index into POOL+esc_byte_off)
//!       [6150]       = ter_byte_off       (16B-aligned byte offset within POOL)
//!       [6151]       = esc_byte_off       (16B-aligned byte offset within POOL)
//!       [6152..6161) = lut[9]             (u32 exponent values 0..255)
//!   [10.03125 MiB .. 10.9375 MiB) : `pool[950,272 B]` unified variable-offset pool (`sec2` + `ter2` + `esc8`)
//!
//! Total expert size: 6 stripes × 10.9375 MiB = 65.625 MiB (vs 96.0 MiB raw = 1.463× lossless, vs 72.75 MiB Zip12!),
//! expanding Tier-1 RAM residency to ~6,064–6,126 experts/rank (~76.8% of the 1.644 TB BF16 model in RAM)
//! with 0.000000 KLD (100% bit-for-bit identical BF16).

const std = @import("std");
const constants = @import("constants.zig");
const safetensors = @import("safetensors.zig");

pub const STRIPE_ROWS: usize = 2048;
pub const STRIPE_COLS: usize = constants.MOE_HIDDEN_SIZE; // 4096
pub const STRIPE_ELEMS: usize = STRIPE_ROWS * STRIPE_COLS; // 8,388,608

pub const SM8_OFFSET: usize = 0;
pub const SM8_BYTES: usize = STRIPE_ELEMS; // 8,388,608 (8.000 MiB)

pub const EXP2_OFFSET: usize = SM8_OFFSET + SM8_BYTES;
pub const EXP2_BYTES: usize = STRIPE_ELEMS / 4; // 2,097,152 (2.000 MiB)

pub const META_OFFSET: usize = EXP2_OFFSET + EXP2_BYTES; // 10.000 MiB
pub const META_BYTES: usize = 32 * 1024; // 32,768 (0.03125 MiB)

pub const POOL_OFFSET: usize = META_OFFSET + META_BYTES; // 10.03125 MiB
pub const POOL_BYTES: usize = 950_272; // 928 KiB = 0.90625 MiB (covers >118% of worst-case real stripe!)

pub const ZIP10_STRIPE_BYTES: usize = POOL_OFFSET + POOL_BYTES; // 11,468,800 (10.9375 MiB)
pub const ZIP10_GATE_UP_STRIPES: usize = 4;
pub const ZIP10_DOWN_STRIPES: usize = 2;
pub const ZIP10_TOTAL_STRIPES: usize = ZIP10_GATE_UP_STRIPES + ZIP10_DOWN_STRIPES; // 6

pub const ZIP10_GATE_UP_BYTES: usize = ZIP10_GATE_UP_STRIPES * ZIP10_STRIPE_BYTES; // 45,875,200 (43.75 MiB)
pub const ZIP10_DOWN_BYTES: usize = ZIP10_DOWN_STRIPES * ZIP10_STRIPE_BYTES; // 22,937,600 (21.875 MiB)
pub const ZIP10_EXPERT_BYTES: usize = ZIP10_TOTAL_STRIPES * ZIP10_STRIPE_BYTES; // 68,812,800 (65.625 MiB)

pub const META_SEC_OFF_BASE: usize = 0;
pub const META_TER_OFF_BASE: usize = 2050;
pub const META_ESC_OFF_BASE: usize = 4100;
pub const META_TER_BYTE_OFF: usize = 6150;
pub const META_ESC_BYTE_OFF: usize = 6151;
pub const META_LUT_BASE: usize = 6152;

pub const DEFAULT_LUT: [9]u8 = .{ 119, 118, 120, 117, 116, 115, 114, 113, 121 };

const ScratchBufs = struct {
    raw_stripe: []u8,
    sec_tmp: []u8,
    ter_tmp: []u8,
    esc_tmp: []u8,
};

// Thread-local staging buffers (allocated once per storage/prewarm thread, reused forever)
threadlocal var tls_scratch: ?ScratchBufs = null;

fn getThreadScratch() !*ScratchBufs {
    if (tls_scratch) |*s| return s;
    const raw = try std.heap.c_allocator.alignedAlloc(u8, .@"64", STRIPE_ELEMS * 2);
    errdefer std.heap.c_allocator.free(raw);
    const sec = try std.heap.c_allocator.alignedAlloc(u8, .@"64", STRIPE_ELEMS / 4 + 64); // max 2 MiB
    errdefer std.heap.c_allocator.free(sec);
    const ter = try std.heap.c_allocator.alignedAlloc(u8, .@"64", STRIPE_ELEMS / 4 + 64);
    errdefer std.heap.c_allocator.free(ter);
    const esc = try std.heap.c_allocator.alignedAlloc(u8, .@"64", STRIPE_ELEMS + 64);
    errdefer std.heap.c_allocator.free(esc);
    tls_scratch = .{ .raw_stripe = raw, .sec_tmp = sec, .ter_tmp = ter, .esc_tmp = esc };
    return &tls_scratch.?;
}

fn buildLookupTable(lut: [9]u8) [256]u8 {
    // Value encoding:
    // 0, 1, 2    -> primary exp2 code 0, 1, 2
    // 4, 5, 6    -> primary 3, sec2 code 0, 1, 2
    // 8, 9, 10   -> primary 3, sec2 3, ter2 code 0, 1, 2
    // 15         -> primary 3, sec2 3, ter2 3, raw esc8
    var tbl: [256]u8 = @splat(15);
    tbl[lut[0]] = 0;
    tbl[lut[1]] = 1;
    tbl[lut[2]] = 2;
    tbl[lut[3]] = 4;
    tbl[lut[4]] = 5;
    tbl[lut[5]] = 6;
    tbl[lut[6]] = 8;
    tbl[lut[7]] = 9;
    tbl[lut[8]] = 10;
    return tbl;
}

inline fn append2Bit(buf: []u8, count: *u32, code: u2) void {
    const idx = count.*;
    const byte_idx = idx >> 2;
    const shift: u3 = @intCast((idx & 3) << 1);
    if ((idx & 3) == 0) {
        buf[byte_idx] = @as(u8, code);
    } else {
        buf[byte_idx] |= (@as(u8, code) << shift);
    }
    count.* = idx + 1;
}

pub fn compressFullStripeWithLut(src_bf16: []const u16, lut: [9]u8, dst_stripe: []u8) !usize {
    constants.assertAlways(dst_stripe.len >= ZIP10_STRIPE_BYTES, "dst_stripe >= ZIP10_STRIPE_BYTES");
    constants.assertEq(usize, src_bf16.len, STRIPE_ELEMS, "src_bf16 exact length");

    const scratch = try getThreadScratch();
    const sm8 = dst_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp2_u16: [*]u16 = @ptrCast(@alignCast(dst_stripe.ptr + EXP2_OFFSET));
    const meta_u32: [*]u32 = @ptrCast(@alignCast(dst_stripe.ptr + META_OFFSET));
    const pool = dst_stripe[POOL_OFFSET .. POOL_OFFSET + POOL_BYTES];

    const tbl = buildLookupTable(lut);
    const v_7f: @Vector(8, u16) = @splat(0x007F);
    const v_80: @Vector(8, u16) = @splat(0x0080);

    var sec_cnt: u32 = 0;
    var ter_cnt: u32 = 0;
    var esc_cnt: u32 = 0;

    for (0..STRIPE_ROWS) |lr| {
        meta_u32[META_SEC_OFF_BASE + lr] = sec_cnt;
        meta_u32[META_TER_OFF_BASE + lr] = ter_cnt;
        meta_u32[META_ESC_OFF_BASE + lr] = esc_cnt;

        const src_row = src_bf16[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const e2_row = exp2_u16 + lr * (STRIPE_COLS / 8);

        var k: usize = 0;
        while (k < STRIPE_COLS) : (k += 8) {
            const wv: @Vector(8, u16) = src_row[k..][0..8].*;
            const sm_v16 = (wv & v_7f) | ((wv >> @splat(8)) & v_80);
            const sm_v8: @Vector(8, u8) = @truncate(sm_v16);
            sm_row[k..][0..8].* = sm_v8;

            var packed_e2: u16 = 0;
            inline for (0..8) |j| {
                const exp_u8: u8 = @intCast((src_row[k + j] >> 7) & 0xFF);
                const enc = tbl[exp_u8];
                if (enc < 3) {
                    packed_e2 |= (@as(u16, enc) << @intCast(j * 2));
                } else {
                    packed_e2 |= (@as(u16, 3) << @intCast(j * 2));
                    if (enc < 7) {
                        append2Bit(scratch.sec_tmp, &sec_cnt, @intCast(enc - 4));
                    } else {
                        append2Bit(scratch.sec_tmp, &sec_cnt, 3);
                        if (enc < 11) {
                            append2Bit(scratch.ter_tmp, &ter_cnt, @intCast(enc - 8));
                        } else {
                            append2Bit(scratch.ter_tmp, &ter_cnt, 3);
                            scratch.esc_tmp[esc_cnt] = exp_u8;
                            esc_cnt += 1;
                        }
                    }
                }
            }
            e2_row[k >> 3] = packed_e2;
        }
    }

    meta_u32[META_SEC_OFF_BASE + STRIPE_ROWS] = sec_cnt;
    meta_u32[META_TER_OFF_BASE + STRIPE_ROWS] = ter_cnt;
    meta_u32[META_ESC_OFF_BASE + STRIPE_ROWS] = esc_cnt;

    const sec_bytes = (@as(usize, sec_cnt) + 3) >> 2;
    const ter_bytes = (@as(usize, ter_cnt) + 3) >> 2;
    const esc_bytes: usize = esc_cnt;

    const ter_byte_off = std.mem.alignForward(usize, sec_bytes + 4, 16);
    const esc_byte_off = std.mem.alignForward(usize, ter_byte_off + ter_bytes + 4, 16);
    const total_pool_used = esc_byte_off + esc_bytes;
    if (total_pool_used > POOL_BYTES) {
        return error.PoolOverflow;
    }

    if (sec_bytes > 0) @memcpy(pool[0..sec_bytes], scratch.sec_tmp[0..sec_bytes]);
    @memset(pool[sec_bytes..ter_byte_off], 0);
    if (ter_bytes > 0) @memcpy(pool[ter_byte_off .. ter_byte_off + ter_bytes], scratch.ter_tmp[0..ter_bytes]);
    @memset(pool[ter_byte_off + ter_bytes .. esc_byte_off], 0);
    if (esc_bytes > 0) @memcpy(pool[esc_byte_off .. esc_byte_off + esc_bytes], scratch.esc_tmp[0..esc_bytes]);

    meta_u32[META_TER_BYTE_OFF] = @intCast(ter_byte_off);
    meta_u32[META_ESC_BYTE_OFF] = @intCast(esc_byte_off);
    for (0..9) |i| {
        meta_u32[META_LUT_BASE + i] = @as(u32, lut[i]);
    }
    return total_pool_used;
}

/// Compresses a full 2,048×4,096 BF16 stripe (`16 MiB` -> `10.9375 MiB`), falling back to optimal
/// per-stripe top-9 exponent histogram LUT if `DEFAULT_LUT` ever overflows `POOL_BYTES`.
pub fn compressFullStripe(src_bf16: []const u16, dst_stripe: []u8) !usize {
    if (compressFullStripeWithLut(src_bf16, DEFAULT_LUT, dst_stripe)) |used| {
        return used;
    } else |_| {}

    var hist: [256]u32 = @splat(0);
    for (src_bf16) |w| hist[(w >> 7) & 0xFF] += 1;

    var order: [256]u8 = undefined;
    for (0..256) |i| order[i] = @intCast(i);
    // Partial selection sort for top 9 most frequent exponents
    var best_lut: [9]u8 = undefined;
    for (0..9) |i| {
        var best_j = i;
        for (i + 1..256) |j| {
            if (hist[order[j]] > hist[order[best_j]]) best_j = j;
        }
        const tmp = order[i];
        order[i] = order[best_j];
        order[best_j] = tmp;
        best_lut[i] = order[i];
    }
    return compressFullStripeWithLut(src_bf16, best_lut, dst_stripe);
}

inline fn read2Bit(buf: []const u8, idx: u32) u32 {
    return @as(u32, (buf[idx >> 2] >> @intCast((idx & 3) << 1)) & 3);
}

/// Exact bit-for-bit reference decompressor matching the Metal GPU kernel unpack logic.
pub fn decompressFullStripe(src_stripe: []const u8, dst_bf16: []u16) void {
    constants.assertAlways(src_stripe.len >= ZIP10_STRIPE_BYTES, "src_stripe >= ZIP10_STRIPE_BYTES");
    constants.assertEq(usize, dst_bf16.len, STRIPE_ELEMS, "dst_bf16 exact length");

    const sm8 = src_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp2_u16: [*]const u16 = @ptrCast(@alignCast(src_stripe.ptr + EXP2_OFFSET));
    const meta_u32: [*]const u32 = @ptrCast(@alignCast(src_stripe.ptr + META_OFFSET));
    const pool = src_stripe[POOL_OFFSET .. POOL_OFFSET + POOL_BYTES];

    const ter_byte_off: usize = meta_u32[META_TER_BYTE_OFF];
    const esc_byte_off: usize = meta_u32[META_ESC_BYTE_OFF];
    const sec_buf = pool;
    const ter_buf = pool[ter_byte_off..];
    const esc_buf = pool[esc_byte_off..];

    var lut: [9]u32 = undefined;
    for (0..9) |i| lut[i] = meta_u32[META_LUT_BASE + i];

    for (0..STRIPE_ROWS) |lr| {
        var sec_idx = meta_u32[META_SEC_OFF_BASE + lr];
        var ter_idx = meta_u32[META_TER_OFF_BASE + lr];
        var esc_idx = meta_u32[META_ESC_OFF_BASE + lr];

        const dst_row = dst_bf16[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const e2_row = exp2_u16 + lr * (STRIPE_COLS / 8);

        var k: usize = 0;
        while (k < STRIPE_COLS) : (k += 8) {
            const e2 = e2_row[k >> 3];
            for (0..8) |j| {
                const p: u32 = (e2 >> @intCast(j * 2)) & 3;
                var exp_val: u32 = undefined;
                if (p != 3) {
                    exp_val = lut[p];
                } else {
                    const sc = read2Bit(sec_buf, sec_idx);
                    sec_idx += 1;
                    if (sc != 3) {
                        exp_val = lut[3 + sc];
                    } else {
                        const tc = read2Bit(ter_buf, ter_idx);
                        ter_idx += 1;
                        if (tc != 3) {
                            exp_val = lut[6 + tc];
                        } else {
                            exp_val = esc_buf[esc_idx];
                            esc_idx += 1;
                        }
                    }
                }
                const s_m: u32 = sm_row[k + j];
                dst_row[k + j] = @intCast(((s_m & 0x80) << 8) | (exp_val << 7) | (s_m & 0x7F));
            }
        }
    }
}

/// TierBank `CustomExpertPartReaderFn` callback: reads 16 MiB raw BF16 sub-expert stripe `part_idx`
/// (`0..3` = `gate_up_proj`, `4..5` = `down_proj`) via `F_NOCACHE` and compresses it directly into
/// the `10.9375 MiB` Zip10 stripe inside `dst_host`.
pub fn readExpertPartCallback(
    _: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    part_idx: u8,
    _: u8,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!usize {
    const scratch = try getThreadScratch();
    const raw_bytes = scratch.raw_stripe;
    const raw_u16: []const u16 = @ptrCast(@alignCast(raw_bytes));
    const raw_stripe_bytes: usize = STRIPE_ELEMS * 2; // 16 MiB

    var name_buf: [128]u8 = undefined;
    if (part_idx < ZIP10_GATE_UP_STRIPES) {
        const p: usize = part_idx;
        const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable;
        const gu_info = try store.getRequired(gu_name);
        const gu_off = @as(u64, expert) * @as(u64, constants.EXPERT_GATE_UP_BYTES) + @as(u64, p * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(gu_info, gu_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = p * ZIP10_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP10_STRIPE_BYTES]);
        return raw_stripe_bytes;
    } else {
        const dp: usize = @as(usize, part_idx) - ZIP10_GATE_UP_STRIPES;
        const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable;
        const dn_info = try store.getRequired(dn_name);
        const dn_off = @as(u64, expert) * @as(u64, constants.EXPERT_DOWN_BYTES) + @as(u64, dp * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(dn_info, dn_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = ZIP10_GATE_UP_BYTES + dp * ZIP10_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP10_STRIPE_BYTES]);
        return raw_stripe_bytes;
    }
}

/// Whole-expert fallback reader callback (invokes `readExpertPartCallback` for all 6 stripes).
pub fn readExpertCallback(
    user_ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!void {
    for (0..ZIP10_TOTAL_STRIPES) |p| {
        _ = try readExpertPartCallback(user_ctx, store, layer, expert, @intCast(p), ZIP10_TOTAL_STRIPES, dst_host, bounce);
    }
}

test "bf16_zip10 lossless round-trip across realistic distribution + all special values" {
    const alloc = std.testing.allocator;
    const raw = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(raw);
    const dst = try alloc.alignedAlloc(u8, .@"64", ZIP10_STRIPE_BYTES);
    defer alloc.free(dst);
    const back = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(back);

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF_1234_5678);
    const rnd = prng.random();
    for (0..STRIPE_ELEMS) |i| {
        const u = rnd.uintLessThan(u32, 10000);
        const exp: u16 = if (u < 3205) 119 else if (u < 5650) 118 else if (u < 7169) 120 else if (u < 8535) 117 else if (u < 9238) 116 else if (u < 9593) 115 else if (u < 9771) 114 else if (u < 9860) 113 else if (u < 9911) 121 else if (u < 9980) 112 else if (u < 9995) 0 else 255;
        const sign: u16 = rnd.int(u1);
        const mant: u16 = rnd.int(u7);
        raw[i] = (sign << 15) | (exp << 7) | mant;
    }
    // Inject exact edge cases: +0, -0, subnormals, +inf, -inf, NaN, all 256 exponents
    raw[0] = 0x0000;
    raw[1] = 0x8000;
    raw[2] = 0x0001;
    raw[3] = 0x7F80;
    raw[4] = 0xFF80;
    raw[5] = 0x7FC1;
    for (0..256) |e| {
        raw[100 + e] = (@as(u16, @intCast(e)) << 7) | @as(u16, @intCast(e & 0x7F));
    }

    const used = try compressFullStripe(raw, dst);
    try std.testing.expect(used < POOL_BYTES);
    decompressFullStripe(dst, back);
    try std.testing.expectEqualSlices(u16, raw, back);
}

test "bf16_zip10 fallback LUT on shifted exponent distribution" {
    const alloc = std.testing.allocator;
    const raw = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(raw);
    const dst = try alloc.alignedAlloc(u8, .@"64", ZIP10_STRIPE_BYTES);
    defer alloc.free(dst);
    const back = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(back);

    var prng = std.Random.DefaultPrng.init(0xDEAD_C0DE_9876_5432);
    const rnd = prng.random();
    for (0..STRIPE_ELEMS) |i| {
        const u = rnd.uintLessThan(u32, 100);
        const exp: u16 = if (u < 40) 140 else if (u < 70) 139 else if (u < 85) 141 else if (u < 95) 138 else 137;
        const sign: u16 = rnd.int(u1);
        const mant: u16 = rnd.int(u7);
        raw[i] = (sign << 15) | (exp << 7) | mant;
    }

    const used = try compressFullStripe(raw, dst);
    try std.testing.expect(used < POOL_BYTES);
    decompressFullStripe(dst, back);
    try std.testing.expectEqualSlices(u16, raw, back);
}
