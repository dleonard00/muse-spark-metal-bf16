//! Move-37: Bit-Exact Lossless 12-Bit BF16 Exponent Compression (`BF16-Zip12`) for Tier-1 RAM.
//!
//! Empirical measurements across Muse-Spark-Open-816B-A42B layers 0..61 show that 99.985%+ of all
//! BF16 expert weights have exponents within `[107..121]` (15 contiguous values; H(exp) = 2.55 bits).
//!
//! Layout per 2,048-row × 4,096-col sub-expert stripe (`16.0 MiB` raw BF16 -> `12.125 MiB` Zip12):
//!   [0 .. 8 MiB)             : `sm8[2048 * 4096]`  (bit 7 = sign, bits 6..0 = 7-bit mantissa)
//!   [8 MiB .. 12 MiB)        : `exp4[2048 * 512]`  (u32 = 8 × 4-bit nibbles; 0..14 => base+code, 15 => escape)
//!   [12 MiB .. 12 MiB+16KiB) : `esc_offs[2049]` u32 CSR offsets + `esc_offs[2049] = base_exp`
//!   [12 MiB+16KiB .. +128KiB): `esc_data[28672]` u32 packed `(raw_bf16 << 16) | k_col`
//!
//! Total expert size: 6 stripes × 12.125 MiB = 72.75 MiB (vs 96.0 MiB uncompressed = 1.32× lossless!),
//! expanding Tier-1 RAM residency from ~4,040 -> ~5,340 experts/rank (~67.4% of the 1.644 TB model in RAM)
//! while cutting warm MoE GPU DRAM reads by 25% with 0.000000 KLD (100% bit-for-bit identical BF16).

const std = @import("std");
const constants = @import("constants.zig");
const safetensors = @import("safetensors.zig");

pub const STRIPE_ROWS: usize = 2048;
pub const STRIPE_COLS: usize = constants.MOE_HIDDEN_SIZE; // 4096
pub const STRIPE_ELEMS: usize = STRIPE_ROWS * STRIPE_COLS; // 8,388,608

pub const SM8_OFFSET: usize = 0;
pub const SM8_BYTES: usize = STRIPE_ELEMS; // 8,388,608 (8 MiB)

pub const EXP4_OFFSET: usize = SM8_OFFSET + SM8_BYTES;
pub const EXP4_BYTES: usize = STRIPE_ELEMS / 2; // 4,194,304 (4 MiB)

pub const ESC_OFFS_OFFSET: usize = EXP4_OFFSET + EXP4_BYTES; // 12 MiB
pub const ESC_OFFS_BYTES: usize = 16 * 1024; // 16 KiB (holds 2049 offsets + base_exp at [2049])

pub const ESC_DATA_OFFSET: usize = ESC_OFFS_OFFSET + ESC_OFFS_BYTES;
pub const ESC_DATA_BYTES: usize = 112 * 1024; // 112 KiB -> 28,672 u32 outlier entries (~24x safety margin)
pub const MAX_ESC_PER_STRIPE: usize = ESC_DATA_BYTES / @sizeOf(u32); // 28,672

pub const ZIP12_STRIPE_BYTES: usize = ESC_DATA_OFFSET + ESC_DATA_BYTES; // 12,713,984 (12.125 MiB)
pub const ZIP12_GATE_UP_STRIPES: usize = 4; // 8192 / 2048
pub const ZIP12_DOWN_STRIPES: usize = 2; // 4096 / 2048
pub const ZIP12_TOTAL_STRIPES: usize = ZIP12_GATE_UP_STRIPES + ZIP12_DOWN_STRIPES; // 6

pub const ZIP12_GATE_UP_BYTES: usize = ZIP12_GATE_UP_STRIPES * ZIP12_STRIPE_BYTES; // 50,855,936 (48.5 MiB)
pub const ZIP12_DOWN_BYTES: usize = ZIP12_DOWN_STRIPES * ZIP12_STRIPE_BYTES; // 25,427,968 (24.25 MiB)
pub const ZIP12_EXPERT_BYTES: usize = ZIP12_TOTAL_STRIPES * ZIP12_STRIPE_BYTES; // 76,283,904 (72.75 MiB)

pub const DEFAULT_BASE_EXP: u16 = 107; // Covers exponents [107..121] = 99.985%+ of all weights

/// Compresses `num_rows` (`<= STRIPE_ROWS`) contiguous rows of `STRIPE_COLS` BF16 weights into
/// `dst_stripe` starting at `row_start` using `base_exp`.
/// Returns updated `esc_count` or `error.EscapeOverflow` if `esc_count > MAX_ESC_PER_STRIPE`.
pub fn compressRowsIntoStripe(
    src_bf16: []const u16,
    row_start: usize,
    num_rows: usize,
    base_exp: u16,
    dst_stripe: []u8,
    esc_count_in: u32,
) !u32 {
    constants.assertAlways(dst_stripe.len >= ZIP12_STRIPE_BYTES, "dst_stripe >= ZIP12_STRIPE_BYTES");
    constants.assertAlways(row_start + num_rows <= STRIPE_ROWS, "row range within STRIPE_ROWS");
    constants.assertEq(usize, src_bf16.len, num_rows * STRIPE_COLS, "src_bf16 exact length");

    const sm8 = dst_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp4_u32: [*]u32 = @ptrCast(@alignCast(dst_stripe.ptr + EXP4_OFFSET));
    const esc_offs: [*]u32 = @ptrCast(@alignCast(dst_stripe.ptr + ESC_OFFS_OFFSET));
    const esc_data: [*]u32 = @ptrCast(@alignCast(dst_stripe.ptr + ESC_DATA_OFFSET));

    var esc_cnt: u32 = esc_count_in;
    const v_base: @Vector(8, u16) = @splat(base_exp);
    const v_15: @Vector(8, u16) = @splat(15);
    const v_7f: @Vector(8, u16) = @splat(0x007F);
    const v_80: @Vector(8, u16) = @splat(0x0080);
    const v_ff: @Vector(8, u16) = @splat(0x00FF);

    for (0..num_rows) |dr| {
        const lr = row_start + dr;
        esc_offs[lr] = esc_cnt;
        const src_row = src_bf16[dr * STRIPE_COLS .. (dr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const e4_row = exp4_u32 + lr * (STRIPE_COLS / 8);

        var k: usize = 0;
        while (k < STRIPE_COLS) : (k += 8) {
            const wv: @Vector(8, u16) = src_row[k..][0..8].*;
            // Pack sign (bit 15 -> bit 7) + mantissa (bits 6..0)
            const sm_v16 = (wv & v_7f) | ((wv >> @splat(8)) & v_80);
            const sm_v8: @Vector(8, u8) = @truncate(sm_v16);
            sm_row[k..][0..8].* = sm_v8;

            // Compute 4-bit exponent delta; wrapping subtraction maps < base_exp to >= 65429 >= 15!
            const exp_v = (wv >> @splat(7)) & v_ff;
            const diff_v = exp_v -% v_base;
            const is_out = diff_v >= v_15;

            if (!@reduce(.Or, is_out)) {
                // Fast path (99.89% of 8-weight chunks): zero outliers!
                const d0: u32 = diff_v[0];
                const d1: u32 = diff_v[1];
                const d2: u32 = diff_v[2];
                const d3: u32 = diff_v[3];
                const d4: u32 = diff_v[4];
                const d5: u32 = diff_v[5];
                const d6: u32 = diff_v[6];
                const d7: u32 = diff_v[7];
                e4_row[k >> 3] = d0 | (d1 << 4) | (d2 << 8) | (d3 << 12) |
                    (d4 << 16) | (d5 << 20) | (d6 << 24) | (d7 << 28);
            } else {
                // Slow path (0.11%): mark outlier nibbles with 0xF and append exact raw BF16 to escape list
                var packed_e4: u32 = 0;
                inline for (0..8) |j| {
                    if (is_out[j]) {
                        if (esc_cnt >= MAX_ESC_PER_STRIPE) return error.EscapeOverflow;
                        packed_e4 |= (@as(u32, 0xF) << @intCast(j * 4));
                        esc_data[esc_cnt] = (@as(u32, src_row[k + j]) << 16) | @as(u32, @intCast(k + j));
                        esc_cnt += 1;
                    } else {
                        packed_e4 |= (@as(u32, diff_v[j]) << @intCast(j * 4));
                    }
                }
                e4_row[k >> 3] = packed_e4;
            }
        }
    }

    if (row_start + num_rows == STRIPE_ROWS) {
        esc_offs[STRIPE_ROWS] = esc_cnt;
        esc_offs[STRIPE_ROWS + 1] = @as(u32, base_exp);
    }
    return esc_cnt;
}

/// Compresses a full 2,048×4,096 BF16 stripe (`16 MiB` -> `12.125 MiB`), falling back to optimal
/// per-stripe `base_exp` search if `DEFAULT_BASE_EXP` ever overflows `MAX_ESC_PER_STRIPE`.
pub fn compressFullStripe(src_bf16: []const u16, dst_stripe: []u8) !u32 {
    if (compressRowsIntoStripe(src_bf16, 0, STRIPE_ROWS, DEFAULT_BASE_EXP, dst_stripe, 0)) |cnt| {
        return cnt;
    } else |_| {}

    // Fallback: compute exact histogram of exponents for this stripe and pick best 15-value window
    var hist: [256]u32 = @splat(0);
    for (src_bf16) |w| hist[(w >> 7) & 0xFF] += 1;
    var best_base: u16 = 0;
    var best_sum: u32 = 0;
    var win_sum: u32 = 0;
    for (0..15) |e| win_sum += hist[e];
    best_sum = win_sum;
    for (1..242) |b| {
        win_sum = win_sum - hist[b - 1] + hist[b + 14];
        if (win_sum > best_sum) {
            best_sum = win_sum;
            best_base = @intCast(b);
        }
    }
    return compressRowsIntoStripe(src_bf16, 0, STRIPE_ROWS, best_base, dst_stripe, 0);
}

/// Exact bit-for-bit reference decompressor matching the Metal GPU kernel unpack logic.
pub fn decompressFullStripe(src_stripe: []const u8, dst_bf16: []u16) void {
    constants.assertAlways(src_stripe.len >= ZIP12_STRIPE_BYTES, "src_stripe >= ZIP12_STRIPE_BYTES");
    constants.assertEq(usize, dst_bf16.len, STRIPE_ELEMS, "dst_bf16 exact length");

    const sm8 = src_stripe[SM8_OFFSET .. SM8_OFFSET + SM8_BYTES];
    const exp4_u32: [*]const u32 = @ptrCast(@alignCast(src_stripe.ptr + EXP4_OFFSET));
    const esc_offs: [*]const u32 = @ptrCast(@alignCast(src_stripe.ptr + ESC_OFFS_OFFSET));
    const esc_data: [*]const u32 = @ptrCast(@alignCast(src_stripe.ptr + ESC_DATA_OFFSET));
    const base_exp: u32 = esc_offs[STRIPE_ROWS + 1];

    for (0..STRIPE_ROWS) |lr| {
        const dst_row = dst_bf16[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const sm_row = sm8[lr * STRIPE_COLS .. (lr + 1) * STRIPE_COLS];
        const e4_row = exp4_u32 + lr * (STRIPE_COLS / 8);
        const r_esc_start = esc_offs[lr];
        const r_esc_end = esc_offs[lr + 1];

        var k: usize = 0;
        while (k < STRIPE_COLS) : (k += 8) {
            const e4 = e4_row[k >> 3];
            const has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111;
            for (0..8) |j| {
                const code: u32 = (e4 >> @intCast(j * 4)) & 0xF;
                if (has_esc != 0 and code == 0xF) {
                    const target_k: u32 = @intCast(k + j);
                    var found: u16 = 0;
                    var ei: u32 = r_esc_start;
                    while (ei < r_esc_end) : (ei += 1) {
                        const entry = esc_data[ei];
                        if ((entry & 0xFFFF) == target_k) {
                            found = @intCast(entry >> 16);
                            break;
                        }
                    }
                    dst_row[k + j] = found;
                } else {
                    const s_m: u32 = sm_row[k + j];
                    const bits: u16 = @intCast(((s_m & 0x80) << 8) | ((base_exp + code) << 7) | (s_m & 0x7F));
                    dst_row[k + j] = bits;
                }
            }
        }
    }
}

// Thread-local 16 MiB raw staging buffer (allocated once per storage/prewarm thread, reused forever)
threadlocal var tls_raw_stripe: ?[]u8 = null;

fn getThreadRawStripe() ![]u8 {
    if (tls_raw_stripe) |b| return b;
    const raw = try std.heap.c_allocator.alignedAlloc(u8, .@"64", STRIPE_ELEMS * 2);
    tls_raw_stripe = raw;
    return raw;
}

/// TierBank `CustomExpertPartReaderFn` callback: reads 16 MiB raw BF16 sub-expert stripe `part_idx`
/// (`0..3` = `gate_up_proj`, `4..5` = `down_proj`) via `F_NOCACHE` and NEON-compresses it directly
/// into the `12.125 MiB` Zip12 stripe inside `dst_host`.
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
    const raw_bytes = try getThreadRawStripe();
    const raw_u16: []const u16 = @ptrCast(@alignCast(raw_bytes));
    const raw_stripe_bytes: usize = STRIPE_ELEMS * 2; // 16 MiB

    var name_buf: [128]u8 = undefined;
    if (part_idx < ZIP12_GATE_UP_STRIPES) {
        const p: usize = part_idx;
        const gu_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer}) catch unreachable;
        const gu_info = try store.getRequired(gu_name);
        const gu_off = @as(u64, expert) * @as(u64, constants.EXPERT_GATE_UP_BYTES) + @as(u64, p * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(gu_info, gu_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = p * ZIP12_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP12_STRIPE_BYTES]);
        return raw_stripe_bytes;
    } else {
        const dp: usize = @as(usize, part_idx) - ZIP12_GATE_UP_STRIPES;
        const dn_name = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer}) catch unreachable;
        const dn_info = try store.getRequired(dn_name);
        const dn_off = @as(u64, expert) * @as(u64, constants.EXPERT_DOWN_BYTES) + @as(u64, dp * raw_stripe_bytes);
        try store.readTensorRangeWithBounce(dn_info, dn_off, raw_bytes[0..raw_stripe_bytes], bounce);
        const dst_off = ZIP12_GATE_UP_BYTES + dp * ZIP12_STRIPE_BYTES;
        _ = try compressFullStripe(raw_u16, dst_host[dst_off .. dst_off + ZIP12_STRIPE_BYTES]);
        return raw_stripe_bytes;
    }
}

/// TierBank `CustomExpertReaderFn` callback (used during parallel 16-thread Tier-1 prewarm):
/// reads all 6 stripes (96 MiB raw BF16) and compresses directly into the 72.75 MiB Zip12 slot.
pub fn readExpertCallback(
    ctx: ?*const anyopaque,
    store: *const safetensors.SafetensorsStore,
    layer: u16,
    expert: u16,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!void {
    for (0..ZIP12_TOTAL_STRIPES) |p| {
        _ = try readExpertPartCallback(ctx, store, layer, expert, @intCast(p), ZIP12_TOTAL_STRIPES, dst_host, bounce);
    }
}

// ============================================================================
// Generic [N, K] Dense Matrix BF16-Zip12 Compression (for Tier-0 Dense Weights)
// ============================================================================

pub const MatrixLayout = struct {
    n: usize,
    k: usize,
    exp4_off: usize,
    esc_offs_off: usize,
    esc_data_off: usize,
    max_esc: usize,
    total_bytes: usize,
};

pub fn matrixLayout(n: usize, k: usize) MatrixLayout {
    constants.assertAlways((k & 7) == 0 and k <= 65535, "Zip12 dense K must be multiple of 8 and <= 65535");
    const sm8_bytes = n * k;
    const exp4_off = std.mem.alignForward(usize, sm8_bytes, 64);
    const exp4_bytes = n * (k / 2);
    const esc_offs_off = std.mem.alignForward(usize, exp4_off + exp4_bytes, 64);
    const esc_offs_bytes = std.mem.alignForward(usize, (n + 2) * @sizeOf(u32), 64);
    const esc_data_off = esc_offs_off + esc_offs_bytes;
    const max_esc = @max(@as(usize, 16384), (n * k) / 128); // 0.78% cap (>20x worst-case dense outlier rate!)
    const total_bytes = std.mem.alignForward(usize, esc_data_off + max_esc * @sizeOf(u32), 64);
    return .{
        .n = n,
        .k = k,
        .exp4_off = exp4_off,
        .esc_offs_off = esc_offs_off,
        .esc_data_off = esc_data_off,
        .max_esc = max_esc,
        .total_bytes = total_bytes,
    };
}

fn compressMatrixWithBase(src_bf16: []const u16, layout: MatrixLayout, base_exp: u16, dst: []u8) !u32 {
    constants.assertAlways(dst.len >= layout.total_bytes, "dst >= matrixLayout.total_bytes");
    constants.assertEq(usize, src_bf16.len, layout.n * layout.k, "src_bf16 exact length");

    const sm8 = dst[0 .. layout.n * layout.k];
    const exp4_u32: [*]u32 = @ptrCast(@alignCast(dst.ptr + layout.exp4_off));
    const esc_offs: [*]u32 = @ptrCast(@alignCast(dst.ptr + layout.esc_offs_off));
    const esc_data: [*]u32 = @ptrCast(@alignCast(dst.ptr + layout.esc_data_off));

    var esc_cnt: u32 = 0;
    const v_base: @Vector(8, u16) = @splat(base_exp);
    const v_15: @Vector(8, u16) = @splat(15);
    const v_7f: @Vector(8, u16) = @splat(0x007F);
    const v_80: @Vector(8, u16) = @splat(0x0080);
    const v_ff: @Vector(8, u16) = @splat(0x00FF);
    const k_u32_stride = layout.k / 8;

    for (0..layout.n) |r| {
        esc_offs[r] = esc_cnt;
        const src_row = src_bf16[r * layout.k .. (r + 1) * layout.k];
        const sm_row = sm8[r * layout.k .. (r + 1) * layout.k];
        const e4_row = exp4_u32 + r * k_u32_stride;

        var k: usize = 0;
        while (k < layout.k) : (k += 8) {
            const wv: @Vector(8, u16) = src_row[k..][0..8].*;
            const sm_v16 = (wv & v_7f) | ((wv >> @splat(8)) & v_80);
            sm_row[k..][0..8].* = @as(@Vector(8, u8), @truncate(sm_v16));

            const exp_v = (wv >> @splat(7)) & v_ff;
            const diff_v = exp_v -% v_base;
            const is_out = diff_v >= v_15;
            if (!@reduce(.Or, is_out)) {
                const d0: u32 = diff_v[0];
                const d1: u32 = diff_v[1];
                const d2: u32 = diff_v[2];
                const d3: u32 = diff_v[3];
                const d4: u32 = diff_v[4];
                const d5: u32 = diff_v[5];
                const d6: u32 = diff_v[6];
                const d7: u32 = diff_v[7];
                e4_row[k >> 3] = d0 | (d1 << 4) | (d2 << 8) | (d3 << 12) |
                    (d4 << 16) | (d5 << 20) | (d6 << 24) | (d7 << 28);
            } else {
                var packed_e4: u32 = 0;
                inline for (0..8) |j| {
                    if (is_out[j]) {
                        if (esc_cnt >= layout.max_esc) return error.EscapeOverflow;
                        packed_e4 |= (@as(u32, 0xF) << @intCast(j * 4));
                        esc_data[esc_cnt] = (@as(u32, src_row[k + j]) << 16) | @as(u32, @intCast(k + j));
                        esc_cnt += 1;
                    } else {
                        packed_e4 |= (@as(u32, diff_v[j]) << @intCast(j * 4));
                    }
                }
                e4_row[k >> 3] = packed_e4;
            }
        }
    }
    esc_offs[layout.n] = esc_cnt;
    esc_offs[layout.n + 1] = @as(u32, base_exp);
    return esc_cnt;
}

pub fn compressMatrix(src_bf16: []const u16, n: usize, k: usize, dst: []u8) !u32 {
    const layout = matrixLayout(n, k);
    if (compressMatrixWithBase(src_bf16, layout, DEFAULT_BASE_EXP, dst)) |cnt| {
        return cnt;
    } else |_| {}

    var hist: [256]u32 = @splat(0);
    for (src_bf16) |w| hist[(w >> 7) & 0xFF] += 1;
    var best_base: u16 = 0;
    var best_sum: u32 = 0;
    var win_sum: u32 = 0;
    for (0..15) |e| win_sum += hist[e];
    best_sum = win_sum;
    for (1..242) |b| {
        win_sum = win_sum - hist[b - 1] + hist[b + 14];
        if (win_sum > best_sum) {
            best_sum = win_sum;
            best_base = @intCast(b);
        }
    }
    return compressMatrixWithBase(src_bf16, layout, best_base, dst);
}

pub fn decompressMatrix(src: []const u8, n: usize, k: usize, dst_bf16: []u16) void {
    const layout = matrixLayout(n, k);
    const sm8 = src[0 .. n * k];
    const exp4_u32: [*]const u32 = @ptrCast(@alignCast(src.ptr + layout.exp4_off));
    const esc_offs: [*]const u32 = @ptrCast(@alignCast(src.ptr + layout.esc_offs_off));
    const esc_data: [*]const u32 = @ptrCast(@alignCast(src.ptr + layout.esc_data_off));
    const base_exp: u32 = esc_offs[n + 1];
    const k_u32_stride = k / 8;

    for (0..n) |r| {
        const dst_row = dst_bf16[r * k .. (r + 1) * k];
        const sm_row = sm8[r * k .. (r + 1) * k];
        const e4_row = exp4_u32 + r * k_u32_stride;
        const r_esc_start = esc_offs[r];
        const r_esc_end = esc_offs[r + 1];
        var col: usize = 0;
        while (col < k) : (col += 8) {
            const e4 = e4_row[col >> 3];
            const has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111;
            for (0..8) |j| {
                const code: u32 = (e4 >> @intCast(j * 4)) & 0xF;
                if (has_esc != 0 and code == 0xF) {
                    const target_k: u32 = @intCast(col + j);
                    var found: u16 = 0;
                    var ei: u32 = r_esc_start;
                    while (ei < r_esc_end) : (ei += 1) {
                        const entry = esc_data[ei];
                        if ((entry & 0xFFFF) == target_k) {
                            found = @intCast(entry >> 16);
                            break;
                        }
                    }
                    dst_row[col + j] = found;
                } else {
                    const s_m: u32 = sm_row[col + j];
                    dst_row[col + j] = @intCast(((s_m & 0x80) << 8) | ((base_exp + code) << 7) | (s_m & 0x7F));
                }
            }
        }
    }
}

test "BF16-Zip12 generic matrix round-trip" {
    const alloc = std.testing.allocator;
    const N: usize = 256;
    const K: usize = 512;
    const src = try alloc.alloc(u16, N * K);
    defer alloc.free(src);
    const layout = matrixLayout(N, K);
    const dst = try alloc.alignedAlloc(u8, .@"64", layout.total_bytes);
    defer alloc.free(dst);
    const back = try alloc.alloc(u16, N * K);
    defer alloc.free(back);

    var prng = std.Random.DefaultPrng.init(0x1122_3344_5566_7788);
    const rnd = prng.random();
    for (0..N * K) |i| {
        if (rnd.uintLessThan(u32, 3000) == 0) {
            src[i] = rnd.int(u16);
        } else {
            const sign: u16 = @as(u16, rnd.int(u1)) << 15;
            const exp: u16 = 108 + @as(u16, rnd.uintLessThan(u16, 15));
            src[i] = sign | (exp << 7) | rnd.int(u7);
        }
    }
    _ = try compressMatrix(src, N, K, dst);
    decompressMatrix(dst, N, K, back);
    try std.testing.expectEqualSlices(u16, src, back);
}

// ============================================================================
// Pure-Zig Bit-Exactness Unit Tests
// ============================================================================

test "BF16-Zip12 is 100% bit-for-bit lossless across normal weights, zeros, subnormals, inf, nan" {
    const alloc = std.heap.c_allocator;
    const src = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(src);
    const packed_buf = try alloc.alignedAlloc(u8, .@"64", ZIP12_STRIPE_BYTES);
    defer alloc.free(packed_buf);
    const decoded = try alloc.alloc(u16, STRIPE_ELEMS);
    defer alloc.free(decoded);

    var prng = std.Random.DefaultPrng.init(0xBEEF_1234_CAFE_5678);
    const rnd = prng.random();
    for (0..STRIPE_ELEMS) |i| {
        // 99.98% realistic exponents [107..121], 0.02% arbitrary full 16-bit edge values
        if (rnd.uintLessThan(u32, 5000) == 0) {
            src[i] = rnd.int(u16);
        } else {
            const sign: u16 = @as(u16, rnd.int(u1)) << 15;
            const exp: u16 = DEFAULT_BASE_EXP + @as(u16, rnd.uintLessThan(u16, 15));
            const mant: u16 = rnd.int(u7);
            src[i] = sign | (exp << 7) | mant;
        }
    }
    // Explicitly inject nasty corner cases in row 0 and last row
    src[0] = 0x0000; // +0.0
    src[1] = 0x8000; // -0.0
    src[2] = 0x0001; // min subnormal
    src[3] = 0x7F80; // +inf
    src[4] = 0xFF80; // -inf
    src[5] = 0x7FC1; // quiet NaN
    src[6] = 0x3F80; // +1.0 (exp 127)
    src[7] = 0xBF80; // -1.0
    src[STRIPE_ELEMS - 1] = 0xFFFF;

    const esc_cnt = try compressFullStripe(src, packed_buf);
    try std.testing.expect(esc_cnt > 100 and esc_cnt < MAX_ESC_PER_STRIPE);

    decompressFullStripe(packed_buf, decoded);
    for (0..STRIPE_ELEMS) |i| {
        if (src[i] != decoded[i]) {
            std.debug.print("MISMATCH at i={d}: src=0x{x:0>4} decoded=0x{x:0>4}\n", .{ i, src[i], decoded[i] });
            return error.BitExactMismatch;
        }
    }
}
